"""Tool output compaction: shorten each tool result with rule-based techniques.

A tool result is replaced by a shorter text (long logs trimmed to their failures and totals,
file reads elided to an outline, repeated lines pointing at the earlier output that holds them,
search hits grouped, JSON arrays reduced to a schema and samples). The techniques are
deterministic rules, grouped in the levels light, medium and heavy, each containing the one
before, and each has an option that turns it off. A result is compacted once, ``delay_in_turns`` turns after it arrived (0 compacts it
before the model first sees it), and never again.

The compacted text is a message patch on the result block, so it applies to every later request
of the run and the prompt prefix before it stays the same. Error results and results without
text are left alone. The text each technique works on, and the text of the earlier results it
may point to, is what the model currently sees.

Repeat pointers written into a result are recorded in the plugin's run state (see
``POINTERS_KEY``) with the lines they stand for, so a later layer that removes or rewrites the
output a pointer names can put those lines back.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from itertools import groupby
from typing import Literal, NamedTuple

from agency.plugin_infra import HookPoint, Plugin

# A relative import, so that loading this file again also reads the technique library again.
from ._tool_output_compaction import (
    LEVELS,
    REGISTRY,
    TEXT_FIELDS,
    Ctx,
    classify,
    compact_text,
)

LOGGER = logging.getLogger(__name__)

POINTERS_KEY = "pointers"
"""Run-state key: ``{result block hash: {pointer marker: [hash of the block the marker names,
text of that block when the marker was written, the lines the marker stands for]}}``."""

DONE_KEY = "done"
"""Run-state key: ``{result block hash: True}`` for every result already given its one chance."""

META_KEY = "meta"
"""Run-state key: ``{result block hash: [command, output kind]}``, fixed when the result is first
seen."""

POINTER = re.compile(r"\[same (\d+) lines as output #(\d+)(?: \(.*?\))?, lines (\d+)-(\d+)\]")

FALLBACK_COMMAND_FIELDS = ("file_path", "path", "pattern", "url")


TECHNIQUE_OPTIONS = {
    "layout_cleanup": "M1",
    "cross_output_repeated_lines": "M2",
    "repeated_multi_line_blocks": "M3",
    "query_biased_line_selection": "M6",
    "run_output_compaction": "M7",
    "test_summary_compactor": "M8",
    "failure_block_clustering": "M9",
    "diff_against_last_passing_run": "M10",
    "compiler_diagnostics": "M11",
    "stack_trace_filtering": "M12",
    "code_read_compaction": "M13",
    "outline_elision": "M14",
    "zero_context_diffs": "M15",
    "structural_diff_postprocessing": "M16",
    "search_trimming": "M17",
    "grep_hits_grouped_by_file": "M18",
    "compressed_directory_listings": "M19",
    "table_compaction": "M20",
    "json_yaml_shape_compression": "M21",
    "json_arrays_schema_and_samples": "M21s",
}
"""The option that turns each technique of the level on or off, with the technique's id."""


@dataclass
class ToolOutputCompactionOptions:
    level: Literal["light", "medium", "heavy"] = "heavy"
    """The technique level: ``light``, ``medium`` or ``heavy`` (each includes the one before)."""

    delay_in_turns: int = 0
    """How many turns a result stays as it arrived before it is compacted. 0 compacts a result
    before the model first sees it."""

    layout_cleanup: bool = True
    """M1, light level and above. Removes ANSI codes, progress states and extra whitespace."""

    cross_output_repeated_lines: bool = True
    """M2, medium level and above. Replaces lines an earlier result holds with a pointer to that result."""

    repeated_multi_line_blocks: bool = True
    """M3, light level and above. Keeps the first copy of a repeated block."""

    query_biased_line_selection: bool = True
    """M6, heavy level and above. Keeps the lines of a long output that fit a token budget."""

    run_output_compaction: bool = True
    """M7, medium level and above. Trims the middle of repeating line patterns in run output."""

    test_summary_compactor: bool = True
    """M8, medium level and above. Drops passing test lines."""

    failure_block_clustering: bool = True
    """M9, medium level and above. Keeps one of each group of alike test failures."""

    diff_against_last_passing_run: bool = True
    """M10, medium level and above. Drops lines the last passing run of the command also printed."""

    compiler_diagnostics: bool = True
    """M11, light level and above. Keeps the first error of each file and line and collapses repeats."""

    stack_trace_filtering: bool = True
    """M12, medium level and above. Skips library frames of stack traces."""

    code_read_compaction: bool = True
    """M13, light level and above. Removes license headers and extra blank lines from code reads."""

    outline_elision: bool = True
    """M14, heavy level and above. Replaces long function bodies of code reads with their outline."""

    zero_context_diffs: bool = True
    """M15, light level and above. Drops unchanged lines of diffs."""

    structural_diff_postprocessing: bool = True
    """M16, medium level and above. Marks whitespace changes, import reorders and moved blocks."""

    search_trimming: bool = True
    """M17, medium level and above. Cuts long search hits and caps the hits of each file."""

    grep_hits_grouped_by_file: bool = True
    """M18, light level and above. Groups search hits under their file."""

    compressed_directory_listings: bool = True
    """M19, heavy level and above. Shortens directory listings."""

    table_compaction: bool = True
    """M20, light level and above. Removes table borders and padding."""

    json_yaml_shape_compression: bool = True
    """M21, light level and above. Writes uniform arrays as one header and one row per entry."""

    json_arrays_schema_and_samples: bool = True
    """M21s, heavy level and above. Replaces long arrays with a schema and samples."""

    def __post_init__(self) -> None:
        if self.level not in LEVELS:
            raise ValueError(f"level is one of {sorted(LEVELS)}, not {self.level!r}")
        if isinstance(self.delay_in_turns, bool) or not isinstance(self.delay_in_turns, int):
            raise ValueError("delay_in_turns must be an integer")
        if self.delay_in_turns < 0:
            raise ValueError("delay_in_turns must not be negative")


class ResultHistory(NamedTuple):
    tool_name: str
    command: str
    kind: str
    query: str
    prior: "list[dict]"
    prior_keys: "list[str]"


def command_of(arguments: dict) -> str:
    """The command, path or pattern a tool call was given, as one string."""
    for key in ("command", "cmd"):
        value = arguments.get(key)
        if isinstance(value, list):
            return " ".join(str(part) for part in value)
        if isinstance(value, str):
            return value
    for key in FALLBACK_COMMAND_FIELDS:
        if isinstance(arguments.get(key), str):
            return arguments[key]
    return json.dumps(arguments)[:500]


def unwrap(text: str) -> "tuple[str, tuple[str, dict] | None]":
    """The native harness returns a tool result as a JSON object with the command output in one
    field; other harnesses return plain text. Returns the text to compact and, for JSON, the
    field and the whole object to put the compacted text back."""
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except ValueError:
            return text, None
        if isinstance(parsed, dict):
            for field in TEXT_FIELDS:
                if isinstance(parsed.get(field), str):
                    return parsed[field], (field, parsed)
    return text, None


def rewrap(text: str, wrapper: "tuple[str, dict] | None") -> str:
    if wrapper is None:
        return text
    field, parsed = wrapper
    return json.dumps({**parsed, field: text})


def arguments_of(tool_use: dict) -> dict:
    raw = tool_use.get("arguments")
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
    except (ValueError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


class ToolOutputCompaction(Plugin):
    name = "tool_output_compaction"
    display_name = "Tool output compaction"
    options_type = ToolOutputCompactionOptions

    def __init__(self, options=None, *, instance_name=None) -> None:
        super().__init__(options, instance_name=instance_name)
        self.bind(
            HookPoint.TOOL_OUTPUT,
            self.compact_tool_output,
            arrival_only=self.options.delay_in_turns == 0,
        )

    def compact_tool_output(self, context) -> None:
        state = context.plugin_run_state
        done = state.setdefault(DONE_KEY, {})
        block = context.block
        if (
            block.block_hash in done
            or context.is_error
            or context.age_in_turns < self.options.delay_in_turns
            or len(block.shown) != 1
            or not isinstance(block.shown[0].get("text"), str)
        ):
            return
        done[block.block_hash] = True
        text, wrapper = unwrap(context.text)
        history = self._history(context, state.setdefault(META_KEY, {}))
        ctx = Ctx(
            tool=history.tool_name,
            command=history.command,
            kind=history.kind,
            query=history.query,
            prior=history.prior,
        )
        skipped = tuple(
            key for name, key in TECHNIQUE_OPTIONS.items() if not getattr(self.options, name)
        )
        outcome = compact_text(text, ctx, self.options.level, skip=skipped)
        for technique_id, error in outcome.failures:
            LOGGER.warning("tool output compaction: %s failed: %s", technique_id, error)
        if not outcome.applied:
            return
        context.replace_text(rewrap(outcome.text, wrapper))
        self._record_pointers(state, block.block_hash, outcome.text, history)
        names = [f"{key} {REGISTRY[key].name}" for key in outcome.applied]
        context.report.update(
            {
                "tool": history.tool_name,
                "kind": history.kind,
                "chars_before": len(text),
                "chars_after": len(outcome.text),
                "techniques": names,
            }
        )
        if len(names) > 1:
            context.report["text_steps"] = {
                "input": text,
                "steps": [{"name": n, "text": out} for n, out in zip(names, outcome.outputs)],
            }

    def _history(self, context, meta: dict) -> ResultHistory:
        """What the techniques need to know about the result at hand, read from the request's
        messages up to the result: its tool name and command, its output kind, what the model was
        saying when it made the call, and the earlier results as the model sees them now."""
        current = context.block
        calls: "dict[str, tuple[str, dict]]" = {}
        query = ""
        prior: "list[dict]" = []
        prior_keys: "list[str]" = []
        for _message_index, grouped in groupby(
            context.egress.blocks(), key=lambda view: view.message_index
        ):
            message_views = list(grouped)
            if message_views[0].role == "assistant":
                query = self._remember_calls(message_views, calls)
                continue
            for view in message_views:
                if (view.message_index, view.block_index) == (
                    current.message_index,
                    current.block_index,
                ):
                    return self._history_of(current, meta, calls, query, prior, prior_keys)
                if self._is_numbered_result(view.original):
                    name, arguments = self._call_of(view, calls)
                    command, kind = self._meta_of(view, meta, name, arguments)
                    shown = unwrap(view.shown_text)[0] if view.shown_text else ""
                    prior.append({"tool": name, "command": command, "kind": kind, "text": shown})
                    prior_keys.append(view.block_hash)
        return self._history_of(current, meta, calls, query, prior, prior_keys)

    def _history_of(self, view, meta, calls, query, prior, prior_keys) -> ResultHistory:
        name, arguments = self._call_of(view, calls)
        command, kind = self._meta_of(view, meta, name, arguments)
        return ResultHistory(name, command, kind, query, prior, prior_keys)

    @staticmethod
    def _call_of(view, calls: dict) -> "tuple[str, dict]":
        return calls.get(view.original.get("tool_call_id"), ("", {}))

    @staticmethod
    def _meta_of(view, meta: dict, name: str, arguments: dict) -> "tuple[str, str]":
        """The command and output kind of a result, decided when it was first seen."""
        if view.block_hash not in meta:
            command = command_of(arguments)
            meta[view.block_hash] = [
                command,
                classify(name, command, unwrap(view.original["text"])[0]),
            ]
        command, kind = meta[view.block_hash]
        return command, kind

    @staticmethod
    def _remember_calls(message_views: list, calls: dict) -> str:
        """Record the tool calls of one assistant message; returns its text and raw call
        arguments, which is what the model was saying when it made them."""
        parts = []
        for view in message_views:
            block = view.original
            if block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
            elif block.get("type") == "tool_use":
                calls[block.get("id")] = (str(block.get("name") or ""), arguments_of(block))
                parts.append(str(block.get("arguments")))
        return "\n".join(parts)

    @staticmethod
    def _is_numbered_result(block: dict) -> bool:
        return (
            block.get("type") == "tool_result"
            and isinstance(block.get("text"), str)
            and not block.get("is_error")
        )

    @staticmethod
    def _record_pointers(state: dict, key: str, text: str, history: ResultHistory) -> None:
        prior = history.prior
        for match in POINTER.finditer(text):
            number, first, last = int(match.group(2)), int(match.group(3)), int(match.group(4))
            if 1 <= number <= len(prior):
                lines = "\n".join(prior[number - 1]["text"].split("\n")[first - 1 : last])
                state.setdefault(POINTERS_KEY, {}).setdefault(key, {})[match.group(0)] = [
                    history.prior_keys[number - 1],
                    prior[number - 1]["text"],
                    lines,
                ]

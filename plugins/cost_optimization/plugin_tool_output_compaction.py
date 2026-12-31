"""Tool output compaction: shorten each tool result with rule-based techniques.

A tool result is replaced by a shorter text (passing tests and library stack frames dropped,
repeated lines pointing at the earlier output that holds them,
search hits grouped, uniform JSON arrays written as rows). The techniques are
deterministic rules, and each has an option that turns it off. A result is compacted once, before
the model first sees it.

The compacted text is a message patch on the result block, so it applies to every later request
of the run and the prompt prefix before it stays the same. Error results and results without
text are left alone. The text each technique works on, and the text of the earlier results it
may point to, is what the model currently sees.

Repeat pointers written into a result are recorded in the plugin's run state (see
``POINTERS_KEY``) with the lines they stand for. When a request no longer shows those lines in the
output a pointer names, because the harness trimmed its history or another plugin rewrote that
output, the lines are put back in place of the pointer.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from itertools import groupby
from typing import NamedTuple

from agency.plugin_infra import HookPoint, Plugin

# A relative import, so that loading this file again also reads the technique library again.
from ._tool_output_compaction import (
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
    "test_and_build_output": "M2",
    "structured_data": "M3",
    "repeated_content": "M4",
}
"""The option that turns each technique on or off, with the technique's id."""


@dataclass
class ToolOutputCompactionOptions:
    layout_cleanup: bool = True
    """M1. Removes ANSI codes and covered progress states."""

    test_and_build_output: bool = True
    """M2. Drops passing-test lines and all but the innermost library stack frames."""

    structured_data: bool = True
    """M3. Writes JSON, YAML and tables as rows and groups search hits by file."""

    repeated_content: bool = True
    """M4. Replaces repeated blocks, and lines an earlier result holds, with markers."""

    def __post_init__(self) -> None:
        for option in TECHNIQUE_OPTIONS:
            if not isinstance(getattr(self, option), bool):
                raise ValueError(f"{option} must be true or false")


class ResultHistory(NamedTuple):
    tool_name: str
    command: str
    kind: str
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
        self.bind(HookPoint.TOOL_OUTPUT, self.compact_tool_output)
        self.bind(HookPoint.LLM_EGRESS, self.restore_dangling_pointers)

    def compact_tool_output(self, context) -> None:
        state = context.plugin_run_state
        done = state.setdefault(DONE_KEY, {})
        block = context.block
        if (
            block.block_hash in done
            or context.is_error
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
            prior=history.prior,
        )
        skipped = tuple(
            key for name, key in TECHNIQUE_OPTIONS.items() if not getattr(self.options, name)
        )
        outcome = compact_text(text, ctx, skip=skipped)
        for technique_id, error in outcome.failures:
            LOGGER.warning("tool output compaction: %s failed: %s", technique_id, error)
        if not outcome.applied:
            return
        context.replace_text(rewrap(outcome.text, wrapper))
        if "M4" in outcome.applied:
            self._record_pointers(state, block.block_hash, text, outcome.text, history)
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

    def restore_dangling_pointers(self, context) -> None:
        """Put back the lines of every pointer whose output this request does not show any more."""
        pointers = context.plugin_run_state.get(POINTERS_KEY)
        if not pointers:
            return
        restored = 0
        prior = []
        # Use the same numbering as _history. An earlier result may still be present
        # but have moved to a different position or had its lines edited.
        for view in context.blocks():
            if not self._is_numbered_result(view.original):
                continue
            text, wrapper = unwrap(view.shown_text)
            original = text
            recorded = pointers.get(view.block_hash)
            if recorded and view.patch_origin == context.origin and len(view.shown) == 1:
                for marker, (target, target_text, lines) in recorded.items():
                    position = int(POINTER.fullmatch(marker).group(2)) - 1
                    if position < len(prior) and prior[position] == (target, target_text):
                        continue
                    text = text.replace(marker, lines)
                if text != original:
                    context.replace_text(view, rewrap(text, wrapper))
                    restored += 1
            prior.append((view.block_hash, text))
        if restored:
            context.report["restored_results"] = restored

    def _history(self, context, meta: dict) -> ResultHistory:
        """What the techniques need to know about the result at hand, read from the request's
        messages up to the result: its tool name and command, its output kind, and the earlier
        results as the model sees them now."""
        current = context.block
        calls: "dict[str, tuple[str, dict]]" = {}
        prior: "list[dict]" = []
        prior_keys: "list[str]" = []
        for _message_index, grouped in groupby(
            context.egress.blocks(), key=lambda view: view.message_index
        ):
            message_views = list(grouped)
            if message_views[0].role == "assistant":
                self._remember_calls(message_views, calls)
                continue
            for view in message_views:
                if (view.message_index, view.block_index) == (
                    current.message_index,
                    current.block_index,
                ):
                    return self._history_of(current, meta, calls, prior, prior_keys)
                if self._is_numbered_result(view.original):
                    name, arguments = self._call_of(view, calls)
                    command, kind = self._meta_of(view, meta, name, arguments)
                    shown = unwrap(view.shown_text)[0] if view.shown_text else ""
                    prior.append({"tool": name, "command": command, "kind": kind, "text": shown})
                    prior_keys.append(view.block_hash)
        return self._history_of(current, meta, calls, prior, prior_keys)

    def _history_of(self, view, meta, calls, prior, prior_keys) -> ResultHistory:
        name, arguments = self._call_of(view, calls)
        command, kind = self._meta_of(view, meta, name, arguments)
        return ResultHistory(name, command, kind, prior, prior_keys)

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
    def _remember_calls(message_views: list, calls: dict) -> None:
        """Record the tool calls of one assistant message."""
        for view in message_views:
            block = view.original
            if block.get("type") == "tool_use":
                calls[block.get("id")] = (str(block.get("name") or ""), arguments_of(block))

    @staticmethod
    def _is_numbered_result(block: dict) -> bool:
        return (
            block.get("type") == "tool_result"
            and isinstance(block.get("text"), str)
            and not block.get("is_error")
        )

    @staticmethod
    def _record_pointers(
        state: dict, key: str, original: str, text: str, history: ResultHistory
    ) -> None:
        prior = history.prior
        # Pointer-like text the tool itself printed is never recorded.
        printed = {match.group(0) for match in POINTER.finditer(original)}
        for match in POINTER.finditer(text):
            number, first, last = int(match.group(2)), int(match.group(3)), int(match.group(4))
            if match.group(0) not in printed and 1 <= number <= len(prior):
                lines = "\n".join(prior[number - 1]["text"].split("\n")[first - 1 : last])
                state.setdefault(POINTERS_KEY, {}).setdefault(key, {})[match.group(0)] = [
                    history.prior_keys[number - 1],
                    prior[number - 1]["text"],
                    lines,
                ]

"""Mechanical compaction: rewrite the turns since the last compaction in place, without a model call.

Each request, the turns since the last compaction (the window, up to the newest turn) are rewritten
by sixteen techniques as message patches: unused outputs are dropped or cut to the lines the
model is likely to need, outputs and lines that later calls replaced or repeated are removed, and
details of edits, scripts and repeated commands are shortened. A window is applied only when the
saving pays for the cache write it causes: the removed characters, read by the calls still to
come, must outweigh the written ones by ``write_read_ratio``. Once applied, a turn is final; the
next window starts after it, so the prompt prefix stays stable between windows.

An unused output is decided by trained reuse models (``models/mechanical_compaction``, see
``SOURCE.txt`` there): keep it, drop it, or drop runs of its lines, whichever has the best expected
net saving, with the probability that the model goes back for it. The same line model compacts the
system prompt once, at the first request, by reading it as a file against the task message.

The models need scikit-learn, joblib and numpy, optional dependencies of the project. Attaching the
plugin fails with a message that says what to install when they are missing or the models do not
load. ``reuse_models`` supplies stand-in models that need none of them.

This is the measured configuration of the mechanical window with dynamic trigger, dynamic line
cut-off and veto: ``compact_trigger="dynamic"``, line granularity, system prompt compaction by line
score. Nothing else of the source's options is ported.

What a later layer finds in ``plugin_run_state`` (read it with
``state.plugin_run_state(instance_name)``; the instance name is ``mechanical_compaction`` unless
the plugin was given another):

* ``windows_applied``: the number of windows compacted so far.
* ``window_boundaries``: one dictionary per applied window, oldest first, with ``first_turn`` and
  ``last_turn`` (turn indexes, from 0, inclusive), ``message_range`` (the first message index of the
  window and the end, exclusive), ``anchor_message_index`` (the last message before the window, or
  -1; the request that ended there is the cache entry the window's request can hit),
  ``turns_total``, ``chars_before``, ``chars_after``, ``remaining_calls_estimate`` and
  ``techniques`` (characters removed and items per technique).
* ``compacted_outputs``: tool call id to a list of ``{"window", "technique", "removed_lines"}``, one
  entry per technique that took lines from that output; ``removed_lines`` is the list of line
  indexes, or None when the whole output was replaced by a pointer.
* ``pointers``: block hash of a tool result to ``{marker: (hash of the result the marker names, its
  text then, the lines the marker stands for)}``, for the repeat pointers the tool output
  compactor wrote.
* ``system_prompt_kept_lines``: block hash of a system text block to the set of its line indexes
  that were kept.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable

from agency.llm.message_store import REQUEST_ENVELOPE_ROLE, MessageBlock, block_of
from agency.plugin_infra import Plugin, llm_egress

from . import _mechanical_compaction_reuse_decisions as decisions_module
from . import _mechanical_compaction_reuse_models as models_module
from . import _mechanical_compaction_turns as turns_module
from . import _mechanical_compaction_window as window_module
from ._mechanical_compaction_reuse_decisions import SYSTEM_PROMPT_FILE, PriceTable
from ._mechanical_compaction_reuse_models import (
    LineScores,
    ReuseModels,
    ReuseModelUnavailable,
    load_reuse_models,
)
from ._mechanical_compaction_window import (
    ToolOutputCompactionRequest,
    ToolOutputCompactor,
    unwrap_tool_result_text,
)

__all__ = [
    "LineScores",
    "MechanicalCompaction",
    "MechanicalCompactionOptions",
    "ReuseModelUnavailable",
    "ReuseModels",
    "ToolOutputCompactionRequest",
    "ToolOutputCompactor",
    "build_reuse_line_scorer",
]

DEFAULT_PRICE_TABLE = (1.1e-7, 1.1e-8, 1.375e-7, 5.5e-7)
"""Price per token of new input, cache read, cache write and output, in the measured configuration."""

RULE_LIBRARY = "rule_library"
REPEAT_POINTER = re.compile(
    r"\[same (\d+) lines as output #(\d+)(?: \(.*?\))?, lines (\d+)-(\d+)\]"
)
CHARS_PER_TOKEN = decisions_module.CHARS_PER_TOKEN
MAXIMUM_POINTER_DEPTH = 8


def shipped_remaining_calls() -> "tuple[float, ...]":
    """The estimated number of calls still to come, by the number of turns so far, of the measured
    configuration."""
    path = models_module.SHIPPED_MODEL_DIRECTORY / "remaining_calls_estimate.json"
    return tuple(float(value) for value in json.loads(path.read_text()))


@dataclass
class MechanicalCompactionOptions:
    price_table: tuple = DEFAULT_PRICE_TABLE
    """Price per token of new input, cache read, cache write and output, in one unit."""

    remaining_calls: "tuple | None" = None
    """Estimated calls still to come, indexed by the number of turns so far (the last entry
    stands for more turns). None takes the table shipped with the plugin."""

    write_read_ratio: float = 12.5
    """A window is applied only when removed characters times remaining calls exceed written
    characters times this."""

    veto_probability: float = 0.3
    """A technique may not remove a line the reuse models give at least this probability of being
    needed again (with the technique's own input set). 0 turns the veto off."""

    markers: bool = True
    """Leave a marker where lines or outputs were removed; without it removed text leaves nothing."""

    compact_system_prompt: bool = True
    """Remove runs of lines of the system prompt, by line score, at the first request."""

    models_directory: "str | None" = None
    """Where output.joblib and line.joblib are; None takes the models shipped with the plugin."""

    reuse_models: "ReuseModels | dict | None" = None
    """Reuse models given directly (a ReuseModels or a dictionary with the keys output and line),
    instead of loading them: for stand-ins that need no scikit-learn."""

    tool_output_compactor: "str | Callable | None" = None
    """Shortens an output that no other technique changed: a callable taking the text and a
    ToolOutputCompactionRequest and returning the text, or ``"rule_library"`` for the rule library
    of tool-output compaction at its strongest level. None leaves that technique out."""

    def __post_init__(self) -> None:
        PriceTable.from_sequence(self.price_table)
        if self.remaining_calls is not None:
            if not self.remaining_calls or not all(
                isinstance(value, (int, float)) and value >= 0 for value in self.remaining_calls
            ):
                raise ValueError(
                    "remaining_calls is a non-empty list of numbers that are not negative"
                )
        if not self.write_read_ratio > 0:
            raise ValueError("write_read_ratio must be greater than 0")
        if not 0 <= self.veto_probability <= 1:
            raise ValueError("veto_probability is between 0 and 1")
        if not (
            self.tool_output_compactor is None
            or self.tool_output_compactor == RULE_LIBRARY
            or callable(self.tool_output_compactor)
        ):
            raise ValueError(
                f"tool_output_compactor is None, {RULE_LIBRARY!r} or a callable, not "
                f"{self.tool_output_compactor!r}"
            )


def _coerce_reuse_models(value) -> ReuseModels:
    if isinstance(value, ReuseModels):
        models = value
    elif isinstance(value, dict) and {"output", "line"} <= set(value):
        models = ReuseModels(value["output"], value["line"])
    else:
        raise ReuseModelUnavailable(
            "reuse_models is a ReuseModels or a dictionary with the keys output and line"
        )
    models_module.check_reuse_models(models)
    return models


def build_reuse_line_scorer(
    models: "ReuseModels | None" = None, models_directory: "str | None" = None
) -> Callable:
    """A line scorer in the form the subtask compaction of the system prompt takes:
    ``scorer(lines, context) -> LineScores``. It reads *lines* as the numbered output of a read of
    ``context.file_name``, as the first call of a run, against ``context.task_text``, at
    ``context.turns`` turns with ``context.remaining_calls`` calls still to come, and returns the
    line model's probability for each line, its calibration and its returns per back. The context
    needs the attributes file_name, task_text, turns and remaining_calls."""
    loaded = models if models is not None else load_reuse_models(models_directory)

    def scorer(lines: "list[str]", context) -> LineScores:
        return models_module.score_lines_as_file_view(
            loaded,
            lines,
            context.file_name,
            context.task_text,
            context.turns,
            context.remaining_calls,
        )

    return scorer


@dataclass
class _Conversation:
    """The conversation of a request: the role and block hashes of each message, in the order of
    the harness's messages (the request envelope has a role and no blocks)."""

    roles: "list[str | None]"
    blocks: "list[list[str]]"
    turns: "list[tuple[int, int]]" = field(default_factory=list)

    @classmethod
    def from_request(cls, context) -> "_Conversation":
        store = context.store
        roles: "list[str | None]" = []
        blocks: "list[list[str]]" = []
        with store:
            for digest in context.harness_message_hashes:
                record = store.message_structure_lookup[digest]
                if "opaque" in record:
                    opaque = record["opaque"]
                    roles.append(opaque.get("role") if isinstance(opaque, dict) else None)
                    blocks.append([])
                elif record.get("role") == REQUEST_ENVELOPE_ROLE:
                    roles.append(REQUEST_ENVELOPE_ROLE)
                    blocks.append([])
                else:
                    roles.append(record.get("role"))
                    blocks.append(list(record.get("blocks") or []))
        conversation = cls(roles, blocks)
        conversation.turns = turns_module.split_turns(roles)[1]
        return conversation


class MechanicalCompaction(Plugin):
    name = "mechanical_compaction"
    options_type = MechanicalCompactionOptions

    def attach(self, run) -> None:
        options = self.options
        if options.reuse_models is not None:
            self._models = _coerce_reuse_models(options.reuse_models)
        else:
            self._models = load_reuse_models(options.models_directory)
        self._prices = PriceTable.from_sequence(options.price_table)
        self._remaining_calls = (
            tuple(float(value) for value in options.remaining_calls)
            if options.remaining_calls is not None
            else shipped_remaining_calls()
        )
        self._block_sizes: "dict[str, int]" = {}
        compactor = options.tool_output_compactor
        if compactor == RULE_LIBRARY:
            try:
                from ._mechanical_compaction_rule_library_adapter import (
                    build_rule_library_compactor,
                )

                compactor = build_rule_library_compactor()
            except ImportError as error:
                raise RuntimeError(
                    "tool_output_compactor 'rule_library' needs the rule library of tool-output "
                    f"compaction, which could not be imported ({error}); pass a callable or None"
                ) from error
        self._compactor: "ToolOutputCompactor | None" = compactor

    def line_scorer(self) -> Callable:
        """The line scorer of this plugin's reuse models (see ``build_reuse_line_scorer``). It can
        be taken before the run attaches the plugin, to hand to subtask compaction; the models
        are looked up when it scores, which happens only after the plugin has attached."""

        def scorer(lines, context):
            return build_reuse_line_scorer(self._models)(lines, context)

        return scorer

    # -- the handler ---------------------------------------------------------------------

    @llm_egress()
    def compact_context(self, context) -> None:
        state = context.plugin_run_state
        state.setdefault("windows_applied", 0)
        state.setdefault("window_boundaries", [])
        state.setdefault("compacted_outputs", {})
        state.setdefault("pointers", {})
        state.setdefault("system_prompt_kept_lines", {})
        conversation = _Conversation.from_request(context)
        if self.options.compact_system_prompt:
            self._compact_system_prompt(context, conversation, state)
        self._compact_window(context, conversation, state)
        self._expand_stale_pointers(context, conversation, state)

    # -- shared helpers ------------------------------------------------------------------

    def _remaining_for(self, turns_so_far: int) -> float:
        table = self._remaining_calls
        return table[min(turns_so_far, len(table) - 1)]

    def _block_size(self, store, block_hash: str) -> int:
        if block_hash not in self._block_sizes:
            self._block_sizes[block_hash] = len(
                json.dumps(store.message_block_lookup[block_hash], default=str)
            )
        return self._block_sizes[block_hash]

    def _shown_tokens(self, store, conversation: _Conversation) -> float:
        """The size of the whole prompt as the model sees it now, in tokens."""
        lookup = store.message_patch_lookup
        total = 0
        for hashes in conversation.blocks:
            for block_hash in hashes:
                for shown in lookup.get(block_hash) or (
                    [block_hash] if block_hash not in lookup else []
                ):
                    total += self._block_size(store, shown)
        return total / CHARS_PER_TOKEN

    @staticmethod
    def _shown_text(store, key: str) -> str:
        """The text of tool result *key* as the model sees it now (unwrapped; empty once removed)."""
        patched = store.message_patch_lookup.get(key)
        if key in store.message_patch_lookup:
            raw = "\n".join(str(store.message_block_lookup[h].get("text") or "") for h in patched)
        else:
            raw = str(store.message_block_lookup[key].get("text") or "")
        return unwrap_tool_result_text(raw)[0] if raw else ""

    @staticmethod
    def _output_keys(store, conversation: _Conversation, upto: int) -> "list[str]":
        """The tool results before message *upto* that have text and are not errors, in order."""
        keys = []
        for index in range(upto):
            for block_hash in conversation.blocks[index]:
                payload = store.message_block_lookup[block_hash]
                if (
                    payload.get("type") == "tool_result"
                    and isinstance(payload.get("text"), str)
                    and not payload.get("is_error")
                ):
                    keys.append(block_hash)
        return keys

    # -- the system prompt ---------------------------------------------------------------

    def _compact_system_prompt(self, context, conversation: _Conversation, state: dict) -> None:
        """Each system text block, read as a file view against the user messages before the first
        reply, loses the lines whose removal pays. It is decided once per block, at the first
        request, and patched like a window patches (a kept block to itself)."""
        store = context.store
        payload = store.message_block_lookup
        patch_lookup = store.message_patch_lookup
        pending = [
            (index, block_hash)
            for index, role in enumerate(conversation.roles)
            if role == "system"
            for block_hash in conversation.blocks[index]
            if block_hash not in patch_lookup and payload[block_hash].get("type") == "text"
        ]
        if not pending:
            return
        turns = conversation.turns
        first = turns[0][0] if turns else len(conversation.roles)
        task_text = "\n".join(
            str(payload[h].get("text") or "")
            for index in range(first)
            for h in conversation.blocks[index]
            if conversation.roles[index] == "user"
        )
        remaining = self._remaining_for(len(turns))
        shown_tokens = self._shown_tokens(store, conversation)
        before = after = removed_lines = 0
        cutoffs = []
        with store:
            for _, block_hash in pending:
                block = payload[block_hash]
                lines = str(block.get("text") or "").splitlines()
                choice = decisions_module.choose_system_prompt_lines_to_remove(
                    self._models,
                    lines,
                    task_text,
                    turns=len(turns),
                    remaining_calls=remaining,
                    shown_tokens=shown_tokens,
                    prices=self._prices,
                )
                if choice is None:
                    store.add_patch(block_hash, [block_hash], origin=context.origin)
                    state["system_prompt_kept_lines"][block_hash] = set(range(len(lines)))
                    continue
                removed, cutoff = choice
                kept = set(range(len(lines))) - set(removed)
                new = dict(block_of(block))
                new["text"] = window_module.keep_lines(
                    lines,
                    kept,
                    [(SYSTEM_PROMPT_FILE, number + 1) for number in range(len(lines))],
                    self.options.markers,
                )
                store.add_patch(
                    block_hash,
                    [store.add_block(MessageBlock(block.get("role", "system"), new))],
                    origin=context.origin,
                )
                state["system_prompt_kept_lines"][block_hash] = kept
                before += len(str(block.get("text") or ""))
                after += len(new["text"])
                removed_lines += len(removed)
                cutoffs.append(cutoff)
        if before:
            context.mark_modified()
            details = {
                "chars_before": before,
                "chars_after": after,
                "lines_removed": removed_lines,
                "cutoff": cutoffs,
            }
            context.report["system_prompt"] = details
            context.run.record_event(
                "mechanical_compaction_system_prompt", details, context.call_label
            )

    # -- the window ----------------------------------------------------------------------

    def _compact_window(self, context, conversation: _Conversation, state: dict) -> None:
        store = context.store
        roles, blocks, turns = conversation.roles, conversation.blocks, conversation.turns
        lookup = store.message_patch_lookup
        done = [
            k
            for k, (start, _) in enumerate(turns)
            if blocks[start] and all(h in lookup for h in blocks[start])
        ]
        first_turn = done[-1] + 1 if done else 0
        window = turns[first_turn:]
        if not window:
            return
        shown = []
        for index in range(window[0][0]):
            for block_hash in blocks[index]:
                for shown_hash in lookup.get(block_hash, [block_hash]):
                    payload = store.message_block_lookup[shown_hash]
                    shown.append(str(payload.get("text") or payload.get("arguments") or ""))
        prior_keys = self._output_keys(store, conversation, window[0][0])
        prior = [
            {"tool": "", "command": "", "kind": "", "text": self._shown_text(store, key)}
            for key in prior_keys
        ]
        calls, task_text = decisions_module.build_tool_call_records(
            store, roles, blocks, turns, with_hidden_lines=True
        )
        remaining = self._remaining_for(len(turns))
        decisions = decisions_module.ReuseDecisions(
            self._models,
            calls,
            task_text,
            at=len(turns),
            remaining_calls=remaining,
            shown_tokens=self._shown_tokens(store, conversation),
            prices=self._prices,
            veto_probability=self.options.veto_probability,
        )
        plan = window_module.compute_window_plan(
            store,
            roles,
            blocks,
            window,
            "\n".join(shown),
            prior,
            decide_unused_output=decisions.decide_unused_output,
            veto=decisions.veto if self.options.veto_probability else None,
            markers=self.options.markers,
            tool_output_compactor=self._compactor,
        )
        removed, written = plan.chars_before - plan.chars_after, plan.chars_after
        if removed <= 0 or removed * remaining <= written * self.options.write_read_ratio:
            return
        with store:
            for block_hash, new in plan.patches.items():
                if new is None:
                    if block_hash not in lookup:
                        store.add_patch(block_hash, [block_hash], origin=context.origin)
                    continue
                store.add_patch(
                    block_hash, [store.add_block(block) for block in new], origin=context.origin
                )
                for block in new:
                    if block.payload.get("type") == "tool_result" and isinstance(
                        block.payload.get("text"), str
                    ):
                        self._record_pointers(
                            state,
                            block_hash,
                            unwrap_tool_result_text(block.payload["text"])[0],
                            prior,
                            prior_keys,
                        )
        context.mark_modified()
        boundary = {
            "first_turn": first_turn,
            "last_turn": first_turn + len(window) - 1,
            "message_range": (window[0][0], window[-1][1]),
            "anchor_message_index": window[0][0] - 1,
            "turns_total": len(turns),
            "chars_before": plan.chars_before,
            "chars_after": plan.chars_after,
            "remaining_calls_estimate": remaining,
            "techniques": plan.by_technique,
        }
        window_number = state["windows_applied"]
        state["windows_applied"] = window_number + 1
        state["window_boundaries"].append(boundary)
        for entry in plan.dropped:
            state["compacted_outputs"].setdefault(str(entry["tool_call_id"]), []).append(
                {
                    "window": window_number,
                    "technique": entry["technique"],
                    "removed_lines": entry.get("removed_lines"),
                }
            )
        context.report["window"] = {
            key: boundary[key]
            for key in (
                "first_turn",
                "last_turn",
                "turns_total",
                "chars_before",
                "chars_after",
                "remaining_calls_estimate",
            )
        }
        context.run.record_event(
            "mechanical_compaction_window",
            {**boundary, "dropped": plan.dropped},
            context.call_label,
        )

    # -- repeat pointers -----------------------------------------------------------------

    @staticmethod
    def _record_pointers(state: dict, key: str, text: str, prior: list, prior_keys: list) -> None:
        """Each repeat pointer in *text* (as written against *prior*): the output it names, that
        output's text then, and the lines it stands for."""
        for match in REPEAT_POINTER.finditer(text):
            number, first, last = int(match.group(2)), int(match.group(3)), int(match.group(4))
            if 1 <= number <= len(prior):
                lines = "\n".join(prior[number - 1]["text"].split("\n")[first - 1 : last])
                state["pointers"].setdefault(key, {})[match.group(0)] = (
                    prior_keys[number - 1],
                    prior[number - 1]["text"],
                    lines,
                )

    def _resolved(self, state: dict, key: str, text: str, shown_now: dict, depth: int = 0) -> str:
        """*text* (of tool result *key*) with every pointer whose named output is gone, or shows
        none of the pointer's lines any more, replaced by those lines (resolved again if they hold
        pointers themselves). A named output that was only compacted keeps its pointer."""
        for marker, (target, _, lines) in state["pointers"].get(key, {}).items():
            if marker in text and depth < MAXIMUM_POINTER_DEPTH:
                now = set(shown_now.get(target, "").split("\n"))
                if not any(line.strip() and line in now for line in lines.split("\n")):
                    text = text.replace(
                        marker, self._resolved(state, target, lines, shown_now, depth + 1)
                    )
        return text

    def _expand_stale_pointers(self, context, conversation: _Conversation, state: dict) -> None:
        """A kept tool result whose repeat pointer names an output the model no longer sees (removed,
        or showing none of the pointer's lines) gets the lines the pointer stood for back, from
        where they first appeared. Pointers only name earlier outputs, so the rewritten result is
        after the first change of this request and no other cached prefix changes."""
        if not state["pointers"]:
            return
        store = context.store
        lookup, payload = store.message_patch_lookup, store.message_block_lookup
        keys = self._output_keys(store, conversation, len(conversation.roles))
        shown_now = {
            key: self._shown_text(store, key)
            for key in keys
            if not (key in lookup and not lookup[key])
        }
        expanded = added = 0
        with store:
            for key in keys:
                if key not in state["pointers"] or key not in shown_now:
                    continue
                shown = lookup.get(key, [key])
                if len(shown) != 1:
                    continue
                block = payload[shown[0]]
                body, wrapper = unwrap_tool_result_text(str(block.get("text") or ""))
                new = self._resolved(state, key, body, shown_now)
                if new == body:
                    continue
                fields = dict(block_of(block))
                fields["text"] = json.dumps({**wrapper[1], wrapper[0]: new}) if wrapper else new
                store.add_patch(
                    key,
                    [store.add_block(MessageBlock(block.get("role", "tool"), fields))],
                    origin=context.origin,
                )
                expanded += 1
                added += len(new) - len(body)
                shown_now[key] = new
        if expanded:
            context.mark_modified()
            details = {"outputs": expanded, "chars_added": added}
            context.report["pointers_expanded"] = details
            context.run.record_event(
                "mechanical_compaction_pointers_expanded", details, context.call_label
            )

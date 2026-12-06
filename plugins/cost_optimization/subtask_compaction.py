"""Subtask compaction: once enough segments of the conversation have closed, the turns since the last
compaction are removed and one summary written by the harness stands in their place.

A turn is one reply of the model with the tool results that answer it. Each turn is labelled by
what its calls do (read, search, edit, test, setup, run) and the turns since the last compaction are
split into contiguous segments: a segment closes after a test that follows an edit in it, or where
the turn class changes. When ``interval_segments`` segments have closed, the last (open) segment is
kept as it is and every other turn is removed; one summary takes the place of the first removed
turn. The summary lists the commands that were run, the edits, the last test result, optionally the
commands that bring back a removed read or search, and optionally an index of the names in the
removed outputs. No model call is made. At the first compaction the system prompt can also lose
the lines a line model scores as unlikely to be needed (see ``_subtask_compaction_system_prompt``).
Processed turns are final: a later compaction sees only newer turns.

The patches are written against the message store, so the originals stay recorded and every later
request is patched identically; the state is recomputed from the messages at every request.

What a layer stacked on this one can read, in ``plugin_run_state`` (see ``BOUNDARY_KEYS``):

``final_turn_first_message_blocks``
    The hashes of the blocks of the first message of every turn this plugin made final: the open
    segment and the removed turns of each compaction. A turn whose first message has all its blocks
    in this set is not touched again. A layer that patches turns itself keeps its own record and
    must leave these turns out of its window.
``boundary_turn``
    The index, in the turn numbering of the request, of the last turn made final, or -1. The turns
    after it are the stretch the next compaction looks at.
``compactions``
    One dictionary per compaction: the turn range, the open and removed turns, the call ids of the
    removed calls, the block the summary was placed on, and the sizes.
``segments_closed``
    Closed segments in the stretch after ``boundary_turn``, as counted at the latest request that
    had more turns there than the interval (0 until then).

Not ported: the model-written summary variants, the exploration predictors, and the token-estimate
trigger of the mechanical window.
"""

from __future__ import annotations

import collections
import importlib
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from agency.llm.message_store import REQUEST_ENVELOPE_ROLE, MessageBlock
from agency.plugin_infra import EventKind, Plugin, llm_egress


def _sibling(name: str):
    """A helper module next to this file: as a package member, or by path when this file was loaded
    on its own."""
    if __package__:
        return importlib.import_module(f"{__package__}.{name}")
    key = f"{__name__}__{name}"
    if key in sys.modules:
        return sys.modules[key]
    path = Path(__file__).resolve().parent / f"{name}.py"
    spec = importlib.util.spec_from_file_location(key, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(key, None)
        raise
    return module


labels = _sibling("_subtask_compaction_labels")
system_prompt = _sibling("_subtask_compaction_system_prompt")

SUBTASK_COMPACTION_EVENT = EventKind(
    "subtask_compaction",
    "Subtask compaction removed closed turns and put a summary in their place.",
    ("turns", "open_turns", "outputs_removed", "turns_removed", "summary_chars"),
)
BOUNDARY_KEYS = (
    "final_turn_first_message_blocks",
    "boundary_turn",
    "compactions",
    "segments_closed",
)
EXPLORATION_MODES = ("dropped", "kept", "latest_read_per_file")
SYSTEM_PROMPT_MODES = ("untouched", "line_score_at_first_compaction")
CHARS_PER_TOKEN = 4


@dataclass
class SubtaskCompactionOptions:
    interval_segments: int = 6
    """Compact once this many segments have closed since the last compaction. When 0, the
    ``interval_tokens`` and ``interval_steps`` pair is used instead."""
    interval_tokens: int = 0
    """With ``interval_segments`` 0: compact once the turns since the last compaction hold this many
    tokens (characters / 4) or ``interval_steps`` turns, whichever comes first."""
    interval_steps: int = 0
    cooldown_turns: int = 4
    """After a compaction is skipped, wait until this many more turns exist."""
    exploration: str = "dropped"
    """What happens to exploration turns (mostly reads and searches, no edits) among the closed
    turns: ``dropped`` removes them with the rest, ``kept`` keeps their outputs whole,
    ``latest_read_per_file`` keeps only the latest read of each file."""
    re_fetch_commands: bool = True
    name_index: bool = True
    system_prompt: str = "line_score_at_first_compaction"
    """``line_score_at_first_compaction`` compacts the system prompt at the first compaction when a
    ``system_prompt_line_scorer`` is given; ``untouched`` never does."""
    system_prompt_line_scorer: "Callable | None" = None
    """``scorer(lines, SystemPromptScoringContext) -> LineScores`` (see
    ``_subtask_compaction_system_prompt``). None leaves the system prompt unchanged."""
    remaining_calls: "tuple[float, ...]" = ()
    """Estimated calls still to come, by turn count (the last value serves later turns). Needed by
    the system prompt compaction."""
    model_price_table: "tuple[float, ...]" = ()
    """Price per token of new input, cache read, cache write and output. Needed by the system
    prompt compaction."""
    markers: bool = True
    """Mark each run of removed system prompt lines."""

    def __post_init__(self) -> None:
        if self.interval_segments < 0 or self.interval_tokens < 0 or self.interval_steps < 0:
            raise ValueError("the compaction intervals must not be negative")
        if not self.interval_segments and not (
            self.interval_tokens > 0 and self.interval_steps > 0
        ):
            raise ValueError(
                "give interval_segments > 0, or interval_tokens > 0 and interval_steps > 0"
            )
        if self.exploration not in EXPLORATION_MODES:
            raise ValueError(
                f"exploration is one of {list(EXPLORATION_MODES)}, not {self.exploration!r}"
            )
        if self.system_prompt not in SYSTEM_PROMPT_MODES:
            raise ValueError(
                f"system_prompt is one of {list(SYSTEM_PROMPT_MODES)}, not {self.system_prompt!r}"
            )
        if self.system_prompt_line_scorer is not None and (
            not self.remaining_calls or len(self.model_price_table) != 4
        ):
            raise ValueError(
                "system prompt compaction by line score needs remaining_calls and "
                "model_price_table (new input, cache read, cache write, output per token)"
            )


def _chars(payload: dict) -> int:
    return len(json.dumps(payload, default=str))


@dataclass
class _Stretch:
    """The conversation of one request: its messages, the block hashes of each, the turns as
    ``(start, end)`` message ranges, the turns already final, the turns not yet final, and the
    characters in the turns not yet final."""

    chat: list
    blocks: list
    turn_ranges: list
    final: list
    live: list
    chars: int


@dataclass
class _Plan:
    """What one compaction does: the calls, the open turns, the exploration turns, the calls whose
    outputs stay whole, the removed calls (by position) and turns, the summary and its host block."""

    calls: list
    task_text: str
    open_turns: set
    exploration_turns: list
    whole: set
    dropped: list
    removed_turns: list
    text: str
    host: "str | None"


class SubtaskCompaction(Plugin):
    name = "subtask_compaction"
    options_type = SubtaskCompactionOptions

    def attach(self, run) -> None:
        run.runtime.registry.events.register(SUBTASK_COMPACTION_EVENT)

    # -- the request, as the harness sent it ------------------------------------------

    @staticmethod
    def _conversation(store, harness_messages, digests):
        """The conversation messages without the request envelope, and the block hashes of each."""
        chat, blocks = [], []
        for message, digest in zip(harness_messages, digests):
            if message.get("role") == REQUEST_ENVELOPE_ROLE:
                continue
            chat.append(message)
            blocks.append(list(store.message_structure_lookup[digest].get("blocks") or []))
        return chat, blocks

    @staticmethod
    def _view_chars(store, hashes) -> int:
        lookup, payload = store.message_patch_lookup, store.message_block_lookup
        return sum(
            _chars(payload[shown]) for h in hashes for shown in (lookup[h] if h in lookup else [h])
        )

    @staticmethod
    def _calls(store, chat, blocks, turn_ranges) -> "tuple[list, str]":
        """The calls with their original outputs and the visible text of their turn, and the text
        of the messages before the first reply."""
        payload = store.message_block_lookup
        results = {
            str(payload[h].get("tool_call_id")): str(payload[h].get("text") or "")
            for hashes in blocks
            for h in hashes
            if payload[h].get("type") == "tool_result"
        }
        calls = []
        for turn, (start, end) in enumerate(turn_ranges):
            said = "\n".join(
                str(payload[h].get("text") or "")
                for i in range(start, end)
                if chat[i].get("role") == "assistant"
                for h in blocks[i]
                if payload[h].get("type") in ("text", "thinking")
            )
            for i in range(start, end):
                if chat[i].get("role") != "assistant":
                    continue
                for h in blocks[i]:
                    block = payload[h]
                    if block.get("type") != "tool_use":
                        continue
                    raw = block.get("arguments")
                    try:
                        args = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
                    except (ValueError, TypeError):
                        args = {}
                    calls.append(
                        {
                            "turn": turn,
                            "id": str(block.get("id")),
                            "name": str(block.get("name") or ""),
                            "args": args if isinstance(args, dict) else {},
                            "out": results.get(str(block.get("id")), ""),
                            "text": said,
                        }
                    )
        first = turn_ranges[0][0] if turn_ranges else len(chat)
        task_text = "\n".join(
            str(payload[h].get("text") or "")
            for i in range(first)
            for h in blocks[i]
            if chat[i].get("role") in ("user", "system")
        )
        return calls, task_text

    # -- the compaction ----------------------------------------------------------------

    def _exploration_kept(self, calls: list, exploration_indexes: list) -> set:
        """The outputs of exploration turns that stay whole."""
        mode = self.options.exploration
        if mode == "dropped" or not exploration_indexes:
            return set()
        if mode == "kept":
            return set(exploration_indexes)
        superseded = {
            i
            for i in exploration_indexes
            if labels.label(calls[i]) == "read"
            and any(
                j > i
                and labels.label(calls[j]) == "read"
                and labels.target_paths(calls[j]) & labels.target_paths(calls[i])
                for j in exploration_indexes
            )
        }
        return set(exploration_indexes) - superseded

    def _summary(self, calls: list, dropped: list, texts: list, earlier: bool) -> str:
        parts = [
            labels.SUMMARY_HEADER,
            "Commands run:\n" + labels.commands_run(calls, dropped),
            labels.facts(calls, dropped),
        ]
        if self.options.re_fetch_commands:
            again = labels.re_fetch_commands(calls, dropped)
            if again:
                parts.append("To see a removed output again, run:\n" + again)
        if self.options.name_index:
            parts.append("Names in the removed outputs: " + labels.name_index(texts))
        return "\n\n".join(parts)

    def _compact_system_prompt(self, context, chat, blocks, turn_ranges, task_text) -> dict:
        """The first compaction's system prompt compaction. Each system text block is decided once;
        what it was decided to be is remembered, so it is never scored again."""
        options = self.options
        scorer = options.system_prompt_line_scorer
        if options.system_prompt != "line_score_at_first_compaction" or scorer is None:
            return {}
        store, payload = context.store, context.store.message_block_lookup
        decided = context.plugin_run_state.setdefault("system_prompt_decided", set())
        turn_count = len(turn_ranges)
        remaining = options.remaining_calls[min(turn_count, len(options.remaining_calls) - 1)]
        shown_tokens = sum(self._view_chars(store, hashes) for hashes in blocks) / CHARS_PER_TOKEN
        removed = {"lines_removed": 0, "chars_before": 0, "chars_after": 0, "tau": []}
        with store:
            for i, message in enumerate(chat):
                if message.get("role") != "system":
                    continue
                for h in blocks[i]:
                    block = payload[h]
                    if (
                        h in decided
                        or h in store.message_patch_lookup
                        or block.get("type") != "text"
                    ):
                        continue
                    decided.add(h)
                    outcome = system_prompt.compact_system_prompt_text(
                        str(block.get("text") or ""),
                        scorer,
                        task_text=task_text,
                        turns=turn_count,
                        remaining_calls=remaining,
                        price_table=tuple(options.model_price_table),
                        shown_tokens=shown_tokens,
                        markers=options.markers,
                    )
                    if outcome is None:
                        continue
                    text, info = outcome
                    fields = {k: v for k, v in block.items() if k != "role"}
                    fields["text"] = text
                    replacement = store.add_block(MessageBlock(block.get("role", "system"), fields))
                    store.add_patch(h, [replacement], origin=context.origin)
                    removed["lines_removed"] += info["lines_removed"]
                    removed["chars_before"] += info["chars_before"]
                    removed["chars_after"] += info["chars_after"]
                    removed["tau"].append(info["tau"])
        return removed if removed["lines_removed"] else {}

    def _stretch(self, context) -> "_Stretch | None":
        """The turns of the request that no compaction has made final yet, or None if there are
        none."""
        store, request = context.store, context.request
        final_blocks = context.plugin_run_state["final_turn_first_message_blocks"]
        chat, blocks = self._conversation(
            store, request.harness_messages, request.harness_message_hashes
        )
        _, turn_ranges = labels.turns(chat)
        final = [
            k
            for k, (start, _) in enumerate(turn_ranges)
            if blocks[start] and all(h in final_blocks for h in blocks[start])
        ]
        live = list(range(final[-1] + 1 if final else 0, len(turn_ranges)))
        if not live:
            return None
        chars = sum(
            self._view_chars(store, blocks[i]) for k in live for i in range(*turn_ranges[k])
        )
        return _Stretch(chat, blocks, turn_ranges, final, live, chars)

    def _interval_reached(self, state: dict, stretch: _Stretch) -> bool:
        options = self.options
        if options.interval_segments:
            # Closing that many segments takes one more turn than segments, at the least.
            if len(stretch.live) <= options.interval_segments:
                return False
        elif (
            stretch.chars // CHARS_PER_TOKEN < options.interval_tokens
            and len(stretch.live) < options.interval_steps
        ):
            return False
        skipped_at = state["cooldown"].get(stretch.turn_ranges[stretch.live[0]][0])
        return skipped_at is None or len(stretch.turn_ranges) - skipped_at >= options.cooldown_turns

    @staticmethod
    def _host_block(store, stretch, calls, closed, removed_turns, dropped, counts):
        """The block the summary takes the place of: the first block that stands only once in the
        request, in a user message of the removed turns if there is one, else the first of the
        first removed turn, else a call of a removed output."""
        payload = store.message_block_lookup
        turn_blocks = [
            (stretch.chat[i].get("role"), h)
            for t in removed_turns
            for i in range(*stretch.turn_ranges[t])
            for h in stretch.blocks[i]
            if counts[h] == 1
        ]
        for role, h in turn_blocks:
            if role == "user":
                return h
        if removed_turns:
            first = range(*stretch.turn_ranges[removed_turns[0]])
            host = next((h for i in first for h in stretch.blocks[i] if counts[h] == 1), None)
            if host is not None:
                return host
        by_id = {c["id"]: n for n, c in enumerate(calls)}
        return next(
            (
                h
                for t in closed
                for i in range(*stretch.turn_ranges[t])
                for h in stretch.blocks[i]
                if payload[h].get("type") == "tool_use"
                and by_id.get(str(payload[h].get("id"))) in dropped
                and counts[h] == 1
            ),
            None,
        )

    def _seen_calls(self, store, stretch, calls, dropped) -> list:
        """The calls with the output of each removed call as the model is shown it now."""
        payload, lookup = store.message_block_lookup, store.message_patch_lookup
        result_of = {
            str(payload[h].get("tool_call_id")): h
            for hashes in stretch.blocks
            for h in hashes
            if payload[h].get("type") == "tool_result"
        }
        shown = {}
        for i in dropped:
            result = result_of.get(calls[i]["id"])
            if result is not None:
                shown[calls[i]["id"]] = "\n".join(
                    str(payload[g].get("text") or "") for g in lookup.get(result, [result])
                )
        return [dict(c, out=shown.get(c["id"], c["out"])) for c in calls]

    def _plan(self, context, stretch: _Stretch) -> "_Plan | None":
        """What this compaction removes; None if too few segments have closed or no block can
        carry the summary."""
        state, store = context.plugin_run_state, context.store
        calls, task_text = self._calls(store, stretch.chat, stretch.blocks, stretch.turn_ranges)
        by_turn: dict = {}
        for n, call in enumerate(calls):
            by_turn.setdefault(call["turn"], []).append(n)
        found = labels.segments(calls, by_turn, stretch.live)
        state["segments_closed"] = len(found) - 1
        if self.options.interval_segments and len(found) - 1 < self.options.interval_segments:
            return None
        open_turns = set(found[-1]) if len(found) > 1 else {stretch.live[-1]}
        closed = [t for t in stretch.live if t not in open_turns]
        exploration_turns = [t for t in closed if labels.is_exploration(calls, by_turn.get(t, []))]
        whole = self._exploration_kept(
            calls, [i for t in exploration_turns for i in by_turn.get(t, [])]
        )
        dropped = [i for t in closed for i in by_turn.get(t, []) if i not in whole]
        removed_turns = [t for t in closed if all(i in dropped for i in by_turn.get(t, []))]
        text, host = "", None
        if removed_turns or dropped:
            seen = self._seen_calls(store, stretch, calls, dropped)
            texts = [labels.output_of(seen[i]) for i in dropped]
            text = self._summary(seen, dropped, texts, bool(stretch.final))
            counts = collections.Counter(h for hashes in stretch.blocks for h in hashes)
            host = self._host_block(store, stretch, calls, closed, removed_turns, dropped, counts)
            if host is None:
                anchor = stretch.turn_ranges[stretch.live[0]][0]
                state["cooldown"][anchor] = len(stretch.turn_ranges)
                return None
        return _Plan(
            calls,
            task_text,
            open_turns,
            exploration_turns,
            whole,
            dropped,
            removed_turns,
            text,
            host,
        )

    @staticmethod
    def _removable_blocks(store, stretch: _Stretch, plan: _Plan) -> set:
        """The blocks of the removed turns and the removed calls, except the host. A block that
        also stands in a turn that stays is left, or it would vanish there too."""
        payload = store.message_block_lookup
        counts = collections.Counter(h for hashes in stretch.blocks for h in hashes)
        by_id = {c["id"]: n for n, c in enumerate(plan.calls)}
        removable: "collections.Counter" = collections.Counter()
        for t in stretch.live:
            for i in range(*stretch.turn_ranges[t]):
                for h in stretch.blocks[i]:
                    block = payload[h]
                    key = block.get("id") if block.get("type") == "tool_use" else None
                    key = block.get("tool_call_id") if key is None else key
                    n = by_id.get(str(key))
                    if h != plan.host and (
                        t in plan.removed_turns or (n is not None and n in plan.dropped)
                    ):
                        removable[h] += 1
        return {h for h, n in removable.items() if n == counts[h]}

    def _apply(self, context, stretch: _Stretch, plan: _Plan) -> None:
        state, store = context.plugin_run_state, context.store
        system_report = {}
        if not stretch.final:
            system_report = self._compact_system_prompt(
                context, stretch.chat, stretch.blocks, stretch.turn_ranges, plan.task_text
            )
        removed = self._removable_blocks(store, stretch, plan)
        removed_chars = sum(self._view_chars(store, [h]) for h in removed)
        if plan.host is not None:
            removed_chars += self._view_chars(store, [plan.host])
        with store:
            for h in removed:
                store.add_patch(h, [], origin=context.origin)
            if plan.host is not None:
                summary = store.add_block(
                    MessageBlock("user", {"type": "text", "index": 0, "text": plan.text})
                )
                store.add_patch(plan.host, [summary], origin=context.origin)
        state["final_turn_first_message_blocks"].update(
            h for t in stretch.live for h in stretch.blocks[stretch.turn_ranges[t][0]]
        )
        state["boundary_turn"] = stretch.live[-1]
        report = {
            "turns": [stretch.live[0], stretch.live[-1]],
            "open_turns": len(plan.open_turns),
            "exploration_turns": len(plan.exploration_turns),
            "outputs_kept_whole": len(plan.whole),
            "outputs_removed": len(plan.dropped),
            "turns_removed": len(plan.removed_turns),
            "context_tokens_estimate": stretch.chars // CHARS_PER_TOKEN,
            "chars_before": stretch.chars,
            "chars_after": stretch.chars - removed_chars + len(plan.text),
            "summary_chars": len(plan.text),
            "turns_total": len(stretch.turn_ranges),
        }
        if system_report:
            report["system_prompt"] = system_report
        state["compactions"].append(
            {
                **report,
                "open_turn_indexes": sorted(plan.open_turns),
                "removed_turn_indexes": plan.removed_turns,
                "removed_call_ids": [plan.calls[i]["id"] for i in plan.dropped],
                "host_block": plan.host,
            }
        )
        context.report.update(report)
        context.mark_modified()
        context.run.runtime.registry.events.register(SUBTASK_COMPACTION_EVENT)
        context.emit(SUBTASK_COMPACTION_EVENT.name, report)

    @llm_egress()
    def compact(self, context) -> None:
        state = context.plugin_run_state
        state.setdefault("final_turn_first_message_blocks", set())
        state.setdefault("boundary_turn", -1)
        state.setdefault("compactions", [])
        state.setdefault("cooldown", {})
        state.setdefault("segments_closed", 0)
        stretch = self._stretch(context)
        if stretch is None or not self._interval_reached(state, stretch):
            return
        plan = self._plan(context, stretch)
        if plan is not None:
            self._apply(context, stretch, plan)

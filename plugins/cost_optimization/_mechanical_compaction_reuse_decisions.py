"""What to do with an output nobody used: keep it, drop it, or drop runs of its lines.

A hidden output costs nothing to carry and nothing to read in the calls to come, but if the model
goes back for it, that costs a call over the whole context. The decision takes the option with the
best expected net saving, with the probability of going back from the reuse models.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

from . import _mechanical_compaction_reuse_models as models_module
from . import _mechanical_compaction_text_features as features_module
from . import _mechanical_compaction_turns as turns_module

CHARS_PER_TOKEN = 4
MARKER_TOKENS = 7
REREAD_OUTPUT_TOKENS = 150
REREAD_ARGUMENT_TOKENS = 60
DYNAMIC_TAUS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)
"""The probability cut-offs tried for the lines of each output."""

SYSTEM_PROMPT_FILE = "system_prompt.md"


@dataclass(frozen=True)
class PriceTable:
    """The price of a token, in the same unit for every field."""

    new_input: float
    cache_read: float
    cache_write: float
    output: float

    @classmethod
    def from_sequence(cls, values: "tuple | list") -> "PriceTable":
        if len(values) != 4 or not all(isinstance(value, (int, float)) for value in values):
            raise ValueError(
                "price_table is four numbers: the price per token of new input, cache read, cache "
                "write and output"
            )
        return cls(*[float(value) for value in values])

    def reread_cost(self, shown_tokens: float) -> float:
        """The cost of one call that reads the whole context, and brings a hidden output back."""
        return (
            shown_tokens * self.cache_read
            + REREAD_OUTPUT_TOKENS * self.output
            + REREAD_ARGUMENT_TOKENS * self.cache_write
        )

    def cost_per_token_over_remaining_calls(self, remaining_calls: float) -> float:
        """What a token costs when it is written once and read by every remaining call."""
        return self.cache_write + self.cache_read * max(0.0, remaining_calls - 1)


def line_runs(rows: list, probabilities: list, tau: float) -> "list[list[int]]":
    """Runs of consecutive output lines (rows: line index, text, inputs) with a probability below
    *tau* and at least the minimum run length of text."""
    runs: "list[list[int]]" = []
    for position, ((line_index, _, _), probability) in enumerate(zip(rows, probabilities)):
        if probability < tau:
            if runs and runs[-1][-1] == position - 1 and rows[position - 1][0] == line_index - 1:
                runs[-1].append(position)
            else:
                runs.append([position])
    return [
        run
        for run in runs
        if sum(len(rows[position][1]) + 1 for position in run)
        >= features_module.MIN_REMOVED_RUN_CHARS
    ]


def best_line_runs(
    rows: list,
    probabilities: list,
    return_probability: "Callable[[float], float]",
    returns_per_back: float,
    reread_cost: float,
    cost_per_token: float,
    best: float = 0.0,
) -> "tuple[float, list | None, float | None]":
    """Of DYNAMIC_TAUS, the cut-off whose runs (never every line) have the best expected net saving
    above *best*, as (net saving, removed row positions, cut-off); (best, None, None) when none
    beats it. The removed tokens are neither written nor read by the calls to come, unless the
    model goes back for them."""
    removed_best = tau_best = None
    for tau in DYNAMIC_TAUS:
        spans = line_runs(rows, probabilities, tau)
        removed = [position for run in spans for position in run]
        if not removed or len(removed) == len(rows):
            continue
        saved = max(
            0.0,
            sum(len(rows[position][1]) + 1 for position in removed) / CHARS_PER_TOKEN
            - MARKER_TOKENS * len(spans),
        )
        back = return_probability(max(probabilities[position] for position in removed))
        net = (1 - back) * saved * cost_per_token - back * reread_cost * returns_per_back
        if net > best:
            best, removed_best, tau_best = net, removed, tau
    return best, removed_best, tau_best


def build_tool_call_records(
    store, roles: list, blocks: list, turns: list, *, with_hidden_lines: bool
) -> "tuple[list[features_module.ToolCallRecord], str]":
    """The calls of the conversation as the reuse models take them (the original outputs, not the
    patched ones, and the visible text and thinking of their turn) and the task text. With
    *with_hidden_lines* each call also records which file lines its shown text replaced by a
    marker."""
    payload = store.message_block_lookup
    results = {
        str(payload[h].get("tool_call_id")): str(payload[h].get("text") or "")
        for hashes in blocks
        for h in hashes
        if payload[h].get("type") == "tool_result"
    }
    shown = {
        str(payload[h].get("tool_call_id")): "\n".join(
            str(payload[r].get("text") or "") for r in store.message_patch_lookup[h]
        )
        for hashes in blocks
        for h in hashes
        if payload[h].get("type") == "tool_result" and store.message_patch_lookup.get(h)
    }
    records = []
    for turn, (start, end) in enumerate(turns):
        said = "\n".join(
            str(payload[h].get("text") or "")
            for index in range(start, end)
            if roles[index] == "assistant"
            for h in blocks[index]
            if payload[h].get("type") in ("text", "thinking")
        )
        for index in range(start, end):
            if roles[index] != "assistant":
                continue
            for h in blocks[index]:
                block = payload[h]
                if block.get("type") != "tool_use":
                    continue
                raw = block.get("arguments")
                try:
                    arguments = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
                except (ValueError, TypeError):
                    arguments = {}
                record = features_module.ToolCallRecord(
                    turn=turn,
                    call_id=str(block.get("id")),
                    tool_name=str(block.get("name") or ""),
                    arguments=arguments if isinstance(arguments, dict) else {},
                    output=results.get(str(block.get("id")), ""),
                    model_text=said,
                )
                if with_hidden_lines:
                    shown_text = shown.get(record.call_id)
                    record.hidden_lines = features_module.hidden_file_lines(record, shown_text)
                    record.output_dropped = features_module.output_is_dropped(record, shown_text)
                    record.shown_chars = len(shown.get(record.call_id, record.output))
                records.append(record)
    first = turns[0][0] if turns else len(roles)
    task_text = "\n".join(
        str(payload[h].get("text") or "")
        for index in range(first)
        for h in blocks[index]
        if roles[index] in ("user", "system")
    )
    return records, task_text


def _command_of_call(call: features_module.ToolCallRecord) -> str:
    command = turns_module.command_of(call.arguments)
    if command:
        return command
    for key in ("file_path", "path", "pattern", "url"):
        if isinstance(call.arguments.get(key), str):
            return call.arguments[key]
    return json.dumps(call.arguments)[:500]


class ReuseDecisions:
    """The decisions of one window: what to do with each unused output, and which lines the reuse
    models want kept whatever a technique says."""

    def __init__(
        self,
        models: models_module.ReuseModels,
        calls: "list[features_module.ToolCallRecord]",
        task_text: str,
        *,
        at: int,
        remaining_calls: float,
        shown_tokens: float,
        prices: PriceTable,
        veto_probability: float,
    ) -> None:
        self.models = models
        self.calls = calls
        self.task_text = task_text
        self.at = at
        self.remaining_calls = remaining_calls
        self.veto_probability = veto_probability
        self.reread_cost = prices.reread_cost(shown_tokens)
        self.cost_per_token = prices.cost_per_token_over_remaining_calls(remaining_calls)
        self._index = {call.call_id: position for position, call in enumerate(calls)}
        self._veto_features: dict = {}
        self._veto_line_probabilities: dict = {}

    def _asked_again(self, position: int) -> "tuple[set, set]":
        """The row indexes of the output that the model asked for again after a removal, and the
        lines hidden by calls before it."""
        call = self.calls[position]
        hidden_before = set().union(*(other.hidden_lines for other in self.calls[:position]))
        asked = {
            index
            for index, row in enumerate(features_module.view_rows(call))
            if row.file_name and (row.file_name, row.line_number) in hidden_before
        }
        return asked, hidden_before

    def decide_unused_output(self, call_id: str):
        """ "drop", "keep" or the set of line indexes to keep, for an output no later call used. What
        the model asked for again after a removal (lines hidden earlier, or a command whose earlier
        output was dropped) is kept; removed lines come in runs of the minimum run length or more,
        never the whole output."""
        position = self._index.get(call_id)
        if position is None:
            return "drop"
        call = self.calls[position]
        command = _command_of_call(call)
        if any(
            other.output_dropped and _command_of_call(other) == command
            for other in self.calls[:position]
        ):
            return "keep"
        asked, _ = self._asked_again(position)
        text_lines = (features_module.output_content(call.output) or "").splitlines()
        output_features = features_module.window_output_features(
            self.calls, position, self.at, self.task_text, self.remaining_calls
        )
        probability_output = models_module.positive_probabilities(
            self.models.output, [output_features]
        )[0]
        rows = [
            (row.output_line_index, row.text, row.features)
            for row in features_module.window_line_features(
                self.calls, position, self.at, self.task_text, self.remaining_calls
            )
            or []
        ] or None
        if asked and not rows:
            return "keep"
        probabilities = None
        if rows:
            probabilities = models_module.positive_probabilities(
                self.models.line, [features for _, _, features in rows]
            )
            probabilities = [
                1.0 if line_index in asked else probability
                for (line_index, _, _), probability in zip(rows, probabilities)
            ]
        best, choice = 0.0, "keep"
        shown_chars = call.shown_chars if call.shown_chars is not None else len(call.output)
        saved = max(0.0, shown_chars / CHARS_PER_TOKEN - MARKER_TOKENS)
        back = models_module.return_probability(self.models.output, probability_output)
        cost = back * self.reread_cost * self.models.output.get("returns_per_back", 1.0)
        if not asked and (1 - back) * saved * self.cost_per_token - cost > best:
            best, choice = (1 - back) * saved * self.cost_per_token - cost, "drop"
        if rows:
            best, removed, _ = best_line_runs(
                rows,
                probabilities,
                lambda probability: models_module.return_probability(self.models.line, probability),
                self.models.line.get("returns_per_back", 1.0),
                self.reread_cost,
                self.cost_per_token,
                best,
            )
            if removed is not None:
                choice = set(range(len(text_lines))) - {rows[j][0] for j in removed}
        return choice or ("keep" if asked else "drop")

    def veto(self, call_id: str, technique: str, lines):
        """The lines of what *technique* would remove that the reuse models, asked with the input
        for that technique, give a probability of at least the veto threshold, and the lines the
        model asked for again after a removal. For the whole output (*lines* None) a boolean."""
        position = self._index.get(call_id)
        if position is None:
            return set()
        asked, _ = self._asked_again(position)
        if position not in self._veto_features:
            self._veto_features[position] = (
                features_module.window_output_features(
                    self.calls, position, self.at, self.task_text, self.remaining_calls
                ),
                {
                    row.output_line_index: row.features
                    for row in features_module.window_line_features(
                        self.calls, position, self.at, self.task_text, self.remaining_calls
                    )
                    or []
                },
            )
        output_features, line_features = self._veto_features[position]
        flag = f"t_{technique}"
        if lines is None:
            probability = models_module.positive_probabilities(
                self.models.output, [{**output_features, flag: 1.0}]
            )[0]
            return bool(asked) or probability >= self.veto_probability
        key = (position, technique)
        if key not in self._veto_line_probabilities:
            indexes = list(line_features)
            scores = models_module.positive_probabilities(
                self.models.line, [{**line_features[index], flag: 1.0} for index in indexes]
            )
            self._veto_line_probabilities[key] = dict(zip(indexes, scores))
        probabilities = self._veto_line_probabilities[key]
        return {
            index
            for index in lines
            if index in asked
            or (index in line_features and probabilities[index] >= self.veto_probability)
        }


def choose_system_prompt_lines_to_remove(
    models: models_module.ReuseModels,
    lines: "list[str]",
    task_text: str,
    *,
    turns: int,
    remaining_calls: float,
    shown_tokens: float,
    prices: PriceTable,
) -> "tuple[list[int], float] | None":
    """The indexes of the lines of a system text block (read as a file view of the system prompt
    file against the task text) that removing pays for, and the cut-off that chose them; None when
    removing lines does not pay."""
    call = features_module.ToolCallRecord(
        turn=0,
        call_id="system_prompt",
        tool_name="read",
        arguments={"file_path": SYSTEM_PROMPT_FILE},
        output="\n".join(f"{index + 1}\t{line}" for index, line in enumerate(lines)),
    )
    found = features_module.window_line_features([call], 0, turns, task_text, remaining_calls)
    rows = [(row.output_line_index, row.text, row.features) for row in found or []]
    if not rows:
        return None
    probabilities = models_module.positive_probabilities(
        models.line, [features for _, _, features in rows]
    )
    _, removed, tau = best_line_runs(
        rows,
        probabilities,
        lambda probability: models_module.return_probability(models.line, probability),
        models.line.get("returns_per_back", 1.0),
        prices.reread_cost(shown_tokens),
        prices.cost_per_token_over_remaining_calls(remaining_calls),
    )
    if removed is None:
        return None
    return [rows[position][0] for position in removed], tau

"""System prompt compaction by line score, as subtask compaction does it at its first compaction.

Each system text block is read as a file view of ``system_prompt.md`` against the task message. A
line model gives every line the probability that the model goes back for it if it is hidden. Runs
of consecutive low-probability lines are removed when the expected saving pays for the expected
re-read; the run set is the best of a fixed list of probability cut-offs. This module holds that
decision. The line model itself is supplied by the caller as a *scorer*, so no model library is
needed here.

The scorer is ``scorer(lines, context) -> LineScores``. To reproduce the mechanical compaction's
line model it must, for the synthetic call below, return what that model returns:

* the call is a ``read`` of ``context.file_name`` whose output is ``"{k + 1}\\t{line}"`` for each
  line ``k`` (turn 0, no model text, empty ``hidden`` set), scored at ``context.turns`` turns with
  ``context.remaining_calls`` calls still to come, against ``context.task_text``;
* ``probabilities[k]`` is the line model's probability for line ``k``: its features from the
  window line features of that call, passed through the model's own feature vector and
  ``predict_proba``;
* ``return_probability(p)`` is the model's ``output_calibration`` applied to the highest
  probability among the removed lines;
* ``returns_per_back`` is the model's ``returns_per_back`` (1.0 when it has none).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

SYSTEM_PROMPT_FILE = "system_prompt.md"
CHARS_PER_TOKEN = 4
MIN_RUN_CHARS = 200
MARKER_TOKENS = 7
REREAD_OUTPUT_TOKENS = 150
REREAD_ARGUMENT_TOKENS = 60
DYNAMIC_TAUS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)


@dataclass(frozen=True)
class SystemPromptScoringContext:
    """What the scorer is told about the prompt it scores."""

    file_name: str
    task_text: str
    turns: int
    remaining_calls: float


@dataclass
class LineScores:
    """A scorer's answer for one system text block."""

    probabilities: "list[float]"
    return_probability: "Callable[[float], float]"
    returns_per_back: float = 1.0


LineScorer = Callable[["list[str]", SystemPromptScoringContext], LineScores]


def removed_marker(first: int, last: int) -> str:
    span = f"line {first}" if first == last else f"lines {first}-{last}"
    return f"[{span} omitted]"


def keep_lines(lines: "list[str]", kept: set, markers: bool = True) -> str:
    """*lines* with the ones not in *kept* replaced by one marker per run of removed lines, which
    names the line numbers; without *markers* the removed lines leave nothing."""
    parts: "list[str]" = []
    run: "list[int]" = []

    def flush() -> None:
        if run and markers:
            parts.append(removed_marker(run[0] + 1, run[-1] + 1))
        run.clear()

    for index, line in enumerate(lines):
        if index in kept:
            flush()
            parts.append(line)
        else:
            run.append(index)
    flush()
    return "\n".join(parts)


def line_runs(lines: "list[str]", probabilities: "list[float]", tau: float) -> "list[list[int]]":
    """Runs of consecutive lines with probability below *tau* and at least MIN_RUN_CHARS of text."""
    runs: "list[list[int]]" = []
    for index, probability in enumerate(probabilities):
        if probability < tau:
            if runs and runs[-1][-1] == index - 1:
                runs[-1].append(index)
            else:
                runs.append([index])
    return [run for run in runs if sum(len(lines[j]) + 1 for j in run) >= MIN_RUN_CHARS]


def best_line_runs(
    lines: "list[str]",
    probabilities: "list[float]",
    scores: LineScores,
    reread: float,
    per_token: float,
) -> "tuple[list[int] | None, float | None]":
    """Of DYNAMIC_TAUS, the cut-off whose runs (never every line) have the best expected net saving
    above zero: the removed tokens are neither written nor read by the calls to come, unless the
    model goes back for them, which costs a call over the whole context. ``(removed line indexes,
    tau)``, or ``(None, None)`` when no cut-off pays."""
    best = 0.0
    removed = chosen = None
    for tau in DYNAMIC_TAUS:
        spans = line_runs(lines, probabilities, tau)
        low = [j for run in spans for j in run]
        if not low or len(low) == len(lines):
            continue
        saved_tokens = sum(len(lines[j]) + 1 for j in low) / CHARS_PER_TOKEN
        tokens = max(0.0, saved_tokens - MARKER_TOKENS * len(spans))
        back = float(scores.return_probability(max(probabilities[j] for j in low)))
        net = (1 - back) * tokens * per_token - back * reread * scores.returns_per_back
        if net > best:
            best, removed, chosen = net, low, tau
    return removed, chosen


def compact_system_prompt_text(
    text: str,
    scorer: LineScorer,
    *,
    task_text: str,
    turns: int,
    remaining_calls: float,
    price_table: "tuple[float, float, float, float]",
    shown_tokens: float,
    markers: bool = True,
) -> "tuple[str, dict] | None":
    """The compacted text of one system text block and what was done, or None when removing lines
    does not pay. *price_table* is the price per token of new input, cache read, cache write and
    output; *shown_tokens* the size of the whole prompt the model sees now."""
    lines = text.splitlines()
    if not lines:
        return None
    context = SystemPromptScoringContext(SYSTEM_PROMPT_FILE, task_text, turns, remaining_calls)
    scores = scorer(lines, context)
    if len(scores.probabilities) != len(lines):
        raise ValueError(
            f"the scorer gave {len(scores.probabilities)} probabilities for {len(lines)} lines"
        )
    _, read, write, output = price_table
    reread = shown_tokens * read + REREAD_OUTPUT_TOKENS * output + REREAD_ARGUMENT_TOKENS * write
    per_token = write + read * max(0.0, remaining_calls - 1)
    removed, tau = best_line_runs(lines, scores.probabilities, scores, reread, per_token)
    if removed is None:
        return None
    kept = set(range(len(lines))) - set(removed)
    compacted = keep_lines(lines, kept, markers)
    info = {
        "lines_removed": len(removed),
        "tau": tau,
        "chars_before": len(text),
        "chars_after": len(compacted),
    }
    return compacted, info

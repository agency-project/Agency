"""The levels of tool-output compaction and the pipeline that applies a level's techniques.

Levels nest: light, then medium, then heavy. Every technique receives the text of the earlier
results as the model sees them (``Ctx.prior``).
"""

from __future__ import annotations

from typing import NamedTuple

from . import code_diff, layout_repeats, line_selection, run_test, search_list, structured  # noqa: F401  (register)
from .base import REGISTRY, Ctx, Technique
from .classify import classify as classify  # noqa: F401

REGISTRY["OM21s"] = Technique(
    "OM21s", "JSON arrays: schema + samples", structured.m21_schema_samples
)

_SHELL = {
    "script run",
    "other shell",
    "process/system",
    "poll/wait on background job",
    "network",
    "other tool",
}
_RUN = {"test run", "build/compile", "lint/typecheck", "install"} | _SHELL

# The output kinds each technique fires on; None means every kind.
APPLIES = {
    "M1": None,
    "OM2": None,
    "OM3": None,
    "OM6": _RUN | {"search hits", "web", "git", "stack trace", "file listing"},
    "OM7": _RUN,
    "M2": None,
    "OM13": {"file read"},
    "OM14": {"file read"},
    "OM15": {"diff", "git"},
    "OM16": {"diff", "git"},
    "OM17": {"search hits"},
    "OM18": {"search hits"},
    "OM19": {"file listing"},
    "OM20": {"table", "json/yaml"} | _SHELL,
    "OM21": {"json/yaml", "file read", "web"} | _SHELL,
    "OM21s": {"json/yaml", "file read", "web"} | _SHELL,
}

# light: near-lossless; medium adds run/test/search trimming and pointers to earlier outputs; heavy
# adds budgeted line selection, outline elision of code reads, listing compression and JSON schema
# plus samples.
_LIGHT = ["M1", "OM3", "OM13", "OM15", "OM18", "OM20", "OM21"]
_MEDIUM = _LIGHT + ["M2", "OM2", "OM7", "OM16", "OM17"]
_HEAVY = _MEDIUM + ["OM6", "OM14", "OM19", "OM21s"]
LEVELS = {
    "light": frozenset(_LIGHT),
    "medium": frozenset(_MEDIUM),
    "heavy": frozenset(_HEAVY),
}

# Layout first, then type-specific techniques (the stronger of competing pairs first), then repeats,
# then the token budget.
ORDER = [
    "M1",
    "OM21s",
    "OM21",
    "OM20",
    "M2",
    "OM7",
    "OM14",
    "OM13",
    "OM16",
    "OM15",
    "OM17",
    "OM18",
    "OM19",
    "OM3",
    "OM2",
    "OM6",
]

# Fields of a JSON-wrapped tool result that may hold the command output.
TEXT_FIELDS = ("output", "content")


class Compaction(NamedTuple):
    text: str
    applied: list[str]
    failures: list[tuple[str, str]]
    outputs: list[str]
    """The text after each technique of ``applied``, in the same order."""


def compact_text(text: str, ctx: Ctx, level: str, skip: "tuple[str, ...]" = ()) -> Compaction:
    """Run the level's techniques (except *skip*) in ORDER on *text*. A step that does not shorten
    the text is discarded. A technique that raises is skipped and listed in ``failures``: a
    technique bug must never break the agent's tool result."""
    enabled = LEVELS[level] - set(skip)
    applied: list[str] = []
    failures: list[tuple[str, str]] = []
    outputs: list[str] = []
    for technique_id in ORDER:
        if technique_id not in enabled:
            continue
        kinds = APPLIES[technique_id]
        if kinds is not None and ctx.kind not in kinds:
            continue
        # Structural move detection needs the original hunk offsets. Only remove
        # context with it when zero-context diffs were also requested.
        if technique_id == "OM15" and "OM16" in applied:
            continue
        try:
            if technique_id == "OM16" and "OM15" not in enabled:
                out = code_diff.structural_diff(text, ctx, strip_context=False)
            else:
                out = REGISTRY[technique_id].fn(text, ctx)
        except Exception as exc:  # noqa: BLE001 - see the docstring
            failures.append((technique_id, f"{type(exc).__name__}: {exc}"))
            continue
        if out != text and len(out) < len(text):
            text = out
            applied.append(technique_id)
            outputs.append(text)
    return Compaction(text, applied, failures, outputs)

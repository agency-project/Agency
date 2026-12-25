"""The levels of tool-output compaction and the pipeline that applies a level's techniques.

Levels nest: light, then medium, then heavy. Every technique receives the text of the earlier
results as the model sees them (``Ctx.prior``).
"""

from __future__ import annotations

from typing import NamedTuple

from . import code_diff, layout_repeats, line_selection, run_test, search_list, structured  # noqa: F401  (register)
from .base import REGISTRY, Ctx, Technique
from .classify import classify as classify  # noqa: F401

REGISTRY["M21s"] = Technique("M21s", "JSON arrays: schema + samples", structured.m21_schema_samples)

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
    "M2": None,
    "M3": None,
    "M6": _RUN | {"search hits", "web", "git", "stack trace", "file listing"},
    "M7": _RUN,
    "M8": {"test run", "script run", "other shell", "build/compile", "poll/wait on background job"},
    "M9": {"test run", "script run", "other shell", "poll/wait on background job"},
    "M10": _RUN,
    "M11": {"build/compile", "lint/typecheck", "script run", "other shell", "test run", "install"},
    "M12": {
        "stack trace",
        "script run",
        "test run",
        "other shell",
        "build/compile",
        "poll/wait on background job",
    },
    "M13": {"file read"},
    "M14": {"file read"},
    "M15": {"diff", "git"},
    "M16": {"diff", "git"},
    "M17": {"search hits"},
    "M18": {"search hits"},
    "M19": {"file listing"},
    "M20": {"table", "json/yaml"} | _SHELL,
    "M21": {"json/yaml", "file read", "web"} | _SHELL,
    "M21s": {"json/yaml", "file read", "web"} | _SHELL,
}

# light: near-lossless; medium adds run/test/search trimming and pointers to earlier outputs; heavy
# adds budgeted line selection, outline elision of code reads, listing compression and JSON schema
# plus samples.
_LIGHT = ["M1", "M3", "M11", "M13", "M15", "M18", "M20", "M21"]
_MEDIUM = _LIGHT + ["M2", "M7", "M8", "M9", "M10", "M12", "M16", "M17"]
_HEAVY = _MEDIUM + ["M6", "M14", "M19", "M21s"]
LEVELS = {
    "light": frozenset(_LIGHT),
    "medium": frozenset(_MEDIUM),
    "heavy": frozenset(_HEAVY),
}

# Layout first, then type-specific techniques (the stronger of competing pairs first), then repeats,
# then the token budget.
ORDER = [
    "M1",
    "M21s",
    "M21",
    "M20",
    "M11",
    "M12",
    "M9",
    "M8",
    "M10",
    "M7",
    "M14",
    "M13",
    "M15",
    "M16",
    "M17",
    "M18",
    "M19",
    "M3",
    "M2",
    "M6",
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
        try:
            out = REGISTRY[technique_id].fn(text, ctx)
        except Exception as exc:  # noqa: BLE001 - see the docstring
            failures.append((technique_id, f"{type(exc).__name__}: {exc}"))
            continue
        if out != text and len(out) < len(text):
            text = out
            applied.append(technique_id)
            outputs.append(text)
    return Compaction(text, applied, failures, outputs)

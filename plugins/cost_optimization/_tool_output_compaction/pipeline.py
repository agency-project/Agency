"""The pipeline that applies the tool-output compaction techniques.

Every technique receives the text of the earlier results as the model sees them (``Ctx.prior``).
"""

from __future__ import annotations

from typing import NamedTuple

from . import layout_repeats, run_test, structured  # noqa: F401  (register)
from .base import REGISTRY, Ctx
from .classify import classify as classify  # noqa: F401

# Layout first, then type-specific techniques, then repeats.
ORDER = ["M1", "M2", "M3", "M4"]

# A technique's output is kept only if it saves more than this many characters.
CHARACTERS_SAVED_THRESHOLD = 0

# Fields of a JSON-wrapped tool result that may hold the command output.
TEXT_FIELDS = ("output", "content")


class Compaction(NamedTuple):
    text: str
    applied: list[str]
    failures: list[tuple[str, str]]
    outputs: list[str]
    """The text after each technique of ``applied``, in the same order."""


def compact_text(text: str, ctx: Ctx, skip: "tuple[str, ...]" = ()) -> Compaction:
    """Run the techniques (except *skip*) in ORDER on *text*. A step that saves no more than
    CHARACTERS_SAVED_THRESHOLD characters is discarded. A technique that raises is skipped and listed in ``failures``: a
    technique bug must never break the agent's tool result."""
    enabled = set(ORDER) - set(skip)
    applied: list[str] = []
    failures: list[tuple[str, str]] = []
    outputs: list[str] = []
    for technique_id in ORDER:
        if technique_id not in enabled:
            continue
        try:
            out = REGISTRY[technique_id].fn(text, ctx)
        except Exception as exc:  # noqa: BLE001 - see the docstring
            failures.append((technique_id, f"{type(exc).__name__}: {exc}"))
            continue
        if len(text) - len(out) > CHARACTERS_SAVED_THRESHOLD:
            text = out
            applied.append(technique_id)
            outputs.append(text)
    return Compaction(text, applied, failures, outputs)

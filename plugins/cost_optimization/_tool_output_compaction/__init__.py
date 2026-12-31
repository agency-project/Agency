"""The rule library of tool-output compaction: output classification, the M-techniques and the
pipeline that runs them. Standard library only."""

from .base import REGISTRY, Ctx, Technique
from .classify import classify
from .pipeline import ORDER, TEXT_FIELDS, Compaction, compact_text

__all__ = [
    "ORDER",
    "REGISTRY",
    "TEXT_FIELDS",
    "Compaction",
    "Ctx",
    "Technique",
    "classify",
    "compact_text",
]

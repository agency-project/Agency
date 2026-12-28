"""The rule library of tool-output compaction: output classification, the M-techniques and the
levels that group them. Standard library only; OM14 also uses tree-sitter grammars when installed."""

from .base import REGISTRY, Ctx, Technique, ntok
from .classify import classify
from .pipeline import APPLIES, LEVELS, ORDER, TEXT_FIELDS, Compaction, compact_text

__all__ = [
    "APPLIES",
    "LEVELS",
    "ORDER",
    "REGISTRY",
    "TEXT_FIELDS",
    "Compaction",
    "Ctx",
    "Technique",
    "classify",
    "compact_text",
    "ntok",
]

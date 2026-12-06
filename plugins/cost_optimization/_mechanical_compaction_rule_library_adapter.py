"""Connects mechanical compaction to the rule library of tool-output compaction.

The window rewrite shortens an output that no other technique touched with the rule library, at the
strongest level, and a technique of the library may not remove a line that the reuse models want
kept. The library lives in ``_tool_output_compaction`` and is imported only when this adapter is
built.
"""

from __future__ import annotations

from collections import Counter

from ._mechanical_compaction_window import ToolOutputCompactionRequest, ToolOutputCompactor

LEVEL = "heavy"


def build_rule_library_compactor(level: str = LEVEL) -> ToolOutputCompactor:
    """A tool output compactor that runs the techniques of *level* of the rule library, in the
    library's order. A step that does not shorten the text, that drops a line that must be kept,
    or that raises, is discarded."""
    from . import _tool_output_compaction as library

    if level not in library.LEVELS:
        raise ValueError(f"the rule library has the levels {sorted(library.LEVELS)}, not {level!r}")

    def compact(text: str, request: ToolOutputCompactionRequest) -> str:
        context = library.Ctx(
            tool=request.tool_name,
            command=request.command,
            kind=library.classify(request.tool_name, request.description, text),
            query=request.query,
            prior=request.prior_outputs,
        )
        for technique_id in library.ORDER:
            if technique_id not in library.LEVELS[level]:
                continue
            kinds = library.APPLIES[technique_id]
            if kinds is not None and context.kind not in kinds:
                continue
            try:
                shortened = library.REGISTRY[technique_id].fn(text, context)
            except Exception:  # noqa: BLE001, S112 - a technique bug must never break the tool result
                continue
            if shortened == text or len(shortened) >= len(text):
                continue
            if request.keep_lines:
                before = Counter(line.strip() for line in text.splitlines())
                after = Counter(line.strip() for line in shortened.splitlines())
                if any(
                    after[line] < count
                    for line, count in before.items()
                    if line in request.keep_lines
                ):
                    continue
            text = shortened
        return text

    return compact

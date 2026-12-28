"""Technique interface. A technique is a deterministic function of one tool output and what the harness already saw.

    @technique("M1", "layout cleanup")
    def layout(text: str, ctx: Ctx) -> str: ...

Return the text unchanged when the technique does not apply. The runner counts a technique as "firing" on an
output when the returned text differs. A function must not read the clock, the network, a model or global state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional


def ntok(text: str) -> int:
    """Token estimate (4 characters per token): the sandbox has no tokenizer files."""
    return (len(text) + 3) // 4


@dataclass
class Ctx:
    tool: str = ""  # tool name as logged ("bash", "Read", "exec_command", ...)
    command: str = ""  # the command, path or pattern the agent passed
    kind: str = ""  # output type from classify.classify (test run, file read, search hits, ...)
    query: str = (
        ""  # what the agent was doing: its text and commands in the call that issued this output
    )
    prior: list = field(
        default_factory=list
    )  # earlier outputs of the same run, oldest first: dicts with tool, command, kind, text (original; as shown under tool_compact "predictor")


@dataclass
class Technique:
    mid: str  # "M1" ... "OM21"
    name: str
    fn: Callable[[str, Ctx], str]
    lossless: bool = False
    inverse: Optional[Callable[[str, Ctx], str]] = (
        None  # for lossless techniques: compressed -> original, used in the round-trip test
    )
    note: str = ""  # what the technique needs or assumes, for the report


REGISTRY: dict[str, Technique] = {}


def technique(mid, name, lossless=False, inverse=None, note=""):
    def deco(fn):
        REGISTRY[mid] = Technique(mid, name, fn, lossless, inverse, note)
        return fn

    return deco

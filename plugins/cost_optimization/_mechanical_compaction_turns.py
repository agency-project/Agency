"""Turns of a conversation and the classes of tool calls, the same for every harness.

A turn is the run of assistant messages the model produced in one go (some harnesses send the
reasoning and each call as its own message) and the non-assistant messages that answer them. Tool
names differ per harness, so they are matched in lower case by class.
"""

from __future__ import annotations

import re

EDIT_TOOLS = {
    "edit",
    "write",
    "multiedit",
    "notebookedit",
    "apply_patch",
    "str_replace_editor",
    "str_replace_based_edit_tool",
}
SHELL_TOOLS = {
    "bash",
    "shell",
    "shell_command",
    "exec",
    "exec_command",
    "local_shell",
    "run_command",
    "container.exec",
}
WRITES_FILE = re.compile(
    r"""open\([^)]*,\s*['"][wa]b?['"]|\.write_text\(|\.write\(|sed -i|perl -pi|\bpatch\b -|git apply|"""
    r"""(?:cat|tee)\s*>{1,2}\s*(?!/tmp|/dev)[\w./-]+|>{1,2}\s*(?!/tmp|/dev|&)[\w./-]+\.\w+\s*(?:<<|$)""",
    re.M,
)
RUNS_CHECK = re.compile(
    r"\b(pytest|py\.test|unittest|tox\b|nox\b|make (test|check)|go test|npm (run )?test|yarn test|"
    r"cargo test|mvn test|gradle test|ctest|runtests|run_tests|"
    r"(python[0-9.]*|node|bash|sh|ruby)\s+\S*(test|repro|check|verify)\S*)"
)
EDITED_IN_COMMAND = re.compile(r"(?:sed -i[^\n]*?\s|open\(['\"])([\w./-]+\.\w+)")
PATCH_FILE = re.compile(r"^\*\*\* (?:Update|Add|Delete) File: (\S+)", re.M)


def split_turns(roles: "list[str | None]") -> "tuple[int, list[tuple[int, int]]]":
    """(index of the first assistant message, [(start, end), ...] of the turns); end is exclusive.
    *roles* is the role of each message of the conversation."""
    starts = [
        index
        for index, role in enumerate(roles)
        if role == "assistant" and (index == 0 or roles[index - 1] != "assistant")
    ]
    if not starts:
        return len(roles), []
    return starts[0], [
        (start, starts[k + 1] if k + 1 < len(starts) else len(roles))
        for k, start in enumerate(starts)
    ]


def command_of(arguments: dict) -> str:
    """The shell command a call carries, as one string."""
    for key in ("command", "cmd"):
        value = arguments.get(key)
        if isinstance(value, list):
            return " ".join(str(item) for item in value)
        if isinstance(value, str):
            return value
    return ""

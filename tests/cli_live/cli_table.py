"""How each CLI is driven from the command line, without its interactive screen.

Every CLI has a mode that takes one prompt, prints the answer and exits. The
session is still a CLI mode `agency <cli>` run: the CLI keeps the terminal,
reads the user's own settings and its exit status is the run's result.

The harnesses come from the product's registry (tests/product_space.py); only
what differs between the CLIs is written here, keyed by harness name.
tests/interactive/test_live_cli_coverage.py fails when a harness with a CLI
mode launch has no entry.
"""

from __future__ import annotations

from agency.interactive.commands import HARNESSES as INTERACTIVE_COMMANDS
from tests.product_space import CLI_MODE_HARNESSES

__all__ = [
    "CLI_HOME_DIRECTORY",
    "CLI_MODE_HARNESSES",
    "COMMAND_OF_HARNESS",
    "GLOBAL_INSTRUCTIONS_FILE",
    "PROJECT_INSTRUCTIONS_FILE",
    "SHELL_TOOL_NAMES",
    "continue_arguments",
    "one_prompt_arguments",
]

# harness -> the `agency <command>` that runs it.
COMMAND_OF_HARNESS = {
    harness: command for command, (harness, _display_name) in INTERACTIVE_COMMANDS.items()
}

# Flags that let the CLI run tools without asking, which a one-prompt run
# needs because nobody is there to approve.
_RUN_TOOLS_WITHOUT_ASKING = {
    "claude_code": ["--dangerously-skip-permissions"],
    "codex": ["--dangerously-bypass-approvals-and-sandbox"],
    "grok": ["--always-approve"],
    "kimi": [],
    "opencode": ["--auto"],
}

# Where each CLI reads the user's own standing instructions, relative to the
# user's home, and the file name it reads inside a project.
GLOBAL_INSTRUCTIONS_FILE = {
    "claude_code": ".claude/CLAUDE.md",
    "codex": ".codex/AGENTS.md",
    "grok": ".grok/AGENTS.md",
    "kimi": ".kimi-code/AGENTS.md",
    "opencode": ".config/opencode/AGENTS.md",
}
PROJECT_INSTRUCTIONS_FILE = {
    "claude_code": "CLAUDE.md",
    "codex": "AGENTS.md",
    "grok": "AGENTS.md",
    "kimi": "AGENTS.md",
    "opencode": "AGENTS.md",
}

# The CLI's own settings directory in the user's home, for a CLI that Agency
# runs from a home of its own with the user's settings merged in. A harness
# with no entry runs in the user's own home, and Agency creates no home for it.
CLI_HOME_DIRECTORY = {"grok": ".grok", "kimi": ".kimi-code"}

# Every spelling of a shell tool across the CLIs, for a policy that targets it.
SHELL_TOOL_NAMES = (
    "Bash",
    "bash",
    "Shell",
    "shell",
    "run_terminal_cmd",
    "run_terminal_command",
    "run_shell_command",
)


def _tool_flags(harness: str, run_tools: bool) -> "list[str]":
    return _RUN_TOOLS_WITHOUT_ASKING[harness] if run_tools else []


def one_prompt_arguments(harness: str, prompt: str, *, run_tools: bool = False) -> "list[str]":
    flags = _tool_flags(harness, run_tools)
    if harness in ("claude_code", "grok", "kimi"):
        return [*flags, "-p", prompt]
    if harness == "codex":
        return ["exec", "--skip-git-repo-check", *flags, prompt]
    if harness == "opencode":
        return ["run", *flags, prompt]
    raise NotImplementedError(f"no one-prompt command line is defined for {harness}")


def continue_arguments(harness: str, prompt: str, *, run_tools: bool = False) -> "list[str]":
    """One prompt in the session the previous run in this project left."""
    flags = _tool_flags(harness, run_tools)
    if harness in ("claude_code", "grok", "kimi"):
        return ["-c", *flags, "-p", prompt]
    if harness == "codex":
        return ["exec", "--skip-git-repo-check", *flags, "resume", "--last", prompt]
    if harness == "opencode":
        return ["run", "-c", *flags, prompt]
    raise NotImplementedError(f"no continue command line is defined for {harness}")

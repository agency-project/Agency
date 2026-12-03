"""How each CLI is driven from the command line, without its interactive screen.

Every CLI has a mode that takes one prompt, prints the answer and exits. The
session is still an attended `agency <cli>` run: the CLI keeps the terminal,
reads the user's own settings and its exit status is the run's result.
"""

from __future__ import annotations

COMMANDS = ["claude", "codex", "grok", "kimi", "opencode"]

# Flags that let the CLI run tools without asking, which a one-prompt run
# needs because nobody is there to approve.
_RUN_TOOLS_WITHOUT_ASKING = {
    "claude": ["--dangerously-skip-permissions"],
    "codex": ["--dangerously-bypass-approvals-and-sandbox"],
    "grok": ["--always-approve"],
    "kimi": [],
    "opencode": ["--auto"],
}

# One-prompt modes that run tools with no approval step, so the CLI's own
# approvals cannot be observed without its interactive screen.
ONE_PROMPT_RUNS_TOOLS_UNASKED = ("grok", "kimi")

# Where each CLI reads the user's own standing instructions, relative to the
# user's home, and the file name it reads inside a project.
GLOBAL_INSTRUCTIONS_FILE = {
    "claude": ".claude/CLAUDE.md",
    "codex": ".codex/AGENTS.md",
    "grok": ".grok/AGENTS.md",
    "kimi": ".kimi-code/AGENTS.md",
    "opencode": ".config/opencode/AGENTS.md",
}
PROJECT_INSTRUCTIONS_FILE = {
    "claude": "CLAUDE.md",
    "codex": "AGENTS.md",
    "grok": "AGENTS.md",
    "kimi": "AGENTS.md",
    "opencode": "AGENTS.md",
}

# The CLI's own settings directory in the user's home, and the file in it that
# Agency merges its additions into (None when Agency leaves the file alone).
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


def one_prompt_arguments(command: str, prompt: str, *, run_tools: bool = False) -> "list[str]":
    flags = _RUN_TOOLS_WITHOUT_ASKING[command] if run_tools else []
    if command == "claude":
        return [*flags, "-p", prompt]
    if command == "codex":
        return ["exec", "--skip-git-repo-check", *flags, prompt]
    if command == "grok":
        return [*flags, "-p", prompt]
    if command == "kimi":
        return [*flags, "-p", prompt]
    return ["run", *flags, prompt]


def continue_arguments(command: str, prompt: str, *, run_tools: bool = False) -> "list[str]":
    """One prompt in the session the previous run in this project left."""
    flags = _RUN_TOOLS_WITHOUT_ASKING[command] if run_tools else []
    if command == "claude":
        return ["-c", *flags, "-p", prompt]
    if command == "codex":
        return ["exec", "--skip-git-repo-check", *flags, "resume", "--last", prompt]
    if command == "grok":
        return ["-c", *flags, "-p", prompt]
    if command == "kimi":
        return ["-c", *flags, "-p", prompt]
    return ["run", "-c", *flags, prompt]

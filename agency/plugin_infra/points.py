"""The points of a run where a plugin can act.

Each point has its own context type (contexts.py). The tool input and sandbox
environment groups have two points each because the same kind of change is made
at two different moments.
"""

from __future__ import annotations

from enum import Enum


class HookPoint(Enum):
    LLM_EGRESS = "llm_egress"
    """A request the harness made is about to go to the LLM backend. The plugin sees the
    request's blocks as the model would see them and patches them."""

    LLM_INGRESS = "llm_ingress"
    """The LLM backend's complete, usable response is about to go to the harness. The plugin
    may change its blocks; the original stays recorded."""

    TOOL_INPUT_REWRITE = "tool_input_rewrite"
    """A tool call in an LLM response is about to go to the harness. The plugin may rewrite its
    arguments; this works for every harness because every harness receives its tool calls from
    the LLM response."""

    TOOL_INPUT_ADMISSION = "tool_input_admission"
    """A tool call reached admission, after the permission policy allowed it. The plugin may deny
    it. It cannot change the input: a harness's own admission hook can only allow or deny."""

    TOOL_OUTPUT = "tool_output"
    """A tool result is about to go to the LLM backend for the first time, or later when a
    trigger says so. The plugin may replace its text. It runs before the LLM egress hooks of the
    same request, so those hooks see the result as the plugin left it."""

    SYSCALL_ADMISSION = "syscall_admission"
    """A syscall of a process in the sandbox reached admission, after the permission policy allowed
    it. The plugin names the syscalls it gates. It may deny the syscall and cannot change it. The
    daemon holds a syscall until the host answers only for the exec family, the syscalls the
    policy hooks and the syscalls the plugins present at the harness launch name, so a denial
    stops only those."""

    SANDBOX_ENGINE_START = "sandbox_engine_start"
    """The engine started a skill run, before the harness daemon launches. The plugin gets the
    sandbox and the engine's configuration and may set environment variables, run commands and
    write files."""

    SANDBOX_EXEC = "sandbox_exec"
    """A process in the sandbox is about to exec. The plugin may add environment variables to
    the new process."""

    EVENT = "event"
    """An event was published. The plugin observes it and cannot change the run through this
    point."""

"""Helpers for decoding harness-native tool hook payloads."""

from __future__ import annotations

from ._syscall_event import agsyscallevent


def hook_payload_to_syscallevent(payload: dict):
    """Translate a `PreToolUse`/`PostToolUse`-shaped hook payload (Claude
    Code and Codex use near-identical JSON here: `tool_name`, `tool_input`)
    into the same `agsyscallevent` shape `agproxy_ptrace` delivers to
    `agpolicy.check()`, so one policy implementation can back both
    mediation paths without knowing which one is active."""
    tool_input = payload.get("tool_input") or {}
    argv = None
    if "command" in tool_input:
        # Bash-family tools: the harness's own shell-parsing already
        # happened, so this is a best-effort split, not a real argv array
        # the way agproxy_ptrace's execve resolution gives you.
        argv = str(tool_input["command"]).split()
    return agsyscallevent(
        syscall=payload.get("tool_name", "unknown"),
        pid=payload.get("pid", -1),
        tid=payload.get("pid", -1),
        argv=argv,
        envp=None,
        path=tool_input.get("path") or tool_input.get("file_path"),
        timestamp=0.0,
        tool_name=payload.get("tool_name") or "unknown",
        tool_args=tool_input,
    )


def decision_to_hook_response(decision: "bool | tuple[bool, str]") -> dict:
    """Translate the shared allow-or-deny result into hook JSON."""
    allowed, reason = decision if isinstance(decision, tuple) else (decision, None)
    if not allowed:
        return {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": reason or "denied by agpolicy",
            }
        }
    return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "allow"}}

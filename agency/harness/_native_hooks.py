"""Harness-native hook fallback with reduced coverage: `agproxy_ptrace` is the default
mediation path everywhere it's usable (Linux with a working ptrace), and
this module handles the case where ptrace supervision is unavailable or disabled
(interactive CLI mode on non-Linux, non-x86_64, Rosetta, or explicit
`--ptrace.enabled=false`).

Scope deliberately narrow: this provides the hook-JSON <-> `agsyscallevent`/
allow-or-deny translation (the part worth writing once, correctly, since
Claude Code's and Codex's PreToolUse/PostToolUse hook payload shapes are
near-identical), `resolve_mediation_mode()`, and `resolve_supervision_mode()`
to decide and validate which supervision path a launch takes. Non-CLI
managed/container/chroot execution still requires `agproxy_ptrace`.

**Lives at the `harness` top level, not inside
`adapters/`**: `agprof_ingest.py`/`agmanager_host/profiler_ingest.py` (both
top-level-ish "service" modules) need to import this for hook-payload
parsing, while every concrete backend in `adapters/` imports
`agprof_ingest.py`. Nesting this module inside `adapters/` made
that a real circular dependency between the two layers (a service module
reaching down into the backends package, while the backends package reaches
back up into the service module) -- not a hard `ImportError` (every import
site is function-local/lazy), but a real layering violation. This module
has no backend-specific state or logic of its own (pure hook-JSON
translation), so it belongs as a peer of `_syscall_event.py`, not nested
under the backends it happens to currently only be used to support.
"""

from __future__ import annotations

from ._syscall_event import agsyscallevent


def supervision_request(enabled: "bool | str") -> str:
    """Translate ``ptraceconfig.enabled`` (True, False, or 'auto') into a mediation request."""
    if isinstance(enabled, bool):
        return "ptrace" if enabled else "native_hooks"
    if enabled == "auto":
        return "auto"
    raise ValueError(f"ptrace.enabled must be true, false, or 'auto', got {enabled!r}")


def resolve_mediation_mode(mediation_mode: str) -> str:
    """Resolve "auto" to a concrete mode; "ptrace"/"native_hooks" pass
    through unchanged (an explicit request is never silently overridden)."""
    if mediation_mode != "auto":
        return mediation_mode
    from .ptrace.supervisor import ptrace_available

    return "ptrace" if ptrace_available() else "native_hooks"


def _validate_unsupervised_config(config, policy=None) -> None:
    if not config.agent.cli_mode:
        raise ValueError(
            "Unsupervised mode (ptrace.enabled=false or auto fallback) is only supported for "
            "interactive CLI mode (agent.cli_mode=True); container, chroot, and managed "
            "workflows require ptrace supervision"
        )
    if policy is not None and getattr(policy, "syscall_hooks", None):
        raise ValueError("agpolicy.syscall_hooks cannot be enforced without ptrace supervision")
    for field in ("file_access", "time_control", "time_realtime", "cpu_pinning"):
        if getattr(config.ptrace, field, False):
            raise ValueError(f"ptrace.{field} requires ptrace supervision")
    if getattr(config.ptrace, "profiler", None) is not None:
        raise ValueError("ptrace.profiler requires ptrace supervision")


def resolve_supervision_mode(
    config,
    policy=None,
    *,
    check_ptrace_available: bool = False,
) -> str:
    """Validate and resolve the supervision mode ('ptrace' or 'native_hooks') for *config*."""
    mode = resolve_mediation_mode(supervision_request(config.ptrace.enabled))
    if mode == "ptrace":
        if check_ptrace_available:
            from .ptrace.supervisor import ptrace_available

            if not ptrace_available():
                raise RuntimeError(
                    "ptrace supervision is unavailable on this host (requires Linux x86-64 with "
                    "working ptrace and pyseccomp); pass --ptrace.enabled=false or "
                    "--ptrace.enabled=auto to run without ptrace/cgroup supervision "
                    "(reduced enforcement and telemetry)"
                )
        return "ptrace"
    if mode == "native_hooks":
        _validate_unsupervised_config(config, policy)
        return "native_hooks"
    raise ValueError(f"unsupported supervision mode {mode!r}")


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


__all__ = [
    "supervision_request",
    "resolve_mediation_mode",
    "resolve_supervision_mode",
    "hook_payload_to_syscallevent",
    "decision_to_hook_response",
]

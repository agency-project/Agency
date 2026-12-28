"""Execution-local supervision selection and validation."""

from __future__ import annotations

import sys


class UnsupportedFeatureError(NotImplementedError):
    """The selected execution environment cannot provide a requested guarantee."""


EXEC_SYSCALLS = frozenset({"execve", "execveat"})


def supervision_request(enabled: bool | str) -> str:
    if enabled == "auto":
        return "auto"
    if isinstance(enabled, bool):
        return "ptrace" if enabled else "posix"
    raise ValueError(f"ptrace.enabled must be true, false, or 'auto', got {enabled!r}")


def resolve_supervision_mode(config, *, check_available: bool = False) -> str:
    mode = supervision_request(config.ptrace.enabled)
    if mode == "auto":
        if sys.platform == "linux":
            mode = "ptrace"
        elif sys.platform == "darwin":
            mode = "posix"
        else:
            raise UnsupportedFeatureError(f"Agency execution is unavailable on {sys.platform}")
    if mode == "ptrace" and check_available:
        from .ptrace.supervisor import ptrace_available

        if not ptrace_available():
            raise UnsupportedFeatureError(
                "ptrace supervision is unavailable in this execution environment. "
                "Check the Linux architecture, libseccomp installation and tracing permissions."
            )
    return mode


def time_control_enabled(config) -> bool:
    value = config.ptrace.time_control
    return not config.agent.cli_mode if value is None else value


def supervision_capabilities(config) -> dict:
    mode = resolve_supervision_mode(config)
    traced = sorted(config.ptrace.syscalls) if mode == "ptrace" else []
    return {
        "backend": mode,
        "syscall_policy": mode == "ptrace",
        "traced_syscalls": traced,
        "file_access": mode == "ptrace",
        "process_control": "traced" if mode == "ptrace" else "observed_processes",
    }


def require_syscall_policy(
    capabilities: dict, *, names=(), default_to_deny=False, exec_environment=False
) -> None:
    names = set(names)
    if not (names or default_to_deny or exec_environment):
        return
    if not capabilities.get("syscall_policy"):
        requested = ", ".join(
            [
                *(["agpolicy.syscall_hooks or syscall admission plugins"] if names else []),
                *(["agpolicy.default_to_deny"] if default_to_deny else []),
                *(["sandbox_exec plugins"] if exec_environment else []),
            ]
        )
        raise UnsupportedFeatureError(
            f"{requested} requires syscall interception. "
            "Run this workload in a supported Linux environment."
        )
    traced = set(capabilities.get("traced_syscalls", ()))
    if exec_environment:
        names |= EXEC_SYSCALLS
    if missing := names - traced:
        raise UnsupportedFeatureError(
            f"Requested syscall hooks are outside ptrace.syscalls: {', '.join(sorted(missing))}"
        )
    if default_to_deny and not traced:
        raise UnsupportedFeatureError("agpolicy.default_to_deny requires traced syscalls")


def validate_supervision(config, capabilities: dict) -> None:
    if capabilities["syscall_policy"]:
        from .ptrace._seccomp_filter import clock_syscalls, resolve_trace_syscalls

        resolve_trace_syscalls(config.ptrace.syscalls)
        reserved = set()
        if time_control_enabled(config):
            reserved.update(clock_syscalls(config.ptrace.time_realtime))
        if config.ptrace.cpu_pinning:
            reserved.add("sched_setaffinity")
        if conflicts := reserved.intersection(config.ptrace.syscalls):
            raise UnsupportedFeatureError(
                "ptrace.syscalls conflicts with internal clock or CPU controls for "
                + ", ".join(sorted(conflicts))
                + ". Disable the conflicting control before adding these syscall hooks."
            )
        return
    if tuple(config.ptrace.syscalls) != type(config.ptrace)().syscalls:
        raise UnsupportedFeatureError("A custom ptrace.syscalls list requires Linux supervision")
    for name in ("time_control", "time_realtime", "cpu_pinning", "profiler"):
        if getattr(config.ptrace, name):
            raise UnsupportedFeatureError(f"ptrace.{name} requires Linux supervision")


def process_launcher(config, *, protect_daemon: bool = False):
    if resolve_supervision_mode(config) == "posix":
        if protect_daemon:
            raise UnsupportedFeatureError("Docker Desktop requires Linux supervision")
        from .posix_process import PosixProcess

        return PosixProcess.launch

    from .ptrace.supervisor import agProxyPtrace

    if protect_daemon:
        return agProxyPtrace(config, allow_initial_exec=True, protect_daemon=True).launch
    return agProxyPtrace(config, allow_initial_exec=True).launch

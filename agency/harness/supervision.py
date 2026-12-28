"""Select a process launcher in the harness daemon's execution environment."""

from __future__ import annotations

from ._native_hooks import resolve_supervision_mode


def process_launcher(config):
    """Return the launch callable shared by native, PTY and interactive adapters."""
    if resolve_supervision_mode(config) == "native_hooks":
        from .posix_process import PosixProcess

        return PosixProcess.launch

    from .ptrace.supervisor import agProxyPtrace

    return agProxyPtrace(config, allow_initial_exec=True).launch

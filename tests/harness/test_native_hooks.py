"""Tests for the harness-native hook fallback's translation logic.
Deliberately narrow scope -- see _native_hooks.py's module docstring:
this is a reduced-coverage fallback, not wired into any concrete backend's
execute() path yet."""

from __future__ import annotations

import sys
from unittest.mock import patch

import pytest

from agency.configs.agconfig import agconfig, agentconfig, ptraceconfig
from agency.harness._native_hooks import decision_to_hook_response, hook_payload_to_syscallevent
from agency.harness.supervision import (
    require_syscall_policy,
    resolve_supervision_mode,
    supervision_capabilities,
    supervision_request,
    validate_supervision,
)


def test_hook_payload_to_syscallevent_bash_command():
    payload = {"tool_name": "Bash", "tool_input": {"command": "rm -rf /tmp/x"}, "pid": 123}
    event = hook_payload_to_syscallevent(payload)
    assert event.syscall == "Bash"
    assert event.pid == 123
    assert event.argv == ["rm", "-rf", "/tmp/x"]
    assert event.path is None
    assert event.tool_name == "Bash"
    assert event.tool_args == {"command": "rm -rf /tmp/x"}


def test_hook_event_uses_shared_architecture_neutral_policy_type():
    from agency.harness._syscall_event import agsyscallevent
    from agency.harness import _native_hooks

    event = hook_payload_to_syscallevent({"tool_name": "Read", "tool_input": {}})
    assert type(event) is agsyscallevent
    assert _native_hooks.agsyscallevent is agsyscallevent
    try:
        from agency.harness.ptrace import supervisor
    except RuntimeError:
        # The ptrace implementation itself is x86_64-only, but both import
        # sites still resolve their class from this neutral module.
        return
    assert supervisor.agsyscallevent is agsyscallevent


def test_hook_payload_to_syscallevent_file_path():
    payload = {"tool_name": "Read", "tool_input": {"file_path": "/etc/passwd"}}
    event = hook_payload_to_syscallevent(payload)
    assert event.syscall == "Read"
    assert event.argv is None
    assert event.path == "/etc/passwd"


def test_decision_to_hook_response_allow():
    resp = decision_to_hook_response(True)
    assert resp["hookSpecificOutput"]["permissionDecision"] == "allow"
    assert "updatedInput" not in resp["hookSpecificOutput"]


def test_decision_to_hook_response_deny():
    resp = decision_to_hook_response((False, "nope"))
    assert resp["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert resp["hookSpecificOutput"]["permissionDecisionReason"] == "nope"


@pytest.mark.parametrize(
    ("enabled", "expected"),
    [(True, "ptrace"), (False, "posix"), ("auto", "auto")],
)
def test_supervision_request_accepts_valid_values(enabled, expected):
    assert supervision_request(enabled) == expected


@pytest.mark.parametrize("bad", [1, 0, None, "yes", "true", "false", ""])
def test_supervision_request_rejects_invalid_values(bad):
    with pytest.raises(ValueError, match="ptrace.enabled"):
        supervision_request(bad)


def test_linux_auto_does_not_downgrade_a_broken_tracer(monkeypatch):
    monkeypatch.setattr("agency.harness.supervision.sys.platform", "linux")
    cfg = agconfig()
    with patch("agency.harness.ptrace.supervisor.ptrace_available", return_value=False):
        with pytest.raises(NotImplementedError, match="ptrace supervision is unavailable"):
            resolve_supervision_mode(cfg, check_available=True)


def test_darwin_default_supports_managed_runs_without_syscall_policy(monkeypatch):
    monkeypatch.setattr("agency.harness.supervision.sys.platform", "darwin")
    cfg = agconfig()
    caps = supervision_capabilities(cfg)
    assert caps["backend"] == "posix"
    validate_supervision(cfg, caps)
    require_syscall_policy(caps)
    with pytest.raises(NotImplementedError, match="default_to_deny"):
        require_syscall_policy(caps, default_to_deny=True)
    with pytest.raises(NotImplementedError, match="sandbox_exec"):
        require_syscall_policy(caps, exec_environment=True)
    with pytest.raises(NotImplementedError, match="syscall_hooks"):
        require_syscall_policy(caps, names=("execve",))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("time_control", True),
        ("time_realtime", True),
        ("cpu_pinning", True),
        ("profiler", "perf"),
    ],
)
def test_resolve_supervision_mode_rejects_ptrace_only_features_when_unsupervised(field, value):
    options = {"enabled": False, "time_control": False, field: value}
    cfg = agconfig(agentconfig(cli_mode=True), ptraceconfig(**options))
    with pytest.raises(NotImplementedError, match=f"ptrace.{field}"):
        validate_supervision(cfg, supervision_capabilities(cfg))


def test_ptrace_probe_rejects_non_linux_and_missing_pyseccomp(monkeypatch):
    import sys
    from agency.harness.ptrace import supervisor

    monkeypatch.setattr(supervisor.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(sys, "platform", "darwin")
    assert supervisor._probe_ptrace_available() is False

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(supervisor.importlib.util, "find_spec", lambda _name: None)
    assert supervisor._probe_ptrace_available() is False


@pytest.mark.skipif(sys.platform != "linux", reason="Linux syscall ABI")
@pytest.mark.usefixtures("ptrace_required")
def test_requested_syscalls_are_validated_against_the_native_filter():
    cfg = agconfig(ptraceconfig(syscalls=("agency_nonexistent_syscall",)))
    with pytest.raises(ValueError, match="unavailable on this Linux architecture"):
        validate_supervision(cfg, supervision_capabilities(cfg))


@pytest.mark.skipif(sys.platform != "linux", reason="Linux syscall ABI")
@pytest.mark.usefixtures("ptrace_required")
def test_clock_syscall_policy_cannot_be_shadowed_by_virtualization():
    cfg = agconfig(ptraceconfig(syscalls=("clock_gettime",), time_control=True))
    with pytest.raises(NotImplementedError, match="conflicts.*clock_gettime"):
        validate_supervision(cfg, supervision_capabilities(cfg))
    cfg = agconfig(ptraceconfig(syscalls=("clock_gettime",), time_control=False))
    validate_supervision(cfg, supervision_capabilities(cfg))

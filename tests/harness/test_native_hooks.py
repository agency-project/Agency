"""Tests for the harness-native hook fallback's translation logic.
Deliberately narrow scope -- see _native_hooks.py's module docstring:
this is a reduced-coverage fallback, not wired into any concrete backend's
execute() path yet."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from agency.agpolicy import agpolicy
from agency.configs.agconfig import agconfig, agentconfig, ptraceconfig
from agency.harness._native_hooks import (
    decision_to_hook_response,
    hook_payload_to_syscallevent,
    resolve_mediation_mode,
    resolve_supervision_mode,
    supervision_request,
)


def test_resolve_mediation_mode_passes_through_explicit_ptrace():
    assert resolve_mediation_mode("ptrace") == "ptrace"


def test_resolve_mediation_mode_passes_through_explicit_native_hooks():
    assert resolve_mediation_mode("native_hooks") == "native_hooks"


def test_resolve_mediation_mode_auto_resolves_to_ptrace_when_available():
    with patch("agency.harness.ptrace.supervisor.ptrace_available", return_value=True):
        assert resolve_mediation_mode("auto") == "ptrace"


def test_resolve_mediation_mode_auto_resolves_to_native_hooks_when_unavailable():
    with patch("agency.harness.ptrace.supervisor.ptrace_available", return_value=False):
        assert resolve_mediation_mode("auto") == "native_hooks"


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
    [(True, "ptrace"), (False, "native_hooks"), ("auto", "auto")],
)
def test_supervision_request_accepts_valid_values(enabled, expected):
    assert supervision_request(enabled) == expected


@pytest.mark.parametrize("bad", [1, 0, None, "yes", "true", "false", ""])
def test_supervision_request_rejects_invalid_values(bad):
    with pytest.raises(ValueError, match="ptrace.enabled"):
        supervision_request(bad)


@pytest.mark.parametrize(
    ("enabled", "ptrace_ok", "expected"),
    [
        (True, True, "ptrace"),
        (False, True, "native_hooks"),
        (False, False, "native_hooks"),
        ("auto", True, "ptrace"),
        ("auto", False, "native_hooks"),
    ],
)
def test_resolve_supervision_mode_matrix(enabled, ptrace_ok, expected):
    cfg = agconfig(
        agentconfig(cli_mode=True),
        ptraceconfig(enabled=enabled, time_control=False),
    )
    with patch("agency.harness.ptrace.supervisor.ptrace_available", return_value=ptrace_ok):
        assert resolve_supervision_mode(cfg, check_ptrace_available=True) == expected


def test_resolve_supervision_mode_fails_when_ptrace_requested_and_unavailable():
    cfg = agconfig(agentconfig(cli_mode=True), ptraceconfig(enabled=True, time_control=False))
    with patch("agency.harness.ptrace.supervisor.ptrace_available", return_value=False):
        with pytest.raises(RuntimeError, match="--ptrace.enabled=false"):
            resolve_supervision_mode(cfg, check_ptrace_available=True)


@pytest.mark.parametrize("enabled", [False, "auto"])
def test_resolve_supervision_mode_rejects_non_cli_unsupervised(enabled):
    cfg = agconfig(agentconfig(cli_mode=False), ptraceconfig(enabled=enabled, time_control=False))
    with patch("agency.harness.ptrace.supervisor.ptrace_available", return_value=False):
        with pytest.raises(ValueError, match="interactive CLI mode"):
            resolve_supervision_mode(cfg)


def test_resolve_supervision_mode_rejects_syscall_hooks_when_unsupervised():
    cfg = agconfig(agentconfig(cli_mode=True), ptraceconfig(enabled=False, time_control=False))
    policy = agpolicy(syscall_hooks={"execve": lambda _ev: True})
    with pytest.raises(ValueError, match="syscall_hooks"):
        resolve_supervision_mode(cfg, policy)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("file_access", True),
        ("time_control", True),
        ("time_realtime", True),
        ("cpu_pinning", True),
        ("profiler", "perf"),
    ],
)
def test_resolve_supervision_mode_rejects_ptrace_only_features_when_unsupervised(field, value):
    options = {"enabled": False, "time_control": False, field: value}
    cfg = agconfig(agentconfig(cli_mode=True), ptraceconfig(**options))
    with pytest.raises(ValueError, match=f"ptrace.{field}"):
        resolve_supervision_mode(cfg)


def test_ptrace_probe_rejects_non_linux_and_missing_pyseccomp(monkeypatch):
    import sys
    from agency.harness.ptrace import supervisor

    monkeypatch.setattr(supervisor.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(sys, "platform", "darwin")
    assert supervisor._probe_ptrace_available() is False

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(supervisor.importlib.util, "find_spec", lambda _name: None)
    assert supervisor._probe_ptrace_available() is False

"""The sandbox config's env_vars must reach the react loop's tool commands.

The native adapter builds the react loop's environment explicitly (PATH,
PYTHONPATH, HOME) and the sandbox's tool commands inherit it, so the
config-supplied pairs are the only channel -- the host process's own
environment is never consulted. These tests drive a full
run_daemon_attempt() with a faked ptrace launch and capture the envp the
react loop actually starts with."""

from __future__ import annotations

import json

from agency.configs.agconfig import agconfig as agconfig_cls
from agency.harness import agharness
from agency.harness.adapters.base import AdapterRuntime
from agency.harness.adapters.native import NativeAdapter
from agency.harness.ptrace import supervisor as ptrace_supervisor
from agency.utils import agutil


class _FakeHandle:
    returncode = 0

    def kill(self):
        pass

    def wait(self, timeout=None):
        return (json.dumps({"result": "done", "usage": {}}), "", 0)

    def close(self):
        pass


class _FakeSandbox:
    def exec(self, cmd, workdir=None, timeout=None):
        return ("", 0)

    def write_file_bytes(self, path, data):
        pass

    def read_file_bytes(self, path):
        raise FileNotFoundError(path)


def _run_attempt(monkeypatch, tmp_path, config):
    captured = {}

    class _FakePtrace:
        def __init__(self, agconfig, allow_initial_exec=True):
            pass

        def launch(self, argv, envp, cwd=None, policy=None, ag=None):
            captured["envp"] = envp
            captured["argv"] = argv
            return _FakeHandle()

    monkeypatch.setattr(agutil, "ensure_python_packages_locally", lambda *a, **k: None)
    monkeypatch.setattr(
        agharness, "materialize_config_home_in_container", lambda *a, **k: str(tmp_path)
    )
    monkeypatch.setattr(agharness, "mcp_config_for", lambda *a, **k: {})
    monkeypatch.setattr(ptrace_supervisor, "agProxyPtrace", _FakePtrace)

    adapter = NativeAdapter(config)
    runtime = AdapterRuntime(
        agconfig=config,
        model="m",
        engine_name="eng",
        harness_base_url="http://127.0.0.1:1",
        token="tok",
        syscall_policy=None,
        sandbox=_FakeSandbox(),
    )
    result = adapter.run_daemon_attempt(
        runtime, prompt="hi", resume_session_id=None, prior_session_blob=None, max_turns=None
    )
    assert result.ok
    return captured


def test_native_adapter_injects_config_env_vars_into_react_loop_envp(monkeypatch, tmp_path):
    config = agconfig_cls()
    config.sandbox.env_vars = {
        "VLLM_BASE_URL": "http://127.0.0.1:9211",
        "ANALYSIS_URL": "http://127.0.0.1:8200",
    }

    captured = _run_attempt(monkeypatch, tmp_path, config)

    envp = captured["envp"]
    assert envp["VLLM_BASE_URL"] == "http://127.0.0.1:9211"
    assert envp["ANALYSIS_URL"] == "http://127.0.0.1:8200"
    # The framework's own entries are still there.
    assert envp["PATH"]
    # The running package, wherever it is: the host backend has no /opt/agency_pkg.
    assert envp["PYTHONPATH"] == str(agutil.agency_package_dir() / "agency")


def test_native_adapter_rejects_a_config_env_var_the_system_owns(monkeypatch, tmp_path):
    import pytest

    config = agconfig_cls()
    config.sandbox.env_vars = {"PYTHONPATH": "/elsewhere"}
    with pytest.raises(ValueError, match="reserved for the system"):
        _run_attempt(monkeypatch, tmp_path, config)


def test_native_adapter_envp_is_empty_of_config_vars_by_default(monkeypatch, tmp_path):
    captured = _run_attempt(monkeypatch, tmp_path, agconfig_cls())
    envp = captured["envp"]
    assert "VLLM_BASE_URL" not in envp
    assert "ANALYSIS_URL" not in envp


def test_native_adapter_envp_is_independent_of_the_host_environment(monkeypatch, tmp_path):
    # A same-named host variable must not leak in: the config is the source
    # of truth. No config entry, no variable -- even though the host has one.
    monkeypatch.setenv("VLLM_BASE_URL", "http://host-side:9999")
    captured = _run_attempt(monkeypatch, tmp_path, agconfig_cls())
    assert "VLLM_BASE_URL" not in captured["envp"]

    # ... and a configured value overrides the host's, not the other way.
    config = agconfig_cls()
    config.sandbox.env_vars = {"VLLM_BASE_URL": "http://config-side:9211"}
    captured = _run_attempt(monkeypatch, tmp_path, config)
    assert captured["envp"]["VLLM_BASE_URL"] == "http://config-side:9211"

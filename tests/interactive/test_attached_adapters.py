"""What each adapter launches for an attended session."""

from __future__ import annotations

import json
import shlex
import sys

import pytest

from agency.configs.agconfig import agconfig
from agency.harness.adapters import claude_code as claude_module
from agency.harness.adapters import codex as codex_module
from agency.harness.adapters.base import AdapterRuntime, HarnessAdapter
from agency.harness.protocol import AttachedLaunch

from .helpers import write_fake_cli

TOKEN = "attempt-token"
BASE_URL = "http://127.0.0.1:4321"


def _runtime(config, workspace, cli_args=("--resume",)):
    return AdapterRuntime(
        agconfig=config,
        model="my-model",
        engine_name="engine",
        harness_base_url=BASE_URL,
        token=TOKEN,
        syscall_policy=None,
        attached=AttachedLaunch(workspace_dir=str(workspace), cli_args=list(cli_args)),
    )


def _adapter(harness, tmp_path, **kwargs):
    binary = write_fake_cli(tmp_path / "cli", harness, **kwargs)
    config = agconfig()
    config.agent.harness = harness
    config.harness_adapter.binary_path = str(binary)
    return HarnessAdapter.for_config(harness, config), config, binary


@pytest.fixture(autouse=True)
def _no_context_limit_lookup(monkeypatch):
    monkeypatch.setattr(claude_module, "fetch_context_limit", lambda *a, **k: None)
    monkeypatch.setattr(codex_module, "fetch_context_limit", lambda *a, **k: None)


def test_claude_runs_in_the_workspace_with_the_callers_own_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "user-key")
    monkeypatch.setenv("SOME_USER_VARIABLE", "kept")
    adapter, config, binary = _adapter("claude_code", tmp_path)
    workspace = tmp_path / "project"
    workspace.mkdir()

    launch = adapter.prepare_attached(_runtime(config, workspace))
    try:
        assert launch.cwd == str(workspace)
        assert launch.argv[0] == str(binary)
        assert launch.argv[-1] == "--resume"
        assert launch.argv[launch.argv.index("--model") + 1] == "my-model"
        # Nothing that would isolate the CLI from the caller's setup, bypass its
        # approvals, or add Agency's tools to the caller's session.
        for refused in (
            "--permission-mode",
            "--setting-sources",
            "--strict-mcp-config",
            "--mcp-config",
            "--disallowedTools",
        ):
            assert refused not in launch.argv
        assert "CLAUDE_CONFIG_DIR" not in launch.env
        assert launch.env["SOME_USER_VARIABLE"] == "kept"
        assert "ANTHROPIC_API_KEY" not in launch.env
        assert launch.env["ANTHROPIC_BASE_URL"] == BASE_URL
        assert launch.env["ANTHROPIC_AUTH_TOKEN"] == TOKEN
        assert launch.env["AGPOLICY_BASE_URL"] == BASE_URL
        assert launch.env["AGPOLICY_TOKEN"] == TOKEN
        assert launch.env["AGPOLICY_NATIVE_APPROVALS"] == "1"
        assert launch.state_dir.is_dir()

        settings = json.loads(launch.argv[launch.argv.index("--settings") + 1])
        assert set(settings["hooks"]) == {"PreToolUse", "PostToolUse", "PostToolUseFailure"}
        command = settings["hooks"]["PreToolUse"][0]["hooks"][0]["command"]
        assert shlex.split(command)[0] == sys.executable
        assert shlex.split(command)[1].endswith("_harness_permission_hook.py")
    finally:
        state_dir = launch.state_dir
        launch.cleanup()
    assert not state_dir.exists()


def test_claude_is_told_the_real_context_window(tmp_path, monkeypatch):
    monkeypatch.setattr(claude_module, "fetch_context_limit", lambda *a, **k: 400_000)
    adapter, config, _ = _adapter("claude_code", tmp_path)
    launch = adapter.prepare_attached(_runtime(config, tmp_path))
    try:
        assert "--autocompact" in launch.argv
        assert launch.env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"]
    finally:
        launch.cleanup()


def _overrides(argv):
    return [argv[i + 1] for i, token in enumerate(argv) if token == "-c"]


def test_codex_keeps_the_callers_home_and_passes_agency_as_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "user-codex"))
    adapter, config, binary = _adapter("codex", tmp_path)
    launch = adapter.prepare_attached(_runtime(config, tmp_path, cli_args=("resume", "--last")))
    try:
        assert launch.argv[0] == str(binary)
        assert launch.argv[-2:] == ["resume", "--last"]
        for refused in ("--dangerously-bypass-approvals-and-sandbox", "--no-alt-screen"):
            assert refused not in launch.argv
        assert "--no-daemon" in launch.argv
        assert "--dangerously-bypass-hook-trust" in launch.argv
        assert launch.env["CODEX_HOME"] == str(tmp_path / "user-codex")
        assert launch.env["AGENCY_PROXY_API_KEY"] == TOKEN
        assert launch.env["AGPOLICY_NATIVE_APPROVALS"] == "1"

        overrides = _overrides(launch.argv)
        assert 'model="my-model"' in overrides
        assert 'model_provider="agency-proxy"' in overrides
        assert f'model_providers.agency-proxy.base_url="{BASE_URL}/v1"' in overrides
        assert 'model_providers.agency-proxy.wire_api="responses"' in overrides
        hooks = [o for o in overrides if o.startswith("hooks.")]
        assert [h.split("=", 1)[0] for h in hooks] == ["hooks.PreToolUse", "hooks.PostToolUse"]
        assert all("_harness_permission_hook.py" in h for h in hooks)
        # Agency's tools are not added to the caller's session.
        assert not any(o.startswith("mcp_servers") for o in overrides)
    finally:
        launch.cleanup()


def test_codex_without_a_shared_daemon_gets_no_daemon_option(tmp_path):
    adapter, config, _ = _adapter("codex", tmp_path, daemon_option=False)
    launch = adapter.prepare_attached(_runtime(config, tmp_path))
    try:
        assert "--no-daemon" not in launch.argv
    finally:
        launch.cleanup()


def test_codex_context_window_beyond_its_default_gets_a_model_catalog(tmp_path, monkeypatch):
    monkeypatch.setattr(codex_module, "fetch_context_limit", lambda *a, **k: 1_000_000)
    adapter, config, _ = _adapter("codex", tmp_path)
    launch = adapter.prepare_attached(_runtime(config, tmp_path))
    try:
        overrides = _overrides(launch.argv)
        assert "model_context_window=1000000" in overrides
        catalog = next(o for o in overrides if o.startswith("model_catalog_json="))
        assert (launch.state_dir / "model_catalog.json").is_file()
        assert str(launch.state_dir) in catalog
    finally:
        launch.cleanup()


def test_reasoning_settings_reach_codex(tmp_path):
    adapter, config, _ = _adapter("codex", tmp_path)
    config.llm.reasoning_effort = "high"
    adapter.change_config(config)
    launch = adapter.prepare_attached(_runtime(config, tmp_path))
    try:
        assert 'model_reasoning_effort="high"' in _overrides(launch.argv)
    finally:
        launch.cleanup()

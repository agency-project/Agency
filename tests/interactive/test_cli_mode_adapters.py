"""What each adapter launches in CLI mode."""

from __future__ import annotations

import json
import os
import shlex
import sys
import tomllib

import pytest

from agency.configs.agconfig import agconfig
from agency.harness.adapters import base as base_module
from agency.harness.adapters.base import AdapterRuntime, HarnessAdapter

from .helpers import write_fake_cli

TOKEN = "attempt-token"
BASE_URL = "http://127.0.0.1:4321"


def _runtime(config, workspace, cli_args=("--resume",)):
    # The CLI runs in the daemon's own working directory.
    os.chdir(workspace)
    config.agent.cli_mode = True
    config.agent.cli_arguments = list(cli_args)
    return AdapterRuntime(
        agconfig=config,
        model="my-model",
        engine_name="engine",
        harness_base_url=BASE_URL,
        token=TOKEN,
        syscall_policy=None,
    )


def _adapter(harness, tmp_path, **kwargs):
    binary = write_fake_cli(tmp_path / "cli", harness, **kwargs)
    config = agconfig()
    config.agent.harness = harness
    config.harness_adapter.binary_path = str(binary)
    return HarnessAdapter.for_config(harness, config), config, binary


@pytest.fixture(autouse=True)
def _agency_home(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()


@pytest.fixture(autouse=True)
def _no_context_limit_lookup(monkeypatch):
    monkeypatch.setattr(base_module, "fetch_context_limit", lambda *a, **k: None)


def test_claude_runs_in_the_workspace_with_the_callers_own_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "user-key")
    monkeypatch.setenv("SOME_USER_VARIABLE", "kept")
    adapter, config, binary = _adapter("claude_code", tmp_path)
    workspace = tmp_path / "project"
    workspace.mkdir()

    launch = adapter.prepare_cli_mode(_runtime(config, workspace))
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
        assert set(settings["hooks"]) == {
            "SessionStart",
            "PreToolUse",
            "PostToolUse",
            "PostToolUseFailure",
        }
        command = settings["hooks"]["PreToolUse"][0]["hooks"][0]["command"]
        assert shlex.split(command)[0] == sys.executable
        assert shlex.split(command)[1].endswith("_harness_permission_hook.py")
    finally:
        state_dir = launch.state_dir
        launch.cleanup()
    assert not state_dir.exists()


def test_claude_native_auth_overlay_uses_proxy_and_preserves_native_login(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "user-native-key")
    adapter, config, binary = _adapter("claude_code", tmp_path)
    config.llm.auth_mode = "native"
    workspace = tmp_path / "project"
    workspace.mkdir()
    proxy_env = {
        "HTTPS_PROXY": "http://agency:attempt-token@127.0.0.1:54321",
        "https_proxy": "http://agency:attempt-token@127.0.0.1:54321",
        "NO_PROXY": "localhost,127.0.0.1,::1",
        "no_proxy": "localhost,127.0.0.1,::1",
        "NODE_EXTRA_CA_CERTS": "/tmp/trust.pem",
    }
    rt = AdapterRuntime(
        agconfig=config,
        model="",
        engine_name="engine",
        harness_base_url=BASE_URL,
        token=TOKEN,
        syscall_policy=None,
        native_proxy_env=proxy_env,
    )
    os.chdir(workspace)
    config.agent.cli_mode = True
    config.agent.cli_arguments = ["--resume"]
    launch = adapter.prepare_cli_mode(rt)
    try:
        assert launch.argv[0] == str(binary)
        assert "--model" not in launch.argv
        assert "--autocompact" not in launch.argv
        assert "--settings" in launch.argv
        assert launch.argv[-1] == "--resume"
        assert "ANTHROPIC_BASE_URL" not in launch.env
        assert "ANTHROPIC_AUTH_TOKEN" not in launch.env
        assert launch.env["ANTHROPIC_API_KEY"] == "user-native-key"
        for key, value in proxy_env.items():
            assert launch.env[key] == value
        assert launch.env["AGPOLICY_BASE_URL"] == BASE_URL
        assert launch.env["AGPOLICY_TOKEN"] == TOKEN
    finally:
        launch.cleanup()


def test_claude_is_told_the_real_context_window(tmp_path, monkeypatch):
    monkeypatch.setattr(base_module, "fetch_context_limit", lambda *a, **k: 400_000)
    adapter, config, _ = _adapter("claude_code", tmp_path)
    launch = adapter.prepare_cli_mode(_runtime(config, tmp_path))
    try:
        assert "--autocompact" in launch.argv
        assert launch.env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"]
    finally:
        launch.cleanup()


@pytest.mark.parametrize("flag_style", ["separate", "equals"])
def test_claude_merges_inline_user_settings_and_strips_duplicate_flag(tmp_path, flag_style):
    adapter, config, _ = _adapter("claude_code", tmp_path)
    user_hook = {"matcher": "Bash", "hooks": [{"type": "command", "command": "echo check"}]}
    stop_hook = {"hooks": [{"type": "command", "command": "echo done"}]}
    user_settings = {
        "permissions": {"allow": ["Read"]},
        "hooks": {
            "PreToolUse": [user_hook],
            "Stop": [stop_hook],
        },
    }
    raw = json.dumps(user_settings)
    cli_args = (
        ("--verbose", "--settings", raw, "--resume")
        if flag_style == "separate"
        else ("--verbose", f"--settings={raw}", "--resume")
    )

    launch = adapter.prepare_cli_mode(_runtime(config, tmp_path, cli_args=cli_args))
    try:
        assert launch.argv.count("--settings") == 1
        assert not any(arg.startswith("--settings=") for arg in launch.argv)
        assert "--verbose" in launch.argv
        assert launch.argv[-1] == "--resume"

        merged = json.loads(launch.argv[launch.argv.index("--settings") + 1])
        assert merged["permissions"] == {"allow": ["Read"]}
        assert merged["hooks"]["Stop"] == [stop_hook]
        assert merged["hooks"]["PreToolUse"][0] == user_hook
        assert len(merged["hooks"]["PreToolUse"]) == 2
        _assert_permission_hook(merged["hooks"]["PreToolUse"][1])
        _assert_permission_hook(merged["hooks"]["PostToolUse"][0])
        _assert_permission_hook(merged["hooks"]["PostToolUseFailure"][0])
    finally:
        launch.cleanup()


@pytest.mark.parametrize("relative", [False, True])
def test_claude_merges_user_settings_from_file_path(tmp_path, relative):
    adapter, config, _ = _adapter("claude_code", tmp_path)
    workspace = tmp_path / "project"
    workspace.mkdir()
    settings_file = workspace / "custom-settings.json"
    user_post_hook = {"hooks": [{"type": "command", "command": "echo post"}]}
    settings_file.write_text(
        json.dumps(
            {
                "theme": "light",
                "hooks": {"PostToolUse": [user_post_hook]},
            }
        )
    )
    flag_val = "custom-settings.json" if relative else str(settings_file)
    cli_args = ("--settings", flag_val) if not relative else (f"--settings={flag_val}",)

    launch = adapter.prepare_cli_mode(_runtime(config, workspace, cli_args=cli_args))
    try:
        assert launch.argv.count("--settings") == 1
        assert not any(arg.startswith("--settings=") for arg in launch.argv)

        merged = json.loads(launch.argv[launch.argv.index("--settings") + 1])
        assert merged["theme"] == "light"
        assert merged["hooks"]["PostToolUse"][0] == user_post_hook
        assert len(merged["hooks"]["PostToolUse"]) == 2
        _assert_permission_hook(merged["hooks"]["PostToolUse"][1])
        _assert_permission_hook(merged["hooks"]["PreToolUse"][0])
        _assert_permission_hook(merged["hooks"]["PostToolUseFailure"][0])
    finally:
        launch.cleanup()


def test_claude_ignores_settings_flag_after_double_dash(tmp_path):
    adapter, config, _ = _adapter("claude_code", tmp_path)
    launch = adapter.prepare_cli_mode(
        _runtime(config, tmp_path, cli_args=("--", "--settings", "not-a-file"))
    )
    try:
        assert launch.argv[-3:] == ["--", "--settings", "not-a-file"]
        settings = json.loads(launch.argv[launch.argv.index("--settings") + 1])
        assert set(settings["hooks"]) == {
            "SessionStart",
            "PreToolUse",
            "PostToolUse",
            "PostToolUseFailure",
        }
    finally:
        launch.cleanup()


@pytest.mark.parametrize(
    "bad_value",
    [
        "{not valid json",
        "nonexistent-settings.json",
    ],
)
def test_claude_rejects_unreadable_or_invalid_user_settings(tmp_path, bad_value):
    adapter, config, _ = _adapter("claude_code", tmp_path)
    with pytest.raises(ValueError, match="--settings"):
        adapter.prepare_cli_mode(_runtime(config, tmp_path, cli_args=("--settings", bad_value)))


def _overrides(argv):
    return [argv[i + 1] for i, token in enumerate(argv) if token == "-c"]


def test_codex_keeps_the_callers_home_and_passes_agency_as_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "user-codex"))
    adapter, config, binary = _adapter("codex", tmp_path)
    launch = adapter.prepare_cli_mode(_runtime(config, tmp_path, cli_args=("resume", "--last")))
    try:
        assert launch.argv[0] == str(binary)
        assert launch.argv[-2:] == ["resume", "--last"]
        for refused in (
            "--dangerously-bypass-approvals-and-sandbox",
            "--dangerously-bypass-hook-trust",
            "--no-alt-screen",
        ):
            assert refused not in launch.argv
        assert "--no-daemon" in launch.argv
        assert launch.env["CODEX_HOME"] == str(tmp_path / "user-codex")
        assert launch.env["AGENCY_PROXY_API_KEY"] == TOKEN
        assert launch.env["AGPOLICY_NATIVE_APPROVALS"] == "1"

        overrides = _overrides(launch.argv)
        assert 'model="my-model"' in overrides
        assert 'model_provider="agency-proxy"' in overrides
        assert f'model_providers.agency-proxy.base_url="{BASE_URL}/v1"' in overrides
        assert 'model_providers.agency-proxy.wire_api="responses"' in overrides
        hooks = [o for o in overrides if o.startswith("hooks.")]
        assert [h.split("=", 1)[0] for h in hooks] == [
            "hooks.PreToolUse",
            "hooks.PostToolUse",
            "hooks.Stop",
            "hooks.Interrupt",
        ]
        assert all("_harness_permission_hook.py" in h for h in hooks)
        # Agency's tools are not added to the caller's session.
        assert not any(o.startswith("mcp_servers") for o in overrides)
    finally:
        launch.cleanup()


def test_codex_native_auth_overlay_uses_requires_openai_auth_and_separate_header(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "user-codex"))
    adapter, config, binary = _adapter("codex", tmp_path)
    config.llm.auth_mode = "native"
    launch = adapter.prepare_cli_mode(_runtime(config, tmp_path, cli_args=("resume", "--last")))
    try:
        assert launch.argv[0] == str(binary)
        assert launch.argv[-2:] == ["resume", "--last"]
        assert TOKEN not in " ".join(launch.argv)
        assert launch.env["CODEX_HOME"] == str(tmp_path / "user-codex")
        assert launch.env["AGENCY_PROXY_API_KEY"] == TOKEN

        overrides = _overrides(launch.argv)
        parsed = tomllib.loads("\n".join(overrides))
        assert "model" not in parsed
        assert "model_context_window" not in parsed
        assert "model_catalog_json" not in parsed
        assert parsed["model_provider"] == "agency_native"
        provider = parsed["model_providers"]["agency_native"]
        assert provider["base_url"] == f"{BASE_URL}/v1"
        assert provider["wire_api"] == "responses"
        assert provider["requires_openai_auth"] is True
        assert provider["supports_websockets"] is True
        assert provider["env_http_headers"] == {"x-agency-token": "AGENCY_PROXY_API_KEY"}
        assert "env_key" not in provider
        assert set(parsed["hooks"]) == {"PreToolUse", "PostToolUse", "Stop", "Interrupt"}
    finally:
        launch.cleanup()


def test_codex_without_a_shared_daemon_gets_no_daemon_option(tmp_path):
    adapter, config, _ = _adapter("codex", tmp_path, daemon_option=False)
    launch = adapter.prepare_cli_mode(_runtime(config, tmp_path))
    try:
        assert "--no-daemon" not in launch.argv
    finally:
        launch.cleanup()


@pytest.mark.parametrize(
    ("cli_args", "expected_bypass"),
    [
        (("exec", "--skip-git-repo-check", "hi"), True),
        (("e", "hi"), True),
        (("-C", "/tmp", "--profile=work", "exec", "hi"), True),
        ((), False),
        (("resume", "--last"), False),
        (("--", "exec"), False),
        (("-m", "exec", "hi"), False),
    ],
)
def test_codex_hook_trust_bypass_only_for_noninteractive_exec(tmp_path, cli_args, expected_bypass):
    adapter, config, _ = _adapter("codex", tmp_path)
    launch = adapter.prepare_cli_mode(_runtime(config, tmp_path, cli_args=cli_args))
    try:
        assert ("--dangerously-bypass-hook-trust" in launch.argv) is expected_bypass
    finally:
        launch.cleanup()


@pytest.mark.parametrize(
    ("context_limit", "expected_window"),
    [
        (None, 272_000),
        (200_000, 200_000),
        (1_000_000, 1_000_000),
    ],
)
def test_codex_always_gets_a_model_catalog(tmp_path, monkeypatch, context_limit, expected_window):
    monkeypatch.setattr(base_module, "fetch_context_limit", lambda *a, **k: context_limit)
    adapter, config, _ = _adapter("codex", tmp_path)
    launch = adapter.prepare_cli_mode(_runtime(config, tmp_path))
    try:
        overrides = _overrides(launch.argv)
        if context_limit is not None:
            assert f"model_context_window={context_limit}" in overrides
        else:
            assert not any(o.startswith("model_context_window=") for o in overrides)
        catalog_override = next(o for o in overrides if o.startswith("model_catalog_json="))
        catalog_path = launch.state_dir / "model_catalog.json"
        assert catalog_path.is_file()
        assert str(launch.state_dir) in catalog_override
        entry = json.loads(catalog_path.read_text())["models"][0]
        assert entry["slug"] == "my-model"
        assert entry["context_window"] == expected_window
        assert entry["max_context_window"] == expected_window
    finally:
        launch.cleanup()


def test_reasoning_settings_reach_codex(tmp_path):
    adapter, config, _ = _adapter("codex", tmp_path)
    config.llm.reasoning_effort = "high"
    adapter.change_config(config)
    launch = adapter.prepare_cli_mode(_runtime(config, tmp_path))
    try:
        assert 'model_reasoning_effort="high"' in _overrides(launch.argv)
    finally:
        launch.cleanup()


def _unpinned_adapter(harness, tmp_path):
    config = agconfig()
    config.agent.harness = harness
    config.harness_adapter.binary_path = str(tmp_path / "cli")
    return HarnessAdapter.for_config(harness, config), config


def _assert_permission_hook(entry):
    command = entry["hooks"][0]["command"]
    assert shlex.split(command)[0] == sys.executable
    assert shlex.split(command)[1].endswith("_harness_permission_hook.py")


def test_grok_runs_from_a_home_linking_the_callers_with_agency_merged_into_config(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(base_module, "fetch_context_limit", lambda *a, **k: 300_000)
    real_home = tmp_path / "user-grok"
    (real_home / "sessions").mkdir(parents=True)
    (real_home / "leader.sock").write_text("")
    (real_home / "config.toml").write_text('theme = "dark"\n[models]\nweb_search = "x"\n')
    monkeypatch.setenv("GROK_HOME", str(real_home))
    adapter, config = _unpinned_adapter("grok", tmp_path)
    launch = adapter.prepare_cli_mode(_runtime(config, tmp_path, cli_args=("--continue",)))
    try:
        socket = launch.state_dir / "leader.sock"
        assert launch.argv == [str(tmp_path / "cli"), "--leader-socket", str(socket), "--continue"]
        home = tmp_path / "home" / ".local/share/agency/cli_homes/grok"
        assert launch.env["GROK_HOME"] == str(home)
        assert launch.env["AGPOLICY_NATIVE_APPROVALS"] == "1"
        assert (home / "sessions").resolve() == (real_home / "sessions").resolve()
        assert not (home / "leader.sock").exists()
        merged = tomllib.loads((home / "config.toml").read_text())
        assert merged["theme"] == "dark"
        assert merged["models"] == {"web_search": "x", "default": "agency-proxy"}
        entry = merged["model"]["agency-proxy"]
        assert entry["model"] == "my-model"
        assert entry["base_url"] == f"{BASE_URL}/v1"
        assert entry["api_key"] == TOKEN
        assert entry["api_backend"] == "chat_completions"
        assert entry["context_window"] == 300_000
        assert set(merged["hooks"]) == {"PreToolUse", "PostToolUse"}
        _assert_permission_hook(merged["hooks"]["PreToolUse"][0])
        assert (real_home / "config.toml").read_text().startswith('theme = "dark"')
    finally:
        launch.cleanup()


def test_kimi_model_comes_from_the_environment_and_hooks_from_a_linked_home(tmp_path, monkeypatch):
    monkeypatch.setattr(base_module, "fetch_context_limit", lambda *a, **k: 250_000)
    real_home = tmp_path / "user-kimi"
    (real_home / "sessions").mkdir(parents=True)
    (real_home / "config.toml").write_text('theme = "dark"\n')
    monkeypatch.setenv("KIMI_CODE_HOME", str(real_home))
    adapter, config = _unpinned_adapter("kimi", tmp_path)
    launch = adapter.prepare_cli_mode(_runtime(config, tmp_path, cli_args=("--continue",)))
    try:
        assert launch.argv == [str(tmp_path / "cli"), "--continue"]
        assert launch.env["KIMI_MODEL_NAME"] == "my-model"
        assert launch.env["KIMI_MODEL_API_KEY"] == TOKEN
        assert launch.env["KIMI_MODEL_BASE_URL"] == f"{BASE_URL}/v1"
        assert launch.env["KIMI_MODEL_PROVIDER_TYPE"] == "openai"
        assert launch.env["KIMI_MODEL_MAX_CONTEXT_SIZE"] == "250000"
        home = tmp_path / "home" / ".local/share/agency/cli_homes/kimi"
        assert launch.env["KIMI_CODE_HOME"] == str(home)
        # The caller's sessions stay theirs; only config.toml is replaced.
        assert (home / "sessions").resolve() == (real_home / "sessions").resolve()
        merged = tomllib.loads((home / "config.toml").read_text())
        assert merged["theme"] == "dark"
        assert [hook["event"] for hook in merged["hooks"]] == [
            "PreToolUse",
            "PostToolUse",
            "PostToolUseFailure",
        ]
        assert "_harness_permission_hook.py" in merged["hooks"][0]["command"]
        assert (real_home / "config.toml").read_text() == 'theme = "dark"\n'
    finally:
        launch.cleanup()


def test_kimi_keeps_hooks_the_caller_already_configured(tmp_path, monkeypatch):
    real_home = tmp_path / "user-kimi"
    real_home.mkdir()
    (real_home / "config.toml").write_text('hooks = [{event = "Stop", command = "mine"}]\n')
    monkeypatch.setenv("KIMI_CODE_HOME", str(real_home))
    adapter, config = _unpinned_adapter("kimi", tmp_path)
    launch = adapter.prepare_cli_mode(_runtime(config, tmp_path))
    try:
        merged = tomllib.loads(
            (tmp_path / "home" / ".local/share/agency/cli_homes/kimi/config.toml").read_text()
        )
        assert merged["hooks"][0] == {"event": "Stop", "command": "mine"}
        assert len(merged["hooks"]) == 4
    finally:
        launch.cleanup()


def test_kimi_without_an_existing_home_still_gets_its_own(tmp_path, monkeypatch):
    monkeypatch.setenv("KIMI_CODE_HOME", str(tmp_path / "missing"))
    adapter, config = _unpinned_adapter("kimi", tmp_path)
    launch = adapter.prepare_cli_mode(_runtime(config, tmp_path))
    try:
        merged = tomllib.loads(
            (tmp_path / "home" / ".local/share/agency/cli_homes/kimi/config.toml").read_text()
        )
        assert len(merged["hooks"]) == 3
        assert not (tmp_path / "missing").exists()
    finally:
        launch.cleanup()


def test_opencode_provider_and_plugin_are_inline_config_over_the_callers(tmp_path, monkeypatch):
    monkeypatch.setattr(base_module, "fetch_context_limit", lambda *a, **k: 200_000)
    adapter, config = _unpinned_adapter("opencode", tmp_path)
    launch = adapter.prepare_cli_mode(_runtime(config, tmp_path, cli_args=("--continue",)))
    try:
        assert launch.argv == [str(tmp_path / "cli"), "--continue"]
        inline = json.loads(launch.env["OPENCODE_CONFIG_CONTENT"])
        provider = inline["provider"]["agency-proxy"]
        assert provider["options"] == {"baseURL": f"{BASE_URL}/v1", "apiKey": TOKEN}
        assert inline["model"] == "agency-proxy/my-model"
        assert provider["models"]["my-model"]["limit"]["context"] > 180_000
        # Titles, subagents and the caller's own agents are left alone.
        assert "agent" not in inline and "mcp" not in inline
        assert "plugin" not in inline
        assert launch.env["AGENCY_PTY_STATE"] == str(launch.state_dir)
        # The plugin's package install lands in a private directory.
        config_directory = launch.state_dir / "config"
        assert launch.env["OPENCODE_CONFIG_DIR"] == str(config_directory)
        assert (config_directory / "package-lock.json").is_file()
        assert (config_directory / "plugin" / "agpolicy_plugin.js").is_file()
    finally:
        launch.cleanup()


def test_opencode_private_config_directory_links_the_callers_own(tmp_path, monkeypatch):
    monkeypatch.setattr(base_module, "fetch_context_limit", lambda *a, **k: 200_000)
    monkeypatch.delenv("OPENCODE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    real = tmp_path / "home" / ".config" / "opencode"
    (real / "plugin").mkdir(parents=True)
    (real / "node_modules").mkdir()
    (real / "AGENTS.md").write_text("caller instructions")
    (real / "opencode.json").write_text("{}")
    (real / "package.json").write_text("{}")
    (real / "plugin" / "caller_plugin.js").write_text("// caller")
    (real / "plugin" / "agpolicy_plugin.js").write_text("// caller copy that must not be written")
    adapter, config = _unpinned_adapter("opencode", tmp_path)
    launch = adapter.prepare_cli_mode(_runtime(config, tmp_path))
    try:
        private = launch.state_dir / "config"
        assert (private / "AGENTS.md").is_symlink()
        assert (private / "AGENTS.md").read_text() == "caller instructions"
        assert (private / "opencode.json").is_symlink()
        assert (private / "plugin" / "caller_plugin.js").is_symlink()
        # Agency's own entries are its own files, not the caller's.
        assert not (private / "plugin" / "agpolicy_plugin.js").is_symlink()
        assert not (private / "package.json").is_symlink()
        assert not (private / "node_modules").is_symlink()
        assert (real / "plugin" / "agpolicy_plugin.js").read_text().startswith("// caller copy")
    finally:
        launch.cleanup()
    assert (real / "AGENTS.md").read_text() == "caller instructions"


def test_every_harness_with_a_command_has_a_cli_mode_launch(tmp_path):
    from agency.interactive.commands import HARNESSES

    for harness, _name in HARNESSES.values():
        adapter, config = _unpinned_adapter(harness, tmp_path)
        assert type(adapter).cli_mode_overlay is not HarnessAdapter.cli_mode_overlay, harness


def test_a_harness_without_a_cli_mode_launch_says_so(tmp_path):
    adapter, config = _unpinned_adapter("native", tmp_path)
    with pytest.raises(NotImplementedError, match="no CLI mode launch"):
        adapter.cli_mode_overlay(_runtime(config, tmp_path), tmp_path, "cli", None)


def test_what_grok_keeps_in_agencys_home_survives_to_the_next_session(tmp_path, monkeypatch):
    real_home = tmp_path / "user-grok"
    (real_home / "sessions").mkdir(parents=True)
    monkeypatch.setenv("GROK_HOME", str(real_home))
    adapter, config = _unpinned_adapter("grok", tmp_path)
    agency_home = tmp_path / "home" / ".local/share/agency/cli_homes/grok"

    first = adapter.prepare_cli_mode(_runtime(config, tmp_path))
    (agency_home / "remembered.json").write_text("kept")
    first.cleanup()
    assert agency_home.is_dir()

    (real_home / "added_later").mkdir()
    (real_home / "sessions").rmdir()
    second = adapter.prepare_cli_mode(_runtime(config, tmp_path))
    try:
        assert (agency_home / "remembered.json").read_text() == "kept"
        assert (agency_home / "added_later").resolve() == (real_home / "added_later").resolve()
        assert not os.path.lexists(agency_home / "sessions")
    finally:
        second.cleanup()


def test_a_second_session_at_the_same_time_gets_a_throwaway_home(tmp_path, monkeypatch):
    monkeypatch.setenv("GROK_HOME", str(tmp_path / "user-grok"))
    adapter, config = _unpinned_adapter("grok", tmp_path)
    agency_home = tmp_path / "home" / ".local/share/agency/cli_homes/grok"

    first = adapter.prepare_cli_mode(_runtime(config, tmp_path))
    second = adapter.prepare_cli_mode(_runtime(config, tmp_path))
    try:
        assert first.env["GROK_HOME"] == str(agency_home)
        assert second.env["GROK_HOME"] == str(second.state_dir / "grok-home")
        # Each session's config names its own gateway.
        assert "api_key" in (second.state_dir / "grok-home" / "config.toml").read_text()
    finally:
        second.cleanup()
        first.cleanup()
    third = adapter.prepare_cli_mode(_runtime(config, tmp_path))
    try:
        assert third.env["GROK_HOME"] == str(agency_home)
    finally:
        third.cleanup()

"""Claude native launch configuration and opt-in provider integration tests."""

from __future__ import annotations

import json
import shlex
import sys
from unittest.mock import MagicMock


from agency.configs.agconfig import agconfig, harnessadapterconfig
from agency.harness.adapters.claude_code import ClaudeCodeAdapter
from agency.harness.agharness import ATTEMPT_ROOT_ENV
from agency.harness.adapters.base import AdapterRuntime

STAND_IN = "/stand-in/harness-cli"  # adapters only build argv; nothing runs it


def test_native_launch_uses_attempt_credential_and_lifecycle_hooks(tmp_path, monkeypatch):
    monkeypatch.setattr("agency.harness.agharness.materialize_config_home", lambda *a: tmp_path)
    config = agconfig(harnessadapterconfig(binary_path=STAND_IN))
    runtime = AdapterRuntime(
        config, "test-model", "agent", "http://daemon", "attempt-key", MagicMock()
    )
    config_home = tmp_path
    argv, env = ClaudeCodeAdapter(config).prepare_pty(runtime, config_home)
    assert argv[argv.index("--permission-mode") + 1] == "bypassPermissions"
    assert json.loads((config_home / ".claude.json").read_text())["bypassPermissionsModeAccepted"]
    assert "-p" not in argv
    assert "--output-format" not in argv
    assert env["ANTHROPIC_AUTH_TOKEN"] == env["AGPOLICY_TOKEN"] == "attempt-key"
    assert env["CLAUDE_CONFIG_DIR"] == str(config_home)
    assert env["IS_SANDBOX"] == "1"
    assert env["CLAUDE_CODE_ATTRIBUTION_HEADER"] == "0"
    settings = json.loads(argv[argv.index("--settings") + 1])
    # Claude Code >= 2.1.3xx takes bypass-mode consent from settings, not .claude.json.
    assert settings["skipDangerousModePermissionPrompt"] is True
    hooks = settings["hooks"]
    assert set(hooks) >= {
        "PreToolUse",
        "PostToolUse",
        "PostToolUseFailure",
        "SessionStart",
        "UserPromptSubmit",
        "Stop",
        "StopFailure",
        "SessionEnd",
    }
    commands = {entry["hooks"][0]["command"] for entries in hooks.values() for entry in entries}
    assert commands == {
        shlex.join([sys.executable, f"{config_home}/agpolicy_hook.py"]),
        shlex.join([sys.executable, f"{config_home}/claude_lifecycle_hook.py"]),
    }
    assert not (config_home / "agency_lifecycle.py").exists()
    assert (config_home / "agency-submission.json").exists()


def test_native_launch_keeps_claude_files_under_the_attempt_root(tmp_path, monkeypatch):
    monkeypatch.setattr("agency.harness.agharness.materialize_config_home", lambda *a: tmp_path)
    config = agconfig(harnessadapterconfig(binary_path=STAND_IN))
    runtime = AdapterRuntime(
        config, "test-model", "agent", "http://daemon", "attempt-key", MagicMock()
    )
    monkeypatch.delenv(ATTEMPT_ROOT_ENV, raising=False)
    _, env = ClaudeCodeAdapter(config).prepare_pty(runtime, tmp_path)
    assert "CLAUDE_CODE_TMPDIR" not in env
    monkeypatch.setenv(ATTEMPT_ROOT_ENV, "/work/agency")
    _, env = ClaudeCodeAdapter(config).prepare_pty(runtime, tmp_path)
    assert env["CLAUDE_CODE_TMPDIR"] == "/work/agency"


def test_native_launch_disallows_subagents_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr("agency.harness.agharness.materialize_config_home", lambda *a: tmp_path)
    config = agconfig(harnessadapterconfig(binary_path=STAND_IN))
    runtime = AdapterRuntime(
        config, "test-model", "agent", "http://daemon", "attempt-key", MagicMock()
    )
    argv, _ = ClaudeCodeAdapter(config).prepare_pty(runtime, tmp_path)
    idx = argv.index("--disallowedTools")
    assert argv[idx + 1] == "Agent"


def test_native_launch_omits_disallowed_tools_when_subagents_allowed(tmp_path, monkeypatch):
    monkeypatch.setattr("agency.harness.agharness.materialize_config_home", lambda *a: tmp_path)
    config = agconfig(harnessadapterconfig(allow_subagents=True, binary_path=STAND_IN))
    runtime = AdapterRuntime(
        config, "test-model", "agent", "http://daemon", "attempt-key", MagicMock()
    )
    argv, _ = ClaudeCodeAdapter(config).prepare_pty(runtime, tmp_path)
    assert "--disallowedTools" not in argv


def test_native_launch_restores_conversation_before_resuming(tmp_path, monkeypatch):
    monkeypatch.setattr("agency.harness.agharness.materialize_config_home", lambda *a: tmp_path)
    from agency.harness.adapters.claude_code import _session_path

    config = agconfig(harnessadapterconfig(binary_path=STAND_IN))
    runtime = AdapterRuntime(
        config, "test-model", "agent", "http://daemon", "attempt-key", MagicMock()
    )
    argv, _ = ClaudeCodeAdapter(config).prepare_pty(
        runtime,
        tmp_path,
        resume_session_id="native-session",
        prior_session_blob=b'{"type":"user"}\n',
    )
    assert argv[-2:] == ["--resume", "native-session"]
    from pathlib import Path

    assert Path(_session_path(str(tmp_path), "native-session")).read_bytes() == b'{"type":"user"}\n'

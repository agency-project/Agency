"""Argument handling of ``agency [options] claude|codex [CLI arguments]``."""

from __future__ import annotations

import pytest

from agency import cli
from agency.interactive import entry
from agency.utils import agutil


def test_options_before_the_command_are_agencys_and_the_rest_is_the_clis():
    arguments = entry.parse_arguments(
        [
            "--cwd",
            "/work",
            "--port=7000",
            "--policy",
            "p.py",
            "--llmconfig.model=m",
            "--llmconfig.base_url=http://h/v1",
            "claude",
            "--resume",
            "--port",
            "9",
        ]
    )
    assert arguments.command == "claude"
    assert arguments.cwd == "/work"
    assert arguments.port == 7000
    assert arguments.policy == "p.py"
    assert arguments.overrides == ["--llmconfig.model=m", "--llmconfig.base_url=http://h/v1"]
    # Anything after the command is the CLI's, even what looks like Agency's.
    assert arguments.cli_args == ["--resume", "--port", "9"]


def test_a_leading_double_dash_after_the_command_is_dropped():
    assert entry.parse_arguments(["codex", "--", "--sandbox", "read-only"]).cli_args == [
        "--sandbox",
        "read-only",
    ]


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        ([], "expected a command"),
        (["--cwd", "/x"], "expected a command"),
        (["--port", "abc", "claude"], "--port needs an integer"),
        (["--cwd"], "--cwd needs a value"),
        (["--resume", "claude"], "unexpected argument '--resume'"),
        (["bogus"], "unexpected argument 'bogus'"),
    ],
)
def test_malformed_arguments_say_what_is_wrong(argv, message):
    with pytest.raises(entry.UsageError, match=message):
        entry.parse_arguments(argv)


def test_config_is_the_overrides_with_cli_mode_on():
    config = entry.build_config(
        entry.parse_arguments(["--llmconfig.model=m", "--llmconfig.base_url=http://h/v1", "codex"])
    )
    assert (config.llm.model, config.llm.base_url) == ("m", "http://h/v1")
    assert config.agent.harness == "codex"
    assert config.agent.cli_mode is True
    assert config.agent.cli_arguments == []
    assert config.ptrace.time_control is False


def test_the_cli_arguments_reach_the_config_unchanged():
    config = entry.build_config(
        entry.parse_arguments(["--llmconfig.model=m", "codex", "exec", "--flag", "value"])
    )
    assert config.agent.cli_arguments == ["exec", "--flag", "value"]


def test_claude_and_codex_default_to_native_auth_when_model_is_omitted():
    for command, harness in (("claude", "claude_code"), ("codex", "codex")):
        config = entry.build_config(entry.parse_arguments([command]))
        assert config.agent.harness == harness
        assert config.llm.auth_mode == "native"
        assert config.llm.model == ""
        assert config.llm.provider is None


def test_explicit_model_selects_managed_auth_mode():
    config = entry.build_config(entry.parse_arguments(["--llmconfig.model=m", "claude"]))
    assert config.llm.auth_mode == "managed"
    assert config.llm.model == "m"


def test_other_harnesses_still_require_a_model():
    for command in ("grok", "kimi", "opencode"):
        with pytest.raises(entry.UsageError, match="--llmconfig.model"):
            entry.build_config(entry.parse_arguments([command]))


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--llmconfig.auth_mode=native", "--llmconfig.model=m", "claude"], "cannot combine"),
        (
            ["--llmconfig.auth_mode=native", "--llmconfig.provider=anthropic", "claude"],
            "cannot combine",
        ),
        (
            ["--llmconfig.auth_mode=native", "--llmconfig.base_url=http://h/v1", "codex"],
            "cannot combine",
        ),
        (["--llmconfig.auth_mode=native", "grok"], "only supported for claude and codex"),
        (["--llmconfig.auth_mode=managed", "claude"], "--llmconfig.model"),
        (["--llmconfig.provider=anthropic", "claude"], "--llmconfig.model"),
        (["--llmconfig.base_url=http://h/v1", "codex"], "--llmconfig.model"),
        (["--llmconfig.api_key=secret", "claude"], "--llmconfig.model"),
        (["--llmconfig.auth_mode=bogus", "claude"], "unknown --llmconfig.auth_mode"),
    ],
)
def test_ambiguous_or_contradictory_auth_options_are_rejected(argv, message):
    with pytest.raises(entry.UsageError, match=message):
        entry.build_config(entry.parse_arguments(argv))


def test_claude_native_preflight_rejects_bedrock_and_custom_base_url(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("CLAUDE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_USE_BEDROCK", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_USE_VERTEX", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_USE_FOUNDRY", raising=False)
    monkeypatch.delenv("NODE_TLS_REJECT_UNAUTHORIZED", raising=False)

    config = entry.build_config(entry.parse_arguments(["claude"]))
    entry._validate_native_preflight(config, tmp_path)

    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    with pytest.raises(entry.UsageError, match="CLAUDE_CODE_USE_BEDROCK"):
        entry._validate_native_preflight(config, tmp_path)
    monkeypatch.delenv("CLAUDE_CODE_USE_BEDROCK")

    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://proxy.example.com")
    with pytest.raises(entry.UsageError, match="ANTHROPIC_BASE_URL"):
        entry._validate_native_preflight(config, tmp_path)
    monkeypatch.delenv("ANTHROPIC_BASE_URL")

    monkeypatch.setenv("NODE_TLS_REJECT_UNAUTHORIZED", "0")
    with pytest.raises(entry.UsageError, match="TLS certificate verification"):
        entry._validate_native_preflight(config, tmp_path)


def test_codex_native_preflight_validates_routing_without_reading_auth_json(tmp_path, monkeypatch):
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    # Unreadable auth.json proves Agency never opens it.
    auth_json = codex_home / "auth.json"
    auth_json.write_text('{"tokens": {"access_token": "secret"}}')
    auth_json.chmod(0o000)
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    try:
        config = entry.build_config(entry.parse_arguments(["codex"]))
        entry._validate_native_preflight(config, tmp_path)

        oss_config = entry.build_config(entry.parse_arguments(["codex", "--oss"]))
        with pytest.raises(entry.UsageError, match="--oss"):
            entry._validate_native_preflight(oss_config, tmp_path)

        other_provider = entry.build_config(
            entry.parse_arguments(["codex", "-c", 'model_provider="ollama"'])
        )
        with pytest.raises(entry.UsageError, match="model_provider='openai'"):
            entry._validate_native_preflight(other_provider, tmp_path)

        bad_url = entry.build_config(
            entry.parse_arguments(["codex", "-c", 'openai_base_url="http://remote.example/v1"'])
        )
        with pytest.raises(entry.UsageError, match="HTTPS"):
            entry._validate_native_preflight(bad_url, tmp_path)

        loopback_url = entry.build_config(
            entry.parse_arguments(["codex", "-c", 'openai_base_url="http://127.0.0.1:9999/v1"'])
        )
        entry._validate_native_preflight(loopback_url, tmp_path)
    finally:
        auth_json.chmod(0o600)


def test_agent_accepts_native_auth_config_for_supported_harnesses():
    from agency.agent import agent
    from agency.configs.agconfig import agconfig, agentconfig, llmconfig

    ag = agent(
        "native-claude",
        agconfig=agconfig(llmconfig(auth_mode="native"), agentconfig(harness="claude_code")),
    )
    assert ag.agconfig.llm.auth_mode == "native"
    assert ag.harness == "claude_code"

    with pytest.raises(ValueError, match="only supported"):
        agent(
            "native-grok",
            agconfig=agconfig(llmconfig(auth_mode="native"), agentconfig(harness="grok")),
        )

    with pytest.raises(ValueError, match="cannot combine"):
        agent(
            "native-conflict",
            agconfig=agconfig(
                llmconfig(auth_mode="native", model="claude-sonnet-4-6"),
                agentconfig(harness="claude_code"),
            ),
        )


def test_the_command_chooses_the_harness():
    for command, harness in (("claude", "claude_code"), ("codex", "codex")):
        config = entry.build_config(entry.parse_arguments(["--llmconfig.model=m", command]))
        assert config.agent.harness == harness


def test_policy_file_must_export_a_policy(tmp_path):
    good = tmp_path / "good.py"
    good.write_text(
        "from agency.agpolicy import agpolicy\npolicy = agpolicy(default_to_deny=True)\n"
    )
    assert entry._load_policy(str(good)).default_to_deny is True
    bad = tmp_path / "bad.py"
    bad.write_text("policy = 3\n")
    with pytest.raises(entry.UsageError, match="agpolicy instance"):
        entry._load_policy(str(bad))
    with pytest.raises(entry.UsageError, match="cannot load policy"):
        entry._load_policy(str(tmp_path / "missing.py"))


def test_without_a_terminal_it_refuses_and_prints_usage(capsys, monkeypatch):
    monkeypatch.setattr(entry.sys.stdin, "isatty", lambda: False, raising=False)
    assert entry.main(["--llmconfig.model=m", "claude"]) == 2
    error = capsys.readouterr().err
    assert "needs your terminal" in error
    assert "usage: agency" in error


def test_help_prints_usage(capsys):
    assert entry.main(["--help"]) == 0
    assert "usage: agency" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["claude"], True),
        (["--cwd", "/x", "claude", "--resume"], True),
        (["--llmconfig.model=m", "codex"], True),
        (["run", "script.py"], False),
        (["--port", "1", "install-harnesses"], False),
        ([], False),
    ],
)
def test_which_command_lines_are_interactive(argv, expected):
    assert cli._is_interactive_command(argv) is expected


def test_an_interactive_run_keeps_its_files_out_of_the_project(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    interactive = ["/usr/bin/agency", "--llmconfig.model=m", "claude"]
    assert agutil.launched_as_interactive_command(interactive)
    monkeypatch.setattr(agutil.sys, "argv", interactive)
    assert agutil.default_runs_root() == str(tmp_path / ".local/share/agency/runs")
    monkeypatch.setattr(agutil.sys, "argv", ["/usr/bin/agency", "run", "x.py"])
    assert agutil.default_runs_root() == "agency_runs"
    monkeypatch.setattr(agutil.sys, "argv", ["pytest", "claude"])
    assert agutil.default_runs_root() == "agency_runs"


def test_exit_status_of_a_signalled_cli_follows_shell_convention():
    assert entry._exit_status(0) == 0
    assert entry._exit_status(7) == 7
    assert entry._exit_status(-9) == 137

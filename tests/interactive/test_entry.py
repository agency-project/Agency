"""Argument handling of ``agency [options] claude|codex [CLI arguments]``."""

from __future__ import annotations

import os

import pytest

from agency import cli
from agency.interactive import entry
from agency.utils import agutil
from tests.cli_live.cli_table import COMMAND_OF_HARNESS
from tests.product_space import MANAGED_ONLY_CLI_HARNESSES, SUBSCRIPTION_HARNESSES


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
    assert config.tool.timeout_s is None


def test_a_cli_session_serves_the_plugin_control_api_unless_told_not_to():
    base = ["--llmconfig.model=m"]
    assert entry.build_config(entry.parse_arguments([*base, "claude"])).plugin.server_enabled
    switched_off = entry.build_config(
        entry.parse_arguments([*base, "--plugin.server_enabled=false", "claude"])
    )
    assert switched_off.plugin.server_enabled is False


def test_the_cli_arguments_reach_the_config_unchanged():
    config = entry.build_config(
        entry.parse_arguments(["--llmconfig.model=m", "codex", "exec", "--flag", "value"])
    )
    assert config.agent.cli_arguments == ["exec", "--flag", "value"]


@pytest.mark.parametrize("harness", MANAGED_ONLY_CLI_HARNESSES)
def test_a_model_is_required_for_non_native_harnesses(harness):
    command = COMMAND_OF_HARNESS[harness]
    with pytest.raises(entry.UsageError, match="--llmconfig.model"):
        entry.build_config(entry.parse_arguments([command]))


@pytest.mark.parametrize("harness", SUBSCRIPTION_HARNESSES)
def test_subscription_harnesses_default_to_native_provider(monkeypatch, harness):
    command = COMMAND_OF_HARNESS[harness]
    monkeypatch.delenv(entry.API_KEY_ENVIRONMENT_VARIABLE, raising=False)
    config = entry.build_config(entry.parse_arguments([command]))
    assert config.agent.harness == harness
    assert config.llm.provider == "harness_default"
    assert config.llm.model == ""
    assert config.llm.api_key is None


def test_explicit_native_provider_accepts_claude_and_codex(monkeypatch):
    monkeypatch.delenv(entry.API_KEY_ENVIRONMENT_VARIABLE, raising=False)
    config = entry.build_config(
        entry.parse_arguments(["--llmconfig.provider=harness_default", "claude"])
    )
    assert config.llm.provider == "harness_default"


def test_explicit_native_provider_rejects_unsupported_harness():
    with pytest.raises(entry.UsageError, match="only supported for"):
        entry.build_config(entry.parse_arguments(["--llmconfig.provider=harness_default", "grok"]))


def test_explicit_native_provider_rejects_custom_backend_flags():
    with pytest.raises(
        entry.UsageError, match="cannot combine llmconfig.provider='harness_default'"
    ):
        entry.build_config(
            entry.parse_arguments(
                ["--llmconfig.provider=harness_default", "--llmconfig.model=m", "claude"]
            )
        )


def test_custom_backend_flag_preserves_none_provider_and_requires_model(monkeypatch):
    monkeypatch.delenv(entry.API_KEY_ENVIRONMENT_VARIABLE, raising=False)
    config = entry.build_config(
        entry.parse_arguments(["--llmconfig.model=m", "--llmconfig.base_url=http://h/v1", "claude"])
    )
    assert config.llm.provider is None
    with pytest.raises(entry.UsageError, match="--llmconfig.model=NAME"):
        entry.build_config(entry.parse_arguments(["--llmconfig.base_url=http://h/v1", "claude"]))


def test_explicit_provider_is_respected_and_requires_model(monkeypatch):
    monkeypatch.delenv(entry.API_KEY_ENVIRONMENT_VARIABLE, raising=False)
    with pytest.raises(entry.UsageError, match="--llmconfig.model=NAME"):
        entry.build_config(entry.parse_arguments(["--llmconfig.provider=anthropic", "claude"]))


def test_native_preflight_rejects_claude_bedrock_env(capsys, monkeypatch):
    monkeypatch.delenv(entry.API_KEY_ENVIRONMENT_VARIABLE, raising=False)
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    monkeypatch.setattr(entry.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(entry.sys.stdout, "isatty", lambda: True, raising=False)
    assert entry.main(["claude"]) == 2
    assert "CLAUDE_CODE_USE_BEDROCK" in capsys.readouterr().err


@pytest.mark.parametrize(
    "args,reason",
    [(["--oss"], "--oss"), (["exec", "-c", "model_provider=openai"], "model_provider")],
)
def test_native_preflight_rejects_codex_provider_flags(capsys, monkeypatch, tmp_path, args, reason):
    monkeypatch.delenv(entry.API_KEY_ENVIRONMENT_VARIABLE, raising=False)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.setattr(entry.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(entry.sys.stdout, "isatty", lambda: True, raising=False)
    assert entry.main(["codex", *args]) == 2
    assert reason in capsys.readouterr().err


def _api_key_after(monkeypatch, *arguments, environment_value=None):
    monkeypatch.delenv(entry.API_KEY_ENVIRONMENT_VARIABLE, raising=False)
    if environment_value is not None:
        monkeypatch.setenv(entry.API_KEY_ENVIRONMENT_VARIABLE, environment_value)
    config = entry.build_config(
        entry.parse_arguments(["--llmconfig.model=m", *arguments, "claude"])
    )
    return config.llm.api_key


def test_the_api_key_comes_from_the_environment_when_no_option_gives_one(monkeypatch):
    assert _api_key_after(monkeypatch, environment_value="key-from-environment") == (
        "key-from-environment"
    )


def test_an_api_key_option_takes_precedence_over_the_environment(monkeypatch):
    key = _api_key_after(
        monkeypatch, "--llmconfig.api_key=key-from-option", environment_value="key-from-environment"
    )
    assert key == "key-from-option"


@pytest.mark.parametrize("environment_value", [None, ""])
def test_without_a_key_anywhere_the_api_key_stays_unset(monkeypatch, environment_value):
    assert _api_key_after(monkeypatch, environment_value=environment_value) is None


@pytest.mark.parametrize("environment_value", ["key-from-environment", ""])
@pytest.mark.parametrize("arguments", [(), ("--llmconfig.api_key=key-from-option",)])
def test_the_api_key_variable_is_removed_from_the_environment(
    monkeypatch, arguments, environment_value
):
    _api_key_after(monkeypatch, *arguments, environment_value=environment_value)
    assert entry.API_KEY_ENVIRONMENT_VARIABLE not in os.environ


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


def test_the_startup_notice_gives_the_dashboard_link_and_the_session_log(tmp_path):
    arguments = entry.parse_arguments(
        ["--llmconfig.model=m", "--llmconfig.provider=litellm", "claude"]
    )
    config = entry.build_config(arguments)
    config.llm.base_url = "http://router.test/v1"
    log_path = tmp_path / "runs" / "one_run" / "logs" / "interactive-claude-x.log"
    notice = entry.startup_notice(arguments, config, 7861, log_path)
    assert "Claude Code" in notice and "Model:        m" in notice
    assert "litellm at http://router.test/v1" in notice
    assert "http://localhost:7861" in notice
    assert f"Session log:  {log_path}" in notice
    assert f"in {entry.STARTUP_NOTICE_SECONDS} seconds" in notice


def test_the_startup_notice_never_includes_the_api_key(tmp_path):
    arguments = entry.parse_arguments(
        ["--llmconfig.model=m", "--llmconfig.api_key=secret-value", "claude"]
    )
    notice = entry.startup_notice(
        arguments, entry.build_config(arguments), 7860, tmp_path / "a" / "logs" / "x.log"
    )
    assert "secret-value" not in notice


def test_shutdown_lines_go_to_the_terminal_under_one_heading_and_to_the_log(monkeypatch, capsys):
    import io

    terminal = io.StringIO()
    monkeypatch.setattr(entry.sys, "__stdout__", terminal)
    show = entry.shutdown_notice_printer()
    show("CLI", "exited with status 0")
    show("Dashboard", "stopped, port 7860 released")
    assert terminal.getvalue() == (
        "\nAgency shutdown\n"
        f"  {'CLI:':<22}exited with status 0\n"
        f"  {'Dashboard:':<22}stopped, port 7860 released\n"
    )
    assert capsys.readouterr().out == (
        "[shutdown] CLI: exited with status 0\n[shutdown] Dashboard: stopped, port 7860 released\n"
    )


def test_the_dashboard_status_is_checked_against_the_port(tmp_path):
    import socket

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        assert entry.dashboard_shutdown_status(port) == f"still serving on port {port}"
    assert entry.dashboard_shutdown_status(port) == f"stopped, port {port} released"


def test_a_cli_session_samples_resources_once_per_second_unless_a_rate_was_chosen(monkeypatch):
    from agency.observability.profiler.agprof import PROFILE_SAMPLE_HZ_ENV

    monkeypatch.delenv(PROFILE_SAMPLE_HZ_ENV, raising=False)
    entry.default_profile_sample_rate()
    assert os.environ[PROFILE_SAMPLE_HZ_ENV] == "1"

    monkeypatch.setenv(PROFILE_SAMPLE_HZ_ENV, "5")
    entry.default_profile_sample_rate()
    assert os.environ[PROFILE_SAMPLE_HZ_ENV] == "5"


def test_exit_status_of_a_signalled_cli_follows_shell_convention():
    assert entry._exit_status(0) == 0
    assert entry._exit_status(7) == 7
    assert entry._exit_status(-9) == 137


def test_darwin_requires_opt_in_unsupervised_mode(capsys, monkeypatch):
    monkeypatch.setattr(entry.sys, "platform", "darwin")
    monkeypatch.setattr(entry.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(entry.sys.stdout, "isatty", lambda: True, raising=False)
    assert entry.main(["--llmconfig.model=m", "claude"]) == 2
    assert "--ptrace.enabled=false" in capsys.readouterr().err


def test_non_unix_platform_is_rejected(capsys, monkeypatch):
    monkeypatch.setattr(entry.sys, "platform", "win32")
    assert entry.main(["--llmconfig.model=m", "claude"]) == 2
    assert "Linux or macOS only" in capsys.readouterr().err


def test_unsupervised_mode_rejects_syscall_hooks_and_time_control(capsys, monkeypatch, tmp_path):
    monkeypatch.setattr(entry.sys, "platform", "darwin")
    monkeypatch.setattr(entry.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(entry.sys.stdout, "isatty", lambda: True, raising=False)

    policy_file = tmp_path / "policy.py"
    policy_file.write_text(
        "from agency.agpolicy import agpolicy\npolicy = agpolicy(syscall_hooks={'execve': lambda _e: True})\n"
    )
    assert (
        entry.main(
            [
                "--cwd",
                str(tmp_path),
                "--policy",
                str(policy_file),
                "--llmconfig.model=m",
                "--ptrace.enabled=false",
                "claude",
            ]
        )
        == 2
    )
    assert "syscall_hooks" in capsys.readouterr().err

    assert (
        entry.main(
            [
                "--cwd",
                str(tmp_path),
                "--llmconfig.model=m",
                "--ptrace.enabled=false",
                "--ptrace.time_control=true",
                "claude",
            ]
        )
        == 2
    )
    assert "ptrace.time_control" in capsys.readouterr().err


def test_unsupervised_entry_allows_darwin_and_disables_cgroup_profiling(monkeypatch, tmp_path):
    from agency.observability.agwebui import agwebui

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(entry.sys, "platform", "darwin")
    monkeypatch.setattr(entry.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(entry.sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("AGENCY_PROFILE", raising=False)
    # Ensure monkeypatch records AGENCY_RUNS_ROOT even if unset before entry.main() sets it.
    monkeypatch.setenv("AGENCY_RUNS_ROOT", "")
    os.environ.pop("AGENCY_RUNS_ROOT", None)

    binary = tmp_path / "fake-claude"
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)

    seen = {}
    monkeypatch.setattr(entry, "_move_output_to_log", lambda _cmd: tmp_path / "interactive.log")

    def fake_webui_run(_fn, **_kwargs):
        seen["agency_profile"] = os.environ.get("AGENCY_PROFILE")

    monkeypatch.setattr(agwebui, "run", fake_webui_run)
    rc = entry.main(
        [
            "--cwd",
            str(tmp_path),
            "--port",
            "17860",
            "--llmconfig.model=m",
            "--ptrace.enabled=false",
            f"--harnessadapterconfig.binary_path={binary}",
            "claude",
        ]
    )
    assert rc == 0
    assert seen["agency_profile"] == "0"


def test_agprof_and_memory_detection_tolerate_non_linux_and_missing_proc(monkeypatch, tmp_path):
    from agency.observability.profiler import agprof
    from agency.utils import agutil

    monkeypatch.setattr(agprof.sys, "platform", "darwin")
    monkeypatch.setenv("AGENCY_PROFILE", "1")
    monkeypatch.delenv("AGENCY_PROFILE_SCOPE", raising=False)
    with agprof.workload(out_dir=tmp_path / "prof") as prof:
        assert prof is None

    orig_open = open

    def fake_open(path, *args, **kwargs):
        if str(path) == "/proc/meminfo":
            raise FileNotFoundError("no /proc on macOS")
        return orig_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fake_open)
    monkeypatch.setattr(
        agutil.subprocess,
        "run",
        lambda *a, **kw: type("R", (), {"returncode": 0, "stdout": str(8 * 1024 * 1024 * 1024)})(),
    )
    assert agutil.detect_memory_mb() == 8192


def test_native_preflight_rejects_conflicting_anthropic_base_url(capsys, monkeypatch):
    monkeypatch.delenv(entry.API_KEY_ENVIRONMENT_VARIABLE, raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://proxy.example.com")
    monkeypatch.setattr(entry.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(entry.sys.stdout, "isatty", lambda: True, raising=False)
    assert entry.main(["claude"]) == 2
    assert "ANTHROPIC_BASE_URL" in capsys.readouterr().err


def test_native_preflight_rejects_conflicting_codex_openai_base_url(capsys, monkeypatch, tmp_path):
    monkeypatch.delenv(entry.API_KEY_ENVIRONMENT_VARIABLE, raising=False)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example.com/v1")
    monkeypatch.setattr(entry.sys.stdin, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(entry.sys.stdout, "isatty", lambda: True, raising=False)
    assert entry.main(["codex"]) == 2
    assert "OPENAI_BASE_URL" in capsys.readouterr().err


@pytest.mark.parametrize("command", ["claude", "codex"])
@pytest.mark.parametrize(
    "flags,reason",
    [([], "no model"), (["--llmconfig.provider=harness_default"], "--llmconfig.api_key")],
)
def test_agency_api_key_input_keeps_claude_and_codex_on_managed_path(
    monkeypatch, command, flags, reason
):
    monkeypatch.setenv(entry.API_KEY_ENVIRONMENT_VARIABLE, "sk-managed")
    with pytest.raises(entry.UsageError, match=reason):
        entry.build_config(entry.parse_arguments([*flags, command]))
    assert entry.API_KEY_ENVIRONMENT_VARIABLE not in os.environ

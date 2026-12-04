"""`agency claude` / `agency codex` end to end, against stand-in CLIs on a
pseudo-terminal: the real agent, orchestrator, engine, host sandbox, harness
daemon and ptrace launch, with only the CLI binary replaced."""

from __future__ import annotations

import json

import pytest

from .helpers import (
    agency_command,
    agency_environment,
    free_port,
    run_on_terminal,
    write_fake_cli,
)

pytestmark = pytest.mark.timeout(240)

_UNREACHABLE_MODEL_BACKEND = (
    "--llmconfig.model=test-model",
    "--llmconfig.provider=openai",
    "--llmconfig.api_key=unused",
    "--llmconfig.base_url=http://127.0.0.1:9/v1",
)


@pytest.fixture
def session(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    record = tmp_path / "launch.json"

    def run(command, harness, *cli_args, extra=(), answer=b"hello\r", environment=None):
        binary = write_fake_cli(tmp_path / f"fake-{command}", harness)
        argv = agency_command(
            "--cwd",
            str(project),
            "--port",
            str(free_port()),
            *_UNREACHABLE_MODEL_BACKEND,
            f"--harnessadapterconfig.binary_path={binary}",
            *extra,
            command,
            *cli_args,
        )
        env = agency_environment(home, FAKE_OUT=str(record), **(environment or {}))
        shown, status = run_on_terminal(argv, cwd=project, env=env, answer=answer)
        launched = json.loads(record.read_text()) if record.exists() else None
        return shown, status, launched

    run.project = project
    run.home = home
    return run


@pytest.mark.parametrize(("command", "harness"), [("claude", "claude_code"), ("codex", "codex")])
def test_the_cli_owns_the_terminal_and_its_exit_status_is_the_sessions(session, command, harness):
    shown, status, launched = session(command, harness, "--some-flag")

    # Only the CLI's own bytes, plus the terminal echoing the typed line.
    assert shown.replace(b"\r", b"").split(b"\n") == [
        b"FAKE-CLI-READY",
        b"hello",
        b"GOT:hello",
        b"",
    ]
    assert status == 7
    assert launched["tty"] == [True, True]
    assert launched["argv"][-1] == "--some-flag"
    assert launched["env"]["AGPOLICY_NATIVE_APPROVALS"] == "1"


def test_claude_is_pointed_at_the_agency_gateway(session):
    _, _, launched = session("claude", "claude_code")
    env = launched["env"]
    assert env["ANTHROPIC_BASE_URL"].startswith("http://127.0.0.1:")
    assert env["ANTHROPIC_AUTH_TOKEN"] == env["AGPOLICY_TOKEN"]
    assert launched["argv"][launched["argv"].index("--model") + 1] == "test-model"


def test_codex_is_pointed_at_the_agency_gateway(session):
    _, _, launched = session("codex", "codex")
    overrides = [launched["argv"][i + 1] for i, t in enumerate(launched["argv"]) if t == "-c"]
    assert 'model="test-model"' in overrides
    assert any(o.startswith("model_providers.agency-proxy.base_url=") for o in overrides)
    assert launched["env"]["AGENCY_PROXY_API_KEY"] == launched["env"]["AGPOLICY_TOKEN"]


def test_the_api_key_variable_never_reaches_the_cli(session):
    secret = "provider-key-0123456789abcdef"
    _, _, launched = session("claude", "claude_code", environment={"AGENCY_API_KEY_INPUT": secret})
    assert "AGENCY_API_KEY_INPUT" not in launched["env"]
    assert secret not in launched["env"].values()


def test_the_cli_runs_in_the_project_and_agency_leaves_no_files_there(session):
    _, _, launched = session("claude", "claude_code")
    assert launched["cwd"] == str(session.project.resolve())
    assert list(session.project.iterdir()) == []
    runs = session.home / ".local/share/agency/runs"
    assert any(runs.glob("*/logs/interactive-claude-*.log"))


def test_a_session_with_no_model_is_refused_before_anything_starts(session, tmp_path):
    argv = agency_command("--cwd", str(session.project), "claude")
    shown, status = run_on_terminal(
        argv, cwd=session.project, env=agency_environment(session.home), timeout=60
    )
    assert status == 2
    assert b"--llmconfig.model" in shown
    assert list(session.project.iterdir()) == []


def test_ctrl_z_stops_the_whole_job_and_continuing_it_returns_the_terminal_to_the_cli(tmp_path):
    """The shell only sees its own child stop, so the daemon must stop the
    launcher with it, and the CLI must be foreground again after `fg`."""
    import signal

    from .helpers import run_with_keyboard_stop

    project = tmp_path / "project"
    project.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    binary = write_fake_cli(tmp_path / "fake-claude", "claude_code")
    argv = agency_command(
        "--cwd",
        str(project),
        "--port",
        str(free_port()),
        *_UNREACHABLE_MODEL_BACKEND,
        f"--harnessadapterconfig.binary_path={binary}",
        "claude",
    )
    shown, status, stopped_signal = run_with_keyboard_stop(
        argv, cwd=project, env=agency_environment(home)
    )
    assert stopped_signal == signal.SIGSTOP
    assert b"GOT:hello" in shown
    assert status == 7

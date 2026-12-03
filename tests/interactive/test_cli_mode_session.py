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

    def run(command, harness, *cli_args, extra=(), answer=b"hello\r"):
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
        env = agency_environment(home, FAKE_OUT=str(record))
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


def test_the_cli_runs_in_the_project_and_agency_leaves_no_files_there(session):
    _, _, launched = session("claude", "claude_code")
    assert launched["cwd"] == str(session.project.resolve())
    assert list(session.project.iterdir()) == []
    runs = session.home / ".local/share/agency/runs"
    assert any(runs.glob("*/logs/interactive-claude-*.log"))


def test_a_session_with_no_model_is_refused_for_non_native_harnesses(session, tmp_path):
    argv = agency_command("--cwd", str(session.project), "grok")
    shown, status = run_on_terminal(
        argv, cwd=session.project, env=agency_environment(session.home), timeout=60
    )
    assert status == 2
    assert b"--llmconfig.model" in shown
    assert list(session.project.iterdir()) == []


def test_claude_native_login_session_runs_end_to_end_without_model_flag(tmp_path):
    """`agency claude` with no --llmconfig.* starts the daemon's TLS proxy,
    passes HTTPS_PROXY/NODE_EXTRA_CA_CERTS without forcing --model or
    ANTHROPIC_BASE_URL, and removes the ephemeral CA directory on exit."""
    from pathlib import Path

    project = tmp_path / "project"
    project.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    record = tmp_path / "launch.json"
    binary = write_fake_cli(tmp_path / "fake-claude", "claude_code")
    argv = agency_command(
        "--cwd",
        str(project),
        "--port",
        str(free_port()),
        f"--harnessadapterconfig.binary_path={binary}",
        "claude",
        "--resume",
    )
    env = agency_environment(home, FAKE_OUT=str(record))
    shown, status = run_on_terminal(argv, cwd=project, env=env, answer=b"hello\r")
    assert status == 7
    assert b"GOT:hello" in shown
    launched = json.loads(record.read_text())
    assert "--model" not in launched["argv"]
    assert launched["argv"][-1] == "--resume"
    assert "ANTHROPIC_BASE_URL" not in launched["env"]
    assert "ANTHROPIC_AUTH_TOKEN" not in launched["env"]
    assert launched["env"]["HTTPS_PROXY"].startswith("http://agency:")
    trust_path = Path(launched["env"]["NODE_EXTRA_CA_CERTS"])
    # Ephemeral 0700 CA directory must be cleaned up when the session exits.
    assert not trust_path.exists()
    assert not trust_path.parent.exists()


def test_codex_native_login_session_runs_end_to_end_without_model_flag(tmp_path):
    """`agency codex` with no --llmconfig.* configures requires_openai_auth=true,
    supports_websockets=true, and env_http_headers without forcing a model."""
    import tomllib

    project = tmp_path / "project"
    project.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    record = tmp_path / "launch.json"
    binary = write_fake_cli(tmp_path / "fake-codex", "codex")
    argv = agency_command(
        "--cwd",
        str(project),
        "--port",
        str(free_port()),
        f"--harnessadapterconfig.binary_path={binary}",
        "codex",
        "resume",
        "--last",
    )
    env = agency_environment(home, FAKE_OUT=str(record))
    shown, status = run_on_terminal(argv, cwd=project, env=env, answer=b"hello\r")
    assert status == 7
    assert b"GOT:hello" in shown
    launched = json.loads(record.read_text())
    assert launched["argv"][-2:] == ["resume", "--last"]
    overrides = [launched["argv"][i + 1] for i, t in enumerate(launched["argv"]) if t == "-c"]
    parsed = tomllib.loads("\n".join(overrides))
    assert "model" not in parsed
    assert parsed["model_provider"] == "agency_native"
    provider = parsed["model_providers"]["agency_native"]
    assert provider["requires_openai_auth"] is True
    assert provider["supports_websockets"] is True
    assert provider["env_http_headers"] == {"x-agency-token": "AGENCY_PROXY_API_KEY"}
    assert launched["env"]["AGENCY_PROXY_API_KEY"] == launched["env"]["AGPOLICY_TOKEN"]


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

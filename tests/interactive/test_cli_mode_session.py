"""`agency <cli>` end to end for every harness with a CLI mode launch, against
stand-in CLIs on a pseudo-terminal: the real agent, orchestrator, engine, host
sandbox, harness daemon and ptrace launch, with only the CLI binary replaced.

The harnesses come from the product's adapter registry, so one with a CLI mode
launch is covered with no edit here."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tests.cli_live.cli_table import COMMAND_OF_HARNESS
from tests.product_space import (
    CLI_MODE_HARNESSES,
    MANAGED_ONLY_CLI_HARNESSES,
    SUBSCRIPTION_HARNESSES,
)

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

    def run(
        harness,
        *cli_args,
        extra=(),
        answer=b"hello\r",
        environment=None,
        subscription=False,
        terminate=False,
    ):
        binary = write_fake_cli(tmp_path / f"fake-{harness}", harness)
        argv = agency_command(
            "--cwd",
            str(project),
            "--port",
            str(free_port()),
            *(() if subscription else _UNREACHABLE_MODEL_BACKEND),
            f"--harnessadapterconfig.binary_path={binary}",
            *extra,
            COMMAND_OF_HARNESS[harness],
            *cli_args,
        )
        env = agency_environment(home, FAKE_OUT=str(record), **(environment or {}))
        shown, status = run_on_terminal(
            argv,
            cwd=project,
            env=env,
            answer=answer,
            terminate=terminate,
            timeout=30 if terminate else 120,
        )
        launched = json.loads(record.read_text()) if record.exists() else None
        return shown, status, launched

    run.project = project
    run.home = home
    return run


def _what_the_cli_was_given(launched, home) -> str:
    """The arguments, the environment Agency added and the settings files of
    the home the CLI ran from, as text. The hook's own variables are left out:
    they name the gateway for every harness and would hide a CLI that is not
    pointed at it."""
    parts = list(launched["argv"])
    parts += [value for name, value in launched["env"].items() if not name.startswith("AGPOLICY_")]
    for config in (home / ".local/share/agency/cli_homes").glob("*/config.toml"):
        parts.append(config.read_text())
    return "\n".join(parts)


def test_the_cli_owns_the_terminal_and_its_exit_status_is_the_sessions(session, cli_harness):
    shown, status, launched = session(cli_harness, "--some-flag")

    # Agency's startup notice, then only the CLI's own bytes and the terminal
    # echoing the typed line.
    notice, _, after_the_notice = shown.partition(b"FAKE-CLI-READY")
    from_the_cli, _, shutdown = after_the_notice.partition(b"\r\nAgency shutdown")
    assert b"Web UI:       http://localhost:" in notice
    assert b"CLI:" in shutdown and b"exited with status 7" in shutdown
    assert (b"FAKE-CLI-READY" + from_the_cli).replace(b"\r", b"").split(b"\n") == [
        b"FAKE-CLI-READY",
        b"hello",
        b"GOT:hello",
        b"",
    ]
    assert status == 7
    assert launched["tty"] == [True, True]
    assert launched["argv"][-1] == "--some-flag"
    assert launched["env"]["AGPOLICY_NATIVE_APPROVALS"] == "1"


def test_the_cli_is_pointed_at_the_agency_gateway_and_the_model(session, cli_harness):
    _, _, launched = session(cli_harness)
    gateway = launched["env"]["AGPOLICY_BASE_URL"]
    assert gateway.startswith("http://127.0.0.1:")
    given = _what_the_cli_was_given(launched, session.home)
    assert gateway in given, f"{cli_harness}: the CLI is not given the gateway address"
    assert "test-model" in given, f"{cli_harness}: the CLI is not given the model"


def test_claude_is_pointed_at_the_agency_gateway(session):
    _, _, launched = session("claude_code")
    env = launched["env"]
    assert env["ANTHROPIC_BASE_URL"].startswith("http://127.0.0.1:")
    assert env["ANTHROPIC_AUTH_TOKEN"] == env["AGPOLICY_TOKEN"]
    assert launched["argv"][launched["argv"].index("--model") + 1] == "test-model"


def test_codex_is_pointed_at_the_agency_gateway(session):
    _, _, launched = session("codex")
    overrides = [launched["argv"][i + 1] for i, t in enumerate(launched["argv"]) if t == "-c"]
    assert 'model="test-model"' in overrides
    assert any(o.startswith("model_providers.agency-proxy.base_url=") for o in overrides)
    assert launched["env"]["AGENCY_PROXY_API_KEY"] == launched["env"]["AGPOLICY_TOKEN"]


def test_the_api_key_variable_never_reaches_the_cli(session, cli_harness):
    secret = "provider-key-0123456789abcdef"
    _, _, launched = session(cli_harness, environment={"AGENCY_API_KEY_INPUT": secret})
    assert "AGENCY_API_KEY_INPUT" not in launched["env"]
    assert secret not in launched["env"].values()


def test_the_cli_runs_in_the_project_and_agency_leaves_no_files_there(session, cli_harness):
    _, _, launched = session(cli_harness)
    assert launched["cwd"] == str(session.project.resolve())
    assert list(session.project.iterdir()) == []
    runs = session.home / ".local/share/agency/runs"
    command = COMMAND_OF_HARNESS[cli_harness]
    assert any(runs.glob(f"*/logs/interactive-{command}-*.log"))


@pytest.mark.parametrize("cli_harness", MANAGED_ONLY_CLI_HARNESSES)
def test_a_session_with_no_model_is_refused_before_anything_starts(session, cli_harness):
    argv = agency_command("--cwd", str(session.project), COMMAND_OF_HARNESS[cli_harness])
    shown, status = run_on_terminal(
        argv, cwd=session.project, env=agency_environment(session.home), timeout=60
    )
    assert status == 2
    assert shown.startswith(b"agency: no model: pass --llmconfig.model")
    assert list(session.project.iterdir()) == []


@pytest.mark.parametrize(
    "cli_harness,subscription",
    [(h, False) for h in CLI_MODE_HARNESSES] + [(h, True) for h in SUBSCRIPTION_HARNESSES],
)
def test_ctrl_z_stops_the_whole_job_and_continuing_it_returns_the_terminal_to_the_cli(
    tmp_path, cli_harness, subscription
):
    """The shell only sees its own child stop, so the daemon must stop the
    launcher with it, and the CLI must be foreground again after `fg`."""
    import signal

    from .helpers import run_with_keyboard_stop

    project = tmp_path / "project"
    project.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    binary = write_fake_cli(tmp_path / f"fake-{cli_harness}", cli_harness)
    argv = agency_command(
        "--cwd",
        str(project),
        "--port",
        str(free_port()),
        *(() if subscription else _UNREACHABLE_MODEL_BACKEND),
        f"--harnessadapterconfig.binary_path={binary}",
        COMMAND_OF_HARNESS[cli_harness],
    )
    shown, status, stopped_signal = run_with_keyboard_stop(
        argv, cwd=project, env=agency_environment(home)
    )
    assert stopped_signal == signal.SIGSTOP
    assert b"GOT:hello" in shown
    assert status == 7


@pytest.mark.parametrize("harness", SUBSCRIPTION_HARNESSES)
def test_subscription_launch_uses_cli_credentials_and_default_model(session, harness):
    shown, status, launched = session(harness, subscription=True)
    assert status == 7
    assert b"GOT:hello" in shown
    if harness == "claude_code":
        assert "ANTHROPIC_BASE_URL" in launched["env"]
        assert "x-agency-token:" in launched["env"].get("ANTHROPIC_CUSTOM_HEADERS", "")
        assert "ANTHROPIC_AUTH_TOKEN" not in launched["env"]
        assert "--model" not in launched["argv"]
    else:
        assert "AGENCY_PROXY_TOKEN" in launched["env"]
        assert "AGENCY_PROXY_API_KEY" not in launched["env"]
        assert not any(a.startswith("model=") for a in launched["argv"])


@pytest.mark.parametrize("harness", SUBSCRIPTION_HARNESSES)
def test_sigterm_cancels_subscription_session(session, harness):
    shown, status, launched = session(harness, subscription=True, terminate=True)
    assert b"FAKE-CLI-READY" in shown
    assert status == 0  # sigterm_as_exit exits cleanly. A timeout sends SIGKILL.
    for pid in (launched["pid"], launched["parent"]):
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    assert not Path(launched["env"]["AGPOLICY_STATE_DIR"]).exists()

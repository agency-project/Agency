"""However the CLI ends, `agency <cli>` stops everything it started and exits.

The real agent, orchestrator, engine, host sandbox, harness daemon, dashboard and
ptrace launch run against a stand-in CLI on a pseudo-terminal; the stand-in dies
in the way each test names. Afterwards no process of the session may be left, the
dashboard port must be free, the terminal must be back the way it was, and the
session's private files must be gone."""

from __future__ import annotations

import json
import signal
import socket
import sqlite3
import termios
import uuid
from pathlib import Path

import pytest

from tests.cli_live.cli_table import COMMAND_OF_HARNESS
from tests.product_space import CLI_MODE_HARNESSES

from .helpers import (
    DYING_STAND_IN_BODY,
    agency_command,
    agency_environment,
    free_port,
    kill_processes_with_environment_marker,
    live_processes_with_environment_marker,
    run_until_agency_exits,
    write_fake_cli,
)

pytestmark = pytest.mark.timeout(240)

_UNREACHABLE_MODEL_BACKEND = (
    "--llmconfig.model=test-model",
    "--llmconfig.provider=openai",
    "--llmconfig.api_key=unused",
    "--llmconfig.base_url=http://127.0.0.1:9/v1",
)

_ENVIRONMENT_MARKER_VARIABLE = "AGENCY_CLEANUP_TEST_SESSION_MARKER"


def _status_after_signal(name: str) -> int:
    return 128 + int(signal.Signals[name])


# What the stand-in does as it dies, and the exit status `agency` must then have:
# the CLI's own status, or 128 plus the signal number for a signal.
CLI_DEATHS = {
    "exits_with_status_0": ("exit:0", 0),
    "exits_with_status_3": ("exit:3", 3),
    "unhandled_exception": ("unhandled_exception", 1),
    **{
        f"killed_by_{name}": (name, _status_after_signal(name))
        for name in ("SIGKILL", "SIGTERM", "SIGINT", "SIGHUP", "SIGABRT", "SIGSEGV")
    },
}


class _Session:
    def __init__(self, tmp_path: Path) -> None:
        self.project = tmp_path / "project"
        self.project.mkdir()
        self.home = tmp_path / "home"
        self.home.mkdir()
        self.private_temporary_directory = tmp_path / "tmp"
        self.private_temporary_directory.mkdir()
        self.launch_record = tmp_path / "launch.json"
        self.marker = uuid.uuid4().hex
        self.port = free_port()
        self._tmp_path = tmp_path

    def run_until_agency_exits(self, harness: str, death: str, **stand_in_environment):
        binary = write_fake_cli(
            self._tmp_path / f"fake-{harness}", harness, body=DYING_STAND_IN_BODY
        )
        argv = agency_command(
            "--cwd",
            str(self.project),
            "--port",
            str(self.port),
            *_UNREACHABLE_MODEL_BACKEND,
            f"--harnessadapterconfig.binary_path={binary}",
            COMMAND_OF_HARNESS[harness],
        )
        environment = agency_environment(
            self.home,
            FAKE_OUT=str(self.launch_record),
            FAKE_DEATH=death,
            TMPDIR=str(self.private_temporary_directory),
            **{_ENVIRONMENT_MARKER_VARIABLE: self.marker},
            **stand_in_environment,
        )
        return run_until_agency_exits(argv, cwd=self.project, env=environment)

    def leftovers(self) -> "list[str]":
        return live_processes_with_environment_marker(self.marker)

    def dashboard_port_is_listening(self) -> bool:
        with socket.socket() as probe:
            return probe.connect_ex(("127.0.0.1", self.port)) == 0

    def session_files_left_behind(self) -> "list[str]":
        """Everything that belongs to the session alone and has no reason to
        outlive it: private temporary directories, socket files and the
        per-run gateway, scratch and config directories."""
        left = [str(path) for path in self.private_temporary_directory.iterdir()]
        runs = self.home / ".local/share/agency/runs"
        for name in ("gw", "scratch", "config_homes", "sandboxes"):
            left += [str(path) for path in runs.glob(f"*/{name}")]
        left += [str(path) for path in self.home.rglob("*") if path.is_socket()]
        return left

    def profiler_sample_rate(self) -> float:
        """Samples per second the profiler of the session's single run was configured with."""
        (summary_path,) = (self.home / ".local/share/agency/runs").glob("*/profiler/summary.json")
        return json.loads(summary_path.read_text())["sampling"]["configured_hz"]

    def plugin_control_server_events(self) -> int:
        """How many times the session's agent recorded starting its plugin control server."""
        (database,) = (self.home / ".local/share/agency/runs").glob("*/logs/agent_*_data.sqlite3")
        connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
        try:
            return connection.execute(
                "SELECT COUNT(*) FROM events WHERE type = 'plugin_server_started'"
            ).fetchone()[0]
        finally:
            connection.close()

    def gateway_token_files(self) -> "list[str]":
        """Files under the CLI homes Agency owns that still hold this session's
        gateway token."""
        token = json.loads(self.launch_record.read_text())["env"]["AGPOLICY_TOKEN"]
        homes = self.home / ".local/share/agency/cli_homes"
        return [
            str(path)
            for path in homes.rglob("*")
            if path.is_file() and not path.is_symlink() and token in path.read_text(errors="ignore")
        ]


@pytest.fixture
def session(tmp_path):
    started = _Session(tmp_path)
    try:
        yield started
    finally:
        # A failing test must not leave its processes running.
        kill_processes_with_environment_marker(started.marker)


def _cli_ending(death: str) -> str:
    if death.startswith("exit:"):
        return f"exited with status {death.split(':')[1]}"
    if death == "unhandled_exception":
        return "exited with status 1"
    return f"killed by {death}"


def _shutdown_lines(shown: bytes) -> "list[str]":
    """The status lines Agency printed after the CLI ended, one string per line
    with runs of spaces collapsed."""
    _, heading, after = shown.decode(errors="replace").partition("Agency shutdown")
    assert heading, "no shutdown status was printed"
    return [" ".join(line.split()) for line in after.splitlines() if line.strip()]


def _assert_every_component_reported_its_shutdown(
    session: _Session, shown: bytes, death: str, leftover_status: str
) -> None:
    lines = _shutdown_lines(shown)
    profiler_lines = [line for line in lines if line.startswith("Profiler: ")]
    other_lines = [line for line in lines if not line.startswith("Profiler: ")]
    assert other_lines == [
        f"CLI: {_cli_ending(death)}",
        f"Left-over processes: {leftover_status}",
        "Session files: CLI launch files removed",
        "Host services: stopped",
        "Harness daemon: stopped",
        f"Dashboard: stopped, port {session.port} released",
    ]
    assert len(profiler_lines) == 6, profiler_lines
    assert lines.index("Harness daemon: stopped") < lines.index(profiler_lines[0])
    assert lines.index(profiler_lines[-1]) < lines.index(other_lines[-1])


def _assert_everything_was_cleaned_up(session: _Session, attributes) -> None:
    assert session.leftovers() == [], "processes of the session are still running"
    assert not session.dashboard_port_is_listening(), "the dashboard is still serving"
    assert attributes[3] & termios.ECHO and attributes[3] & termios.ICANON, (
        "the terminal was left in the mode the CLI put it in"
    )
    assert session.session_files_left_behind() == []
    assert session.gateway_token_files() == [], "a CLI home still holds the gateway token"
    assert list(session.project.iterdir()) == []


@pytest.mark.parametrize("reason", CLI_DEATHS)
def test_whatever_ends_the_cli_agency_stops_everything_it_started(session, reason):
    death, expected_status = CLI_DEATHS[reason]
    shown, status, attributes = session.run_until_agency_exits(
        CLI_MODE_HARNESSES[0], death, FAKE_RAW_TERMINAL="1"
    )
    assert status == expected_status
    _assert_everything_was_cleaned_up(session, attributes)
    _assert_every_component_reported_its_shutdown(session, shown, death, "none left running")


@pytest.mark.parametrize("harness", CLI_MODE_HARNESSES)
def test_every_harness_is_cleaned_up_after_its_cli_is_killed(session, harness):
    shown, status, attributes = session.run_until_agency_exits(
        harness, "SIGKILL", FAKE_RAW_TERMINAL="1"
    )
    assert status == _status_after_signal("SIGKILL")
    _assert_everything_was_cleaned_up(session, attributes)
    _assert_every_component_reported_its_shutdown(session, shown, "SIGKILL", "none left running")


@pytest.mark.parametrize("where", ["same_process_group", "new_session"])
@pytest.mark.parametrize("reason", ["exits_with_status_0", "killed_by_SIGKILL"])
def test_a_process_the_cli_left_running_is_killed_and_does_not_keep_agency_alive(
    session, reason, where
):
    death, expected_status = CLI_DEATHS[reason]
    shown, status, attributes = session.run_until_agency_exits(
        CLI_MODE_HARNESSES[0],
        death,
        FAKE_RAW_TERMINAL="1",
        FAKE_BACKGROUND_PROCESS="new_session" if where == "new_session" else "same_group",
    )
    assert status == expected_status
    _assert_everything_was_cleaned_up(session, attributes)
    _assert_every_component_reported_its_shutdown(session, shown, death, "1 killed")


def test_a_cli_session_samples_resources_once_per_second_by_default(session, monkeypatch):
    monkeypatch.delenv("AGENCY_PROFILE_SAMPLE_HZ", raising=False)
    session.run_until_agency_exits(CLI_MODE_HARNESSES[0], "exit:0")
    assert session.profiler_sample_rate() == 1.0


def test_the_sample_rate_variable_overrides_the_one_second_default_of_a_cli_session(
    session, monkeypatch
):
    monkeypatch.delenv("AGENCY_PROFILE_SAMPLE_HZ", raising=False)
    session.run_until_agency_exits(CLI_MODE_HARNESSES[0], "exit:0", AGENCY_PROFILE_SAMPLE_HZ="2")
    assert session.profiler_sample_rate() == 2.0


def test_a_cli_session_starts_the_plugin_control_server_and_leaves_no_socket(session):
    session.run_until_agency_exits(CLI_MODE_HARNESSES[0], "exit:0")
    assert session.plugin_control_server_events() == 1
    assert session.session_files_left_behind() == []

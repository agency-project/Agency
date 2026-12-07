"""The host's choice between the harness daemon and the backend's own exec, against a real daemon
route on a real Unix socket and a stand-in backend."""

from __future__ import annotations

import threading
import uuid
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from agency.configs.agconfig import agconfig, sandboxconfig
from agency.engine.harness_daemon_launcher import DaemonHandle
from agency.harness.daemon_exec import ExecService
from agency.harness.servers.harness_interaction_server import HarnessInteractionServer
from agency.sandbox import daemon_exec
from agency.sandbox.daemon_exec import DaemonExecTransport, container_exec_only
from tests.arrival_waits import Arrivals

TOKEN = "t" * 64
ENVIRONMENT = {"PATH": "/usr/local/bin:/usr/bin:/bin"}


class Fallback:
    """What the backend's own exec would run, counting how often it is asked."""

    def __init__(self, output="from the runtime", returncode=0):
        self.calls = 0
        self.output = output
        self.returncode = returncode

    def __call__(self):
        self.calls += 1
        return self.output, self.returncode


class Daemon:
    def __init__(self, tmp_path, token=TOKEN, serve_exec=True):
        self.path = f"/tmp/dxtr_{uuid.uuid4().hex[:10]}.sock"
        self.reports = Arrivals()
        self.command_started = threading.Event()
        self.token = token
        self.service = (
            ExecService(
                TOKEN,
                self.reports.append,
                maximum_output_bytes=1000,
                environment=self._environment,
            )
            if serve_exec
            else None
        )
        self.server = None

    def _environment(self):
        self.command_started.set()
        return ENVIRONMENT

    def start(self):
        self.server = HarnessInteractionServer(
            self.path, lambda _r: None, exec_service=self.service
        )
        self.server.start()
        return self

    def handle(self):
        return DaemonHandle(
            host_uds_path="/unused",
            sandbox_uds_path=self.path,
            container_host_uds_path="/unused",
            container_sandbox_uds_path=self.path,
            engine_name="engine",
            exec_token=self.token,
        )

    def stop(self):
        if self.server is not None:
            self.server.stop()
        Path(self.path).unlink(missing_ok=True)


@pytest.fixture
def daemon(tmp_path):
    started = Daemon(tmp_path).start()
    yield started
    started.stop()


def backend_with(*handles, **sandbox_fields):
    return SimpleNamespace(
        _agconfig=agconfig(sandboxconfig(**sandbox_fields)),
        _agency_harness_daemon_handles={f"engine-{i}": h for i, h in enumerate(handles)},
        exec_recorder=None,
    )


def run(transport, command="echo hi", fallback=None, **keywords):
    fallback = fallback or Fallback()
    keywords.setdefault("fallback_transport", "docker_exec")
    return transport.run(
        command,
        keywords.pop("workdir", "/"),
        keywords.pop("timeout", 10),
        keywords.pop("stdin", None),
        keywords.pop("shell", "bash"),
        fallback=fallback,
        **keywords,
    )


# -- through the daemon -----------------------------------------------------------------------------


def test_a_command_goes_through_the_daemon_when_it_is_up_and_the_runtime_is_not_asked(daemon):
    backend = backend_with(daemon.handle())
    transport = DaemonExecTransport(backend)
    fallback = Fallback()
    assert run(transport, "echo via the daemon", fallback) == ("via the daemon\n", 0)
    assert fallback.calls == 0 and transport.counts == {"harness_daemon": 1}


def test_the_status_stdin_and_workdir_come_through_unchanged(daemon, tmp_path):
    transport = DaemonExecTransport(backend_with(daemon.handle()))
    assert run(transport, "cat; pwd; exit 5", stdin=b"fed\n", workdir=str(tmp_path)) == (
        f"fed\n{tmp_path}\n",
        5,
    )


def test_stdin_with_bytes_that_are_not_text_comes_through(daemon, tmp_path):
    target = tmp_path / "written.bin"
    transport = DaemonExecTransport(backend_with(daemon.handle()))
    data = bytes(range(256)) * 4
    assert run(transport, f"cat > {target}", stdin=data) == ("", 0)
    assert target.read_bytes() == data


def test_the_timeout_message_and_status_are_the_ones_every_transport_gives(daemon):
    transport = DaemonExecTransport(backend_with(daemon.handle()))
    fallback = Fallback()
    assert run(transport, "sleep 30", fallback, timeout=1) == ("Command timed out after 1s", -1)
    assert fallback.calls == 0


def test_the_process_group_of_the_command_is_handed_to_the_caller(daemon):
    groups = []
    transport = DaemonExecTransport(backend_with(daemon.handle()))
    run(transport, "true", on_process_group=groups.append)
    assert len(groups) == 1 and groups[0] > 0


def test_what_the_daemon_runs_can_differ_from_what_the_runtime_would(daemon):
    transport = DaemonExecTransport(backend_with(daemon.handle()))
    fallback = Fallback()
    output, _ = run(
        transport,
        "echo the runtime version",
        fallback,
        daemon_command="echo the daemon version",
        daemon_workdir="/",
    )
    assert output == "the daemon version\n"


def test_the_daemon_reports_the_command_and_the_host_does_not_record_it_again(daemon):
    backend = backend_with(daemon.handle())
    recorded = []
    backend.exec_recorder = recorded.append
    transport = DaemonExecTransport(backend)
    run(transport, "wrapped script", daemon_command="echo shown", record_command="user command")
    assert daemon.reports.wait_for_count(1)
    assert daemon.reports[0]["command"] == "user command"
    assert daemon.reports[0]["transport"] == "harness_daemon"
    assert recorded == []


# -- falling back: the daemon was never reached ---------------------------------------------------


def test_with_no_daemon_yet_the_runtime_runs_the_command_and_the_host_records_it():
    backend = backend_with()
    recorded = []
    backend.exec_recorder = recorded.append
    transport = DaemonExecTransport(backend)
    fallback = Fallback("fell back\n", 3)
    result = run(transport, "echo x", fallback, stdin=b"abc", record_command="user", workdir="/w")
    assert result == ("fell back\n", 3) and fallback.calls == 1
    assert transport.counts == {"docker_exec": 1}
    (record,) = recorded
    assert record["transport"] == "docker_exec" and record["command"] == "user"
    assert record["returncode"] == 3 and record["output"] == "fell back\n"
    assert record["workdir"] == "/w" and record["stdin_bytes"] == 3 and record["shell"] == "bash"
    assert record["duration_s"] >= 0 and len(record["exec_id"]) == 32


def test_a_socket_that_does_not_exist_falls_back(tmp_path):
    handle = Daemon(tmp_path).handle()
    transport = DaemonExecTransport(backend_with(handle))
    fallback = Fallback()
    assert run(transport, "echo x", fallback) == ("from the runtime", 0)
    assert fallback.calls == 1 and transport.counts == {"docker_exec": 1}


def test_a_socket_that_refuses_the_connection_falls_back(tmp_path):
    import socket

    path = f"/tmp/dxtr_{uuid.uuid4().hex[:10]}.sock"
    leftover = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    leftover.bind(path)
    leftover.close()
    try:
        handle = DaemonHandle("/u", path, "/u", path, "engine", exec_token=TOKEN)
        transport = DaemonExecTransport(backend_with(handle))
        fallback = Fallback()
        assert run(transport, "echo x", fallback)[0] == "from the runtime"
        assert fallback.calls == 1
    finally:
        Path(path).unlink(missing_ok=True)


def test_a_daemon_that_answers_it_serves_no_exec_falls_back(tmp_path):
    silent = Daemon(tmp_path, serve_exec=False).start()
    try:
        transport = DaemonExecTransport(backend_with(silent.handle()))
        fallback = Fallback()
        assert run(transport, "echo x", fallback)[0] == "from the runtime"
        assert fallback.calls == 1
    finally:
        silent.stop()


def test_a_daemon_that_refuses_the_token_falls_back_without_running_the_command(daemon, tmp_path):
    marker = tmp_path / "ran"
    wrong = Daemon(tmp_path, token="w" * 64)
    wrong.path = daemon.path
    transport = DaemonExecTransport(backend_with(wrong.handle()))
    fallback = Fallback()
    assert run(transport, f"touch {marker}", fallback)[0] == "from the runtime"
    assert fallback.calls == 1 and not marker.exists()


def test_a_daemon_that_could_not_be_used_is_left_alone_until_the_retry_interval_passes(
    tmp_path,
):
    dead = Daemon(tmp_path)
    handle = dead.handle()
    transport = DaemonExecTransport(backend_with(handle))
    fallback = Fallback()
    run(transport, "echo 1", fallback)
    dead.start()
    try:
        assert run(transport, "echo 2", fallback)[0] == "from the runtime"
        assert fallback.calls == 2 and transport.counts == {"docker_exec": 2}
        transport._unavailable_until[TOKEN] = 0.0
        assert run(transport, "echo 3", fallback)[0] == "3\n"
        assert fallback.calls == 2 and transport.counts["harness_daemon"] == 1
    finally:
        dead.stop()


def test_the_wait_before_trying_a_daemon_again_is_a_few_seconds_and_no_more():
    assert 1 <= daemon_exec.DAEMON_RETRY_INTERVAL_S <= 30


def test_a_new_daemon_with_another_token_is_tried_at_once_after_the_old_one_failed(
    daemon, tmp_path
):
    dead = Daemon(tmp_path, token="d" * 64)
    transport = DaemonExecTransport(backend_with(dead.handle()))
    run(transport, "echo 1")
    backend = transport._backend
    backend._agency_harness_daemon_handles["engine-new"] = daemon.handle()
    assert run(transport, "echo 2")[0] == "2\n"


def test_the_newest_daemon_is_used_when_there_are_several(daemon, tmp_path):
    older = Daemon(tmp_path, token="o" * 64).start()
    try:
        backend = backend_with(older.handle(), daemon.handle())
        transport = DaemonExecTransport(backend)
        run(transport, "echo newest")
        assert daemon.reports.wait_for_count(1) and older.reports == []
    finally:
        older.stop()


def test_turning_exec_off_sends_every_command_to_the_runtime_though_the_daemon_is_up(daemon):
    transport = DaemonExecTransport(backend_with(daemon.handle(), daemon_exec_enabled=False))
    fallback = Fallback()
    assert run(transport, "echo x", fallback)[0] == "from the runtime"
    assert fallback.calls == 1 and daemon.reports == []


def test_a_block_marked_container_only_never_uses_the_daemon(daemon):
    transport = DaemonExecTransport(backend_with(daemon.handle()))
    fallback = Fallback()
    with container_exec_only():
        assert run(transport, "echo x", fallback)[0] == "from the runtime"
        with container_exec_only():
            run(transport, "echo y", fallback)
    assert fallback.calls == 2
    assert run(transport, "echo z", fallback)[0] == "z\n"


def test_container_only_is_per_thread(daemon):
    transport = DaemonExecTransport(backend_with(daemon.handle()))
    results = []

    def other_thread():
        results.append(run(transport, "echo other", Fallback())[0])

    with container_exec_only():
        thread = threading.Thread(target=other_thread)
        thread.start()
        thread.join(10)
    assert results == ["other\n"]


# -- a command the daemon accepted is never run again --------------------------------------------


def lose_the_response(transport, handle):
    """Make the host's client lose the response after the daemon has the command."""
    client = transport._client(handle)
    post = client.post

    def lossy(*arguments, **keywords):
        post(*arguments, **keywords)
        raise httpx.ReadError("the response was lost")

    client.post = lossy


def test_a_lost_response_is_an_error_not_a_second_run_and_the_daemon_still_reports(
    daemon, tmp_path
):
    log = tmp_path / "runs"
    handle = daemon.handle()
    backend = backend_with(handle)
    recorded = []
    backend.exec_recorder = recorded.append
    transport = DaemonExecTransport(backend)
    lose_the_response(transport, handle)
    fallback = Fallback()
    output, returncode = run(
        transport, f"echo run >> {log}; echo visible", fallback, record_command="the command"
    )
    assert returncode == -1 and output.startswith("harness daemon exec lost its response")
    assert fallback.calls == 0
    assert daemon.reports.wait_for_count(1)
    assert log.read_text() == "run\n"
    assert daemon.reports[0]["output"] == "visible\n" and daemon.reports[0]["command"] == (
        "the command"
    )
    assert recorded == [] and transport.counts == {"harness_daemon": 1}


def test_a_daemon_that_dies_while_running_a_command_is_an_error_not_a_second_run(daemon, tmp_path):
    handle = daemon.handle()
    transport = DaemonExecTransport(backend_with(handle))
    fallback = Fallback()
    killer = threading.Thread(
        target=lambda: (daemon.command_started.wait(10), daemon.server.stop())
    )
    killer.start()
    run(transport, "sleep 5", fallback, timeout=20)
    killer.join(10)
    assert fallback.calls == 0


# -- the record of a command the runtime ran ---------------------------------------------------------


def test_a_recorder_that_fails_does_not_change_the_result():
    backend = backend_with()

    def failing(_record):
        raise RuntimeError("the data log is gone")

    backend.exec_recorder = failing
    transport = DaemonExecTransport(backend)
    assert run(transport, "echo x", Fallback("kept", 7)) == ("kept", 7)


def test_the_end_marker_a_wrapper_appends_is_left_out_of_the_record_but_not_of_the_result():
    backend = backend_with()
    recorded = []
    backend.exec_recorder = recorded.append
    transport = DaemonExecTransport(backend)
    wrapped = "own output\n\n__END__:1 2"
    result = run(transport, "echo x", Fallback(wrapped, 0), record_output_end_marker="\n__END__")
    assert result == (wrapped, 0)
    assert recorded[0]["output"] == "own output\n"


def test_the_end_marker_is_sent_to_the_daemon_which_reports_without_it(daemon):
    transport = DaemonExecTransport(backend_with(daemon.handle()))
    output, _ = run(
        transport,
        "echo own; printf '\\n__END__:9'",
        record_output_end_marker="\n__END__",
    )
    assert output == "own\n\n__END__:9"
    assert daemon.reports.wait_for_count(1)
    assert daemon.reports[0]["output"] == "own\n"


def test_a_command_the_daemon_may_not_run_goes_to_the_runtime_and_is_recorded(daemon):
    backend = backend_with(daemon.handle())
    recorded = []
    backend.exec_recorder = recorded.append
    transport = DaemonExecTransport(backend)
    fallback = Fallback("from the runtime\n", 0)
    assert run(transport, "echo x", fallback, daemon_allowed=False)[0] == "from the runtime\n"
    assert fallback.calls == 1 and daemon.reports == []
    assert transport.counts == {"docker_exec": 1}
    assert recorded[0]["command"] == "echo x" and recorded[0]["transport"] == "docker_exec"


def test_a_long_output_is_cut_in_the_record_of_a_fallback_command_and_says_so():
    backend = backend_with(exec_report_output_max_bytes=16)
    recorded = []
    backend.exec_recorder = recorded.append
    transport = DaemonExecTransport(backend)
    run(transport, "echo x", Fallback("y" * 100, 0))
    assert recorded[0]["output_total_bytes"] == 100
    assert recorded[0]["output_truncated_bytes"] == 84
    assert "84 of 100 bytes" in recorded[0]["output"]


def test_the_runtimes_failure_to_run_a_command_is_not_hidden_or_recorded():
    backend = backend_with()
    recorded = []
    backend.exec_recorder = recorded.append

    def broken():
        raise RuntimeError("container gone")

    transport = DaemonExecTransport(backend)
    with pytest.raises(RuntimeError, match="container gone"):
        run(transport, "echo x", broken)
    assert recorded == [] and transport.counts == {}

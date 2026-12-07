"""Signal a real multi-agent workload without a model server or a container."""

import os
import select
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import pytest


pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or not hasattr(os, "pidfd_open"),
    reason="requires Linux process file descriptors",
)
REPOSITORY = Path(__file__).resolve().parents[1]
STARTUP_TIMEOUT_SECONDS = 75
SHUTDOWN_TIMEOUT_SECONDS = 15


class SurvivingProcesses(AssertionError):
    pass


def session_members(session_id):
    members = {}
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = path.read_text(errors="replace").rpartition(")")[2].split()
            if int(fields[3]) == session_id and fields[0] not in {"Z", "X"}:
                members[int(path.parent.name)] = int(fields[19])
        except (OSError, IndexError, ValueError):
            continue
    return members


def open_process_descriptors(session_id, handles, cleanup):
    for pid, start_ticks in session_members(session_id).items():
        if pid in handles:
            continue
        try:
            descriptor = os.pidfd_open(pid)
        except ProcessLookupError:
            continue
        cleanup.callback(os.close, descriptor)
        try:
            fields = (
                Path(f"/proc/{pid}/stat").read_text(errors="replace").rpartition(")")[2].split()
            )
        except FileNotFoundError:
            continue
        if int(fields[19]) == start_ticks and int(fields[3]) == session_id:
            handles[pid] = descriptor


def assert_processes_exit(handles, deadline):
    pending = {descriptor: pid for pid, descriptor in handles.items()}
    poller = select.poll()
    for descriptor in pending:
        poller.register(descriptor, select.POLLIN)
    while pending:
        exited = poller.poll(max(0, int(1000 * (deadline - time.monotonic()))))
        if not exited:
            raise SurvivingProcesses(
                f"still running after shutdown: PIDs {sorted(pending.values())}"
            )
        for descriptor, _ in exited:
            poller.unregister(descriptor)
            pending.pop(descriptor)


@pytest.mark.parametrize(
    ("shutdown_signal", "entire_group", "expected_status"),
    [
        pytest.param(signal.SIGTERM, False, 0, id="sigterm-launcher"),
        pytest.param(signal.SIGKILL, True, -signal.SIGKILL, id="sigkill-process-group"),
        pytest.param(
            signal.SIGKILL,
            False,
            -signal.SIGKILL,
            id="sigkill-launcher",
            marks=pytest.mark.xfail(
                raises=SurvivingProcesses,
                strict=True,
                reason="killing only the launcher bypasses Python cleanup and can orphan children",
            ),
        ),
    ],
)
def test_multi_agent_process_shutdown(tmp_path, shutdown_signal, entire_group, expected_status):
    from tests.interactive.helpers import free_port

    # Keep socket paths short and the child outside every real Agency run directory.
    short_temp_root = "/tmp/opencode" if Path("/tmp/opencode").is_dir() else "/tmp"
    with tempfile.TemporaryDirectory(prefix="agstop-", dir=short_temp_root) as socket_root:
        dashboard_port = free_port()
        env = {key: value for key, value in os.environ.items() if not key.startswith("AGENCY_")}
        env.update(
            HOME=str(tmp_path),
            PYTHONPATH=str(REPOSITORY),
            AGENCY_TMP_ROOT=socket_root,
            AGENCY_RUNS_ROOT=str(tmp_path / "runs"),
            AGENCY_PROFILE="0",
        )
        with ExitStack() as cleanup, (tmp_path / "workload.log").open("wb") as log:
            ready_read, ready_write = os.pipe()
            cleanup.callback(os.close, ready_read)
            try:
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "tests.fixtures.process_shutdown_workload",
                        str(ready_write),
                        str(dashboard_port),
                    ],
                    cwd=tmp_path,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    pass_fds=(ready_write,),
                )
            finally:
                os.close(ready_write)
            handles = {}
            try:
                ready, _, _ = select.select([ready_read], [], [], STARTUP_TIMEOUT_SECONDS)
                assert ready and os.read(ready_read, 1) == b"R", (
                    tmp_path / "workload.log"
                ).read_text()
                open_process_descriptors(process.pid, handles, cleanup)
                child_commands = [
                    Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") for pid in handles
                ]
                assert any(
                    b"agency.observability.agwebui.server" in argv for argv in child_commands
                )
                assert any(b"daemon" in argv for argv in child_commands)
                assert any(b"native_harness.cli" in argv for argv in child_commands)
                with socket.create_connection(("127.0.0.1", dashboard_port), timeout=1):
                    pass

                deadline = time.monotonic() + SHUTDOWN_TIMEOUT_SECONDS
                if entire_group:
                    os.killpg(process.pid, shutdown_signal)
                else:
                    process.send_signal(shutdown_signal)
                assert process.wait(timeout=SHUTDOWN_TIMEOUT_SECONDS) == expected_status
                open_process_descriptors(process.pid, handles, cleanup)
                assert_processes_exit(handles, deadline)
                assert not session_members(process.pid)
                with socket.socket() as probe:
                    probe.settimeout(1)
                    assert probe.connect_ex(("127.0.0.1", dashboard_port)) != 0
                if shutdown_signal == signal.SIGTERM:
                    drain_ready, _, _ = select.select([ready_read], [], [], 0)
                    assert drain_ready and os.read(ready_read, 1) == b"D", (
                        "the scheduler did not finish draining"
                    )
                    assert not list(Path(socket_root).iterdir())
            finally:
                open_process_descriptors(process.pid, handles, cleanup)
                for descriptor in handles.values():
                    try:
                        signal.pidfd_send_signal(descriptor, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                process.wait(timeout=5)

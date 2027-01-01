import os
import signal
import sys
import time

import pytest

from agency.harness.posix_process import PosixProcess
from agency.harness.process_info import process_info


def test_posix_controls_observed_children_and_keeps_root_status(tmp_path):
    marker = tmp_path / "child.pid"
    handle = PosixProcess.launch(
        [
            sys.executable,
            "-c",
            "import os, pathlib, sys, time\n"
            "if os.fork() == 0:\n"
            "    pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))\n"
            "    time.sleep(30)\n"
            "time.sleep(30)\n",
            str(marker),
        ],
        os.environ,
    )
    try:
        deadline = time.monotonic() + 5
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert int(marker.read_text()) in handle.pids()
        handle.pause()
        assert handle.wait_paused(5)
        snapshot = handle._control_snapshot()
        assert snapshot["coverage"] == "observed_processes"
        assert snapshot["parked_count"] == 2
        handle.terminate()
        assert handle.wait_for_root_exit(5) == -signal.SIGTERM
        assert handle.wait(5)[2] == -signal.SIGTERM
    finally:
        handle.close()
        handle.close()


def test_posix_reports_exec_failure_and_captures_managed_output():
    with pytest.raises(OSError, match="Could not launch"):
        PosixProcess.launch(["/no/such/agency-executable"], os.environ)
    handle = PosixProcess.launch(
        [sys.executable, "-c", "import sys; print(input().upper()); sys.exit(4)"],
        os.environ,
        stdin_data=b"hello\n",
    )
    try:
        assert handle.wait_for_root_exit(5) == 4
        assert handle.wait(5) == ("HELLO\n", "", 4)
    finally:
        handle.close()


@pytest.mark.skipif(sys.platform != "darwin", reason="libproc hides set-user-ID programs on macOS")
def test_posix_pause_is_confirmed_when_the_harness_runs_set_user_id_programs():
    handle = PosixProcess.launch(
        ["/bin/sh", "-c", "/bin/ps >/dev/null; /usr/bin/top -l 0 -s 1 >/dev/null & wait"],
        os.environ,
    )
    try:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            names = {info.name for pid in handle.pids() if (info := process_info(pid))}
            if "top" in names:
                break
            time.sleep(0.01)
        assert "top" in names
        handle.pause()
        assert handle.wait_paused(5)
        assert handle._control_snapshot()["parked_count"] == 2
        handle.resume()
        assert handle._control_snapshot()["local_state"] != "unknown"
    finally:
        handle.close()


def test_posix_pause_is_not_confirmed_for_a_process_it_may_not_signal(monkeypatch):
    """A command run by sudo is visible but cannot be stopped by the daemon's user."""
    handle = PosixProcess.launch([sys.executable, "-c", "import time; time.sleep(30)"], os.environ)
    try:
        with monkeypatch.context() as patch:

            def refuse(_pid, _signal):
                raise PermissionError

            patch.setattr(os, "kill", refuse)
            handle.pause()
            assert not handle.wait_paused(0.2)
            assert handle._failure is None
    finally:
        handle.close()

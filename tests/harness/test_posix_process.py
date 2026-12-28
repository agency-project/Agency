import os
import signal
import sys
import time

import pytest

from agency.harness.posix_process import PosixProcess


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

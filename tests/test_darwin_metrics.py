import os
import subprocess
import sys
import time

import pytest

from agency import agprof
from agency.harness.process_info import process_info


pytestmark = pytest.mark.skipif(
    sys.platform != "darwin", reason="requires the native macOS resource counters"
)


def test_native_mac_profile_records_spans_and_process_resources(tmp_path):
    with agprof.session(out_dir=tmp_path, sample_hz=40, sample_gpu=False):
        with agprof.span("darwin-work"):
            data = bytearray(8 * 2**20)
            time.sleep(0.12)
            assert data
    coverage = agprof.summary_metrics()["coverage"]["resources"]
    assert coverage["source"] == "libproc"
    assert "thread_runqueue" in coverage["unavailable"]
    assert (tmp_path / "agprof.trace.json").is_file()
    assert process_info(os.getpid()).started > 0
    assert any(name.endswith(":rss_mb") and value > 0 for _, name, value in agprof._samples)


def test_native_mac_cpu_time_matches_the_process_clock():
    from agency.observability.profiler.darwin_metrics import _usage

    counted, clock = _usage(os.getpid())[0], time.process_time()
    while time.process_time() - clock < 0.5:
        pass
    elapsed = time.process_time() - clock
    assert (_usage(os.getpid())[0] - counted) / 1e6 == pytest.approx(elapsed, rel=0.1)


def test_native_mac_profile_reports_cpu_and_disk_for_each_agent(tmp_path):
    worker = subprocess.Popen([sys.executable, "-c", "while True: pass"])
    try:
        with agprof.session(out_dir=tmp_path, sample_hz=20, sample_gpu=False):
            agprof.host_workload_started("agent-a", worker.pid)
            time.sleep(1)
    finally:
        agprof.host_workload_stopped("agent-a")
        worker.kill()
        worker.wait()
    (row,) = agprof.summary_metrics()["sandbox_metrics"]
    assert row["label"] == "agent-a"
    # Far above the 1/42 that unconverted ticks give, with room for a busy machine.
    assert row["cpu_average_percent"] > 20
    assert row["memory_average_mb"] > 0
    assert row["io_read_mb"] is not None and row["io_write_mb"] is not None

import os
import sys
import time

import pytest

from agency import agprof
from agency.harness.process_info import process_info


@pytest.mark.skipif(sys.platform != "darwin", reason="requires the native macOS resource counters")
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

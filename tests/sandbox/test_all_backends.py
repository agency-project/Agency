"""Tier 3: the sandbox-wide ``agSandbox`` contract, run on every backend
(exec, exec_detached, file I/O, workspace, output_dir).

Split from the original single file for CI wall time (the mounts/isolation/
lifecycle half is test_all_backends_lifecycle.py); the shared harness
(_Box, fixtures, helpers) lives in test_all_backends_common.py. Each test
is parametrized over ``sandbox_kind`` (chroot in both filesystem layouts --
the host-probe default overlay and the forced ``chroot-copy`` full copy --
plus docker and podman) and only
uses the public ``agSandbox`` facade, so the same assertion holds for all
backends. A backend that is not usable on the host fails. Where a
backend genuinely cannot honour part of the contract the test calls
``box.requires("<capability>")`` so a backend without it asserts its absence
instead of the test being dropped.
"""

from tests.sandbox.test_all_backends_common import (  # noqa: F401
    _HEARTBEAT_LOOP,
    ABSENCE_PROBES,
    _Box,
    backend_view,
    box,
    fake_gpu_nodes,
    gpu_node_views,
    heartbeat_advances,
    ok,
    read_heartbeat,
    sb,
    sha256,
    wait_until,
)

import contextlib  # noqa: F401
import functools  # noqa: F401
import hashlib  # noqa: F401
import os  # noqa: F401
import pickle  # noqa: F401
import socket  # noqa: F401
import subprocess  # noqa: F401
import sys  # noqa: F401
import threading  # noqa: F401
import time  # noqa: F401
import uuid  # noqa: F401
from concurrent.futures import ThreadPoolExecutor  # noqa: F401
from pathlib import Path  # noqa: F401
from unittest.mock import MagicMock  # noqa: F401

import pytest  # noqa: F401
from tests.product_space import SANDBOXES  # noqa: F401

from agency.orchestrator.agresources import (  # noqa: F401
    MIN_CPUS,
    MIN_MEMORY_MB,
    agResourcePool,
)
from tests.sandbox.conftest import (  # noqa: F401
    BACKEND_CAPABILITIES,
    CapabilityAbsent,
    CAPABILITY_DESCRIPTIONS,
    CONTAINER_BACKENDS,
    backend_class,  # noqa: F401
    checkpoint_exists,  # noqa: F401
    make_backend,  # noqa: F401
    make_sandbox,  # noqa: F401
    requires,  # noqa: F401
)


# ---------------------------------------------------------------------------
# The capability table itself
# ---------------------------------------------------------------------------


class TestCapabilityTable:
    def test_every_backend_has_a_well_formed_entry(self):
        assert set(BACKEND_CAPABILITIES) == set(SANDBOXES)
        for kind, capabilities in BACKEND_CAPABILITIES.items():
            assert capabilities <= set(CAPABILITY_DESCRIPTIONS), kind

    def test_container_backends_are_one_family(self):
        families = {BACKEND_CAPABILITIES[kind] for kind in CONTAINER_BACKENDS}
        assert len(families) == 1

    def test_requires_names_backend_and_capability_when_absent(self):
        with pytest.raises(CapabilityAbsent, match=r"chroot.*network_namespace"):
            requires("chroot", "network_namespace")
        requires("docker", "network_namespace")  # present: must not raise

    def test_every_capability_has_an_absence_probe(self):
        assert set(ABSENCE_PROBES) == set(CAPABILITY_DESCRIPTIONS)

    def test_unknown_capability_is_an_error_not_a_silent_pass(self):
        with pytest.raises(KeyError):
            requires("chroot", "no_such_capability")


# ---------------------------------------------------------------------------
# exec
# ---------------------------------------------------------------------------


class TestExec:
    def test_simple_command(self, sb):
        out, rc = sb.exec("echo hello")
        assert rc == 0
        assert out.strip() == "hello"

    def test_nonzero_exit_code(self, sb):
        _, rc = sb.exec("exit 42")
        assert rc == 42

    def test_stderr_is_captured_in_the_output(self, sb):
        out, rc = sb.exec("echo err >&2; exit 3")
        assert "err" in out
        assert rc == 3

    def test_stdout_and_stderr_both_reach_the_output(self, sb):
        out, _ = sb.exec("echo to-out; echo to-err >&2")
        assert "to-out" in out and "to-err" in out

    def test_default_workdir_is_workspace(self, sb):
        assert ok(sb, "pwd") == "/workspace"

    def test_workdir_argument(self, sb):
        ok(sb, "mkdir -p /tmp/mydir")
        assert ok(sb, "pwd", workdir="/tmp/mydir") == "/tmp/mydir"

    def test_timeout_returns_minus_one_and_the_sandbox_stays_usable(self, sb):
        ok(sb, "true")  # the sandbox's first command also starts the sandbox
        duration = f"60.{uuid.uuid4().int % 10**8}"
        started = time.monotonic()
        out, rc = sb.exec(f"sleep {duration} & sleep {duration}", timeout=2)
        elapsed = time.monotonic() - started
        assert rc == -1
        assert "timed out" in out.lower()
        assert elapsed < 2.5, f"the call returned after {elapsed:.1f} s"
        left = ok(
            sb,
            "for f in /proc/[0-9]*/cmdline; do tr '\\0' ' ' < $f; echo; done 2>/dev/null"
            f" | grep '^sleep {duration}' || true",
        )
        assert left == "", f"processes of the timed-out command are still running: {left}"
        assert ok(sb, "echo still-alive") == "still-alive"

    def test_each_exec_is_a_fresh_shell(self, sb):
        ok(sb, "export AGENCY_TEST_VAR=1; cd /tmp")
        assert ok(sb, "echo [$AGENCY_TEST_VAR]; pwd") == "[]\n/workspace"

    def test_gpus_are_hidden_when_none_is_reserved(self, box, fake_gpu_nodes):
        sandbox = box.sandbox(agconfig=box.config(gpu=True))
        assert gpu_node_views(sandbox) == {0: "hidden", 1: "hidden"}

    def test_quotes_dollars_and_backslashes_survive(self, sb):
        out = ok(sb, "echo 'it'\"'\"'s \"quoted\" $NOT_EXPANDED \\\\ done'")
        assert out == 'it\'s "quoted" $NOT_EXPANDED \\\\ done'

    def test_unicode_output(self, sb):
        assert ok(sb, "echo 'héllo ✓ 日本語'") == "héllo ✓ 日本語"

    def test_multiline_script_and_heredoc(self, sb):
        script = "a=2\nb=3\necho $((a*b))\ncat <<'EOF'\n$literal 'text' \"here\"\nEOF"
        assert ok(sb, script) == "6\n$literal 'text' \"here\""

    def test_pipes_redirects_and_subshells(self, sb):
        out = ok(
            sb, "printf 'b\\na\\nc\\n' | sort > /workspace/sorted.txt; cat /workspace/sorted.txt"
        )
        assert out == "a\nb\nc"
        assert ok(sb, "echo $(echo nested)") == "nested"

    def test_large_output_is_returned_whole(self, sb):
        out = ok(sb, "head -c 300000 /dev/zero | tr '\\0' x")
        assert out == "x" * 300000

    def test_python_is_usable(self, sb):
        assert ok(sb, "python3 -c 'print(1+1)'") == "2"

    def test_dev_null_and_urandom_are_usable(self, sb):
        assert ok(sb, "echo hi > /dev/null && echo OK") == "OK"
        assert ok(sb, "head -c 8 /dev/urandom | wc -c") == "8"

    def test_a_failing_command_does_not_break_later_ones(self, sb):
        _, rc = sb.exec("definitely-not-a-command-xyz")
        assert rc != 0
        assert ok(sb, "echo recovered") == "recovered"

    def test_interactive_harnesses_can_allocate_a_pty(self, sb):
        out = ok(
            sb,
            "python3 -c 'import os; master, slave = os.openpty(); "
            'assert os.isatty(slave); os.close(master); os.close(slave); print("ok")\'',
        )
        assert out == "ok"

    def test_python_semaphores_can_be_created(self, sb):
        out = ok(
            sb,
            "python3 -c 'import multiprocessing; "
            "semaphore = multiprocessing.BoundedSemaphore(1); "
            'assert semaphore.acquire(False); semaphore.release(); print("ok")\'',
        )
        assert out == "ok"

    def test_only_the_node_of_a_leased_gpu_is_visible(self, box, fake_gpu_nodes):
        sandbox = box.sandbox(agconfig=box.config(gpu=True))
        sandbox._real_gpu_ids = [1]
        assert gpu_node_views(sandbox) == {0: "hidden", 1: "usable"}
        sandbox._real_gpu_ids = []

    def test_the_nodes_of_several_leased_gpus_are_visible(self, box, fake_gpu_nodes):
        sandbox = box.sandbox(agconfig=box.config(gpu=True))
        sandbox._real_gpu_ids = [0, 1]
        assert gpu_node_views(sandbox) == {0: "usable", 1: "usable"}
        sandbox._real_gpu_ids = []

    def test_no_visible_devices_variable_is_set(self, sb):
        assert ok(sb, "echo [$CUDA_VISIBLE_DEVICES][$HIP_VISIBLE_DEVICES]") == "[][]"


# ---------------------------------------------------------------------------
# exec_detached
# ---------------------------------------------------------------------------


class TestExecDetached:
    def test_returns_immediately(self, sb):
        # Warm up: the cold start happens lazily on the first call of any
        # kind and would otherwise be conflated with exec_detached()'s own latency.
        ok(sb, "true")
        started = time.monotonic()
        sb.exec_detached("sleep 8 && touch /workspace/detached_marker.txt")
        elapsed = time.monotonic() - started
        assert elapsed < 4, f"exec_detached() blocked for {elapsed:.2f}s"
        # The command is still sleeping, which proves the call did not wait for it.
        _, rc = sb.exec("test -f /workspace/detached_marker.txt")
        assert rc != 0

    def test_process_runs_to_completion(self, sb):
        sb.exec_detached("sleep 1 && touch /workspace/detached_marker2.txt")
        assert wait_until(
            lambda: sb.exec("test -f /workspace/detached_marker2.txt")[1] == 0, timeout=20
        ), "detached process never created its marker file"

    def test_long_lived_process_outlives_the_call(self, sb):
        sb.exec_detached(_HEARTBEAT_LOOP.format(name="detached_hb"))
        assert heartbeat_advances(sb, "detached_hb")

    def test_workdir(self, sb):
        sb.exec_detached("pwd > /tmp/detached_workdir.txt", workdir="/tmp")
        content = wait_until(
            lambda: sb.exec("cat /tmp/detached_workdir.txt")[0].strip(), timeout=20
        )
        assert content == "/tmp"

    def test_a_failing_detached_command_does_not_raise(self, sb):
        assert sb.exec_detached("exit 3") is None
        assert ok(sb, "echo fine") == "fine"


# ---------------------------------------------------------------------------
# file I/O
# ---------------------------------------------------------------------------


class TestFileIO:
    def test_write_and_read_round_trip(self, sb):
        sb.write_file("/workspace/hello.txt", "hello world\n")
        assert sb.read_file("/workspace/hello.txt") == "hello world\n"

    def test_write_replaces_existing_content(self, sb):
        sb.write_file("/workspace/f.txt", "a long first version\n")
        sb.write_file("/workspace/f.txt", "short\n")
        assert sb.read_file("/workspace/f.txt") == "short\n"

    def test_empty_file(self, sb):
        sb.write_file("/workspace/empty.txt", "")
        assert sb.read_file("/workspace/empty.txt") == ""

    def test_content_without_trailing_newline_is_preserved(self, sb):
        sb.write_file("/workspace/nonl.txt", "no newline")
        assert sb.read_file("/workspace/nonl.txt") == "no newline"

    def test_write_creates_parent_directories(self, sb):
        sb.write_file("/workspace/a/b/c.txt", "deep\n")
        assert sb.read_file("/workspace/a/b/c.txt") == "deep\n"

    def test_write_special_characters(self, sb):
        payload = "line1\nline2\ttab\n$VAR 'quotes' \"double\" `tick` \\back\n"
        sb.write_file("/workspace/special.txt", payload)
        assert sb.read_file("/workspace/special.txt") == payload

    def test_unicode_content(self, sb):
        payload = "héllo ✓ 日本語 🚀\n"
        sb.write_file("/workspace/unicode.txt", payload)
        assert sb.read_file("/workspace/unicode.txt") == payload

    def test_path_with_spaces(self, sb):
        sb.write_file("/workspace/dir with space/file name.txt", "spaced\n")
        assert sb.read_file("/workspace/dir with space/file name.txt") == "spaced\n"
        sb.write_file_bytes("/workspace/other dir/b.bin", b"\x00\x01")
        assert sb.read_file_bytes("/workspace/other dir/b.bin") == b"\x00\x01"

    def test_bytes_round_trip_covers_every_byte_value(self, sb):
        data = bytes(range(256)) * 4
        sb.write_file_bytes("/workspace/bin.dat", data)
        assert sb.read_file_bytes("/workspace/bin.dat") == data

    def test_large_bytes_round_trip(self, sb):
        data = os.urandom(1024 * 1024)
        sb.write_file_bytes("/workspace/big.dat", data)
        assert sb.read_file_bytes("/workspace/big.dat") == data

    def test_write_file_bytes_creates_parent_directories(self, sb):
        sb.write_file_bytes("/workspace/x/y/z.bin", b"\xff\xfe")
        assert sb.read_file_bytes("/workspace/x/y/z.bin") == b"\xff\xfe"

    def test_read_missing_file_raises_file_not_found(self, sb):
        with pytest.raises(FileNotFoundError):
            sb.read_file("/workspace/does_not_exist.txt")
        with pytest.raises(FileNotFoundError):
            sb.read_file_bytes("/workspace/does_not_exist.bin")

    def test_read_directory_raises_is_a_directory_error(self, sb):
        with pytest.raises(IsADirectoryError):
            sb.read_file("/workspace")
        with pytest.raises(IsADirectoryError):
            sb.read_file_bytes("/workspace")

    def test_read_binary_file_as_text_raises_unicode_decode_error(self, sb):
        sb.write_file_bytes("/workspace/binary.bin", bytes([0x89, 0x50, 0x4E, 0x47]))
        with pytest.raises(UnicodeDecodeError):
            sb.read_file("/workspace/binary.bin")
        assert sb.read_file_bytes("/workspace/binary.bin") == bytes([0x89, 0x50, 0x4E, 0x47])

    def test_file_written_by_the_api_is_visible_to_exec(self, sb):
        sb.write_file("/workspace/from_api.txt", "api\n")
        assert ok(sb, "cat /workspace/from_api.txt") == "api"

    def test_file_written_by_exec_is_visible_to_the_api(self, sb):
        ok(sb, "printf 'from-exec' > /workspace/from_exec.txt")
        assert sb.read_file("/workspace/from_exec.txt") == "from-exec"

    def test_remove_files_deletes_files_and_ignores_missing_ones(self, sb):
        sb.write_file("/workspace/gone.txt", "x")
        sb.remove_files(["/workspace/gone.txt", "/workspace/never_existed.txt"])
        with pytest.raises(FileNotFoundError):
            sb.read_file("/workspace/gone.txt")


# ---------------------------------------------------------------------------
# workspace persistence
# ---------------------------------------------------------------------------


class TestWorkspace:
    def test_state_persists_across_exec_calls(self, sb):
        ok(sb, "mkdir -p /workspace/proj && echo one > /workspace/proj/a.txt")
        ok(sb, "echo two >> /workspace/proj/a.txt")
        assert ok(sb, "cat /workspace/proj/a.txt") == "one\ntwo"

    def test_tmp_is_writable_and_persists_across_exec_calls(self, sb):
        ok(sb, "echo scratch > /tmp/agency_scratch.txt")
        assert ok(sb, "cat /tmp/agency_scratch.txt") == "scratch"

    def test_stop_keeps_the_workspace_and_exec_resumes(self, sb):
        sb.write_file("/workspace/persistent.txt", "saved\n")
        sb.stop()
        assert sb._checkpoint_image is None, "stop() must not create a checkpoint"
        assert ok(sb, "cat /workspace/persistent.txt") == "saved"
        assert sb.read_file("/workspace/persistent.txt") == "saved\n"

    def test_repeated_stop_and_resume(self, sb):
        for i in range(3):
            sb.write_file(f"/workspace/round{i}.txt", f"{i}\n")
            sb.stop()
        for i in range(3):
            assert sb.read_file(f"/workspace/round{i}.txt") == f"{i}\n"

    def test_stop_before_anything_started_is_harmless(self, sb):
        sb.stop()
        assert ok(sb, "echo ok") == "ok"


# ---------------------------------------------------------------------------
# output_dir sharing
# ---------------------------------------------------------------------------


class TestOutputDir:
    def test_agent_can_write_and_read_its_output_dir(self, box, tmp_path):
        out_dir = tmp_path / "agent_output" / "test-agent"
        sb = box.sandbox(agconfig=box.config(("agent_output", out_dir, "/agent_output", "rw")))
        _, rc = sb.exec("echo hello > /agent_output/result.txt")
        assert rc == 0
        assert (out_dir / "result.txt").read_text().strip() == "hello"
        assert ok(sb, "cat /agent_output/result.txt") == "hello"

    def test_per_agent_output_dirs_are_isolated(self, box, tmp_path):
        out1 = tmp_path / "agent_output" / "brave-fox"
        out2 = tmp_path / "agent_output" / "swift-hawk"
        sb1 = box.sandbox(agconfig=box.config(("agent_output", out1, "/agent_output", "rw")))
        sb2 = box.sandbox(agconfig=box.config(("agent_output", out2, "/agent_output", "rw")))
        ok(sb1, "echo from_agent1 > /agent_output/out.txt")
        assert ok(sb1, "cat /agent_output/out.txt") == "from_agent1"
        assert (out1 / "out.txt").read_text().strip() == "from_agent1"
        _, rc = sb2.exec("test -e /agent_output/out.txt")
        assert rc != 0
        assert not (out2 / "out.txt").exists()

    def test_agents_mounting_the_same_output_dir_share_files(self, box, tmp_path):
        shared = tmp_path / "agent_output" / "shared"
        mount = ("agent_output", shared, "/agent_output", "rw")
        sb1 = box.sandbox(agconfig=box.config(mount))
        sb2 = box.sandbox(agconfig=box.config(mount))
        ok(sb1, "echo from-1 > /agent_output/a.txt")
        assert ok(sb2, "cat /agent_output/a.txt") == "from-1"
        ok(sb2, "echo from-2 > /agent_output/b.txt")
        assert ok(sb1, "cat /agent_output/b.txt") == "from-2"
        assert (shared / "a.txt").read_text().strip() == "from-1"
        assert (shared / "b.txt").read_text().strip() == "from-2"

    def test_output_survives_destroy_of_the_writing_sandbox(self, box, tmp_path):
        out_dir = tmp_path / "agent_output" / "durable"
        sb = box.sandbox(agconfig=box.config(("agent_output", out_dir, "/agent_output", "rw")))
        ok(sb, "echo durable > /agent_output/keep.txt")
        sb.destroy()
        assert (out_dir / "keep.txt").read_text().strip() == "durable"

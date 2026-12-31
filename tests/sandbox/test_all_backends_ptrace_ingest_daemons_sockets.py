"""Tier 3: the sandbox-wide ``agSandbox`` contract, run on every backend
(ptrace pid ingest, daemons, unix sockets).

Split from the original single file for CI wall time, then split again so
this half, test_all_backends_checkpoints.py and
test_all_backends_resources.py run on separate CI runners; the shared harness
(_Box, fixtures, helpers) lives in test_all_backends_common.py. Each test
is parametrized over ``sandbox_kind`` (chroot in both filesystem layouts --
the host-probe default overlay and the forced ``chroot-copy`` full copy --
plus docker and podman) and only
uses the public ``agSandbox`` facade, so the same assertion holds for all
backends. A backend that is not usable on the host skips itself. Where a
backend genuinely cannot honour part of the contract the test calls
``box.requires("<capability>")`` so a backend without it asserts its absence
instead of the test being dropped.
"""

from tests.sandbox.test_all_backends_common import (  # noqa: F401
    _HEARTBEAT_LOOP,
    _Box,
    backend_view,
    average_cpus_used as average_cpus_used_by,
    box,
    effective_limits,
    heartbeat_advances,
    ok,
    read_heartbeat,
    require_enforced,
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

from agency.orchestrator.agresources import (  # noqa: F401
    MIN_CPUS,
    MIN_MEMORY_MB,
    agResourcePool,
)
from tests.sandbox.conftest import (  # noqa: F401
    BACKEND_CAPABILITIES,
    CAPABILITY_DESCRIPTIONS,
    CONTAINER_BACKENDS,
    backend_class,  # noqa: F401
    checkpoint_exists,  # noqa: F401
    make_backend,  # noqa: F401
    make_sandbox,  # noqa: F401
    requires,  # noqa: F401
)

# ---------------------------------------------------------------------------
# ptrace pid ingest (the alternate pid-population path for harness agents)
# ---------------------------------------------------------------------------


class TestIngestPtracePids:
    """``ingest_ptrace_pids()`` pids are trusted regardless of what the
    sandbox's own /proc scan shows, since a harness's ptrace events are
    authoritative and generally describe a different PID namespace."""

    def test_ingested_pid_appears_live(self, box, sb):
        box.requires("ptrace_ingest")
        sb._backend.ingest_ptrace_pids(spawned={999001})
        assert 999001 in sb.get_live_pids()

    def test_ingested_pid_that_exited_is_removed(self, box, sb):
        box.requires("ptrace_ingest")
        sb._backend.ingest_ptrace_pids(spawned={999002})
        assert 999002 in sb.get_live_pids()
        sb._backend.ingest_ptrace_pids(exited={999002})
        assert 999002 not in sb.get_live_pids()

    def test_ptrace_pid_is_not_pruned_by_proc_scan_absence(self, box, sb):
        box.requires("ptrace_ingest")
        sb._backend.ingest_ptrace_pids(spawned={999003})
        for _ in range(3):
            assert 999003 in sb.get_live_pids()

    def test_ingest_coexists_with_a_real_exec_tracked_pid(self, box, sb):
        box.requires("ptrace_ingest")
        sb.exec("sleep 30 &")
        sb._backend.ingest_ptrace_pids(spawned={999004})
        live = sb.get_live_pids()
        assert 999004 in live
        assert len(live) >= 2  # the real sleep + the injected ptrace pid

    def test_release_daemon_also_clears_a_ptrace_managed_pid(self, box, sb):
        box.requires("ptrace_ingest")
        sb._backend.ingest_ptrace_pids(spawned={999005})
        sb.release_daemon(999005)
        assert 999005 not in sb.get_live_pids()


# ---------------------------------------------------------------------------
# daemons (exec_detached)
# ---------------------------------------------------------------------------


class TestDaemons:
    def test_stdout_and_stderr_can_be_redirected_to_a_log_inside_the_sandbox(self, sb):
        sb.exec_detached("( echo to-stdout; echo to-stderr >&2 ) > /workspace/daemon.log 2>&1")
        log = wait_until(lambda: sb.exec("cat /workspace/daemon.log")[0].strip(), timeout=20)
        assert "to-stdout" in log and "to-stderr" in log
        assert "to-stdout" in sb.read_file("/workspace/daemon.log")

    def test_a_daemon_keeps_appending_to_its_log_while_it_lives(self, sb):
        sb.exec_detached(
            "i=0; while true; do echo tick-$i >> /workspace/ticks.log; i=$((i+1)); sleep 0.2; done"
        )

        def lines():
            out, rc = sb.exec("wc -l < /workspace/ticks.log")
            return int(out.strip()) if rc == 0 and out.strip().isdigit() else 0

        first = wait_until(lambda: lines() >= 2 and lines(), timeout=20)
        assert first
        assert wait_until(lambda: lines() > first, timeout=20)

    def test_a_daemon_outlives_the_exec_calls_that_follow_it(self, sb):
        sb.exec_detached(_HEARTBEAT_LOOP.format(name="daemon_hb"))
        for _ in range(3):
            ok(sb, "echo unrelated-call")
        assert heartbeat_advances(sb, "daemon_hb")

    def test_a_detached_daemon_is_tracked_by_the_sandbox(self, box, sb):
        box.requires("detached_pid_tracking")
        sb.exec_detached("sleep 60")
        assert sb.get_live_pids()

    def test_stop_tears_the_daemon_down_but_keeps_files(self, sb):
        sb.write_file("/workspace/kept.txt", "kept\n")
        sb.exec_detached(_HEARTBEAT_LOOP.format(name="daemon_hb"))
        assert heartbeat_advances(sb, "daemon_hb")
        sb.stop()
        assert sb.read_file("/workspace/kept.txt") == "kept\n"
        assert not heartbeat_advances(sb, "daemon_hb"), "daemon survived stop()"

    def test_rm_container_tears_the_daemon_down(self, sb):
        sb.exec_detached(_HEARTBEAT_LOOP.format(name="daemon_hb"))
        assert heartbeat_advances(sb, "daemon_hb")
        sb.commit()
        sb.rm_container()
        assert not heartbeat_advances(sb, "daemon_hb"), "daemon survived rm_container()"

    def test_destroy_tears_the_daemon_down(self, box, tmp_path):
        # Observed from the host through a mount: nothing inside the destroyed
        # sandbox can be asked, but its last write to the shared directory
        # must be the last.
        host = tmp_path / "beat"
        sb = box.sandbox(agconfig=box.config(("beat", host, "/mnt/beat", "rw")))
        sb.exec_detached(
            "while true; do date +%s%N > /mnt/beat/tick.tmp && mv /mnt/beat/tick.tmp /mnt/beat/tick;"
            " sleep 0.2; done"
        )
        assert wait_until(lambda: (host / "tick").exists(), timeout=30)
        before = (host / "tick").read_text()
        assert wait_until(lambda: (host / "tick").read_text() != before, timeout=10)
        sb.destroy()
        time.sleep(0.7)
        settled = (host / "tick").read_text()
        time.sleep(1.5)
        assert (host / "tick").read_text() == settled, "daemon kept running after destroy()"


# ---------------------------------------------------------------------------
# unix domain sockets across the mount boundary
# (mirrors harness_daemon_launcher: a host dir bind-mounted rw, one socket
# served from each side, and the in-sandbox path computed from the host path)
# ---------------------------------------------------------------------------

_UDS_SERVER = """
import os, socket, sys
path = sys.argv[1]
server = socket.socket(socket.AF_UNIX)
server.bind(path)
os.chmod(path, 0o777)
server.listen(4)
while True:
    conn, _ = server.accept()
    with conn:
        conn.recv(64)
        conn.sendall(b"pong-from-sandbox")
"""

_UDS_CLIENT = (
    'python3 -c "import socket, sys; s = socket.socket(socket.AF_UNIX); s.settimeout(10); '
    "s.connect(sys.argv[1]); s.sendall(b'ping'); print(s.recv(64).decode())\" "
)


@contextlib.contextmanager
def _host_uds_server(path: Path, reply: bytes = b"pong-from-host", mode: int = 0o777):
    server = socket.socket(socket.AF_UNIX)
    server.bind(str(path))
    os.chmod(path, mode)
    server.listen(4)
    server.settimeout(60)
    received: list[bytes] = []

    def serve():
        try:
            while True:
                conn, _ = server.accept()
                with conn:
                    received.append(conn.recv(64))
                    conn.sendall(reply)
        except OSError:
            return

    worker = threading.Thread(target=serve, daemon=True)
    worker.start()
    try:
        yield received
    finally:
        server.close()
        worker.join(timeout=5)


def _uds_layout(tmp_root: Path, *, long_paths: bool):
    """(host_dir, mount_point, socket file name). With *long_paths*, both the
    host-side and the in-sandbox socket paths are exactly 100 characters, close
    to the 108-byte sun_path limit."""
    name = "agency.sock"
    if not long_paths:
        return tmp_root / "uds", "/mnt/uds", name
    pad_host = 100 - len(str(tmp_root)) - 2 - len(name)
    pad_mount = 100 - len("/mnt/") - 1 - len(name)
    return tmp_root / ("h" * pad_host), "/mnt/" + "m" * pad_mount, name


@pytest.fixture
def uds_root():
    import shutil
    import tempfile

    root = Path(tempfile.mkdtemp(prefix="agu", dir="/tmp"))
    yield root
    shutil.rmtree(root, ignore_errors=True)


def test_harness_gateway_exposes_only_the_sandboxes_own_sockets(box):
    from agency.utils.agutil import AGENCY_LLM_GATEWAY_CONTAINER_MOUNT

    first = box.sandbox()
    second = box.sandbox()
    first_socket = first._gateway_directory / "first.sock"
    second_socket = second._gateway_directory / "second.sock"
    gateway = AGENCY_LLM_GATEWAY_CONTAINER_MOUNT
    with _host_uds_server(first_socket), _host_uds_server(second_socket):
        assert ok(first, _UDS_CLIENT + f"{gateway}/first.sock") == "pong-from-host"
        assert ok(second, _UDS_CLIENT + f"{gateway}/second.sock") == "pong-from-host"
        ok(first, f"test ! -e {gateway}/second.sock")
        ok(second, f"test ! -e {gateway}/first.sock")
        first.stop()
        assert ok(first, _UDS_CLIENT + f"{gateway}/first.sock") == "pong-from-host"
        first.destroy()
        assert not first_socket.parent.exists()
        assert ok(second, _UDS_CLIENT + f"{gateway}/second.sock") == "pong-from-host"


@pytest.mark.parametrize("long_paths", [False, True], ids=["short-path", "100-char-path"])
class TestUnixSockets:
    def _sandbox(self, box, uds_root, long_paths):
        host_dir, mount_point, name = _uds_layout(uds_root, long_paths=long_paths)
        host_dir.mkdir(parents=True, exist_ok=True)
        if long_paths:
            assert len(str(host_dir / name)) == 100 and len(f"{mount_point}/{name}") == 100
        sb = box.sandbox(agconfig=box.config(("uds", host_dir, mount_point, "rw")))
        return sb, host_dir / name, f"{mount_point}/{name}"

    def test_sandbox_client_reaches_a_host_server(self, box, uds_root, long_paths):
        sb, host_sock, sandbox_sock = self._sandbox(box, uds_root, long_paths)
        with _host_uds_server(host_sock) as received:
            _, rc = sb.exec(f"test -S {sandbox_sock}")
            assert rc == 0, "the host socket is not visible as a socket inside the sandbox"
            assert ok(sb, _UDS_CLIENT + sandbox_sock) == "pong-from-host"
        assert received == [b"ping"]

    def test_host_client_reaches_a_sandbox_server(self, box, uds_root, long_paths):
        sb, host_sock, sandbox_sock = self._sandbox(box, uds_root, long_paths)
        sb.write_file("/workspace/uds_server.py", _UDS_SERVER)
        sb.exec_detached(f"python3 /workspace/uds_server.py {sandbox_sock}")

        def connect():
            try:
                with socket.socket(socket.AF_UNIX) as client:
                    client.settimeout(5)
                    client.connect(str(host_sock))
                    client.sendall(b"ping")
                    return client.recv(64)
            except OSError:
                return b""

        assert wait_until(connect, timeout=60, interval=0.5) == b"pong-from-sandbox"

    def test_an_owner_only_host_socket_needs_the_host_users_identity(
        self, box, uds_root, long_paths
    ):
        # Containers reach a 0600 socket of the host user (rootless podman maps the sandbox's
        # root onto that user, docker's root bypasses the check); a jail with its own uid cannot.
        sb, host_sock, sandbox_sock = self._sandbox(box, uds_root, long_paths)
        with _host_uds_server(host_sock, mode=0o600) as received:
            assert ok(sb, f"stat -c %a {sandbox_sock}") == "600"
            if getattr(sb._backend, "daemon_uid", None) is None:
                assert ok(sb, _UDS_CLIENT + sandbox_sock) == "pong-from-host"
            else:
                output, rc = sb.exec(_UDS_CLIENT + sandbox_sock)
                assert rc != 0 and "PermissionError" in output, output
                assert received == []

    def test_a_socket_survives_the_sandbox_restarting(self, box, uds_root, long_paths):
        sb, host_sock, sandbox_sock = self._sandbox(box, uds_root, long_paths)
        with _host_uds_server(host_sock):
            assert ok(sb, _UDS_CLIENT + sandbox_sock) == "pong-from-host"
            sb.stop()
            assert ok(sb, _UDS_CLIENT + sandbox_sock) == "pong-from-host"

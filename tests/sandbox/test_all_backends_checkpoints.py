"""Tier 3: the sandbox-wide ``agSandbox`` contract, run on every backend
(checkpoints, process tracking, daemons, unix sockets).

Split from the original single file for CI wall time, then split again so
this half and test_all_backends_resources.py run on separate CI runners; the shared harness
(_Box, fixtures, helpers) lives in test_all_backends_common.py. Each test
is parametrized over ``sandbox_kind`` (chroot, docker, podman) and only
uses the public ``agSandbox`` facade, so the same assertion holds for all
backends. A backend that is not usable on the host skips itself. Where a
backend genuinely cannot honour part of the contract the test calls
``box.requires("<capability>")`` so the gap shows up as a skip with a
reason instead of the test being dropped.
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
# agent.save() / agent.load() round trip
# ---------------------------------------------------------------------------


class TestAgentSaveLoad:
    def _agconfig(self, kind):
        from agency.configs.agconfig import agconfig, llmconfig, sandboxconfig

        return agconfig(sandboxconfig(backend=kind), llmconfig(api_key="k", model="m"))

    def test_save_records_the_checkpoint_image_kind(self, box, tmp_path):
        import json
        import tarfile

        from agency.agent import agent
        from agency.agname import agname
        from agency.sandbox.agsandbox import agSandbox

        cfg = self._agconfig(box.kind)
        ag = agent(agconfig=cfg)
        try:
            ag.sandbox = box.adopt(agSandbox(ag.agname, agconfig=cfg))
            ag.sandbox.write_file("/workspace/marker.txt", "data\n")
            ag.sandbox.commit()

            ckpt = tmp_path / "agent.ckpt"
            ag.save(ckpt)

            with tarfile.open(ckpt, "r:gz") as tar:
                state = json.loads(tar.extractfile("state.json").read())
            assert state["sandbox_image_kind"] == ag.sandbox.image_kind
            assert state["sandbox_image_kind"] == (
                "chroot" if box.kind == "chroot" else "container"
            )
            # docker/podman checkpoints name the runtime that produced them
            # so load() restores through it; chroot has no runtime.
            assert state.get("sandbox_runtime") == (None if box.kind == "chroot" else box.kind)
        finally:
            agname._allocated.discard(str(ag.agname))

    def test_save_then_load_restores_the_workspace(self, box, tmp_path):
        from agency.agent import agent
        from agency.agname import agname
        from agency.sandbox.agsandbox import agSandbox

        cfg = self._agconfig(box.kind)
        ag = agent(agconfig=cfg)
        ag2 = None
        try:
            ag.sandbox = box.adopt(agSandbox(ag.agname, agconfig=cfg))
            ag.sandbox.write_file("/workspace/marker.txt", "checkpointed-via-agent\n")
            ag.sandbox.commit()

            ckpt = tmp_path / "agent.ckpt"
            ag.save(ckpt)
            saved_agname = str(ag.agname)
            ag.sandbox.destroy()
            agname._allocated.discard(saved_agname)

            ag2 = agent.load(ckpt, agconfig=cfg)
            box.adopt(ag2.sandbox)
            assert type(ag2.sandbox._backend) is type(ag.sandbox._backend)
            assert ag2.sandbox.read_file("/workspace/marker.txt") == "checkpointed-via-agent\n"
        finally:
            if ag2 is not None:
                agname._allocated.discard(str(ag2.agname))


# ---------------------------------------------------------------------------
# background-process tracking
# ---------------------------------------------------------------------------


class TestProcessTracking:
    def test_background_pid_is_tracked(self, sb):
        sb.exec("sleep 30 &")
        assert len(sb.get_live_pids()) > 0

    def test_foreground_spawned_child_is_tracked(self, sb):
        # A foreground command that forks a child and exits: the child escapes
        # the shell's job table but must still be tracked.
        sb.write_file(
            "/workspace/spawner.py",
            "import subprocess\nsubprocess.Popen(['sleep', '30'])\n",
        )
        sb.exec("python3 /workspace/spawner.py")
        assert len(sb.get_live_pids()) > 0

    def test_child_of_an_exited_parent_is_still_tracked(self, sb):
        # The orphaned child is reparented to init and escapes any walk down
        # from the original pid.
        sb.write_file(
            "/workspace/spawner.py",
            "import subprocess, os\nsubprocess.Popen(['sleep', '30'])\nos._exit(0)\n",
        )
        sb.exec("python3 /workspace/spawner.py")
        assert len(sb.get_live_pids()) > 0

    def test_process_tree_descendants_are_tracked(self, sb):
        sb.write_file(
            "/workspace/parent.py",
            (
                "import subprocess, time\n"
                "time.sleep(0.2)\n"
                "subprocess.Popen(['sleep', '30'])\n"
                "subprocess.Popen(['sleep', '30'])\n"
                "time.sleep(30)\n"
            ),
        )
        sb.exec("python3 /workspace/parent.py &")
        # parent + 2 children, however long the interpreter takes to start.
        assert wait_until(lambda: len(sb.get_live_pids()) >= 3, timeout=20)

    def test_multiple_children_spawned_within_one_call_are_tracked(self, sb):
        sb.write_file(
            "/workspace/parent.py",
            (
                "import subprocess\n"
                "subprocess.Popen(['sleep', '30'])\n"
                "subprocess.Popen(['sleep', '30'])\n"
            ),
        )
        sb.exec("python3 /workspace/parent.py")
        assert len(sb.get_live_pids()) >= 2

    def test_double_forked_daemon_is_tracked(self, sb):
        # Classic double fork: the grandchild is reparented to init and detached
        # from the shell's job table.
        sb.write_file(
            "/workspace/daemon.py",
            (
                "import os, time\n"
                "if os.fork() == 0:\n"
                "    if os.fork() == 0:\n"
                "        time.sleep(30)\n"
                "    os._exit(0)\n"
                "os.wait()\n"
            ),
        )
        sb.exec("python3 /workspace/daemon.py")
        assert len(sb.get_live_pids()) > 0

    def test_setsid_daemon_is_tracked_and_killed_by_stop(self, box, sb):
        # A daemon that leaves the command's session/process group (nohup,
        # setsid, daemonize libraries) must still count as the sandbox's.
        box.requires("session_escape_tracking")
        sb.exec(f'setsid sh -c "{_HEARTBEAT_LOOP.format(name="hb")}" >/dev/null 2>&1 &')
        assert heartbeat_advances(sb)
        assert wait_until(lambda: sb.get_live_pids(), timeout=20), "setsid daemon not tracked"
        assert sb._has_pending_background_work() is True
        sb.stop()
        assert sb.get_live_pids() == set()
        assert not heartbeat_advances(sb), "setsid daemon survived stop()"

    def test_setsid_daemon_blocks_wait_for_processes_until_released(self, box, sb):
        box.requires("session_escape_tracking")
        sb.exec("setsid sleep 60 >/dev/null 2>&1 &")
        msg = sb.wait_for_processes("skill", None, ping_interval_s=1, poll_interval_s=0.2)
        assert msg is not None and "still running" in msg
        for pid in list(sb.get_live_pids()):
            sb.release_daemon(pid)
        assert sb.wait_for_processes("skill", None, ping_interval_s=1, poll_interval_s=0.2) is None

    def test_a_grandchild_orphaned_after_release_stays_released(self, box, sb):
        # Release the whole tree while it is intact, then let the middle
        # process exit: the grandchild is reparented to init, so no parent
        # link leads back to a released ancestor any more.
        box.requires("session_escape_tracking")
        sb.write_file(
            "/workspace/chain.py",
            (
                "import subprocess, time\n"
                "subprocess.Popen(['sh', '-c', 'sleep 60 & sleep 3'])\n"
                "time.sleep(60)\n"
            ),
        )
        sb.exec("python3 /workspace/chain.py >/dev/null 2>&1 &")
        assert wait_until(lambda: len(sb.get_live_pids()) >= 3, timeout=20)
        for pid in list(sb.get_live_pids()):
            sb.release_daemon(pid)
        assert sb.get_live_pids() == set()
        time.sleep(4)  # the middle sh has now exited and orphaned its sleep
        assert sb.get_live_pids() == set()

    def test_get_live_pids_empty_when_nothing_runs_in_the_background(self, sb):
        sb.exec("echo hi")
        assert sb.get_live_pids() == set()
        assert sb._has_pending_background_work() is False

    def test_exited_background_process_stops_being_live(self, sb):
        # 10s is sized for get_live_pids() itself, not exec(): on chroot the
        # scan walks every process on the host, and a process that exits
        # before the scan reaches it reads as "not tracked" rather than as slow.
        sb.exec("sleep 10 >/dev/null 2>&1 &")
        assert sb.get_live_pids(), "expected the background sleep to be tracked"
        assert sb._has_pending_background_work() is True
        assert wait_until(lambda: not sb.get_live_pids(), timeout=60, interval=1.0), (
            f"background sleep never stopped being live: {sb.get_live_pids()}"
        )
        assert sb._has_pending_background_work() is False

    def test_released_daemon_is_no_longer_monitored(self, sb):
        sb.exec("sleep 30 &")
        live = sb.get_live_pids()
        assert len(live) > 0
        for pid in list(live):
            sb.release_daemon(pid)
        assert sb.get_live_pids() == set()
        assert sb._has_pending_background_work() is False

    def test_children_of_a_released_daemon_are_excluded_too(self, sb):
        # Release the parent before its child even exists; a child it spawns
        # later must inherit the daemon status.
        sb.write_file(
            "/workspace/daemon_parent.py",
            (
                "import subprocess, time\n"
                "time.sleep(0.5)\n"
                "subprocess.Popen(['sleep', '30'])\n"
                "time.sleep(30)\n"
            ),
        )
        sb.exec("python3 /workspace/daemon_parent.py &")
        parent_pids = sb.get_live_pids()
        assert parent_pids, "expected the backgrounded parent to be tracked"
        for pid in parent_pids:
            sb.release_daemon(pid)
        time.sleep(1.5)  # let the child spawn, now that its parent is already a daemon
        assert sb.get_live_pids() == set()

    def test_pid_status_summary_with_no_processes(self, sb):
        assert "no background" in sb.pid_status_summary()

    def test_pid_status_summary_lists_a_running_process(self, sb):
        sb.exec("sleep 30 &")
        assert "PID" in sb.pid_status_summary()

    def test_pid_status_summary_reports_elapsed_time(self, box, sb):
        box.requires("pid_elapsed_summary")
        sb.exec("sleep 30 &")
        summary = sb.pid_status_summary()
        assert "PID" in summary and "running" in summary

    def test_stop_kills_background_processes_but_keeps_the_workspace(self, sb):
        sb.write_file("/workspace/kept.txt", "kept\n")
        sb.exec(f"({_HEARTBEAT_LOOP.format(name='hb')}) >/dev/null 2>&1 &")
        assert heartbeat_advances(sb)
        sb.stop()
        assert sb.get_live_pids() == set()
        # After resuming, the writer must be gone for good while files remain.
        assert sb.read_file("/workspace/kept.txt") == "kept\n"
        assert not heartbeat_advances(sb), "background process survived stop()"

    def test_rm_container_kills_background_processes(self, sb):
        sb.exec(f"({_HEARTBEAT_LOOP.format(name='hb')}) >/dev/null 2>&1 &")
        assert heartbeat_advances(sb)
        sb.commit()  # so the heartbeat file survives the rm_container() below
        sb.rm_container()
        assert sb.get_live_pids() == set()
        assert not heartbeat_advances(sb), "background process survived rm_container()"

    # -- wait_for_processes (the facade's "is the sandbox clean?" check)

    def test_wait_for_processes_returns_none_when_clean(self, sb):
        sb.exec("echo hi")
        assert sb.wait_for_processes("skill", None, ping_interval_s=1, poll_interval_s=0.2) is None

    def test_wait_for_processes_reports_a_still_running_process(self, sb):
        sb.exec("sleep 60 &")
        msg = sb.wait_for_processes("skill", None, ping_interval_s=1, poll_interval_s=0.2)
        assert msg is not None
        assert "still running" in msg
        assert "daemon_release" in msg

    def test_wait_for_processes_notices_a_process_finishing(self, sb):
        sb.exec("sleep 3 >/dev/null 2>&1 &")
        msg = sb.wait_for_processes("skill", None, ping_interval_s=60, poll_interval_s=0.5)
        assert msg is not None
        assert "completed" in msg

    def test_wait_for_processes_ignores_released_daemons(self, sb):
        sb.exec("sleep 60 &")
        for pid in list(sb.get_live_pids()):
            sb.release_daemon(pid)
        assert sb.wait_for_processes("skill", None, ping_interval_s=1, poll_interval_s=0.2) is None

    def test_wait_for_processes_sees_a_child_spawned_after_exec_returned(self, sb):
        sb.write_file(
            "/workspace/parent.py",
            (
                "import subprocess, os, time\n"
                "time.sleep(0.5)\n"  # spawn after exec()'s own bookkeeping already ran
                "subprocess.Popen(['sleep', '30'])\n"
                "os._exit(0)\n"  # parent exits at once, the child detaches
            ),
        )
        sb.exec("python3 /workspace/parent.py &")
        time.sleep(1.5)
        assert sb.get_live_pids(), "expected the delayed child to still be found"
        assert sb._has_pending_background_work() is True
        msg = sb.wait_for_processes("skill", None, ping_interval_s=1, poll_interval_s=0.2)
        assert msg is not None, "reported clean while a background process was still running"


# ---------------------------------------------------------------------------
# ptrace pid ingest (the alternate pid-population path for harness agents)
# ---------------------------------------------------------------------------


class TestIngestPtracePids:
    """``ingest_ptrace_pids()`` pids are trusted regardless of what the
    sandbox's own /proc scan shows, since a harness's ptrace events are
    authoritative and generally describe a different PID namespace."""

    @pytest.fixture(autouse=True)
    def _require_capability(self, box):
        box.requires("ptrace_ingest")

    def test_ingested_pid_appears_live(self, sb):
        sb._backend.ingest_ptrace_pids(spawned={999001})
        assert 999001 in sb.get_live_pids()

    def test_ingested_pid_that_exited_is_removed(self, sb):
        sb._backend.ingest_ptrace_pids(spawned={999002})
        assert 999002 in sb.get_live_pids()
        sb._backend.ingest_ptrace_pids(exited={999002})
        assert 999002 not in sb.get_live_pids()

    def test_ptrace_pid_is_not_pruned_by_proc_scan_absence(self, sb):
        sb._backend.ingest_ptrace_pids(spawned={999003})
        for _ in range(3):
            assert 999003 in sb.get_live_pids()

    def test_ingest_coexists_with_a_real_exec_tracked_pid(self, sb):
        sb.exec("sleep 30 &")
        sb._backend.ingest_ptrace_pids(spawned={999004})
        live = sb.get_live_pids()
        assert 999004 in live
        assert len(live) >= 2  # the real sleep + the injected ptrace pid

    def test_release_daemon_also_clears_a_ptrace_managed_pid(self, sb):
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

    def test_an_owner_only_host_socket_is_still_reachable_from_the_sandbox(
        self, box, uds_root, long_paths
    ):
        # Rootless podman maps the sandbox's root onto the host user, docker's
        # root bypasses the check, chroot maps root onto the user too: a 0600
        # socket owned by the host user must work in every case.
        sb, host_sock, sandbox_sock = self._sandbox(box, uds_root, long_paths)
        with _host_uds_server(host_sock, mode=0o600):
            assert ok(sb, f"stat -c %a {sandbox_sock}") == "600"
            assert ok(sb, _UDS_CLIENT + sandbox_sock) == "pong-from-host"

    def test_a_socket_survives_the_sandbox_restarting(self, box, uds_root, long_paths):
        sb, host_sock, sandbox_sock = self._sandbox(box, uds_root, long_paths)
        with _host_uds_server(host_sock):
            assert ok(sb, _UDS_CLIENT + sandbox_sock) == "pong-from-host"
            sb.stop()
            assert ok(sb, _UDS_CLIENT + sandbox_sock) == "pong-from-host"

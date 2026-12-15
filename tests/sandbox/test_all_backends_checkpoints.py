"""Tier 3: the sandbox-wide ``agSandbox`` contract, run on every backend
(agent save/load, process tracking).

Split from the original single file for CI wall time, then split again so
this half, test_all_backends_ptrace_ingest_daemons_sockets.py and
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
        assert sb.commit(), "commit must succeed: the next assertions depend on the committed state"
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

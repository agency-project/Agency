"""Tests for agency.sandbox.chroot._ChrootBackend (tier 1 and the
non-container family tier 2).

Chroot is the only member of the non-container family, so this one file holds
both the behaviours that family implements itself (section 1: lifecycle,
process-group tracking, GPU release gating, snapshot-directory images) and the
mechanisms unique to chroot (section 2: ``unshare``/``rootlesskit`` probing,
the jail setup script, rbind/devpts/per-file ``/dev`` mounts, GPU device
paths, environment inheritance...). Anything the container backends share
with chroot (exec, file I/O, mounts, isolation, checkpoints...) is asserted
for every backend in test_all_backends.py instead.

Tests that actually enter a jail are marked ``@chroot`` and skip when
unprivileged user namespaces are not usable (``chroot_available()``). The rest
are mock- or filesystem-only and always run.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import agency.sandbox.chroot as _chroot_mod
from agency.sandbox.chroot import (
    _CHROOT_SNAPSHOTS_DIR,
    _ChrootBackend,
    _sanitize_tag,
)
from tests.sandbox.conftest import make_backend

chroot = pytest.mark.usefixtures("chroot_required")


def _make_backend(**kwargs):
    return make_backend("chroot", **kwargs)


@pytest.fixture
def pgid_fallback(monkeypatch):
    """Run with no cgroup mechanism, i.e. the process-group tracking fallback
    these classes pin down. (With a mechanism, tracking reads the jail cgroup
    instead -- see test_chroot_cgroup.py.)"""
    monkeypatch.setattr("agency.sandbox.chroot.select_cgroup_factory", lambda: None)


# ===========================================================================
# 1. NON-CONTAINER FAMILY BEHAVIOURS
#    What a backend that is not a container does for the agSandbox contract,
#    done here with process groups and directory copies.
# ===========================================================================


class TestDetachedExecution:
    # pty allocation and python semaphores inside a jail are covered for every
    # backend by test_all_backends.py::TestExec.
    def test_launch_failure_is_reported(self, monkeypatch):
        sb = _make_backend()
        monkeypatch.setattr(sb, "_exec_in_jail", lambda *args, **kwargs: ("unshare failed", 1))
        with pytest.raises(RuntimeError, match="unshare failed"):
            sb.exec_detached("sleep 20")

    @chroot
    def test_daemon_returns_immediately_and_is_owned_for_teardown(self):
        sb = _make_backend()
        try:
            started = time.monotonic()
            sb.exec_detached("sleep 20")
            assert time.monotonic() - started < 5
            assert sb.get_live_pids()
            groups = set(sb._invocation_pgids)
            sb.stop()
            sb._invocation_pgids = groups
            deadline = time.monotonic() + 3
            while sb.get_live_pids() and time.monotonic() < deadline:
                time.sleep(0.05)
            assert not sb.get_live_pids()
        finally:
            sb.destroy()


# ---------------------------------------------------------------------------
# _own_host_pids -- chroot processes run directly on the host (no PID
# namespace to translate through, unlike _ContainerBackendBase's version),
# and now delegates straight to get_live_pids() (PGID-matched -- see
# chroot.py's module docstring), so a fake /proc table via monkeypatched
# _read_proc_table() is enough to test this, no real chroot jail needed.
# GPU release itself no longer waits on anything backend-specific at all:
# release_gpu() just releases immediately, called after stop()/destroy()'s
# own kill+teardown has already run synchronously (see
# agresources.release_gpu()'s docstring).
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("pgid_fallback")
class TestOwnHostPids:
    def test_matches_pgid_matched_pids(self, monkeypatch):
        sb = _make_backend()
        sb._invocation_pgids = {4242}
        monkeypatch.setattr(
            sb,
            "_read_proc_table",
            lambda script, timeout: ("111 1 4242 S\n222 1 4242 S\n", 0),
        )
        assert sb._own_host_pids() == {111, 222}

    def test_empty_when_nothing_tracked(self):
        sb = _make_backend()
        assert sb._own_host_pids() == set()


# ---------------------------------------------------------------------------
# per-agent sandbox uid (agconfig.sandbox.daemon_uid): the exec wrapper, the
# teardown path, and the workspace ownership. The uid itself is only applied
# when set; every default-path behaviour must stay byte-identical.
# ---------------------------------------------------------------------------


class TestDaemonUidExecWrapper:
    """_run_unshared wraps the argv in `sudo -n setpriv` when daemon_uid is set,
    and leaves it untouched when it is not."""

    @staticmethod
    def _backend(daemon_uid):
        from agency.configs.agconfig import agconfig, llmconfig, sandboxconfig

        agconfig_obj = agconfig(
            llmconfig(provider="echo"),
            sandboxconfig(daemon_uid=daemon_uid),
        )
        return make_backend("chroot", agconfig=agconfig_obj)

    @staticmethod
    def _run_argv(sb):
        seen = {}

        def popen(args, **kw):
            seen["args"] = args
            return _FakeProc(out=b"o", err=b"e")

        def run_inline(call, **kw):
            # the unkillable-grace wrapper runs *call* on a background thread
            # with a wall-clock ceiling; under a loaded machine that ceiling can
            # fire before the thread runs, so these argv tests execute it
            # inline instead (no subprocess is ever spawned)
            return call()

        with (
            patch.object(sb, "_cgroup_driver", return_value=None),
            patch.object(_chroot_mod, "_chroot_unshare_prefix", return_value=["unshare"]),
            patch.object(_chroot_mod.subprocess, "Popen", popen),
            patch.object(_chroot_mod, "run_with_unkillable_child_grace", run_inline),
        ):
            sb._run_unshared("echo hi", timeout=5)
        return seen["args"]

    def test_no_wrap_without_daemon_uid(self):
        args = self._run_argv(self._backend(None))
        assert args[:4] == ["unshare", "--user", "--map-root-user", "--mount"]
        assert not any("setpriv" in str(part) for part in args)

    def test_daemon_uid_routes_through_the_namespace_supervisor(self):
        args = self._run_argv(self._backend(165599))
        # the per-agent uid launch runs the root supervisor module, which
        # writes the full uid/gid maps (engine uid + subuid range) and enters
        # the namespace to run the script as inner root; the uid drop to the
        # daemon uid happens INSIDE the namespace, in _exec_in_jail's script
        assert args[:3] == ["sudo", "-n", args[2]]  # sudo -n <python>
        assert args[3].endswith("_chroot_uid_supervisor.py")
        assert args[4:7] == ["1000", "165000", "1000"] or args[4].isdigit()
        assert "--" in args
        separator = args.index("--")
        assert args[separator + 1 : separator + 3] == ["bash", "-c"]
        # the script travels as a base64 payload decoded inside the namespace
        assert "base64" in args[-1]

    def test_workspace_is_chowned_to_the_daemon_uid(self, tmp_path, monkeypatch):
        from agency.configs.agconfig import agconfig, llmconfig, sandboxconfig

        agconfig_obj = agconfig(
            llmconfig(provider="echo"),
            sandboxconfig(daemon_uid=165599),
        )
        sb = make_backend("chroot", agconfig=agconfig_obj)
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        monkeypatch.setattr(sb, "_workspace", workspace)
        # the template part of materialization is the chroot integration suite's
        # business; these tests pin the ownership step that follows it
        template = tmp_path / "template"
        template.mkdir()
        monkeypatch.setattr("agency.sandbox.chroot_template.chroot_template_dir", lambda: template)
        chowns = []

        def fake_run(cmd, **kw):
            chowns.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "", "")

        monkeypatch.setattr(_chroot_mod.subprocess, "run", fake_run)
        sb._materialize_workspace(None)
        # the whole jail tree plus the workspace are handed to the daemon uid
        assert any(
            cmd[:3] == ["sudo", "-n", "chown"]
            and "-R" in cmd
            and "165599:165599" in cmd
            and str(workspace) in cmd
            for cmd in chowns
        ), chowns

    def test_workspace_chown_failure_fails_the_start_loudly(self, tmp_path, monkeypatch):
        from agency.configs.agconfig import agconfig, llmconfig, sandboxconfig

        agconfig_obj = agconfig(
            llmconfig(provider="echo"),
            sandboxconfig(daemon_uid=165599),
        )
        sb = make_backend("chroot", agconfig=agconfig_obj)
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        monkeypatch.setattr(sb, "_workspace", workspace)
        template = tmp_path / "template"
        template.mkdir()
        monkeypatch.setattr("agency.sandbox.chroot_template.chroot_template_dir", lambda: template)

        def fake_run(cmd, **kw):
            # only the chown is faked (the failure under test); anything else
            # materialization runs (the cp -a snapshot restore) passes through
            # with a bytes-stderr CompletedProcess, as subprocess.run would
            if "chown" in cmd:
                return subprocess.CompletedProcess(cmd, 1, b"", b"chown: not permitted")
            return subprocess.CompletedProcess(cmd, 0, b"", b"")

        monkeypatch.setattr(_chroot_mod.subprocess, "run", fake_run)
        with pytest.raises(RuntimeError, match="could not chown the jail directory and workspace"):
            sb._materialize_workspace(None)

    def test_no_chown_without_daemon_uid(self, tmp_path, monkeypatch):
        sb = _make_backend()
        workspace = tmp_path / "workspace"
        workspace.mkdir()
        monkeypatch.setattr(sb, "_workspace", workspace)
        template = tmp_path / "template"
        template.mkdir()
        monkeypatch.setattr("agency.sandbox.chroot_template.chroot_template_dir", lambda: template)
        calls = []
        monkeypatch.setattr(
            _chroot_mod.subprocess,
            "run",
            lambda cmd, **kw: calls.append(cmd) or subprocess.CompletedProcess(cmd, 0, "", ""),
        )
        sb._materialize_workspace(None)
        assert not any("chown" in c[0] for c in calls if c)


class TestDaemonUidTeardown:
    """_kill_all_sandbox_processes: the graceful /shutdown RPC then the root
    pkill fallback run before the usual killpg when a daemon uid is set."""

    @staticmethod
    def _backend(daemon_uid):
        from agency.configs.agconfig import agconfig, llmconfig, sandboxconfig

        return make_backend(
            "chroot",
            agconfig=agconfig(llmconfig(provider="echo"), sandboxconfig(daemon_uid=daemon_uid)),
        )

    def test_shutdown_rpc_and_pkill_fallback_run_with_a_daemon_uid(self, monkeypatch):
        sb = self._backend(165599)
        killed = []

        class FakeHandle:
            def client(self, timeout_s=None):
                killed.append("rpc")
                raise RuntimeError("socket gone")  # even a dead daemon must not stop teardown

        sb._agency_harness_daemon_handles = {"engine": FakeHandle()}
        monkeypatch.setattr(
            _chroot_mod.subprocess,
            "run",
            lambda cmd, **kw: (
                killed.append(tuple(cmd)) or subprocess.CompletedProcess(cmd, 0, "", "")
            ),
        )
        sb._kill_all_sandbox_processes()
        assert "rpc" in killed
        assert ("sudo", "-n", "pkill", "-KILL", "-u", "165599") in [
            k for k in killed if isinstance(k, tuple)
        ]

    def test_no_pkill_without_daemon_uid(self, monkeypatch):
        sb = self._backend(None)
        calls = []
        monkeypatch.setattr(
            _chroot_mod.subprocess,
            "run",
            lambda cmd, **kw: (
                calls.append(tuple(cmd)) or subprocess.CompletedProcess(cmd, 0, "", "")
            ),
        )
        sb._invocation_pgids = set()
        sb._kill_all_sandbox_processes()
        assert not any("pkill" in c for c in calls)


# ---------------------------------------------------------------------------
# /dev -- individual per-file bind mounts (not a whole-directory bind, which
# silently fails identically to /proc -- see module docstring), verified
# against a real jail rather than just checking the setup script's text.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# _ChrootBackend -- functional (requires unprivileged userns + chroot)
# ---------------------------------------------------------------------------


@chroot
class TestChrootBackendLifecycle:
    def test_destroy_removes_jail_directory(self):
        sb = _make_backend()
        sb.exec("true")
        root = sb._root
        assert root.exists()
        sb.destroy()
        assert not root.exists()

    @staticmethod
    def _find_marked_pid(pids, marker):
        """Identify the specific pid matching *marker* among *pids* --
        blindly grabbing an arbitrary tracked pid (e.g. next(iter(...)))
        is unsafe: a single tracked process group can contain more than one
        pid (the wrapping shell alongside the actual backgrounded command),
        so the marker is what pins down the specific one being tested."""
        for pid in pids:
            try:
                cmdline = open(f"/proc/{pid}/cmdline", "rb").read()
            except OSError:
                continue
            if marker.encode() in cmdline:
                return pid
        return None

    def test_destroy_kills_background_process_before_removing_root(self):
        """Regression: destroy() used to just clear _watched_pids and
        rmtree the jail root, never actually sending a background process
        any signal -- it would keep running independently, chrooted into a
        directory tree that had just been deleted out from under it. Unlike
        the container backend, nothing here does this implicitly (there's
        no container-removal-equivalent hard kill for a chroot jail), so
        destroy() must explicitly terminate anything still running first."""
        sb = _make_backend()
        marker = f"agencytest{uuid.uuid4().hex[:8]}"
        try:
            sb.exec(f"exec -a {marker} sleep 30 &")
            tracked_pid = self._find_marked_pid(sb.get_live_pids(), marker)
            assert tracked_pid is not None, (
                f"expected the marked sleep to be tracked, got {sb.get_live_pids()}"
            )
        finally:
            sb.destroy()

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and os.path.exists(f"/proc/{tracked_pid}"):
            time.sleep(0.1)
        assert not os.path.exists(f"/proc/{tracked_pid}"), (
            "backgrounded process must not survive destroy()"
        )


# ---------------------------------------------------------------------------
# GPU semaphore release in stop()/destroy() -- unlike the container backend,
# chroot has no daemon process to inspect for "confirmed torn down", so there
# is no such gate here: the kill attempt in _kill_all_sandbox_processes() IS
# the confirmation (see its docstring), and release always follows it
# unconditionally. No real chroot required --
# _kill_all_sandbox_processes()/_materialize_workspace() aren't invoked with
# a real jail here, only stop()/destroy()'s own release-ordering logic is
# exercised.
# ---------------------------------------------------------------------------


class TestChrootGpuReleaseGating:
    def _lease_gpu(self, sb, gpu_ids=(3,)):
        released = []
        sb._virtual_gpu_count_requested = len(gpu_ids)
        sb._real_gpu_ids = list(gpu_ids)
        sb._real_gpu_release_fn = lambda ids: released.extend(ids)
        return released

    def test_stop_releases_gpu_after_kill_attempt(self, monkeypatch):
        sb = _make_backend()
        released = self._lease_gpu(sb)
        monkeypatch.setattr(sb, "_kill_all_sandbox_processes", lambda: None)

        sb.stop()

        assert released == [3]
        assert sb._real_gpu_ids == []

    def test_kill_runs_before_release(self, monkeypatch):
        order = []
        sb = _make_backend()
        sb._virtual_gpu_count_requested = 1
        sb._real_gpu_ids = [3]
        sb._real_gpu_release_fn = lambda ids: order.append(("release", ids))
        monkeypatch.setattr(sb, "_kill_all_sandbox_processes", lambda: order.append(("kill",)))

        sb.stop()

        assert order == [("kill",), ("release", [3])]

    def test_gpu_released_exactly_once_across_stop_then_destroy(self, monkeypatch):
        sb = _make_backend()
        released = self._lease_gpu(sb)
        monkeypatch.setattr(sb, "_kill_all_sandbox_processes", lambda: None)

        sb.stop()
        sb.destroy()

        assert released == [3], "GPU must be released exactly once, not once per call"

    def test_destroy_releases_gpu_exactly_once(self, monkeypatch):
        """destroy() calls rm_container() internally -- confirm that single
        call chain still only releases once, not via some hidden double
        invocation."""
        sb = _make_backend()
        released = self._lease_gpu(sb)
        monkeypatch.setattr(sb, "_kill_all_sandbox_processes", lambda: None)

        sb.destroy()

        assert released == [3]

    def test_stop_releases_multiple_held_gpu_ids(self, monkeypatch):
        sb = _make_backend()
        released = self._lease_gpu(sb, gpu_ids=(2, 4))
        monkeypatch.setattr(sb, "_kill_all_sandbox_processes", lambda: None)

        sb.stop()

        assert released == [2, 4]
        assert sb._real_gpu_ids == []


class TestChrootDestroyRetry:
    def test_destroy_remains_retryable_after_removal_failure(self, tmp_path):
        """A failed ``rm_container()`` must not mark the backend destroyed, so
        the caller can retry; once it succeeds destroy() is idempotent. (The
        container family's twin is in test_container_backends.py.)"""
        backend = MagicMock()
        backend._destroyed = False
        backend._watched_pids = {}
        backend._checkpoint_image = None
        backend._accumulator_dir = None
        backend._jail_dir = tmp_path / "sandbox"
        (backend._jail_dir / "root").mkdir(parents=True)
        backend.rm_container.side_effect = [RuntimeError("removal failed"), None]
        with pytest.raises(RuntimeError, match="removal failed"):
            _ChrootBackend.destroy(backend)
        assert not backend._destroyed
        _ChrootBackend.destroy(backend)
        _ChrootBackend.destroy(backend)
        assert backend._destroyed
        assert backend.rm_container.call_count == 2
        assert not backend._jail_dir.exists()


class TestChrootStopAndRemove:
    def test_stop_forgets_tracked_process_groups_but_keeps_the_workspace(self):
        sb = _make_backend()
        sb._workspace.mkdir(parents=True)
        (sb._workspace / "keep.txt").write_text("x")
        sb._invocation_pgids = {4242}
        sb._watched_pids = {7: 1.0}
        with patch("os.killpg"):
            sb.stop()
        assert sb._invocation_pgids == set() and sb._watched_pids == {}
        assert (sb._workspace / "keep.txt").read_text() == "x"

    def test_rm_container_discards_the_workspace_but_not_committed_snapshots(self):
        sb = _make_backend()
        sb._workspace.mkdir(parents=True)
        (sb._workspace / "f.txt").write_text("committed")
        assert sb.commit("agency/keep") is True
        (sb._workspace / "f.txt").write_text("uncommitted")
        sb.rm_container()
        assert not sb._workspace.exists()
        assert (_CHROOT_SNAPSHOTS_DIR / _sanitize_tag("agency/keep") / "f.txt").read_text() == (
            "committed"
        )

    def test_stop_kills_every_tracked_process_group(self):
        sb = _make_backend()
        sb._invocation_pgids = {11, 22}
        killed = []
        with patch("os.killpg", side_effect=lambda pgid, sig: killed.append(pgid)):
            sb.stop()
        assert sorted(killed) == [11, 22]


class TestChrootSnapshots:
    """Checkpoints are plain directory copies under ``_CHROOT_SNAPSHOTS_DIR``
    (``cp -a --reflink=auto``), not image layers. Needs no jail, only a
    filesystem."""

    @staticmethod
    def _started(**kwargs):
        sb = _make_backend(**kwargs)
        sb._workspace.mkdir(parents=True, exist_ok=True)
        return sb

    @staticmethod
    def _template():
        from agency.sandbox.chroot_template import chroot_template_dir

        template = chroot_template_dir()
        if template is None:
            pytest.fail("chroot filesystem template not available on this host")
        return template

    @staticmethod
    def _snapshot(tag):
        return _CHROOT_SNAPSHOTS_DIR / _sanitize_tag(tag)

    def test_commit_before_the_workspace_exists_returns_false(self):
        assert _make_backend().commit("agency/nothing") is False
        assert not self._snapshot("agency/nothing").exists()

    def test_commit_copies_the_workspace_into_a_sanitized_snapshot_directory(self):
        sb = self._started()
        (sb._workspace / "sub").mkdir()
        (sb._workspace / "sub" / "f.txt").write_text("payload")
        assert sb.commit("agency/lifecycle-x:v1") is True
        snap = self._snapshot("agency/lifecycle-x:v1")
        assert (
            snap.parent == _CHROOT_SNAPSHOTS_DIR and "/" not in snap.name and ":" not in snap.name
        )
        assert (snap / "sub" / "f.txt").read_text() == "payload"
        assert sb._checkpoint_image == "agency/lifecycle-x:v1"

    def test_default_tag_is_the_lifecycle_tag(self):
        sb = self._started()
        assert sb.commit() is True
        assert self._snapshot(sb._lifecycle_tag()).is_dir()

    def test_snapshot_is_a_real_copy_not_a_hardlink_clone(self):
        """An in-place write after the commit must not change the snapshot."""
        sb = self._started()
        f = sb._workspace / "f.txt"
        f.write_text("before")
        sb.commit("agency/copy")
        with open(f, "r+") as handle:
            handle.write("AFTER!")
        assert (self._snapshot("agency/copy") / "f.txt").read_text() == "before"

    def test_recommit_replaces_the_snapshot_and_leaves_no_temp_directories(self):
        sb = self._started()
        (sb._workspace / "f.txt").write_text("one")
        sb.commit("agency/twice")
        (sb._workspace / "f.txt").write_text("two")
        (sb._workspace / "new.txt").write_text("n")
        sb.commit("agency/twice")
        snap = self._snapshot("agency/twice")
        assert (snap / "f.txt").read_text() == "two" and (snap / "new.txt").exists()
        assert [p.name for p in _CHROOT_SNAPSHOTS_DIR.iterdir()] == [snap.name]

    def test_a_new_backend_materializes_its_workspace_from_the_checkpoint(self):
        self._template()
        first = self._started()
        (first._workspace / "f.txt").write_text("carried")
        first.commit("agency/seed")
        second = _make_backend(checkpoint_image="agency/seed")
        second._ensure_started()
        assert (second._workspace / "f.txt").read_text() == "carried"
        (second._workspace / "f.txt").write_text("diverged")
        assert (self._snapshot("agency/seed") / "f.txt").read_text() == "carried"

    def test_an_unknown_checkpoint_tag_gives_an_empty_workspace(self):
        self._template()
        sb = _make_backend(checkpoint_image="agency/never-committed")
        sb._ensure_started()
        assert sb._workspace.is_dir() and list(sb._workspace.iterdir()) == []

    def test_an_existing_workspace_is_never_overwritten_by_ensure_started(self):
        sb = _make_backend(checkpoint_image="agency/whatever")
        sb._workspace.mkdir(parents=True)
        (sb._workspace / "live.txt").write_text("live")
        sb._ensure_started()
        assert (sb._workspace / "live.txt").read_text() == "live"

    def test_restore_replaces_the_workspace_and_stops_tracked_processes(self):
        self._template()
        sb = self._started()
        (sb._workspace / "f.txt").write_text("snap")
        sb.commit("agency/r")
        (sb._workspace / "f.txt").write_text("later")
        (sb._workspace / "extra.txt").write_text("later")
        sb._invocation_pgids = {4242}
        killed = []
        with patch("os.killpg", side_effect=lambda pgid, sig: killed.append(pgid)):
            sb.restore("agency/r")
        assert killed == [4242] and sb._invocation_pgids == set()
        assert (sb._workspace / "f.txt").read_text() == "snap"
        assert not (sb._workspace / "extra.txt").exists()
        assert sb._checkpoint_image == "agency/r"

    def test_destroy_removes_the_backends_own_checkpoint_snapshot(self):
        sb = self._started()
        sb.commit("agency/mine")
        sb.destroy()
        assert not self._snapshot("agency/mine").exists()
        assert not sb._root.exists()


class TestChrootSnapshotHelpers:
    """The static image helpers agent.save()/load()/fork() call generically."""

    def test_tag_image_copies_the_snapshot_and_overwrites_the_destination(self):
        src = _CHROOT_SNAPSHOTS_DIR / _sanitize_tag("agency/src")
        dst = _CHROOT_SNAPSHOTS_DIR / _sanitize_tag("agency/dst")
        src.mkdir(parents=True)
        (src / "a.txt").write_text("a")
        dst.mkdir(parents=True)
        (dst / "stale.txt").write_text("stale")
        _ChrootBackend.tag_image("agency/src", "agency/dst")
        assert (dst / "a.txt").read_text() == "a" and not (dst / "stale.txt").exists()
        assert (src / "a.txt").exists(), "tagging copies, it does not move"

    def test_tag_image_of_a_missing_snapshot_is_a_noop(self):
        _ChrootBackend.tag_image("agency/nope", "agency/dst")
        assert not (_CHROOT_SNAPSHOTS_DIR / _sanitize_tag("agency/dst")).exists()

    def test_delete_image_removes_the_snapshot_and_tolerates_a_missing_one(self):
        snap = _CHROOT_SNAPSHOTS_DIR / _sanitize_tag("agency/gone")
        snap.mkdir(parents=True)
        _ChrootBackend.delete_image("agency/gone", force=True)
        assert not snap.exists()
        _ChrootBackend.delete_image("agency/gone")

    def test_export_then_import_restores_the_same_tag(self):
        snap = _CHROOT_SNAPSHOTS_DIR / _sanitize_tag("agency/ckpt:1")
        (snap / "dir").mkdir(parents=True)
        (snap / "dir" / "f.txt").write_text("exported")
        blob = _ChrootBackend.export_image("agency/ckpt:1", 30)
        shutil.rmtree(snap)
        _ChrootBackend.import_image(blob, 30)
        assert (snap / "dir" / "f.txt").read_text() == "exported"

    def test_export_of_a_missing_tag_raises(self):
        with pytest.raises(FileNotFoundError):
            _ChrootBackend.export_image(f"agency/no-such-{uuid.uuid4().hex[:8]}", 30)

    def test_relabel_owner_pid_is_a_noop(self):
        """A chroot snapshot has no label/metadata concept; the method exists
        for API parity so agent.save()/load() can call it for any backend."""
        _ChrootBackend.relabel_owner_pid(f"agency/no-such-{uuid.uuid4().hex[:8]}", 12345, 30)
        _ChrootBackend.relabel_owner_pid(f"agency/no-such-{uuid.uuid4().hex[:8]}", None, 30)

    def test_the_image_kind_is_chroot(self):
        assert _ChrootBackend.IMAGE_KIND == "chroot"


# ===========================================================================
# 2. CHROOT-ONLY MECHANISMS
#    unshare/rootlesskit probing, the jail setup script, process-group
#    tracking, GPU device-node scoping.
# ===========================================================================


class TestSanitizeTag:
    def test_replaces_slash(self):
        assert "/" not in _sanitize_tag("agency/lifecycle-foo")

    def test_replaces_colon(self):
        assert ":" not in _sanitize_tag("agency/lifecycle-foo:v1")

    def test_distinct_tags_stay_distinct(self):
        assert _sanitize_tag("a/b") != _sanitize_tag("a-b")


class TestChrootStateRootEnvOverride:
    """AGENCY_CHROOT_STATE_ROOT relocates the jail/snapshot state root while
    the rest of agency's tmp state (gateway sockets, template) stays local."""

    @staticmethod
    def _state_root(env_value: "str | None") -> "tuple[str, str]":
        """Resolve _CHROOT_STATE_ROOT in a fresh interpreter (module-level
        constant: the only honest way to re-read it is a new import)."""
        import subprocess
        import sys

        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("AGENCY_CHROOT_STATE_ROOT", "AGENCY_SANDBOX_JAIL_ROOT")
        }
        if env_value is not None:
            env["AGENCY_CHROOT_STATE_ROOT"] = env_value
        code = (
            "import agency.sandbox.chroot as c; "
            "print(c._CHROOT_STATE_ROOT); "
            "print(c._CHROOT_STATE_ROOT.parent.parent)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120
        )
        assert proc.returncode == 0, proc.stderr
        state_root, base = proc.stdout.strip().splitlines()
        return state_root, base

    def test_default_lives_under_the_agency_tmp_root(self, monkeypatch):
        monkeypatch.delenv("AGENCY_CHROOT_STATE_ROOT", raising=False)
        monkeypatch.delenv("AGENCY_SANDBOX_JAIL_ROOT", raising=False)
        state_root, base = self._state_root(None)
        # the run id differs between this interpreter and the subprocess, so
        # compare against the shape: <tmp root>/<run dir>/sandboxes
        from agency.utils.agutil import agency_tmp_dir

        assert Path(state_root).parent.parent == Path(agency_tmp_dir())
        assert Path(state_root).parent.name != ""
        assert Path(state_root).name == "sandboxes"
        assert base == str(Path(agency_tmp_dir()))

    def test_override_relocates_jails_and_snapshots_and_stays_run_scoped(self, tmp_path):
        override = tmp_path / "chroot-state"
        state_root, base = self._state_root(str(override))
        # the run id differs between interpreters; the base (the override,
        # with the per-run directory appended) is what must match exactly
        assert Path(state_root).parent.parent == Path(base) == override
        assert Path(state_root).name == "sandboxes"

    @staticmethod
    def _jail_root_new_name(env_value):
        """Resolve _CHROOT_STATE_ROOT with AGENCY_SANDBOX_JAIL_ROOT (the new
        name) in a fresh interpreter."""
        import subprocess
        import sys

        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("AGENCY_CHROOT_STATE_ROOT", "AGENCY_SANDBOX_JAIL_ROOT")
        }
        env["AGENCY_SANDBOX_JAIL_ROOT"] = env_value
        code = "import agency.sandbox.chroot as c; print(c._CHROOT_STATE_ROOT)"
        proc = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120
        )
        assert proc.returncode == 0, proc.stderr
        return proc.stdout.strip()

    def test_new_name_relocates_and_old_name_still_honored(self, tmp_path):
        override = tmp_path / "jail-root"
        state_root = Path(self._jail_root_new_name(str(override)))
        assert state_root.parent.parent == override
        assert state_root.name == "sandboxes"
        # the deprecated alias must keep working (it is on main via PR #119)
        alias_root, base = self._state_root(str(tmp_path / "alias-root"))
        assert Path(alias_root).parent.parent == Path(tmp_path / "alias-root") == Path(base)
        assert (Path(state_root) / "jails").parent == Path(state_root)

    def test_override_creates_its_directory(self, tmp_path):
        override = tmp_path / "never-yet-created"
        self._state_root(str(override))
        assert override.is_dir()


@pytest.mark.usefixtures("pgid_fallback")
class TestChrootDoesNotAdoptUnwatchedLivePids:
    def test_flag_disabled(self):
        assert _make_backend()._adopt_unwatched_live_pids is False

    def test_get_live_pids_excludes_unrelated_process_groups(self, monkeypatch):
        """A live process outside every tracked _invocation_pgids must never
        appear in get_live_pids() -- PGID matching, not host-wide presence,
        decides membership here."""
        sb = _make_backend()
        sb._invocation_pgids = {4242}
        # Fake /proc table: tracked-group member 111 alive, unrelated stranger
        # 999999 (a different, untracked pgid) also alive.
        monkeypatch.setattr(
            sb,
            "_read_proc_table",
            lambda script, timeout: ("111 1 4242 S\n999999 1 555 S\n", 0),
        )
        live = sb.get_live_pids()
        assert live == {111}


# ---------------------------------------------------------------------------
# _has_pending_background_work / _live_pgid_matched_pids /
# _kill_all_sandbox_processes -- this backend tracks background work purely
# via process groups (see chroot.py's module docstring). Each exec() call's
# underlying unshare invocation is its own new process-group leader (see
# _run_unshared()), and that pgid is recorded into _invocation_pgids. A
# process-group match is a real, kernel-tracked relationship (not a timing
# guess the way an earlier "non-baseline since jail start" scan was) --
# immune to host churn, and confirmed empirically to survive a child
# outliving its exited parent's reparenting, as well as to catch a child
# spawned well after the exec() call that backgrounded its parent already
# returned (something an earlier before/after-diff mechanism, since
# removed, could never see). It's also verified enough to act on
# destructively via os.killpg(), unlike a baseline scan, which could never
# confirm a candidate pid's ownership well enough to justify SIGKILLing it.
#
# (GPU release itself doesn't need any of this: release_gpu() no longer
# waits/polls on anything at all -- see agresources.release_gpu()'s
# docstring for why the caller's own kill+teardown sequence, which already
# ran before release_gpu() is even called, is sufficient confirmation.)
#
# The accepted trade-off: a process that calls setsid()/setpgid() to detach
# into its own new group (nohup/setsid/disown and similar daemonizing
# idioms) escapes this tracking entirely -- confirmed empirically (see
# TestChrootDelayedChildSafety.test_setsid_detached_daemon_is_not_tracked
# below) and accepted deliberately: the alternative (a baseline scan) traded
# that same blind spot for a *worse* one, making
# _has_pending_background_work() never resolve to "done" quickly on any host
# with background churn -- confirmed empirically too.
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("pgid_fallback")
class TestChrootInvocationPgidTracking:
    def _sb(self, **kwargs):
        sb = _make_backend()
        sb._daemon_pids = set()
        sb._watched_pids = {}
        sb._invocation_pgids = {4242}
        for k, v in kwargs.items():
            setattr(sb, k, v)
        return sb

    def test_no_tracked_groups_no_pending_work_without_scanning(self, monkeypatch):
        """A fast path: with nothing in _invocation_pgids, don't even bother
        running a /proc scan."""
        sb = self._sb(_invocation_pgids=set())

        def _fail(*a, **kw):
            raise AssertionError("must not scan /proc when there are no tracked groups")

        monkeypatch.setattr(sb, "_read_proc_table", _fail)
        assert sb._has_pending_background_work() is False

    def test_matching_pgid_flags_pending_work(self, monkeypatch):
        """The exact regression: a pid that was NEVER in _watched_pids (a
        delayed child of an already-exited, already-untracked parent) must
        still be found via its inherited pgid and flag pending work."""
        sb = self._sb()
        monkeypatch.setattr(sb, "_read_proc_table", lambda script, timeout: ("999 1 4242 S\n", 0))
        assert sb._has_pending_background_work() is True
        assert sb._invocation_pgids == {4242}, "still-alive group must not be pruned"

    def test_no_matching_pgid_prunes_group(self, monkeypatch):
        """Once a scan finds nothing alive in a tracked group, that group is
        confirmed permanently gone (a pgid ceases to exist once its last
        member exits) and safe to forget."""
        sb = self._sb()
        monkeypatch.setattr(
            sb,
            "_read_proc_table",
            lambda script, timeout: ("999 1 555 S\n", 0),  # unrelated pgid
        )
        assert sb._has_pending_background_work() is False
        assert sb._invocation_pgids == set()

    def test_zombie_in_matching_group_excluded(self, monkeypatch):
        sb = self._sb()
        monkeypatch.setattr(sb, "_read_proc_table", lambda script, timeout: ("999 1 4242 Z\n", 0))
        assert sb._has_pending_background_work() is False

    def test_daemon_descendant_in_matching_group_excluded(self, monkeypatch):
        """A child of an explicitly-released daemon must not count as
        pending work, matching get_live_pids()'s own daemon-propagation --
        even though it shares a tracked invocation's pgid."""
        sb = self._sb(_daemon_pids={500})
        monkeypatch.setattr(
            sb, "_read_proc_table", lambda script, timeout: ("500 1 4242 S\n999 500 4242 S\n", 0)
        )
        assert sb._has_pending_background_work() is False

    def test_kill_all_sandbox_processes_kills_process_groups(self):
        sb = self._sb()
        killed_pgids = []
        with patch("os.killpg", side_effect=lambda pgid, sig: killed_pgids.append(pgid)):
            sb._kill_all_sandbox_processes()
        assert killed_pgids == [4242]

    def test_kill_all_sandbox_processes_ignores_already_dead_groups(self):
        sb = self._sb()

        def _raise_killpg(pgid, sig):
            raise ProcessLookupError()

        with patch("os.killpg", side_effect=_raise_killpg):
            sb._kill_all_sandbox_processes()  # must not raise


# ---------------------------------------------------------------------------
# Live background-process tracking -- the chroot analogue of
# the container family's PID tracking in test_container_backends.py. Regression coverage
# for two real, previously-silent bugs, both found and fixed against a real
# jail rather than assumed from reading the code:
#
# 1. Before the /proc-visibility fix in sandbox/base.py + chroot.py,
#    mounting (fresh OR bind) a procfs inside the jail silently failed (kernel
#    EINVAL -- see chroot.py's module docstring), so `/proc` inside every jail
#    was always empty and _watched_pids/get_live_pids() never tracked a
#    single background process, no matter what a command spawned.
#
# 2. _exec_with_pid_tracking()'s chroot sub-invocation used to capture output
#    via `$(...)` command substitution -- a real OS pipe, whose EOF (and so
#    $(...)'s own return) blocks until EVERY process holding the write end
#    closes it, including a backgrounded descendant of the chrooted command.
#    That silently made exec() block for the ENTIRE runtime of any `cmd &`
#    before ever reaching its own after-diff -- exactly the case this
#    mechanism exists to detect without waiting on. Confirmed empirically
#    (a `sleep 3 &` made exec() itself take ~3.8s) and fixed by capturing
#    output via a temp file instead, whose reads don't block on other
#    processes' open write handles the way a pipe's do.
#
# Unlike docker/podman, chroot has no isolated PID namespace of its own, so
# get_live_pids() here is PGID-matched rather than baseline-diffed (see
# chroot.py's module docstring): every PID sharing a tracked invocation's
# process group counts, including one spawned well after the exec() call
# that started that invocation already returned. get_live_pids() and
# _has_pending_background_work() are backed by the exact same scan, so they
# can never disagree with each other the way an earlier, since-removed
# before/after-diff `get_live_pids()` and PGID-based
# `_has_pending_background_work()` sometimes did.
# ---------------------------------------------------------------------------


@chroot
@pytest.mark.usefixtures("pgid_fallback")
class TestChrootDelayedChildSafety:
    """End-to-end reproduction, against a real jail, of the bug PGID-based
    tracking was introduced to fix: a child spawned by an already-tracked
    process AFTER that process's own exec() call already returned used to
    be invisible to the old before/after-diff `_watched_pids` mechanism,
    but not to `_has_pending_background_work()`'s pgid scan -- a real gap
    since closed by making get_live_pids() itself PGID-based too (see
    chroot.py's module docstring), so both now agree the child is alive."""

    def test_setsid_detached_daemon_is_not_tracked(self):
        """The accepted, deliberate blind spot OF THE PGID FALLBACK (used
        only when no cgroup mechanism is usable -- with one, the jail
        cgroup catches this process; see test_chroot_cgroup.py). See chroot.py's module
        docstring and TestChrootInvocationPgidTracking's class comment): a
        process that detaches into its own new process group via setsid
        (the same mechanism `nohup`/`disown`/many "daemonize" library
        patterns use) is invisible to _invocation_pgids, since it no longer
        shares its invocation's pgid. Pinned here explicitly so this is a
        visible, intentional decision rather than an implicit gap -- confirm
        it stays this way rather than silently regressing to "worse" (a
        crash) or silently improving to "better" (which would need a design
        change to rely on, not just an incidental fix)."""
        sb = _make_backend()
        try:
            sb.exec("setsid sleep 20 < /dev/null > /dev/null 2>&1 &")
            time.sleep(0.5)
            assert sb._has_pending_background_work() is False, (
                "documenting the accepted gap: a setsid-detached process is "
                "not caught by pgid-based tracking, unlike a plain background job"
            )
        finally:
            sb.destroy()


class TestChrootSetupLinesGpuScoping:
    """Integration check that _setup_lines() actually wires
    gpu_device_paths(self._real_gpu_ids) into the jail's /dev bind mounts,
    rather than every host GPU device -- no real chroot required, this only
    inspects the generated shell lines."""

    @pytest.fixture(autouse=True)
    def _host_without_gpus(self, monkeypatch):
        monkeypatch.setattr(_chroot_mod, "every_gpu_device_path", lambda: [])

    def test_only_the_scoped_gpu_device_is_bind_mounted(self, tmp_path, monkeypatch):
        scoped_dev = tmp_path / "nvidia1"
        scoped_dev.touch()
        sb = _make_backend()
        sb._real_gpu_ids = [1]
        monkeypatch.setattr(
            _chroot_mod,
            "gpu_device_paths",
            lambda gpu_ids: [str(scoped_dev)] if gpu_ids == [1] else [],
        )
        joined = "\n".join(sb._setup_lines())
        assert str(scoped_dev) in joined
        assert "nvidia0" not in joined

    def test_multiple_scoped_gpu_devices_are_bind_mounted(self, tmp_path, monkeypatch):
        dev1 = tmp_path / "nvidia1"
        dev1.touch()
        dev3 = tmp_path / "nvidia3"
        dev3.touch()
        sb = _make_backend()
        sb._real_gpu_ids = [1, 3]
        monkeypatch.setattr(
            _chroot_mod,
            "gpu_device_paths",
            lambda gpu_ids: [str(dev1), str(dev3)] if gpu_ids == [1, 3] else [],
        )
        joined = "\n".join(sb._setup_lines())
        assert str(dev1) in joined
        assert str(dev3) in joined

    def test_no_gpu_leased_bind_mounts_no_gpu_devices(self, monkeypatch):
        sb = _make_backend()
        sb._real_gpu_ids = []
        monkeypatch.setattr(_chroot_mod, "gpu_device_paths", lambda gpu_ids: [])
        joined = "\n".join(sb._setup_lines())
        assert "nvidia" not in joined
        assert "renderD" not in joined
        assert "kfd" not in joined


# ---------------------------------------------------------------------------
# Which namespace-creating prefix works on this host: plain ``unshare``, else
# ``rootlesskit --net=none unshare`` (distros whose AppArmor denies
# CLONE_NEWUSER to unconfined binaries but exempts rootlesskit's profile).
# ---------------------------------------------------------------------------

_ROOTLESSKIT = ["rootlesskit", "--net=none", "unshare"]


@pytest.fixture
def fresh_probe(monkeypatch):
    """Empty probe caches and no userns sysctl, so the probe really runs."""
    monkeypatch.setattr(_chroot_mod, "_chroot_unshare_prefix_cache", None)
    monkeypatch.setattr(_chroot_mod, "_chroot_available_cache", None)

    class _NoSysctl:
        def __init__(self, *_a):
            pass

        def exists(self):
            return False

    monkeypatch.setattr(_chroot_mod, "Path", _NoSysctl)


def _which(*present):
    return lambda name: f"/usr/bin/{name}" if name in present else None


class TestUnsharePrefixCandidates:
    def test_only_plain_unshare_without_rootlesskit(self):
        with patch.object(_chroot_mod.shutil, "which", _which("unshare", "chroot")):
            assert _chroot_mod._unshare_prefix_candidates() == [["unshare"]]

    def test_rootlesskit_is_the_second_candidate_when_installed(self):
        with patch.object(_chroot_mod.shutil, "which", _which("unshare", "rootlesskit")):
            assert _chroot_mod._unshare_prefix_candidates() == [["unshare"], _ROOTLESSKIT]


@pytest.mark.usefixtures("fresh_probe")
class TestChrootAvailabilityProbe:
    @staticmethod
    def _probe(which, run):
        with patch.object(_chroot_mod.shutil, "which", which):
            with patch.object(_chroot_mod.subprocess, "run", run):
                return _chroot_mod._probe_chroot_available()

    def test_missing_unshare_or_chroot_binary_means_unavailable(self):
        run = MagicMock()
        assert self._probe(_which("chroot"), run) is False
        assert self._probe(_which("unshare"), run) is False
        run.assert_not_called()

    def test_sysctl_disabling_userns_means_unavailable_without_probing(self, monkeypatch):
        class _Sysctl:
            def __init__(self, *_a):
                pass

            def exists(self):
                return True

            def read_text(self):
                return "0\n"

        monkeypatch.setattr(_chroot_mod, "Path", _Sysctl)
        run = MagicMock()
        assert self._probe(_which("unshare", "chroot"), run) is False
        run.assert_not_called()

    def test_unreadable_sysctl_falls_through_to_the_live_probe(self, monkeypatch):
        class _Broken:
            def __init__(self, *_a):
                pass

            def exists(self):
                raise OSError("no /proc")

        monkeypatch.setattr(_chroot_mod, "Path", _Broken)
        run = MagicMock(return_value=subprocess.CompletedProcess([], 0))
        assert self._probe(_which("unshare", "chroot"), run) is True

    def test_plain_unshare_is_preferred_and_probed_with_the_real_flags(self):
        run = MagicMock(return_value=subprocess.CompletedProcess([], 0))
        assert self._probe(_which("unshare", "chroot", "rootlesskit"), run) is True
        assert _chroot_mod._chroot_unshare_prefix_cache == ["unshare"]
        assert [c.args[0] for c in run.call_args_list] == [
            ["unshare", "--user", "--map-root-user", "--mount", "true"]
        ]

    def test_rootlesskit_is_used_when_plain_unshare_is_denied(self):
        def run(argv, **_kw):
            return subprocess.CompletedProcess(argv, 1 if argv[0] == "unshare" else 0)

        run = MagicMock(side_effect=run)
        assert self._probe(_which("unshare", "chroot", "rootlesskit"), run) is True
        assert _chroot_mod._chroot_unshare_prefix_cache == _ROOTLESSKIT
        assert [c.args[0][0] for c in run.call_args_list] == ["unshare", "rootlesskit"]
        assert run.call_args_list[1].args[0][:3] == _ROOTLESSKIT

    def test_a_candidate_that_cannot_even_launch_does_not_abort_detection(self, capsys):
        def run(argv, **_kw):
            if argv[0] == "unshare":
                raise OSError("exec failed")
            return subprocess.CompletedProcess(argv, 0)

        assert self._probe(_which("unshare", "chroot", "rootlesskit"), run) is True
        assert _chroot_mod._chroot_unshare_prefix_cache == _ROOTLESSKIT
        assert "capability probe" in capsys.readouterr().out

    def test_every_candidate_failing_means_unavailable_and_no_cached_prefix(self):
        run = MagicMock(return_value=subprocess.CompletedProcess([], 1))
        assert self._probe(_which("unshare", "chroot", "rootlesskit"), run) is False
        assert _chroot_mod._chroot_unshare_prefix_cache is None
        assert run.call_count == 2


class TestChrootUnsharePrefix:
    def test_the_probed_prefix_is_returned(self, monkeypatch):
        monkeypatch.setattr(_chroot_mod, "_chroot_available_cache", True)
        monkeypatch.setattr(_chroot_mod, "_chroot_unshare_prefix_cache", list(_ROOTLESSKIT))
        assert _chroot_mod._chroot_unshare_prefix() == _ROOTLESSKIT

    def test_plain_unshare_is_the_default_when_nothing_was_probed(self, monkeypatch):
        monkeypatch.setattr(_chroot_mod, "_chroot_available_cache", False)
        monkeypatch.setattr(_chroot_mod, "_chroot_unshare_prefix_cache", None)
        assert _chroot_mod._chroot_unshare_prefix() == ["unshare"]


class _FakeProc:
    def __init__(self, pid=4321, rc=0, out=b"out", err=b"", hang=False):
        self.pid, self.returncode, self._out, self._err, self._hang = pid, rc, out, err, hang
        self.killed = False

    def communicate(self, input=None, timeout=None):
        if self._hang and not self.killed:
            raise subprocess.TimeoutExpired("x", timeout)
        return self._out, self._err

    def kill(self):
        self.killed = True


class TestRunUnshared:
    """The lowest-level launch: argv shape, process-group leadership, timeout."""

    @staticmethod
    def _run(proc, prefix=None, **kwargs):
        sb = _make_backend()
        seen = {}

        def popen(args, **kw):
            seen["args"], seen["kw"] = args, kw
            return proc

        # A host's cgroup mechanism would add its own subprocess calls to the
        # patched Popen; the argv under test is the one without it.
        with (
            patch.object(sb, "_cgroup_driver", return_value=None),
            patch.object(_chroot_mod, "_chroot_unshare_prefix", return_value=prefix or ["unshare"]),
        ):
            with patch.object(_chroot_mod.subprocess, "Popen", popen):
                result = sb._run_unshared("echo hi", timeout=kwargs.pop("timeout", 5), **kwargs)
        return result, seen

    def test_argv_is_prefix_then_user_mount_namespace_flags_then_bash(self):
        (output, rc, pgid), seen = self._run(_FakeProc(out=b"o", err=b"e"), prefix=_ROOTLESSKIT)
        assert seen["args"] == [
            *_ROOTLESSKIT,
            "--user",
            "--map-root-user",
            "--mount",
            "--",
            "bash",
            "-c",
            "echo hi",
        ]
        assert (output, rc) == ("oe", 0)

    def test_the_launcher_leads_a_new_session_whose_pgid_is_its_pid(self):
        (_o, _rc, pgid), seen = self._run(_FakeProc(pid=777))
        assert seen["kw"]["start_new_session"] is True
        assert pgid == 777

    def test_stdin_is_piped_only_when_given(self):
        _r, seen = self._run(_FakeProc())
        assert seen["kw"]["stdin"] is None
        _r, seen = self._run(_FakeProc(), stdin=b"data")
        assert seen["kw"]["stdin"] == subprocess.PIPE

    def test_nonzero_exit_status_is_reported(self):
        (output, rc, _pgid), _seen = self._run(_FakeProc(rc=3, out=b"", err=b"boom"))
        assert (output, rc) == ("boom", 3)

    def test_timeout_kills_the_launcher_and_reports_minus_one_with_the_pgid(self):
        proc = _FakeProc(pid=99, hang=True)
        (output, rc, pgid), _seen = self._run(proc, timeout=2)
        assert proc.killed
        assert (output, rc, pgid) == ("Command timed out after 2s", -1, 99)

    def test_a_launch_failure_is_reported_not_raised(self):
        sb = _make_backend()
        with patch.object(_chroot_mod.subprocess, "Popen", side_effect=OSError("no unshare")):
            output, rc, pgid = sb._run_unshared("true", timeout=5)
        assert (output, rc, pgid) == ("no unshare", -1, None)


class TestExecWithPidTracking:
    def test_the_invocations_process_group_is_recorded_and_output_goes_through_a_file(self):
        sb = _make_backend()
        sb._ensure_started = lambda: None
        captured = {}

        def run_unshared(script, *, stdin=None, timeout):
            captured["script"] = script
            return "result", 0, 777

        sb._run_unshared = run_unshared
        assert sb._exec_with_pid_tracking("export A=1; ", "sleep 1 &", "/workspace", 5) == (
            "result",
            0,
        )
        assert sb._invocation_pgids == {777}
        script = captured["script"]
        assert script.startswith("exec 3>&2\n{ mkdir -p ")
        assert script.splitlines()[1].endswith("; } >/dev/null 2>&1")
        assert "mktemp" in script and "$(chroot" not in script
        assert f"chroot {sb._root} bash -c" in script and "export A=1; sleep 1 &" in script
        assert script.rstrip().endswith("exit $__AGENCY_RC")

    def test_an_invocation_without_a_pgid_records_nothing(self):
        sb = _make_backend()
        sb._ensure_started = lambda: None
        sb._run_unshared = lambda script, *, stdin=None, timeout: ("x", 1, None)
        sb._exec_with_pid_tracking("", "true", "/workspace", 5)
        assert sb._invocation_pgids == set()


# ---------------------------------------------------------------------------
# The jail setup script (_setup_lines / _build_jail_script). The jail owns a
# full filesystem copied from the shared template; setup only binds in
# device files and caller-configured mounts. Mounts use --rbind: a bare
# ``mount --bind`` of a directory failed with "wrong fs type" when the host
# root itself was an overlayfs (a sandbox started inside a container), while
# --rbind works there. Setup output and failures must never reach the caller
# or abort the command.
# ---------------------------------------------------------------------------


def _index_of_mount(lines, host_and_jail_path):
    (index,) = [i for i, l in enumerate(lines) if f"mount --rbind {host_and_jail_path} " in l + " "]
    return index


def _lines(sb=None):
    sb = sb or _make_backend()
    return sb, sb._setup_lines()


class TestJailSetupLines:
    def test_no_host_system_directory_is_mounted_into_the_jail(self):
        """The jail owns a full filesystem copied from the shared template;
        host system directories must never be mounted over it. The one
        exception is /proc, which has no copy to own."""
        _sb, lines = _lines()
        system_mounts = [l for l in lines if re.match(r"mount --rbind /(?!dev/|proc )", l)]
        assert system_mounts == []

    def test_a_bare_bind_is_never_used_for_directories(self):
        """The overlay-root regression: ``mount --bind`` on a directory."""
        _sb, lines = _lines()
        directory_binds = [l for l in lines if re.match(r"mount --bind /(?!dev/)", l)]
        assert directory_binds == []

    def test_the_read_only_remount_may_fail_without_failing_setup(self):
        _sb, lines = _lines()
        remounts = [l for l in lines if "remount" in l]
        user_ro_mounts = [l for l in lines if "remount,bind,ro" in l]
        assert all(l.endswith("2>/dev/null || true") for l in user_ro_mounts)
        assert (remounts == user_ro_mounts) or (remounts == [])

    def test_user_mounts_are_rbind_mounted(self, tmp_path):
        rw, ro = tmp_path / "rw", tmp_path / "ro"
        sb = _make_backend(mounts={"a": (str(rw), "/data", "rw"), "b": (str(ro), "/ro/x", "ro")})
        _sb, lines = _lines(sb)
        root = str(sb._root)
        i_rw = _index_of_mount(lines, f"{rw} {root}/data")
        i_ro = _index_of_mount(lines, f"{ro} {root}/ro/x")
        assert i_rw < i_ro
        assert f"mkdir -p {rw}" in lines[:i_rw] and f"mkdir -p {root}/ro/x" in lines[:i_ro]
        assert not any(l.startswith(f"mount -o remount,bind,ro {root}/data") for l in lines)
        assert lines[i_ro + 1] == f"mount -o remount,bind,ro {root}/ro/x 2>/dev/null || true"

    def test_dev_gets_per_file_binds_and_never_a_whole_directory_or_tmpfs(self):
        sb, lines = _lines()
        root, joined = str(sb._root), "\n".join(lines)
        for name in _chroot_mod._CHROOT_DEV_FILES:
            if os.path.exists(f"/dev/{name}"):
                assert f"touch {root}/dev/{name}" in lines
                assert f"mount --bind /dev/{name} {root}/dev/{name}" in lines
        assert "mount --rbind /dev " not in joined and "--bind /dev " not in joined
        assert "tmpfs" not in joined

    def test_dev_pts_is_a_private_devpts_instance_with_ptmx_symlink(self):
        sb, lines = _lines()
        root = str(sb._root)
        assert (
            f"mount -t devpts -o newinstance,ptmxmode=0666,mode=0620 devpts {root}/dev/pts" in lines
        )
        assert f"ln -sfn pts/ptmx {root}/dev/ptmx" in lines

    def test_dev_shm_is_private_and_sticky_world_writable(self):
        sb, lines = _lines()
        root = str(sb._root)
        assert f"mkdir -p {root}/dev/shm" in lines and f"chmod 1777 {root}/dev/shm" in lines

    def test_the_host_proc_is_rbind_mounted_and_no_fresh_procfs_is_mounted(self):
        sb, lines = _lines()
        assert f"mkdir -p {sb._root}/proc" in lines
        assert f"mount --rbind /proc {sb._root}/proc" in lines
        assert "-t proc" not in "\n".join(lines)

    def test_workspace_and_tmp_exist_in_every_jail(self):
        sb, lines = _lines()
        assert f"mkdir -p {sb._root}/workspace" in lines and f"mkdir -p {sb._root}/tmp" in lines


class TestJailHostPath:
    """Mount points are created on the host, so a symlink inside the jail must
    be resolved from the jail's root, never the host's."""

    def test_an_absolute_symlink_is_followed_from_the_jail_root(self, tmp_path):
        (tmp_path / "var").mkdir()
        (tmp_path / "var" / "run").symlink_to("/run")
        assert _chroot_mod._jail_host_path(tmp_path, "/var/run/gw") == str(tmp_path / "run" / "gw")

    def test_a_relative_symlink_is_followed_from_its_own_directory(self, tmp_path):
        (tmp_path / "var").mkdir()
        (tmp_path / "var" / "run").symlink_to("../run")
        assert _chroot_mod._jail_host_path(tmp_path, "/var/run/gw") == str(tmp_path / "run" / "gw")

    def test_dotdot_never_escapes_the_jail_root(self, tmp_path):
        assert _chroot_mod._jail_host_path(tmp_path, "/../../etc") == str(tmp_path / "etc")

    def test_a_symlink_loop_terminates(self, tmp_path):
        (tmp_path / "loop").symlink_to("/loop")
        assert _chroot_mod._jail_host_path(tmp_path, "/loop/x").startswith(str(tmp_path))

    def test_a_path_without_symlinks_is_the_plain_join(self, tmp_path):
        assert _chroot_mod._jail_host_path(tmp_path, "/data/x") == str(tmp_path / "data" / "x")

    def test_the_setup_script_mounts_onto_the_resolved_path(self, tmp_path):
        (tmp_path / "var").mkdir()
        (tmp_path / "var" / "run").symlink_to("/run")
        sb = _make_backend(mounts={"gateway": ("/host/gw", "/var/run/gw", "rw")})
        sb._root = tmp_path
        lines = sb._setup_lines()
        assert f"mkdir -p {tmp_path}/run/gw" in lines
        assert any(f"mount --rbind /host/gw {tmp_path}/run/gw " in l + " " for l in lines)


class TestConfiguredMountFailureIsFatal:
    """A configured mount (for example the harness gateway) that fails to
    mount must stop the jail command loudly, not run on without it."""

    _FAIL_ONLY_THE_GATEWAY_MOUNT = (
        'case "$*" in *host_gateway*) echo "mount: permission denied" >&2; exit 32;; esac'
    )

    @staticmethod
    def _run_setup(tmp_path, mount_stub_body):
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        stub = bin_dir / "mount"
        stub.write_text(f"#!/bin/sh\n{mount_stub_body}\n")
        stub.chmod(0o755)
        host_dir = tmp_path / "host_gateway"
        sb = _make_backend(mounts={"gateway": (str(host_dir), "/var/run/gateway", "rw")})
        sb._root = tmp_path / "jail"
        script = sb._setup_script() + "\necho command-ran"
        return subprocess.run(
            ["bash", "-c", script],
            capture_output=True,
            text=True,
            env={**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"},
        )

    def test_a_failed_configured_mount_stops_the_script_and_reports_why(self, tmp_path):
        result = self._run_setup(tmp_path, self._FAIL_ONLY_THE_GATEWAY_MOUNT)
        assert result.returncode == 97
        assert "command-ran" not in result.stdout
        assert "agency jail setup: mount" in result.stderr
        assert "/var/run/gateway failed: mount: permission denied" in result.stderr

    def test_a_successful_configured_mount_is_silent_and_the_script_continues(self, tmp_path):
        result = self._run_setup(tmp_path, "exit 0")
        assert result.returncode == 0
        assert result.stdout == "command-ran\n"
        assert result.stderr == ""

    def test_a_failed_workspace_mount_stops_the_script_and_reports_why(self, tmp_path):
        stub_body = 'case "$*" in *workspace*) echo "mount: busy" >&2; exit 32;; esac'
        result = self._run_setup(tmp_path, stub_body)
        assert result.returncode == 97
        assert "command-ran" not in result.stdout
        assert "/jail/workspace failed: mount: busy" in result.stderr

    def test_a_failing_dev_bind_alone_does_not_stop_the_script(self, tmp_path):
        stub_body = 'case "$*" in *--rbind*) exit 0;; *) echo noise >&2; exit 1;; esac'
        result = self._run_setup(tmp_path, stub_body)
        assert result.returncode == 0
        assert result.stdout == "command-ran\n" and result.stderr == ""


class TestBuildJailScript:
    def test_setup_is_one_silenced_group_whose_failures_do_not_abort(self):
        sb = _make_backend()
        script = sb._build_jail_script("echo hi", workdir="/workspace", shell="bash")
        _save_stderr, setup, rest = script.split("\n", 2)
        exec_line = rest.split("\n", 1)[1]
        assert setup.startswith("{ ") and setup.endswith("; } >/dev/null 2>&1")
        assert rest.startswith("exec 3>&-\n")
        assert "&&" not in setup, "a failing /dev bind must not stop the later setup lines"
        assert exec_line.startswith(f"exec chroot {sb._root} bash -c ")

    def test_the_command_runs_chrooted_from_its_workdir_with_the_requested_shell(self):
        sb = _make_backend()
        script = sb._build_jail_script("echo hi", workdir="/work dir", shell="sh")
        exec_line = script.split("\n")[-1]
        assert shlex.split(exec_line)[:4] == ["exec", "chroot", str(sb._root), "sh"]
        # umask 000 prefixes the inner command: the jail-wide open-permission
        # policy covers files the jailed process creates
        assert shlex.split(exec_line)[-1] == "umask 000; cd '/work dir' 2>/dev/null; echo hi"

    @chroot
    def test_a_failing_setup_line_neither_breaks_nor_pollutes_the_command(self, monkeypatch):
        """Mount failures (the overlay-root case) are swallowed: the command
        still runs and its output has no mount diagnostics in it."""
        sb = _make_backend()
        real = sb._setup_lines
        broken = [
            "mount --rbind /definitely/not/a/dir /nowhere",
            "mount -t nosuchfs none /nowhere",
            "false",
        ]
        monkeypatch.setattr(sb, "_setup_lines", lambda **kwargs: broken + real(**kwargs))
        try:
            output, rc = sb.exec("echo still-works")
            assert (rc, output.strip()) == (0, "still-works")
        finally:
            sb.destroy()


@chroot
class TestJailFilesystem:
    """What the setup script produces, observed from inside a real jail, for a jail whose
    root is an overlay over the template and for one that holds a copy of it."""

    @pytest.fixture(params=["overlay", "copy"])
    def sb(self, request):
        if request.param == "overlay" and _chroot_mod._overlay_mount_options() is None:
            pytest.skip("overlay mounts are not usable in an unprivileged user namespace here")
        sb = _make_backend()
        sb._agconfig.sandbox.chroot_copy_filesystem_template = request.param == "copy"
        yield sb
        sb.destroy()

    def test_system_directories_are_writable_and_isolated_from_the_template_and_host(self, sb):
        """The jail owns its filesystem (an overlay over the shared template, or
        a copy), so every top-level directory the template provides accepts
        writes and stays isolated from the host and from the shared template:
        a file created inside the jail must not appear in either."""
        from agency.sandbox.chroot_template import chroot_template_dir

        sb._ensure_started()
        template = chroot_template_dir()
        # Directories the jail setup mounts or creates itself, so their
        # contents are not the template's own.
        setup_managed = {"dev", "proc", "workspace"}
        top_level_names = sorted(
            entry.name for entry in template.iterdir() if entry.name not in setup_managed
        )
        probed: "list[str]" = []
        failures: "list[str]" = []
        for name in top_level_names:
            marker = f"agency-write-probe-{uuid.uuid4().hex[:8]}"
            # Resolved from inside the jail, so a symlink (the merged /usr
            # layout) is followed from the jail's root and entries that are
            # not directories there are skipped.
            output, rc = sb.exec(f"test -d /{name} || exit 3; touch /{name}/{marker} && echo rc=0")
            if rc == 3:
                continue
            probed.append(name)
            if rc != 0 or "rc=0" not in output:
                failures.append(f"write to /{name} failed inside the jail: {output}")
            if (template / name / marker).exists():
                failures.append(f"file written inside the jail leaked to the template's /{name}")
            # lexists, not Path.exists: a host directory this user cannot search
            # (such as /root) raises PermissionError there, and nothing unprivileged
            # could have written into it from the jail either.
            if os.path.lexists(f"/{name}/{marker}"):
                failures.append(f"file written inside the jail leaked to the host's /{name}")
        assert probed, "the jail has no writable top-level system directories to probe"
        assert not failures, "\n".join(failures)

    def test_an_existing_system_file_is_isolated_from_the_host(self, sb):
        output, _rc = sb.exec("echo jail-only-line >> /etc/passwd; echo rc=$?")
        assert "rc=0" in output, output
        assert "jail-only-line" not in Path("/etc/passwd").read_text()

    def test_the_templates_interpreters_are_visible_and_executable(self, sb):
        output, rc = sb.exec("test -x /usr/bin/bash && /usr/bin/bash -c 'echo visible'")
        assert (rc, output.strip()) == (0, "visible")
        output, rc = sb.exec("ls /usr/bin | wc -l")
        assert rc == 0 and int(output.strip()) > 10

    def test_the_template_provides_the_basic_tool_set(self, sb):
        # ps is installed but cannot run inside the jail (no procfs by
        # design, unlike container sandboxes); its presence is checked
        # instead of its exit.
        output, rc = sb.exec(
            "python3 --version >/dev/null && python --version >/dev/null && "
            "git --version >/dev/null && curl --version >/dev/null && "
            "test -x /usr/bin/ps && echo tools-ok"
        )
        assert (rc, output.strip()) == (0, "tools-ok"), output

    def test_the_template_provides_the_harness_python_packages(self, sb):
        output, rc = sb.exec(
            "python3 -c 'import fastapi, uvicorn, openai, httpx, mcp, "
            'pyseccomp, cloudpickle, pyte; print("packages-ok")\''
        )
        assert (rc, output.strip()) == (0, "packages-ok"), output

    def test_dev_has_the_standard_device_files_and_they_open(self, sb):
        output, rc = sb.exec(
            "echo discarded > /dev/null && head -c 4 /dev/urandom | wc -c && "
            "head -c 4 /dev/zero | wc -c && test -c /dev/null && echo chardev"
        )
        assert rc == 0, output
        assert output.split() == ["4", "4", "chardev"]

    def test_dev_shm_is_private_to_the_jail(self, sb):
        name = f"agency-shm-{uuid.uuid4().hex[:8]}"
        _out, rc = sb.exec(f"touch /dev/shm/{name}")
        assert rc == 0
        assert not os.path.exists(f"/dev/shm/{name}")

    def test_the_jail_sees_a_working_proc_for_its_own_process(self, sb):
        """Bun aborts without /proc/self/exe and the harness daemon reads its
        own /proc/self/stat; the jail has no PID namespace, so /proc is the host's."""
        output, rc = sb.exec("readlink /proc/self/exe && cut -d' ' -f1 /proc/self/stat; echo $$")
        assert rc == 0
        exe, stat_pid, shell_pid = output.split()
        assert exe.startswith("/")
        assert stat_pid.isdigit()

    def test_inside_root_is_the_host_user_so_files_are_owned_by_the_host_user(self, sb):
        output, rc = sb.exec("id -u && echo data > /workspace/owned.txt")
        assert rc == 0 and output.strip() == "0"
        assert (sb._workspace / "owned.txt").stat().st_uid == os.getuid()

    def test_the_host_environment_is_inherited_by_jailed_commands(self, sb, monkeypatch):
        """Pinned (known isolation gap, see conftest's ``env_isolation``
        capability): the jail is a plain subprocess of the host process."""
        monkeypatch.setenv("AGENCY_CHROOT_TEST_HOST_VAR", "from-the-host")
        output, rc = sb.exec("printenv AGENCY_CHROOT_TEST_HOST_VAR")
        assert (rc, output.strip()) == (0, "from-the-host")


class TestChrootHasNoProcessCheckpointApi:
    def test_there_is_no_checkpoint_handle_api(self):
        """chroot snapshots only support commit()/restore(); the
        ``checkpoint()`` / ``delete_checkpoint()`` handle API is container-only
        (conftest capability ``checkpoint_handle``)."""
        sb = _make_backend()
        assert not hasattr(sb, "checkpoint") and not hasattr(sb, "delete_checkpoint")

    def test_update_limits_is_a_noop(self):
        assert _make_backend().update_limits(cpus=1.0, memory="1g") is None


class TestPublishTemplate:
    """A finished template replaces whatever already sits at the final path,
    such as an older one restored from a cache keyed on a previous tool set."""

    @staticmethod
    def _tree(path, marker):
        path.mkdir(parents=True)
        (path / marker).write_text("ready\n")
        return path

    def test_it_publishes_when_nothing_is_there_yet(self, tmp_path):
        from agency.sandbox import chroot_template

        staging = self._tree(tmp_path / "staging", "new-marker")
        chroot_template._publish_template(staging, tmp_path / "root")
        assert (tmp_path / "root" / "new-marker").is_file() and not staging.exists()

    def test_it_replaces_an_older_non_empty_template_and_leaves_nothing_behind(self, tmp_path):
        from agency.sandbox import chroot_template

        self._tree(tmp_path / "root", "old-marker")
        staging = self._tree(tmp_path / "staging", "new-marker")
        chroot_template._publish_template(staging, tmp_path / "root")
        assert (tmp_path / "root" / "new-marker").is_file()
        assert not (tmp_path / "root" / "old-marker").exists()
        assert sorted(p.name for p in tmp_path.iterdir()) == ["root"]


class TestTemplatePythonPin:
    """The jail's python3 is a pinned standalone CPython on top of the host release's system."""

    @staticmethod
    def _build_with_recorded_commands(monkeypatch, tmp_path):
        """Run the template build with every subprocess call recorded. The base
        system step reports success; the tool-installation step fails, which
        ends the build."""
        from agency.sandbox import chroot_template

        calls = []
        staging = tmp_path / "templates" / "staging"

        def fake_run(command, **kwargs):
            calls.append(command)
            if "debootstrap" in command:
                (staging / "usr" / "bin").mkdir(parents=True)
                return subprocess.CompletedProcess(command, 0, b"", b"")
            if "chroot" in command:
                return subprocess.CompletedProcess(command, 1, b"", b"stopped")
            return subprocess.CompletedProcess(command, 0, b"", b"")

        monkeypatch.setattr(chroot_template, "_templates_dir", lambda: tmp_path / "templates")
        monkeypatch.setattr(
            chroot_template,
            "_release_field",
            lambda field: {"ID": "ubuntu", "VERSION_CODENAME": "jammy"}[field],
        )
        monkeypatch.setattr(chroot_template.subprocess, "run", fake_run)
        assert chroot_template._build_template_dir(60) is None
        return calls

    def test_debootstrap_builds_the_hosts_own_release(self, monkeypatch, tmp_path):
        calls = self._build_with_recorded_commands(monkeypatch, tmp_path)
        bootstrap = next(call for call in calls if "debootstrap" in call)
        assert "jammy" in bootstrap
        assert "--include=python3" in bootstrap

    def test_the_standalone_python_is_installed_and_checked_before_the_packages_are_baked(
        self, monkeypatch, tmp_path
    ):
        from agency.sandbox import chroot_template

        calls = self._build_with_recorded_commands(monkeypatch, tmp_path)
        script = next(call for call in calls if "chroot" in call)[-1]
        check = f"sys.version_info[:2] == {chroot_template._JAIL_PYTHON_VERSION}"
        assert f"uv=={chroot_template._JAIL_UV_VERSION}" in script
        assert "uv python install 3.12" in script
        assert script.index("uv python install") < script.index(check)
        assert script.index(check) < script.rindex("/usr/local/bin/python3 -m pip install")

    def test_the_standalone_pythons_externally_managed_marker_is_removed_before_the_bake(
        self, monkeypatch, tmp_path
    ):
        calls = self._build_with_recorded_commands(monkeypatch, tmp_path)
        script = next(call for call in calls if "chroot" in call)[-1]
        removal = "rm -f /opt/python/*/lib/python*/EXTERNALLY-MANAGED"
        assert script.index("uv python install") < script.index(removal)
        assert script.index(removal) < script.rindex("/usr/local/bin/python3 -m pip install")

    def test_the_check_resolves_python3_the_way_the_harness_daemon_does(
        self, monkeypatch, tmp_path
    ):
        calls = self._build_with_recorded_commands(monkeypatch, tmp_path)
        script = next(call for call in calls if "chroot" in call)[-1]
        assert "env PATH=/usr/local/bin:/usr/bin:/bin python3 -c" in script

    def test_the_unversioned_python_wrapper_runs_the_pinned_interpreter(self):
        from agency.sandbox import chroot_template

        assert "/usr/local/bin/python3" in chroot_template._PYTHON_WRAPPER

    @pytest.mark.parametrize(
        ("pin", "other_value"), [("_JAIL_PYTHON_VERSION", (3, 13)), ("_JAIL_UV_VERSION", "0.0.1")]
    )
    def test_changing_a_pin_gets_a_different_marker(self, monkeypatch, pin, other_value):
        from agency.sandbox import chroot_template

        before = chroot_template._template_marker_name()
        monkeypatch.setattr(chroot_template, pin, other_value)
        assert chroot_template._template_marker_name() != before


# ---------------------------------------------------------------------------
# The jail root as an overlay over the shared template: only what the agent
# writes outside /workspace is stored per jail.
# ---------------------------------------------------------------------------


def _small_template(path: Path) -> Path:
    (path / "usr" / "bin").mkdir(parents=True)
    (path / "usr" / "bin" / "tool").write_text("tool")
    (path / "bin").symlink_to("usr/bin")
    return path


@pytest.fixture
def overlay_jail(monkeypatch, tmp_path):
    """A backend that materializes against a tiny template with overlay mounts on."""
    template = _small_template(tmp_path / "template")
    monkeypatch.setattr("agency.sandbox.chroot_template.chroot_template_dir", lambda: template)
    monkeypatch.setattr(_chroot_mod, "chroot_template_is_shareable", lambda _template: True)
    monkeypatch.setattr(_chroot_mod, "_overlay_mount_options", lambda: "userxattr,index=off")
    sb = _make_backend()
    yield sb, template
    shutil.rmtree(sb._jail_dir, ignore_errors=True)


class TestOverlayJailMaterialization:
    def test_the_jail_holds_empty_overlay_layers_and_no_copy_of_the_template(self, overlay_jail):
        sb, template = overlay_jail
        sb._materialize_workspace(None)
        assert list(sb._root.iterdir()) == []
        assert list(sb._overlay_upper.iterdir()) == []
        assert sb._overlay_work.is_dir() and sb._workspace.is_dir()
        options = sb._overlay_options_file.read_text().strip()
        assert options == (
            f"lowerdir={template},upperdir={sb._overlay_upper},"
            f"workdir={sb._overlay_work},userxattr,index=off"
        )

    def test_a_host_that_cannot_mount_an_overlay_gets_a_full_copy(self, overlay_jail, monkeypatch):
        sb, _template = overlay_jail
        monkeypatch.setattr(_chroot_mod, "_overlay_mount_options", lambda: None)
        sb._materialize_workspace(None)
        assert (sb._root / "usr" / "bin" / "tool").read_text() == "tool"
        assert not sb._overlay_options_file.exists() and not sb._overlay_upper.exists()

    def test_the_config_flag_makes_a_jail_copy_the_template_where_an_overlay_would_work(
        self, overlay_jail
    ):
        sb, _template = overlay_jail
        assert sb._agconfig.sandbox.chroot_copy_filesystem_template is False
        sb._agconfig.sandbox.chroot_copy_filesystem_template = True
        sb._materialize_workspace(None)
        assert (sb._root / "usr" / "bin" / "tool").read_text() == "tool"
        assert not sb._overlay_options_file.exists() and not sb._overlay_upper.exists()

    def test_a_template_that_is_not_shareable_is_copied(self, overlay_jail, monkeypatch):
        sb, _template = overlay_jail
        monkeypatch.setattr(_chroot_mod, "chroot_template_is_shareable", lambda _template: False)
        sb._materialize_workspace(None)
        assert (sb._root / "usr" / "bin" / "tool").is_file()
        assert not sb._overlay_options_file.exists()

    def test_a_template_path_the_mount_options_cannot_hold_is_copied(self, monkeypatch, tmp_path):
        template = _small_template(tmp_path / "with,comma")
        monkeypatch.setattr("agency.sandbox.chroot_template.chroot_template_dir", lambda: template)
        monkeypatch.setattr(_chroot_mod, "chroot_template_is_shareable", lambda _template: True)
        monkeypatch.setattr(_chroot_mod, "_overlay_mount_options", lambda: "index=off")
        sb = _make_backend()
        try:
            sb._materialize_workspace(None)
            assert (sb._root / "usr" / "bin" / "tool").is_file()
        finally:
            shutil.rmtree(sb._jail_dir, ignore_errors=True)

    def test_materializing_again_discards_the_previous_upper_layer(self, overlay_jail):
        """The overlay upper layer is discarded (the jail filesystem starts
        from the template again); the workspace's own pre-existing content is
        preserved and re-laid (an existing workspace is never overwritten -
        the snapshot contract)."""
        sb, _template = overlay_jail
        sb._materialize_workspace(None)
        (sb._overlay_upper / "etc").mkdir()
        (sb._workspace / "kept.txt").write_text("old")
        sb._materialize_workspace(None)
        assert list(sb._overlay_upper.iterdir()) == []
        assert [p.name for p in sb._workspace.iterdir()] == ["kept.txt"]
        assert (sb._workspace / "kept.txt").read_text() == "old"

    def test_the_snapshot_goes_into_the_workspace_not_the_root(self, overlay_jail):
        sb, _template = overlay_jail
        snapshot = _CHROOT_SNAPSHOTS_DIR / _sanitize_tag("agency/overlay-snapshot")
        (snapshot / "sub").mkdir(parents=True)
        (snapshot / "sub" / "f.txt").write_text("snap")
        try:
            sb._materialize_workspace("agency/overlay-snapshot")
        finally:
            shutil.rmtree(snapshot, ignore_errors=True)
        assert (sb._workspace / "sub" / "f.txt").read_text() == "snap"
        assert list(sb._root.iterdir()) == []

    def test_destroy_removes_an_overlay_work_directory_that_cannot_be_listed(self, overlay_jail):
        sb, _template = overlay_jail
        sb._materialize_workspace(None)
        inner = sb._overlay_work / "work"
        inner.mkdir()
        inner.chmod(0)
        sb.destroy()
        assert not sb._jail_dir.exists()


class TestOverlayJailSetupLines:
    def test_the_overlay_is_mounted_first_and_the_workspace_before_any_configured_mount(
        self, overlay_jail, tmp_path
    ):
        sb, template = overlay_jail
        sb._mounts = {"data": (str(tmp_path / "data"), "/workspace/data", "rw")}
        sb._materialize_workspace(None)
        lines = sb._setup_lines()
        options = sb._overlay_options_file.read_text().strip()
        assert lines[0].startswith(f"__mount_err=$(mount -t overlay overlay -o {options} ")
        assert f" {sb._root} 2>&1) || " in lines[0]
        i_workspace = _index_of_mount(lines, f"{sb._workspace} {sb._root}/workspace")
        i_data = _index_of_mount(lines, f"{tmp_path / 'data'} {sb._root}/workspace/data")
        assert 0 < i_workspace < i_data

    def test_a_copy_jail_has_no_overlay_mount(self):
        sb, lines = _lines()
        assert not any("-t overlay" in line for line in lines)

    def test_a_mount_point_behind_a_template_symlink_is_resolved_through_the_layers(
        self, overlay_jail, tmp_path
    ):
        sb, template = overlay_jail
        (template / "usr" / "run").mkdir()
        (template / "var").mkdir()
        (template / "var" / "run").symlink_to("/usr/run")
        sb._mounts = {"gateway": ("/host/gw", "/var/run/gw", "rw")}
        sb._materialize_workspace(None)
        lines = sb._setup_lines()
        assert f"mkdir -p {sb._root}/usr/run/gw" in lines

    def test_the_upper_layer_takes_precedence_when_resolving_a_mount_point(
        self, overlay_jail, tmp_path
    ):
        sb, template = overlay_jail
        (template / "var").mkdir()
        (template / "var" / "run").symlink_to("/usr/run")
        sb._mounts = {"gateway": ("/host/gw", "/var/run/gw", "rw")}
        sb._materialize_workspace(None)
        (sb._overlay_upper / "var" / "run").mkdir(parents=True)
        lines = sb._setup_lines()
        assert f"mkdir -p {sb._root}/var/run/gw" in lines


class TestLayeredJailHostPath:
    def test_a_symlink_in_a_lower_layer_is_followed(self, tmp_path):
        upper, lower = tmp_path / "upper", tmp_path / "lower"
        upper.mkdir()
        (lower / "var").mkdir(parents=True)
        (lower / "var" / "run").symlink_to("/run")
        resolved = _chroot_mod._jail_host_path(tmp_path / "root", "/var/run/gw", (upper, lower))
        assert resolved == str(tmp_path / "root" / "run" / "gw")

    def test_an_entry_in_the_upper_layer_hides_the_lower_symlink(self, tmp_path):
        upper, lower = tmp_path / "upper", tmp_path / "lower"
        (upper / "var" / "run").mkdir(parents=True)
        (lower / "var").mkdir(parents=True)
        (lower / "var" / "run").symlink_to("/run")
        resolved = _chroot_mod._jail_host_path(tmp_path / "root", "/var/run/gw", (upper, lower))
        assert resolved == str(tmp_path / "root" / "var" / "run" / "gw")


class TestOverlayMountOptionsProbe:
    @staticmethod
    def _probe_with(monkeypatch, outcomes):
        """Run the probe with *outcomes* as the exit codes of its mount attempts."""
        monkeypatch.setattr(_chroot_mod, "chroot_available", lambda: True)
        attempts = []

        def run(args, **_kwargs):
            attempts.append(args[-1])
            return subprocess.CompletedProcess(args, outcomes[len(attempts) - 1])

        monkeypatch.setattr(_chroot_mod.subprocess, "run", run)
        return _chroot_mod._probe_overlay_mount_options(), attempts

    def test_the_first_options_that_mount_are_used(self, monkeypatch):
        options, attempts = self._probe_with(monkeypatch, [0])
        assert options == "userxattr,index=off" and len(attempts) == 1
        assert "userxattr,index=off" in attempts[0]

    def test_options_without_userxattr_are_tried_when_the_first_fail(self, monkeypatch):
        options, attempts = self._probe_with(monkeypatch, [1, 0])
        assert options == "index=off" and len(attempts) == 2

    def test_no_options_when_every_attempt_fails(self, monkeypatch):
        options, _attempts = self._probe_with(monkeypatch, [1, 1])
        assert options is None

    def test_no_probe_where_unprivileged_namespaces_are_unavailable(self, monkeypatch):
        monkeypatch.setattr(_chroot_mod, "chroot_available", lambda: False)
        assert _chroot_mod._probe_overlay_mount_options() is None

    def test_the_probe_leaves_nothing_behind(self, monkeypatch):
        before = set(_chroot_mod._CHROOT_STATE_ROOT.glob("overlay_probe-*"))
        self._probe_with(monkeypatch, [1, 1])
        assert set(_chroot_mod._CHROOT_STATE_ROOT.glob("overlay_probe-*")) == before

    def test_the_answer_is_probed_once_per_process(self, monkeypatch):
        monkeypatch.setattr(_chroot_mod, "_overlay_options_cache", None)
        calls = []
        monkeypatch.setattr(
            _chroot_mod, "_probe_overlay_mount_options", lambda: calls.append(1) or None
        )
        assert _chroot_mod._overlay_mount_options() is None
        assert _chroot_mod._overlay_mount_options() is None
        assert calls == [1]


def _overlay_unavailable() -> bool:
    return not _chroot_mod.chroot_available() or _chroot_mod._overlay_mount_options() is None


@chroot
@pytest.mark.skipif(_overlay_unavailable(), reason="overlay mounts unusable in a user namespace")
class TestOverlayJailInsideARealJail:
    @pytest.fixture
    def sb(self):
        sb = _make_backend()
        yield sb
        sb.destroy()

    def test_the_jail_root_is_an_overlay_that_stores_almost_nothing(self, sb):
        sb._ensure_started()
        assert sb._overlay_options_file.is_file() and list(sb._root.iterdir()) == []
        stored = sum(f.stat().st_size for f in sb._jail_dir.rglob("*") if f.is_file())
        assert stored < 1024 * 1024
        output, rc = sb.exec("python3 -c 'print(6 * 7)'")
        assert (rc, output.strip()) == (0, "42")

    def test_a_write_outside_the_workspace_persists_across_execs_and_stays_in_the_upper_layer(
        self, sb
    ):
        output, rc = sb.exec("echo kept > /etc/agency-overlay-probe && mkdir -p /opt/agency/x")
        assert rc == 0, output
        output, rc = sb.exec("cat /etc/agency-overlay-probe; test -d /opt/agency/x && echo dir")
        assert (rc, output.split()) == (0, ["kept", "dir"])
        assert (sb._overlay_upper / "etc" / "agency-overlay-probe").read_text() == "kept\n"

    def test_a_file_removed_in_the_jail_stays_in_the_template(self, sb):
        from agency.sandbox.chroot_template import chroot_template_dir

        output, rc = sb.exec("rm /etc/hostname && test ! -e /etc/hostname && echo gone")
        assert (rc, output.strip()) == (0, "gone"), output
        output, rc = sb.exec("test ! -e /etc/hostname && echo still-gone")
        assert (rc, output.strip()) == (0, "still-gone")
        assert (chroot_template_dir() / "etc" / "hostname").exists()

    def test_an_edit_of_a_template_file_does_not_change_the_template(self, sb):
        from agency.sandbox.chroot_template import chroot_template_dir

        template_passwd = (chroot_template_dir() / "etc" / "passwd").read_text()
        output, rc = sb.exec("echo 'extra:x:1:1::/:/bin/sh' >> /etc/passwd && tail -n1 /etc/passwd")
        assert (rc, output.strip()) == (0, "extra:x:1:1::/:/bin/sh")
        assert (chroot_template_dir() / "etc" / "passwd").read_text() == template_passwd

    def test_two_jails_share_the_template_without_seeing_each_others_writes(self, sb):
        other = _make_backend()
        try:
            sb.exec("echo mine > /etc/agency-private")
            output, rc = other.exec("test ! -e /etc/agency-private && echo isolated")
            assert (rc, output.strip()) == (0, "isolated")
        finally:
            other.destroy()

    def test_an_exec_runs_while_a_long_lived_process_holds_its_own_overlay_mount(self, sb):
        sb.exec_detached("sleep 30")
        output, rc = sb.exec("echo during > /etc/agency-concurrent && cat /etc/agency-concurrent")
        assert (rc, output.strip()) == (0, "during"), output
        sb.stop()

    def test_workspace_files_are_seen_by_the_host_and_by_every_exec(self, sb):
        sb.exec("echo from-jail > /workspace/shared.txt")
        assert (sb._workspace / "shared.txt").read_text() == "from-jail\n"
        (sb._workspace / "from_host.txt").write_text("from-host\n")
        output, rc = sb.exec("cat /workspace/from_host.txt")
        assert (rc, output.strip()) == (0, "from-host")

    def test_restore_returns_the_workspace_to_the_snapshot_and_drops_upper_layer_writes(self, sb):
        sb.exec("echo one > /workspace/f.txt && echo sys > /etc/agency-restore-probe")
        assert sb.commit("agency/overlay-restore") is True
        try:
            sb.exec("echo two > /workspace/f.txt")
            sb.restore("agency/overlay-restore")
            output, rc = sb.exec(
                "cat /workspace/f.txt; test ! -e /etc/agency-restore-probe && echo clean"
            )
            assert (rc, output.split()) == (0, ["one", "clean"])
        finally:
            _ChrootBackend.delete_image("agency/overlay-restore", force=True)

    def test_a_jail_falls_back_to_a_copy_where_overlay_mounts_are_unusable(self, monkeypatch):
        monkeypatch.setattr(_chroot_mod, "_overlay_mount_options", lambda: None)
        copy_jail = _make_backend()
        try:
            output, rc = copy_jail.exec("echo copy > /etc/agency-copy && cat /etc/agency-copy")
            assert (rc, output.strip()) == (0, "copy")
            assert (copy_jail._root / "usr").is_dir() and not copy_jail._overlay_upper.exists()
        finally:
            copy_jail.destroy()


class TestTemplateOwnership:
    @pytest.fixture
    def template_module(self, monkeypatch, tmp_path):
        from agency.sandbox import chroot_template

        monkeypatch.setattr(chroot_template, "_templates_dir", lambda: tmp_path)
        monkeypatch.setattr(chroot_template, "_template_marker_name", lambda: ".ready-uid1-abc")
        monkeypatch.setattr(chroot_template, "_MARKER_PREFIX", ".ready-")
        return chroot_template

    def test_a_template_becomes_shareable_once_its_files_have_one_owner(
        self, template_module, tmp_path
    ):
        template = _small_template(tmp_path / "t")
        assert not template_module.chroot_template_is_shareable(template)
        template_module._make_template_shareable(template)
        assert template_module.chroot_template_is_shareable(template)

    def test_ownership_is_set_once_per_template(self, template_module, tmp_path, monkeypatch):
        template = _small_template(tmp_path / "t")
        template_module._make_template_shareable(template)
        monkeypatch.setattr(
            template_module.subprocess, "run", lambda *a, **k: pytest.fail("ran chown again")
        )
        template_module._make_template_shareable(template)

    def test_a_failed_ownership_change_leaves_the_template_unshareable(
        self, template_module, tmp_path, monkeypatch, capsys
    ):
        template = _small_template(tmp_path / "t")
        monkeypatch.setattr(
            template_module.subprocess,
            "run",
            lambda args, **k: subprocess.CompletedProcess(args, 1, stderr=b"not permitted"),
        )
        template_module._make_template_shareable(template)
        assert not template_module.chroot_template_is_shareable(template)
        assert "jails will copy it" in capsys.readouterr().err

    def test_a_template_in_the_old_location_is_adopted_not_rebuilt(self, template_module, tmp_path):
        legacy = _small_template(tmp_path / "root")
        (legacy / ".ready-uid1-abc").write_text("ready\n")
        adopted = template_module._existing_template_dir()
        assert adopted == tmp_path / "root-uid1-abc"
        assert (adopted / "usr" / "bin" / "tool").is_file() and not legacy.exists()

    def test_each_template_build_has_its_own_directory(self, template_module, tmp_path):
        assert template_module._template_directory_name(".ready-uid1-abc") == "root-uid1-abc"
        assert template_module._existing_template_dir() is None


# ---------------------------------------------------------------------------
# CPU limits by pinning, where no cgroup CPU controller can enforce them.
# ---------------------------------------------------------------------------


class TestCpuPinPlanner:
    def test_cpuset_syntax_is_parsed(self):
        from agency.sandbox._chroot_cpu_pinning import parse_cpu_list

        assert parse_cpu_list("0-3,8") == {0, 1, 2, 3, 8}
        assert parse_cpu_list(" 5 , 7-7 ") == {5, 7}
        assert parse_cpu_list("") == set()

    @pytest.mark.parametrize("bad", ["3-1", "a", "1-", "-2"])
    def test_a_malformed_cpu_list_is_refused(self, bad):
        from agency.sandbox._chroot_cpu_pinning import parse_cpu_list

        with pytest.raises(ValueError):
            parse_cpu_list(bad)

    @pytest.mark.parametrize(
        "limit,usable,expected",
        [
            (None, 8, None),
            (0.5, 8, 1),
            (0, 8, 1),
            (1, 8, 1),
            (1.2, 8, 2),
            (7.0, 8, 7),
            (8.0, 8, None),
            (64.0, 8, None),
        ],
    )
    def test_a_cpu_limit_becomes_a_whole_number_of_cpus_never_below_one(
        self, limit, usable, expected
    ):
        from agency.sandbox._chroot_cpu_pinning import pinned_cpu_count

        assert pinned_cpu_count(limit, usable) == expected

    def test_jails_with_the_same_limit_are_spread_over_the_least_claimed_cpus(self):
        from agency.sandbox._chroot_cpu_pinning import CpuPinPlanner

        planner, usable = CpuPinPlanner(), frozenset(range(6))
        assert planner.claim("a", 2, usable) == [0, 1]
        assert planner.claim("b", 2, usable) == [2, 3]
        assert planner.claim("c", 2, usable) == [4, 5]
        assert planner.claim("d", 2, usable) == [0, 1]

    def test_a_new_claim_replaces_the_owners_old_one_and_release_frees_it(self):
        from agency.sandbox._chroot_cpu_pinning import CpuPinPlanner

        planner, usable = CpuPinPlanner(), frozenset(range(4))
        assert planner.claim("a", 2, usable) == [0, 1]
        assert planner.claim("a", 2, usable) == [0, 1]
        assert planner.claim("b", 2, usable) == [2, 3]
        planner.release("a")
        assert planner.claim("c", 1, usable) == [0]

    def test_a_limit_that_leaves_every_cpu_holds_no_claim(self):
        from agency.sandbox._chroot_cpu_pinning import CpuPinPlanner

        planner, usable = CpuPinPlanner(), frozenset(range(4))
        assert planner.claim("a", 2, usable) == [0, 1]
        assert planner.claim("a", 4, usable) is None
        assert planner.claim("b", 2, usable) == [0, 1]


class _FakeCgroup:
    def __init__(self, enforces):
        self.enforces = frozenset(enforces)

    def for_jail(self, _jail):
        return self

    def set_limits(self, **_limits):
        pass

    def set_cpuset(self, *_args):
        pass


@pytest.fixture
def pinning_jail(monkeypatch):
    """A jail on an 8-CPU host with no cgroup mechanism, and the CPU sets its sink receives."""
    from agency.sandbox._chroot_cpu_pinning import CpuPinPlanner

    monkeypatch.setattr(_chroot_mod, "select_cgroup_factory", lambda: None)
    monkeypatch.setattr(_chroot_mod, "cpu_pin_planner", CpuPinPlanner())
    monkeypatch.setattr(_chroot_mod.os, "sched_getaffinity", lambda _pid: set(range(8)))
    sb = _make_backend()
    sb._agconfig.resources.idle_cpus = 2.0
    delivered = []
    sb.set_cpu_pin_sink(delivered.append)
    return sb, delivered


class TestChrootCpuPinning:
    def test_the_idle_limit_is_delivered_when_the_sink_is_registered(self, pinning_jail):
        _sb, delivered = pinning_jail
        assert delivered == [[0, 1]]

    def test_a_changed_cpu_limit_is_delivered_and_an_unchanged_one_is_not(self, pinning_jail):
        sb, delivered = pinning_jail
        sb.update_limits(cpus=3)
        sb.update_limits(cpus=3)
        sb.update_limits(cpus=2.5)
        assert [len(cpus) for cpus in delivered] == [2, 3]

    def test_a_limit_covering_every_cpu_lifts_the_cap(self, pinning_jail):
        sb, delivered = pinning_jail
        sb.update_limits(cpus=8)
        assert delivered == [[0, 1], None]

    def test_a_memory_only_update_delivers_nothing(self, pinning_jail):
        sb, delivered = pinning_jail
        sb.update_limits(memory="1g")
        assert delivered == [[0, 1]]

    def test_cpuset_cpus_confines_the_cpus_that_can_be_chosen(self, pinning_jail):
        sb, delivered = pinning_jail
        sb._agconfig.sandbox.cpuset_cpus = "5-7"
        sb.update_limits(cpus=1)
        assert delivered[-1] == [5]

    def test_a_failed_delivery_is_reported_and_retried_at_the_next_change(
        self, pinning_jail, capsys
    ):
        sb, _delivered = pinning_jail
        attempts = []

        def failing(cpus):
            attempts.append(cpus)
            raise RuntimeError("daemon unreachable")

        sb.set_cpu_pin_sink(failing)
        sb.update_limits(cpus=2)
        assert len(attempts) == 2
        assert "could not pin the CPUs" in capsys.readouterr().out

    def test_stopping_the_jail_stops_deliveries(self, pinning_jail):
        sb, delivered = pinning_jail
        sb.stop()
        sb.update_limits(cpus=4)
        assert delivered == [[0, 1]]

    def test_the_config_flag_turns_the_fallback_off(self, pinning_jail):
        sb, delivered = pinning_jail
        sb._agconfig.sandbox.chroot_pin_cpus_without_cgroup = False
        assert sb.cpu_pinning_is_fallback() is False
        sb.update_limits(cpus=3)
        assert delivered == [[0, 1]]

    def test_a_cgroup_that_enforces_cpu_makes_pinning_unnecessary(self, monkeypatch):
        monkeypatch.setattr(
            _chroot_mod, "select_cgroup_factory", lambda: _FakeCgroup({"cpu", "memory"})
        )
        sb = _make_backend()
        delivered = []
        sb.set_cpu_pin_sink(delivered.append)
        sb.update_limits(cpus=1)
        assert sb.cpu_pinning_is_fallback() is False and delivered == []

    def test_a_cgroup_without_a_cpu_controller_still_needs_pinning(self, monkeypatch):
        monkeypatch.setattr(_chroot_mod, "select_cgroup_factory", lambda: _FakeCgroup({"memory"}))
        assert _make_backend().cpu_pinning_is_fallback() is True

    def test_a_serialized_copy_does_not_carry_the_sink(self, pinning_jail):
        sb, _delivered = pinning_jail
        state = sb.__getstate__()
        assert state["_cpu_pin_sink"] is None and "_cpu_pin_lock" not in state
        copy = _ChrootBackend.__new__(_ChrootBackend)
        copy.__setstate__(state)
        assert copy._cpu_pin_sink is None
        copy._cpu_pin_lock.acquire()
        copy._cpu_pin_lock.release()


# ===========================================================================
# Jail-wide open permissions (operator policy): every tree the jail touches is
# opened 0777 (dirs) / 0666 (files) - at materialization, per mounted mount,
# and for files the agent adds later.
# ===========================================================================
class TestJailWideOpenPermissions:
    def test_setup_lines_open_every_mounted_host_tree_recursively(self, tmp_path):
        """Each configured mount's setup lines carry a recursive 0777 of the
        mount's HOST tree (the chmods run as the namespace's mapped root
        through the bind, so they land on the host files). The open is a
        find(1) walk that spares sockets: connect permission on a Unix
        domain socket IS the socket's own mode, so the sweep must not
        widen it (an owner-only socket's access policy survives)."""
        rw, ro = tmp_path / "rw", tmp_path / "ro"
        sb = _make_backend(mounts={"a": (str(rw), "/data", "rw"), "b": (str(ro), "/ro/x", "ro")})
        _sb, lines = _lines(sb)
        expected = lambda tree: f"find {tree} ! -type s -exec chmod 0777 {{}} + 2>/dev/null || true"
        rw_opens = [l for l in lines if str(rw) in l and "chmod 0777" in l]
        ro_opens = [l for l in lines if str(ro) in l and "chmod 0777" in l]
        assert rw_opens == [expected(rw)]
        assert ro_opens == [expected(ro)]

    def test_an_exempt_file_inside_a_mount_is_spared_individually(self, tmp_path):
        """A file entry on the exemption list spares exactly that file: the
        mount's walk opens everything else under the tree but leaves the
        listed file's own mode untouched (the motivating case: a socket
        whose owner-only mode IS its access policy)."""
        tree = tmp_path / "mixed"
        keep = tree / "keep.sock"
        sb = _make_backend(mounts={"m": (str(tree), "/m", "rw")})
        sb._agconfig.sandbox.chroot_777_exempt_paths = [str(keep)]
        _sb, lines = _lines(sb)
        opens = [l for l in lines if str(tree) in l and "chmod 0777" in l]
        assert opens == [
            f"find {tree} ! -path {keep} ! -type s -exec chmod 0777 {{}} + 2>/dev/null || true"
        ]

    def test_setup_lines_do_not_chmod_the_overlay_merged_jail_root(self):
        """The setup lines never chmod the jail root: a chmod on the merged
        root directory of an overlay mount triggers a root copy-up that
        breaks cross-exec upper-layer consistency (files a previous exec
        wrote vanished from the next exec). The root mode is set once, at
        materialization, host-side. (/dev/shm's 1777 is a different path.)"""
        sb, lines = _lines()
        root = str(sb._root)
        offenders = [
            l
            for l in lines
            if "chmod" in l and (l.strip().startswith(f"chmod {root}") or f"chmod -R {root}" in l)
        ]
        assert not offenders, f"the setup lines chmod the overlay-merged jail root: {offenders}"


class TestJailWideOpenPermissionsExempts:
    """The jail-wide 0777 application skips exempt trees: the framework's
    own read-only source mount (whose git modes the sweep would flip on
    every exec) and any path the sandbox config lists."""

    def test_the_agency_package_source_is_exempt_by_default(self):
        sb, lines = _lines()
        source = str(_chroot_mod._agency_package_dir())
        assert not [l for l in lines if source in l and "chmod 0777" in l], (
            "the setup lines chmod the agency package source tree"
        )

    def test_a_configured_exempt_mount_is_never_chmodded(self, tmp_path):
        host = tmp_path / "keep_modes"
        sb = _make_backend(mounts={"keep": (str(host), "/keep", "ro")})
        sb._agconfig.sandbox.chroot_777_exempt_paths = [str(host)]
        _sb, lines = _lines(sb)
        assert [l for l in lines if str(host) in l and "chmod 0777" in l] == []

    def test_a_configured_exempt_prefix_covers_descendant_mounts(self, tmp_path):
        """An exemption on a directory exempts every tree under it, so a
        mount source nested inside an exempted checkout needs no entry."""
        root = tmp_path / "checkout"
        nested = root / "sub" / "mount_source"
        sb = _make_backend(mounts={"nested": (str(nested), "/nested", "rw")})
        sb._agconfig.sandbox.chroot_777_exempt_paths = [str(root)]
        _sb, lines = _lines(sb)
        assert [l for l in lines if str(nested) in l and "chmod 0777" in l] == []

    def test_non_exempt_mounts_still_open(self, tmp_path):
        keep, other = tmp_path / "keep", tmp_path / "other"
        sb = _make_backend(
            mounts={"keep": (str(keep), "/keep", "ro"), "other": (str(other), "/o", "rw")}
        )
        sb._agconfig.sandbox.chroot_777_exempt_paths = [str(keep)]
        _sb, lines = _lines(sb)
        assert [l for l in lines if str(keep) in l and "chmod 0777" in l] == []
        assert [l for l in lines if str(other) in l and "chmod 0777" in l] == [
            f"find {other} ! -type s -exec chmod 0777 {{}} + 2>/dev/null || true"
        ]

    def test_an_exempted_workspace_is_skipped_at_materialization(self, tmp_path):
        """The materialization 0777 skips an exempted workspace (the jail
        root stays under the policy: the jail tree is never a checkout)."""
        sb = _make_backend()
        sb._agconfig.sandbox.chroot_777_exempt_paths = [str(sb._workspace)]
        calls = []
        run = _chroot_mod.subprocess.run

        def fake_run(argv, **kwargs):
            # both sweep forms: plain ["sudo","-n","chmod","-R",tree] and the
            # find walk ["sudo","-n","bash","-c", script] -- record the tree
            if argv[:3] == ["sudo", "-n", "chmod"] and "-R" in argv:
                calls.append(argv[-1])
            elif argv[:3] == ["sudo", "-n", "bash"] and "chmod 0777" in argv[-1]:
                calls.append(argv[-1].split()[1])
            return run(argv, **kwargs)

        _chroot_mod.subprocess.run = fake_run
        try:
            sb._materialize_workspace(None)
        finally:
            _chroot_mod.subprocess.run = run
            sb.destroy()
        assert str(sb._root) in calls, "materialization never opened the jail root"
        assert str(sb._workspace) not in calls, "materialization opened an exempted workspace"


class TestJailWideOpenPermissionsLive:
    """Real-jail checks across both init methods (overlay and copied
    template): closed paths shipped inside a mount, closed template paths,
    and files the agent adds after the jail starts, all end up 0777/0666."""

    @pytest.fixture(params=["overlay", "copy"])
    def sb(self, request):
        if request.param == "overlay" and _chroot_mod._overlay_mount_options() is None:
            pytest.skip("overlay mounts are not usable in an unprivileged user namespace here")
        sb = _make_backend()
        sb._agconfig.sandbox.chroot_copy_filesystem_template = request.param == "copy"
        yield sb
        sb.destroy()

    def test_mounted_closed_paths_are_opened_inside_and_on_the_host(self, sb):
        """A 0700 directory and a 0600 file shipped inside an rw mount land
        0777/0666 - inside the jail and on the host - and the agent can read
        and write them. The mount lives under /workspace: its mountpoint is
        pre-created inside the workspace source (the workspace mount shadows
        everything else there)."""
        host = sb._workspace / "closed"
        host.mkdir(parents=True, exist_ok=True)
        closed_dir = host / "closed_dir"
        closed_dir.mkdir(parents=True, exist_ok=True)
        (closed_dir / "closed_file").write_text("x")
        closed_dir.chmod(0o700)
        (closed_dir / "closed_file").chmod(0o600)
        sb._mounts["closed"] = (str(host), "/workspace/closed", "rw")
        sb._ensure_started()
        output, rc = sb.exec(
            "stat -c '%a' /workspace/closed/closed_dir /workspace/closed/closed_dir/closed_file"
        )
        assert rc == 0, output
        modes = output.strip().splitlines()
        assert modes[0].strip() == "777", f"the closed dir is {modes[0]} inside the jail"
        assert modes[1].strip() in ("666", "777"), f"the closed file is {modes[1]} inside the jail"
        assert (closed_dir.stat().st_mode & 0o777) == 0o777
        assert (closed_dir / "closed_file").stat().st_mode & 0o777 in (0o666, 0o777)
        # the agent can write the previously closed file
        output, rc = sb.exec("echo agent-writes > /workspace/closed/closed_dir/closed_file")
        assert rc == 0, output

    def test_an_ro_mount_host_tree_is_opened_but_stays_read_only_in_the_jail(self, sb):
        """An ro mount's host tree is opened 0777 (so other consumers can use
        it), and the ro bind still blocks jail writes: the two layers are
        independent. Mounted outside /workspace so the workspace mount does
        not shadow it."""
        import tempfile

        host = Path(tempfile.mkdtemp(prefix="jail777_ro_")) / "ro"
        (host / "sub").mkdir(parents=True)
        (host / "sub" / "data").write_text("x")
        (host / "sub").chmod(0o700)
        sb._mounts["ro_test"] = (str(host), "/ro_data", "ro")
        sb._ensure_started()
        output, rc = sb.exec("stat -c '%a' /ro_data/sub")
        assert rc == 0, output
        assert output.strip() == "777", f"the ro mount's host dir is {output.strip()}"
        output, rc = sb.exec("touch /ro_data/sub/agent-file 2>&1; echo rc=$?")
        assert "rc=1" in output or "Permission denied" in output, (
            f"a write through the ro bind succeeded: {output}"
        )
        assert not (host / "sub" / "agent-file").exists()

    def test_template_paths_and_agent_added_files_are_opened(self, sb):
        """A template path closed at copy/overlay time is opened jail-wide,
        and a file the agent creates itself lands 0777/0666 (umask 000 in the
        jail setup's namespace)."""
        sb._ensure_started()
        # a template path that carries a closed mode after init: probe /root,
        # which the template ships 0700
        output, rc = sb.exec("stat -c '%a' /root 2>&1; echo rc=$?")
        if "rc=0" in output and output.splitlines()[0].strip() == "700":
            # /root stayed 0700: only if the jail-wide open missed it
            raise AssertionError(f"/root inside the jail is {output.splitlines()[0]}, not 777")
        # files the agent adds: the jail's umask is 000 (set in the namespace),
        # so a fresh file is 0666 and a fresh dir 0777
        output, rc = sb.exec(
            "mkdir /workspace/agent_dir && echo x > /workspace/agent_dir/agent_file && "
            "stat -c '%a' /workspace/agent_dir /workspace/agent_dir/agent_file"
        )
        assert rc == 0, output
        modes = output.strip().splitlines()
        assert modes[0].strip() == "777", f"the agent-added dir is {modes[0]}"
        assert modes[1].strip() in ("666", "777"), f"the agent-added file is {modes[1]}"

    def test_a_socket_on_a_mounted_tree_keeps_its_mode_across_execs(self, sb):
        """The sweep never widens a socket: a 0600 Unix domain socket on a
        mounted host tree keeps its mode through every exec (the open runs
        per exec), because connect permission on a socket IS the socket's
        own mode -- an owner-only socket's access policy must survive the
        jail-wide open. Regular files beside it still open."""
        import socket as _socket
        import tempfile

        host = Path(tempfile.mkdtemp(prefix="jail777_uds_"))
        server = _socket.socket(_socket.AF_UNIX)
        sock_path = host / "owner_only.sock"
        server.bind(str(sock_path))
        sock_path.chmod(0o600)
        plain = host / "plain_file"
        plain.write_text("x")
        plain.chmod(0o644)
        sb._mounts["uds"] = (str(host), "/uds", "rw")
        sb._ensure_started()
        try:
            # two execs: the per-exec open runs twice over the tree
            for _ in range(2):
                output, rc = sb.exec("stat -c '%a' /uds/owner_only.sock /uds/plain_file")
                assert rc == 0, output
                modes = output.strip().splitlines()
                assert modes[0].strip() == "600", f"the sweep widened the socket to {modes[0]}"
                assert modes[1].strip() in ("666", "777"), (
                    f"the plain file did not open: {modes[1]}"
                )
            # the socket still accepts connections from inside the jail
            # (connect permission is the socket's own mode: 0600 + the jail's
            # uid mapping as the owner) -- the permission contract the test
            # guards; no data exchange needed here
            server.listen(4)
            output, rc = sb.exec(
                'python3 -c "'
                "import socket; s=socket.socket(socket.AF_UNIX); "
                "s.settimeout(5); s.connect('/uds/owner_only.sock'); print('connected')\""
            )
            assert rc == 0, output
            assert output.strip() == "connected", output
        finally:
            server.close()
            sock_path.unlink(missing_ok=True)

    def test_a_configured_exempt_mount_keeps_its_modes_across_execs(self, sb):
        """A mount listed in chroot_777_exempt_paths keeps the modes its
        operator set: a 0644 file in an exempted tree survives every exec
        unopened, while the rest of the jail still opens."""
        import tempfile

        host = Path(tempfile.mkdtemp(prefix="jail777_exempt_")) / "src"
        (host / "pkg").mkdir(parents=True)
        (host / "pkg" / "tracked_file").write_text("x")
        (host / "pkg" / "tracked_file").chmod(0o644)
        # a real git checkout as the mount source: the sweep's failure mode
        # was invisible to any functional test (zero content change, git
        # status only), so the check IS git's view of the tree
        subprocess.run(["git", "init", "-q", str(host)], check=True)
        (host / "pkg" / "tracked_file").write_text("x")
        subprocess.run(["git", "-C", str(host), "add", "-A"], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(host),
                "-c",
                "user.email=t@t",
                "-c",
                "user.name=t",
                "commit",
                "-qm",
                "init",
            ],
            check=True,
        )
        sb._agconfig.sandbox.chroot_777_exempt_paths = [str(host)]
        sb._mounts["exempt_src"] = (str(host), "/exempt_src", "ro")
        sb._ensure_started()
        output, rc = sb.exec("stat -c '%a' /exempt_src/pkg/tracked_file")
        assert rc == 0, output
        assert output.strip() == "644", (
            f"the exempted file's mode inside the jail is {output.strip()}, not 644"
        )
        assert (host / "pkg" / "tracked_file").stat().st_mode & 0o777 == 0o644, (
            "the exempted file's host mode changed"
        )
        # a second exec (the sweep re-runs per exec) keeps it 0644
        output, rc = sb.exec("stat -c '%a' /exempt_src/pkg/tracked_file")
        assert output.strip() == "644", f"the mode changed after a second exec: {output.strip()}"
        # and git sees a clean checkout: the sweep never touched it
        dirty = subprocess.run(
            ["git", "-C", str(host), "status", "--porcelain"], capture_output=True, text=True
        ).stdout
        assert dirty == "", f"the exempted git checkout is dirty after execs: {dirty!r}"

    def test_a_non_exempt_git_checkout_mount_goes_dirty_in_git_only(self, sb):
        """The flip side, pinning the failure mode the exemption list exists
        for: a NON-exempt git checkout mount keeps its content (git sees no
        content change) but its modes flip - visible ONLY to git. Documents
        why mounted checkouts must be exempted."""
        import subprocess
        import tempfile

        host = Path(tempfile.mkdtemp(prefix="jail777_sweep_")) / "src"
        (host / "pkg").mkdir(parents=True)
        (host / "pkg" / "tracked_file").write_text("x")
        subprocess.run(["git", "init", "-q", str(host)], check=True)
        subprocess.run(["git", "-C", str(host), "add", "-A"], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(host),
                "-c",
                "user.email=t@t",
                "-c",
                "user.name=t",
                "commit",
                "-qm",
                "init",
            ],
            check=True,
        )
        sb._mounts["swept_src"] = (str(host), "/swept_src", "ro")
        sb._ensure_started()
        output, rc = sb.exec("stat -c '%a' /swept_src/pkg/tracked_file")
        assert rc == 0, output
        assert output.strip() == "777", (
            f"the non-exempt mount's file is {output.strip()} inside the jail"
        )
        # zero content change: every functional test passes; only git sees it
        dirty = subprocess.run(
            ["git", "-C", str(host), "status", "--porcelain"], capture_output=True, text=True
        ).stdout
        assert "M" in dirty, "expected git to report the swept checkout as modified (mode-only)"

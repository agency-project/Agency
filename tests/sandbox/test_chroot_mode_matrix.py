"""The chroot backend in every combination of its two independent choices.

Filesystem: an overlay over the shared template, or a full copy of it (the
``chroot_copy_filesystem_template`` config flag). CPU control: a cgroup, or -- where no
cgroup CPU controller exists -- pinning the daemon's traced processes to a set of CPUs
(``chroot_pin_cpus_without_cgroup``). Every test here runs in a real jail, once per
combination, so a change to one choice cannot quietly break the other.

Pinning is observed the way the daemon applies it: a real Harness Manager serves its socket
in this process, the jail's pin sink sends to it, and a process launched under the tracer
reports the CPUs it may run on.
"""

from __future__ import annotations

import os
import shutil
import sys
import uuid
from pathlib import Path

import pytest

import agency.sandbox._chroot_cgroup as cg
import agency.sandbox.chroot as chroot_module
from agency.sandbox._chroot_cpu_pinning import cpu_pin_planner
from agency.sandbox.chroot import _CHROOT_SNAPSHOTS_DIR, _ChrootBackend, _sanitize_tag
from tests.sandbox.conftest import make_backend

pytestmark = pytest.mark.usefixtures("chroot_required")

_USABLE_CPUS = len(os.sched_getaffinity(0))
_IDLE_CPUS = 2


@pytest.fixture(params=["overlay", "copy"])
def filesystem_mode(request):
    if request.param == "overlay" and chroot_module._overlay_mount_options() is None:
        pytest.skip("overlay mounts are not usable in an unprivileged user namespace here")
    return request.param


@pytest.fixture
def daemon_socket_client():
    """A real Harness Manager serving a real socket, and a client for it, in this process."""
    from agency.engine.clients import HarnessInteractionClient
    from agency.harness.daemon import HarnessManager

    socket_dir = Path(f"/tmp/agency-matrix-{uuid.uuid4().hex[:8]}")
    socket_dir.mkdir(parents=True)
    manager = HarnessManager(
        str(socket_dir / "sandbox.sock"),
        str(socket_dir / "host.sock"),
        "matrix-agent",
        "claude_code",
        attempt_handler=lambda request: None,
        harness_api_port=0,
    )
    manager.start()
    client = HarnessInteractionClient(str(socket_dir / "sandbox.sock"), timeout_s=5.0)
    try:
        yield client
    finally:
        client.close()
        manager.stop()
        shutil.rmtree(socket_dir, ignore_errors=True)


@pytest.fixture(params=["cgroup", "ptrace_pinning"])
def cpu_mode(request, monkeypatch):
    cg.reset_cgroup_factory_for_tests()
    if request.param == "cgroup":
        factory = cg.select_cgroup_factory()
        if factory is None or "cpu" not in factory.for_jail("probe-cpu-enforcement").enforces:
            pytest.fail("no usable cgroup CPU controller for the chroot backend on this host")
    else:
        request.getfixturevalue("ptrace_required")
        if _USABLE_CPUS <= _IDLE_CPUS:
            pytest.skip(f"pinning to {_IDLE_CPUS} CPUs needs more than {_USABLE_CPUS} usable CPUs")
        monkeypatch.setattr(chroot_module, "select_cgroup_factory", lambda: None)
    yield request.param
    cg.reset_cgroup_factory_for_tests()


@pytest.fixture
def jail(filesystem_mode, cpu_mode, request):
    backend = make_backend("chroot")
    backend._agconfig.sandbox.chroot_copy_filesystem_template = filesystem_mode == "copy"
    backend._agconfig.resources.idle_cpus = float(_IDLE_CPUS)
    if cpu_mode == "ptrace_pinning":
        client = request.getfixturevalue("daemon_socket_client")
        backend.set_cpu_pin_sink(client.set_cpu_affinity)
    yield backend
    backend.destroy()


class _AllowPolicy:
    def check(self, _ag, _event):
        return True


def _traced_cpu_count() -> int:
    """How many CPUs a process launched under the daemon's tracer may run on."""
    from agency.configs.agconfig import agconfig
    from agency.harness.ptrace.supervisor import agProxyPtrace

    config = agconfig()
    config.ptrace.time_control = False
    config.ptrace.cpu_pinning = True
    script = "import os; print(len(os.sched_getaffinity(0)))"
    handle = agProxyPtrace(config).launch([sys.executable, "-c", script], {}, policy=_AllowPolicy())
    stdout, stderr, returncode = handle.wait(timeout=60)
    assert returncode == 0, stderr
    return int(stdout)


def _cpus_the_jail_is_capped_to(jail, cpu_mode) -> float:
    """The CPU cap in force, read from whichever mechanism applies it."""
    if cpu_mode == "cgroup":
        return jail._cgroup_driver().read_limits()["cpus"]
    return _traced_cpu_count()


@pytest.fixture(autouse=True)
def _no_cap_left_behind():
    yield
    from agency.harness.ptrace.cpu_affinity import cpu_affinity_cap

    cpu_affinity_cap.set_allowed(None)


class TestWhichMechanismControlsCpu:
    def test_pinning_is_the_fallback_only_without_a_cgroup_cpu_controller(self, jail, cpu_mode):
        jail.exec("true")
        assert jail.cpu_pinning_is_fallback() is (cpu_mode == "ptrace_pinning")

    def test_the_idle_cpu_limit_is_in_force_from_the_start(self, jail, cpu_mode):
        jail.exec("true")
        assert _cpus_the_jail_is_capped_to(jail, cpu_mode) == _IDLE_CPUS

    def test_a_changed_cpu_limit_replaces_the_previous_one(self, jail, cpu_mode):
        jail.exec("true")
        jail.update_limits(cpus=1)
        assert _cpus_the_jail_is_capped_to(jail, cpu_mode) == 1
        jail.update_limits(cpus=2)
        assert _cpus_the_jail_is_capped_to(jail, cpu_mode) == 2

    def test_a_fractional_limit_is_enforced_as_far_as_the_mechanism_can(self, jail, cpu_mode):
        jail.exec("true")
        jail.update_limits(cpus=1.5)
        assert _cpus_the_jail_is_capped_to(jail, cpu_mode) == (1.5 if cpu_mode == "cgroup" else 2)

    def test_the_mechanism_not_in_use_is_never_engaged(self, jail, cpu_mode):
        jail.exec("true")
        jail.update_limits(cpus=1)
        if cpu_mode == "cgroup":
            assert jail._cpu_pin_sink is None and jail._cpu_pin_delivered is not None
        else:
            assert jail._cgroup_driver() is None


class TestJailFilesystemUnderEachCpuControl:
    def test_system_writes_persist_across_commands_and_stay_out_of_the_template_and_host(
        self, jail
    ):
        from agency.sandbox.chroot_template import chroot_template_dir

        output, rc = jail.exec("echo kept > /etc/agency-matrix-probe && mkdir -p /opt/matrix/x")
        assert rc == 0, output
        output, rc = jail.exec("cat /etc/agency-matrix-probe; test -d /opt/matrix/x && echo dir")
        assert (rc, output.split()) == (0, ["kept", "dir"])
        assert not (chroot_template_dir() / "etc" / "agency-matrix-probe").exists()
        assert not os.path.lexists("/etc/agency-matrix-probe")

    def test_a_template_file_can_be_edited_and_deleted_inside_the_jail_only(self, jail):
        from agency.sandbox.chroot_template import chroot_template_dir

        template_passwd = (chroot_template_dir() / "etc" / "passwd").read_text()
        output, rc = jail.exec("echo 'extra:x:1:1::/:/bin/sh' >> /etc/passwd && rm /etc/hostname")
        assert rc == 0, output
        output, rc = jail.exec("tail -n1 /etc/passwd; test ! -e /etc/hostname && echo removed")
        assert (rc, output.split("\n")[:2]) == (0, ["extra:x:1:1::/:/bin/sh", "removed"])
        assert (chroot_template_dir() / "etc" / "passwd").read_text() == template_passwd
        assert (chroot_template_dir() / "etc" / "hostname").exists()

    def test_two_jails_do_not_see_each_others_writes(self, jail, filesystem_mode):
        other = make_backend("chroot")
        other._agconfig.sandbox.chroot_copy_filesystem_template = filesystem_mode == "copy"
        try:
            jail.exec("echo mine > /etc/agency-private")
            output, rc = other.exec("test ! -e /etc/agency-private && echo isolated")
            assert (rc, output.strip()) == (0, "isolated")
        finally:
            other.destroy()

    def test_workspace_files_are_shared_with_the_host_and_every_command(self, jail):
        jail.exec("echo from-jail > /workspace/shared.txt")
        assert (jail._workspace / "shared.txt").read_text() == "from-jail\n"
        (jail._workspace / "from_host.txt").write_text("from-host\n")
        output, rc = jail.exec("cat /workspace/from_host.txt")
        assert (rc, output.strip()) == (0, "from-host")

    def test_a_long_lived_process_and_a_new_command_share_the_jail(self, jail):
        jail.exec_detached("sleep 30")
        assert jail.get_live_pids()
        output, rc = jail.exec("echo during > /etc/agency-concurrent && cat /etc/agency-concurrent")
        assert (rc, output.strip()) == (0, "during"), output
        jail.stop()
        assert not jail.get_live_pids()

    def test_a_mount_under_the_workspace_and_one_behind_a_template_symlink(
        self, filesystem_mode, tmp_path
    ):
        data, run = tmp_path / "data", tmp_path / "gateway"
        data.mkdir()
        run.mkdir()
        (data / "d.txt").write_text("data\n")
        (run / "g.txt").write_text("gateway\n")
        jail = make_backend(
            "chroot",
            mounts={
                "data": (str(data), "/workspace/data", "rw"),
                "gateway": (str(run), "/var/run/agency_gw", "ro"),
            },
        )
        jail._agconfig.sandbox.chroot_copy_filesystem_template = filesystem_mode == "copy"
        try:
            output, rc = jail.exec(
                "cat /workspace/data/d.txt /var/run/agency_gw/g.txt /run/agency_gw/g.txt"
            )
            assert (rc, output.split()) == (0, ["data", "gateway", "gateway"]), output
            jail.exec("echo written > /workspace/data/new.txt")
            assert (data / "new.txt").read_text() == "written\n"
            output, rc = jail.exec("echo nope > /var/run/agency_gw/new.txt")
            assert rc != 0 and not (run / "new.txt").exists()
        finally:
            jail.destroy()

    def test_a_snapshot_restores_the_workspace_and_discards_system_writes(self, jail, cpu_mode):
        jail.exec("echo one > /workspace/f.txt && echo sys > /etc/agency-restore-probe")
        jail.update_limits(cpus=1)
        assert jail.commit("agency/matrix-restore") is True
        try:
            jail.exec("echo two > /workspace/f.txt")
            jail.restore("agency/matrix-restore")
            output, rc = jail.exec(
                "cat /workspace/f.txt; test ! -e /etc/agency-restore-probe && echo clean"
            )
            assert (rc, output.split()) == (0, ["one", "clean"])
            assert _cpus_the_jail_is_capped_to(jail, cpu_mode) == 1
        finally:
            _ChrootBackend.delete_image("agency/matrix-restore", force=True)
            assert not (_CHROOT_SNAPSHOTS_DIR / _sanitize_tag("agency/matrix-restore")).exists()

    def test_a_background_process_is_tracked_whichever_way_cpu_is_controlled(self, jail):
        jail.exec_detached("sleep 60")
        assert jail.get_live_pids()
        assert jail._has_pending_background_work() is True


class TestEachFilesystemModeBuildsTheJailItPromises:
    def test_the_layout_on_disk_matches_the_mode(self, jail, filesystem_mode):
        jail.exec("true")
        assert jail._overlay_options_file.exists() is (filesystem_mode == "overlay")
        assert jail._overlay_upper.exists() is (filesystem_mode == "overlay")
        assert (jail._root / "usr").is_dir() is (filesystem_mode == "copy")
        assert jail._workspace.is_dir()

    def test_an_overlay_jail_stores_almost_nothing_and_a_copy_jail_stores_the_template(
        self, jail, filesystem_mode
    ):
        from agency.sandbox.chroot_template import chroot_template_dir

        jail.exec("true")
        stored = sum(f.stat().st_size for f in jail._jail_dir.rglob("*") if f.is_file())
        template = sum(f.stat().st_size for f in chroot_template_dir().rglob("*") if f.is_file())
        if filesystem_mode == "overlay":
            assert stored < 1024 * 1024
        else:
            assert stored > template // 2

    def test_destroy_removes_the_jail_and_releases_its_cpu_control(self, jail, cpu_mode):
        jail.exec("true")
        jail.update_limits(cpus=1)
        jail.destroy()
        assert not jail._jail_dir.exists()
        if cpu_mode == "cgroup":
            assert jail._cgroup is None
        else:
            assert jail._cpu_pin_sink is None
            assert jail._name not in cpu_pin_planner._claims

    def test_a_python_program_runs_in_the_jail(self, jail):
        output, rc = jail.exec("python3 -c 'print(6 * 7)'")
        assert (rc, output.strip()) == (0, "42")

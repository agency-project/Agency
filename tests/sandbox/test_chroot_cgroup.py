"""Tests for per-jail cgroup resource control in the chroot backend
(agency.sandbox._chroot_cgroup and its wiring in _ChrootBackend).

Driver logic is checked against fake cgroup trees under tmp_path, so it runs
on any host. The ``@live`` tests enter a real jail and only run where a cgroup
mechanism is usable (delegated v2, systemd user manager, or writable v1).
"""

from __future__ import annotations

import contextlib
import os
import shlex
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import agency.sandbox._chroot_cgroup as cg
from tests.sandbox.conftest import make_backend


@pytest.fixture(autouse=True)
def _fresh_factory():
    cg.reset_cgroup_factory_for_tests()
    yield
    cg.reset_cgroup_factory_for_tests()


@pytest.mark.parametrize(
    "text,expected",
    [
        ("1024", 1024),
        ("512m", 512 * 1024**2),
        ("1g", 1024**3),
        ("2GB", 2 * 1024**3),
        ("64k", 65536),
    ],
)
def test_parse_memory_bytes(text, expected):
    assert cg.parse_memory_bytes(text) == expected


def test_parse_memory_rejects_garbage():
    with pytest.raises(ValueError):
        cg.parse_memory_bytes("lots")


class TestV2Driver:
    def test_limits_use_docker_semantics(self, tmp_path):
        d = cg._V2Driver("j", tmp_path, {"cpu", "memory"})
        d.set_limits(cpus=1.5, memory="256m")
        assert (tmp_path / "j" / "cpu.max").read_text() == "150000 100000"
        assert (tmp_path / "j" / "memory.max").read_text() == str(256 * 1024**2)
        assert (tmp_path / "j" / "memory.swap.max").read_text() == "0"

    def test_none_leaves_limit_unchanged(self, tmp_path):
        d = cg._V2Driver("j", tmp_path, {"cpu", "memory"})
        d.set_limits(cpus=2.0)
        assert not (tmp_path / "j" / "memory.max").exists()
        d.set_limits(memory="1g")
        assert (tmp_path / "j" / "cpu.max").read_text() == "200000 100000"

    def test_missing_controller_warns_once_not_raises(self, tmp_path, capsys):
        d = cg._V2Driver("j", tmp_path, {"memory"})
        d.set_limits(cpus=1.0)
        d.set_limits(cpus=2.0)
        assert capsys.readouterr().out.count("cpu controller unavailable") == 1

    def test_join_prefix_moves_the_spawned_process(self, tmp_path):
        prefix = cg._V2Driver("j", tmp_path, {"cpu"}).command_prefix()
        assert prefix[:2] == ["sh", "-c"]
        assert shlex.quote(str(tmp_path / "j" / "cgroup.procs")) in prefix[2]
        assert prefix[2].endswith('exec "$@"')


class TestV1Driver:
    def _groups(self, tmp_path):
        groups = {}
        for c in ("cpu", "memory"):
            g = tmp_path / c / "agency-chroot"
            g.mkdir(parents=True)
            groups[c] = g
        return groups

    def test_limits(self, tmp_path):
        d = cg._V1Driver("j", self._groups(tmp_path))
        d.set_limits(cpus=0.5, memory="128m")
        assert (tmp_path / "cpu/agency-chroot/j/cpu.cfs_quota_us").read_text() == "50000"
        assert (tmp_path / "cpu/agency-chroot/j/cpu.cfs_period_us").read_text() == "100000"
        assert (tmp_path / "memory/agency-chroot/j/memory.limit_in_bytes").read_text() == str(
            128 * 1024**2
        )

    def test_join_prefix_covers_every_controller(self, tmp_path):
        prefix = cg._V1Driver("j", self._groups(tmp_path)).command_prefix()
        assert "cpu/agency-chroot/j/cgroup.procs" in prefix[2]
        assert "memory/agency-chroot/j/cgroup.procs" in prefix[2]


class TestSelection:
    def test_off_disables(self, monkeypatch):
        monkeypatch.setenv("AGENCY_CHROOT_CGROUP", "off")
        assert cg.select_cgroup_factory() is None

    def test_probe_order_prefers_v2_then_systemd_then_v1(self, monkeypatch):
        monkeypatch.delenv("AGENCY_CHROOT_CGROUP", raising=False)
        monkeypatch.setattr(cg, "_probe_v2", lambda: None)
        monkeypatch.setattr(cg, "_probe_systemd", lambda: ({"cpu", "memory"}, []))
        # Verification runs the real launcher, so stub it: this test is about order only.
        monkeypatch.setattr(cg, "_verify_membership", lambda factory: True)
        monkeypatch.setattr(cg, "_probe_v1", lambda: pytest.fail("v1 probed despite systemd"))
        assert cg.select_cgroup_factory().mechanism == "systemd"

    def test_falls_back_to_v1_then_none(self, monkeypatch, capsys):
        monkeypatch.delenv("AGENCY_CHROOT_CGROUP", raising=False)
        monkeypatch.setattr(cg, "_probe_v2", lambda: None)
        monkeypatch.setattr(cg, "_probe_systemd", lambda: None)
        monkeypatch.setattr(cg, "_probe_v1", lambda: None)
        assert cg.select_cgroup_factory() is None
        assert "will NOT be enforced" in capsys.readouterr().out


class TestBackendWiring:
    def _backend_with_driver(self):
        b = make_backend("chroot")
        driver = MagicMock()
        driver.command_prefix.return_value = ["PREFIX"]
        b._cgroup = driver
        return b, driver

    def test_update_limits_forwards_same_signature_as_container(self):
        b, driver = self._backend_with_driver()
        b.update_limits(cpus=2.0, memory="1g")
        driver.set_limits.assert_called_once_with(cpus=2.0, memory="1g")

    def test_update_limits_noop_without_args_or_mechanism(self, monkeypatch):
        b, driver = self._backend_with_driver()
        b.update_limits()
        driver.set_limits.assert_not_called()
        b._cgroup = None
        monkeypatch.setattr("agency.sandbox.chroot.select_cgroup_factory", lambda: None)
        b.update_limits(cpus=1.0)  # must not raise

    def test_kill_reaches_the_cgroup(self):
        b, driver = self._backend_with_driver()
        b._kill_all_sandbox_processes()
        driver.kill.assert_called_once()

    def test_destroy_removes_cgroup_and_blocks_recreation(self):
        b, driver = self._backend_with_driver()
        b.destroy()
        driver.remove.assert_called_once()
        assert b._cgroup_driver() is None


class TestReadLimits:
    def test_v2_round_trip_and_unlimited(self, tmp_path):
        d = cg._V2Driver("j", tmp_path, {"cpu", "memory"})
        assert d.read_limits() == {"cpus": None, "memory_bytes": None}
        (tmp_path / "j" / "cpu.max").write_text("max 100000")
        (tmp_path / "j" / "memory.max").write_text("max")
        assert d.read_limits() == {"cpus": None, "memory_bytes": None}
        d.set_limits(cpus=2.5, memory="1g")
        assert d.read_limits() == {"cpus": 2.5, "memory_bytes": 2**30}

    def test_v1_round_trip_and_unlimited_sentinel(self, tmp_path):
        groups = {}
        for c in ("cpu", "memory"):
            groups[c] = tmp_path / c
            groups[c].mkdir()
        d = cg._V1Driver("j", groups)
        (tmp_path / "cpu/j/cpu.cfs_period_us").write_text("100000")
        (tmp_path / "cpu/j/cpu.cfs_quota_us").write_text("-1")
        (tmp_path / "memory/j/memory.limit_in_bytes").write_text("9223372036854771712")
        assert d.read_limits() == {"cpus": None, "memory_bytes": None}
        d.set_limits(cpus=0.5, memory="64m")
        assert d.read_limits() == {"cpus": 0.5, "memory_bytes": 64 * 2**20}

    @pytest.mark.parametrize(
        ("text", "seconds"),
        [("500ms", 0.5), ("1.5s", 1.5), ("12s", 12.0), ("1min 30s", 90.0), ("250us", 0.00025)],
    )
    def test_systemd_timespan_parsing(self, text, seconds):
        assert cg._parse_timespan_s(text) == pytest.approx(seconds)


class TestMembershipVerification:
    def _factory(self, driver):
        return cg.CgroupFactory("fake", lambda jail: driver)

    def test_a_join_that_silently_fails_is_rejected(self, monkeypatch):
        driver = MagicMock()
        driver.command_prefix.return_value = ["env"]  # runs the command, never joins
        driver.pids.return_value = set()
        assert cg._verify_membership(self._factory(driver)) is False
        driver.remove.assert_called_once()

    def test_a_working_join_is_accepted(self):
        driver = MagicMock()
        driver.command_prefix.return_value = ["env"]
        # Report whatever process the probe started as a member.
        import subprocess

        real_popen = subprocess.Popen
        started = []

        def popen(*a, **k):
            p = real_popen(*a, **k)
            started.append(p.pid)
            return p

        driver.pids.side_effect = lambda: set(started)
        with patch("agency.sandbox._chroot_cgroup.subprocess.Popen", popen):
            assert cg._verify_membership(self._factory(driver)) is True

    def test_failed_candidate_falls_through_to_the_next(self, monkeypatch, capsys):
        monkeypatch.delenv("AGENCY_CHROOT_CGROUP", raising=False)
        first = cg.CgroupFactory("first", lambda jail: None)
        second = cg.CgroupFactory("second", lambda jail: None)
        monkeypatch.setattr(cg, "_candidates", lambda choice: iter([first, second]))
        monkeypatch.setattr(cg, "_verify_membership", lambda f: f.mechanism == "second")
        assert cg.select_cgroup_factory().mechanism == "second"
        assert "'first' looked usable but failed" in capsys.readouterr().out


class TestArgumentFidelity:
    """A launcher that rewrites arguments (systemd-run's `$$` -> `$` unit-file
    unescaping) would corrupt every jailed command, e.g. `echo $$`."""

    _MANGLER = [
        "python3",
        "-c",
        "import os, sys; os.execvp(sys.argv[1], [a.replace('$$', '$') for a in sys.argv[1:]])",
    ]

    def test_passthrough_prefix_survives(self):
        assert cg._arguments_survive(["env"]) is True

    def test_rewriting_prefix_is_detected(self):
        assert cg._arguments_survive(self._MANGLER) is False

    def test_failing_prefix_is_not_a_pass(self):
        assert cg._arguments_survive(["false"]) is False

    def test_mechanism_that_rewrites_arguments_is_rejected(self):
        driver = MagicMock()
        driver.command_prefix.return_value = self._MANGLER
        driver.pids.return_value = set()
        assert cg._verify_membership(cg.CgroupFactory("fake", lambda jail: driver)) is False

    def test_systemd_negotiation_prefers_no_extra_option(self, monkeypatch):
        monkeypatch.setattr(cg, "_arguments_survive", lambda prefix: True)
        assert cg._negotiate_systemd_arguments("s.slice") == []

    def test_systemd_negotiation_falls_back_to_disabling_expansion(self, monkeypatch):
        monkeypatch.setattr(
            cg, "_arguments_survive", lambda prefix: "--expand-environment=no" in prefix
        )
        assert cg._negotiate_systemd_arguments("s.slice") == ["--expand-environment=no"]

    def test_systemd_negotiation_gives_up_when_nothing_preserves_arguments(self, monkeypatch):
        monkeypatch.setattr(cg, "_arguments_survive", lambda prefix: False)
        assert cg._negotiate_systemd_arguments("s.slice") is None

    def test_systemd_driver_prefix_carries_the_negotiated_option(self):
        prefix = cg._SystemdDriver("j", {"cpu"}, ["--expand-environment=no"]).command_prefix()
        assert prefix[-2:] == ["--expand-environment=no", "--"]


class TestCgroupBasedTracking:
    """get_live_pids() reads the jail cgroup's members (real /proc, fake
    driver), instead of scanning the host for tracked process groups."""

    @pytest.fixture
    def procs(self):
        started = []
        yield started
        for p in started:
            p.kill()
            p.wait()

    def _backend(self, pids):
        b = make_backend("chroot")
        driver = MagicMock()
        driver.pids.side_effect = lambda: {p.pid for p in pids}
        b._cgroup = driver
        b._cgroup_limits_applied = True
        return b

    def test_members_are_reported_whatever_their_process_group(self, procs):
        import subprocess

        # A different session/pgid from this test, never recorded anywhere.
        procs.append(subprocess.Popen(["sleep", "30"], start_new_session=True))
        b = self._backend(procs)
        assert b._invocation_pgids == set()
        assert b.get_live_pids() == {procs[0].pid}
        assert b._has_pending_background_work() is True

    def test_zombies_are_not_live(self, procs):
        import subprocess

        z = subprocess.Popen(["true"])
        procs.append(z)
        deadline = time.time() + 5
        while Path(f"/proc/{z.pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z":
            assert time.time() < deadline
            time.sleep(0.02)
        assert self._backend(procs).get_live_pids() == set()

    def test_release_daemon_excludes_it_and_its_later_children(self, procs):
        import subprocess

        parent = subprocess.Popen(["sh", "-c", "sleep 30 & wait"])
        procs.append(parent)
        b = self._backend(procs)
        child = None
        deadline = time.time() + 5
        while child is None and time.time() < deadline:
            kids = [
                int(x)
                for x in Path(f"/proc/{parent.pid}/task/{parent.pid}/children").read_text().split()
            ]
            child = kids[0] if kids else None
            time.sleep(0.02)
        assert child is not None
        try:
            b.release_daemon(parent.pid)
            assert b.get_live_pids() == set()
        finally:
            with contextlib.suppress(OSError):
                os.kill(child, 9)  # orphaned by the fixture killing its parent

    def test_no_mechanism_falls_back_to_process_groups(self, monkeypatch):
        monkeypatch.setattr("agency.sandbox.chroot.select_cgroup_factory", lambda: None)
        b = make_backend("chroot")
        b._invocation_pgids = {2**22 + 12345}  # no such group
        with patch.object(b, "_live_pgid_matched_pids", return_value={4242}) as pgid_scan:
            assert b.get_live_pids() == {4242}
        pgid_scan.assert_called_once()


class TestSerializedCopy:
    def test_copy_reattaches_without_resetting_raised_limits(self, monkeypatch):
        import pickle

        driver = MagicMock()
        factory = MagicMock()
        factory.for_jail.return_value = driver
        monkeypatch.setattr("agency.sandbox.chroot.select_cgroup_factory", lambda: factory)
        b = make_backend("chroot")
        assert b._cgroup_driver() is driver
        assert driver.set_limits.call_count == 1  # idle limits, once
        copy = pickle.loads(pickle.dumps(b))
        assert copy._cgroup is None
        assert copy._cgroup_driver() is driver  # re-attached lazily...
        assert driver.set_limits.call_count == 1  # ...without re-applying idle limits


_factory = None


def _live_mechanism():
    global _factory
    if _factory is None:
        cg.reset_cgroup_factory_for_tests()
        _factory = cg.select_cgroup_factory() or False
    return _factory


@pytest.fixture
def chroot_cgroup_mechanism_required():
    if not _live_mechanism():
        pytest.fail("no usable cgroup mechanism for the chroot backend on this host")


live = pytest.mark.usefixtures("chroot_required", "chroot_cgroup_mechanism_required")


@live
class TestLiveEnforcement:
    @pytest.fixture
    def backend(self):
        b = make_backend("chroot")
        yield b
        b.destroy()

    def _alloc(self, b, mb):
        return b._container_exec(
            f"python3 -c \"x=bytearray({mb}*1024*1024); print('ok')\"", shell="sh"
        )

    def test_memory_limit_kills_overrun_and_updates_live(self, backend):
        backend.update_limits(memory="256m")
        assert self._alloc(backend, 100)[0].strip() == "ok"
        assert self._alloc(backend, 600)[0].strip() != "ok"
        backend.update_limits(memory="1g")
        assert self._alloc(backend, 600)[0].strip() == "ok"

    def test_cpu_limit_throttles(self, backend):
        prog = (
            "import time,resource\\nt=time.time()\\nwhile time.time()-t<3: pass\\n"
            "print(resource.getrusage(resource.RUSAGE_SELF).ru_utime/(time.time()-t))"
        )
        backend.update_limits(cpus=0.5)
        out = backend._container_exec(f"python3 -c \"$(printf '{prog}')\"", shell="sh")[0]
        assert 0.3 < float(out.strip().splitlines()[-1]) < 0.7

    def test_kill_catches_setsid_daemons(self, backend):
        backend._container_exec("setsid sleep 300 >/dev/null 2>&1 &", shell="sh")
        driver = backend._cgroup
        import time

        deadline = time.time() + 5
        while not driver.pids() and time.time() < deadline:
            time.sleep(0.1)
        assert driver.pids()
        backend._kill_all_sandbox_processes()
        deadline = time.time() + 5
        while driver.pids() and time.time() < deadline:
            time.sleep(0.1)
        assert not driver.pids()

    def test_setsid_daemon_is_reported_by_get_live_pids(self, backend):
        backend._exec_with_pid_tracking("", "setsid sleep 300 >/dev/null 2>&1 &", "/", 30)
        import time as _t

        deadline = _t.time() + 10
        while not backend.get_live_pids() and _t.time() < deadline:
            _t.sleep(0.1)
        live = backend.get_live_pids()
        assert live, "setsid daemon escaped tracking"
        assert not (live & {p for p in backend._invocation_pgids}), (
            "it should be outside the tracked pgids"
        )
        assert backend._has_pending_background_work() is True

    def test_pickled_copy_sees_the_same_processes(self, backend):
        import pickle

        backend._exec_with_pid_tracking("", "sleep 300 >/dev/null 2>&1 &", "/", 30)
        live = backend.get_live_pids()
        assert live
        assert pickle.loads(pickle.dumps(backend)).get_live_pids() == live

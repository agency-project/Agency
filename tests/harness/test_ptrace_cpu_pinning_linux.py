"""Traced tasks are kept on the CPUs the shared cap allows: at launch, in children and
threads, against a task's own sched_setaffinity, and when the cap changes while they run."""

from __future__ import annotations

import os
import sys

import pytest

from agency.configs.agconfig import agconfig
from agency.harness.ptrace.cpu_affinity import CpuAffinityCap, cpu_affinity_cap
from agency.harness.ptrace.supervisor import agProxyPtrace

ptrace = pytest.mark.usefixtures("ptrace_required")

_DAEMONS_CPUS = sorted(os.sched_getaffinity(0))
needs_three_cpus = pytest.mark.skipif(len(_DAEMONS_CPUS) < 3, reason="needs three usable CPUs")


class _AllowPolicy:
    def check(self, _ag, _event):
        return True


@pytest.fixture(autouse=True)
def _no_cap_left_behind():
    yield
    cpu_affinity_cap.set_allowed(None)


def _launch(argv, *, pinning=True):
    config = agconfig()
    config.ptrace.time_control = False
    config.ptrace.cpu_pinning = pinning
    return agProxyPtrace(config).launch(argv, {}, policy=_AllowPolicy())


def _python(script, **kwargs):
    return _launch([sys.executable, "-c", script], **kwargs)


def _affinity_printed_by(script, *, pinning=True) -> "list[int]":
    handle = _python(script, pinning=pinning)
    stdout, stderr, returncode = handle.wait(timeout=60)
    assert returncode == 0, stderr
    return sorted(int(cpu) for cpu in stdout.split())


_PRINT_AFFINITY = "import os; print(*sorted(os.sched_getaffinity(0)))"


@ptrace
@needs_three_cpus
class TestPinningAtLaunch:
    def test_a_launched_process_runs_only_on_the_allowed_cpus(self):
        allowed = _DAEMONS_CPUS[:2]
        cpu_affinity_cap.set_allowed(allowed)
        assert _affinity_printed_by(_PRINT_AFFINITY) == allowed

    def test_without_a_cap_the_process_keeps_every_cpu(self):
        assert _affinity_printed_by(_PRINT_AFFINITY) == _DAEMONS_CPUS

    def test_a_loop_started_without_pinning_ignores_the_cap(self):
        cpu_affinity_cap.set_allowed(_DAEMONS_CPUS[:1])
        assert _affinity_printed_by(_PRINT_AFFINITY, pinning=False) == _DAEMONS_CPUS

    def test_child_processes_and_threads_stay_on_the_allowed_cpus(self):
        allowed = _DAEMONS_CPUS[:2]
        cpu_affinity_cap.set_allowed(allowed)
        script = (
            "import os, subprocess, sys, threading\n"
            "seen = []\n"
            "t = threading.Thread(target=lambda: seen.append(sorted(os.sched_getaffinity(0))))\n"
            "t.start(); t.join()\n"
            "child = subprocess.run([sys.executable, '-c', 'import os; "
            "print(*sorted(os.sched_getaffinity(0)))'], capture_output=True, text=True)\n"
            "print(*seen[0]); print(child.stdout.strip())\n"
        )
        handle = _python(script)
        stdout, stderr, returncode = handle.wait(timeout=60)
        assert returncode == 0, stderr
        thread_line, child_line = stdout.strip().splitlines()
        assert [int(c) for c in thread_line.split()] == allowed
        assert [int(c) for c in child_line.split()] == allowed


@ptrace
@needs_three_cpus
class TestAgainstATasksOwnAffinityRequests:
    @staticmethod
    def _request_then_report(requested: "list[int]") -> "list[int]":
        script = f"import os; os.sched_setaffinity(0, {requested}); {_PRINT_AFFINITY}"
        handle = _python(script)
        stdout, stderr, returncode = handle.wait(timeout=60)
        assert returncode == 0, stderr
        return sorted(int(cpu) for cpu in stdout.split())

    def test_a_request_for_every_cpu_is_kept_inside_the_allowed_ones(self):
        allowed = _DAEMONS_CPUS[:2]
        cpu_affinity_cap.set_allowed(allowed)
        assert self._request_then_report(_DAEMONS_CPUS) == allowed

    def test_a_request_for_a_subset_of_the_allowed_cpus_is_honored(self):
        cpu_affinity_cap.set_allowed(_DAEMONS_CPUS[:2])
        assert self._request_then_report([_DAEMONS_CPUS[1]]) == [_DAEMONS_CPUS[1]]

    def test_a_request_for_cpus_that_are_all_disallowed_gets_the_allowed_ones(self):
        allowed = _DAEMONS_CPUS[:2]
        cpu_affinity_cap.set_allowed(allowed)
        assert self._request_then_report([_DAEMONS_CPUS[-1]]) == allowed

    def test_a_request_is_untouched_when_there_is_no_cap(self):
        assert self._request_then_report(_DAEMONS_CPUS[1:]) == _DAEMONS_CPUS[1:]


def _allowed_list_of(pid: int) -> "list[int]":
    for line in open(f"/proc/{pid}/status", encoding="utf-8"):
        if line.startswith("Cpus_allowed_list:"):
            cpus: "list[int]" = []
            for part in line.split(":")[1].strip().split(","):
                first, _, last = part.partition("-")
                cpus.extend(range(int(first), int(last or first) + 1))
            return cpus
    raise AssertionError("no Cpus_allowed_list")


@ptrace
@needs_three_cpus
class TestChangingTheCapWhileRunning:
    def test_a_running_process_follows_the_cap_and_gets_every_cpu_back_when_it_is_lifted(self):
        handle = _launch(["/bin/sleep", "60"])
        try:
            assert _allowed_list_of(handle.root_pid) == _DAEMONS_CPUS
            cpu_affinity_cap.set_allowed(_DAEMONS_CPUS[:1])
            assert _allowed_list_of(handle.root_pid) == _DAEMONS_CPUS[:1]
            cpu_affinity_cap.set_allowed(_DAEMONS_CPUS[:2])
            assert _allowed_list_of(handle.root_pid) == _DAEMONS_CPUS[:2]
            cpu_affinity_cap.set_allowed(None)
            assert _allowed_list_of(handle.root_pid) == _DAEMONS_CPUS
        finally:
            handle.close()

    def test_a_cap_naming_no_cpu_of_the_daemon_leaves_tasks_as_they_are(self):
        handle = _launch(["/bin/sleep", "60"])
        try:
            cpu_affinity_cap.set_allowed([max(_DAEMONS_CPUS) + 1000])
            assert _allowed_list_of(handle.root_pid) == _DAEMONS_CPUS
        finally:
            handle.close()


class TestCapValues:
    @pytest.mark.parametrize("bad", [[], [-1], [True], ["0"], [1.5]])
    def test_a_value_that_is_not_a_set_of_cpu_numbers_is_refused(self, bad):
        with pytest.raises(ValueError):
            CpuAffinityCap().set_allowed(bad)

    def test_the_cap_reads_back_what_was_set_and_none_lifts_it(self):
        cap = CpuAffinityCap()
        cap.set_allowed([2, 0, 2])
        assert cap.allowed() == frozenset({0, 2})
        cap.set_allowed(None)
        assert cap.allowed() is None

    def test_every_registered_loop_is_told_of_each_change(self):
        class Loop:
            applied = 0

            def apply_cpu_affinity(self):
                self.applied += 1

        cap, loop = CpuAffinityCap(), Loop()
        cap.register(loop)
        cap.set_allowed([0])
        cap.set_allowed(None)
        assert loop.applied == 2


@pytest.fixture
def daemon_socket_client():
    """A real Harness Manager serving a real socket, and a client for it, in this process."""
    import uuid
    from pathlib import Path

    from agency.engine.clients import HarnessInteractionClient
    from agency.harness.daemon import HarnessManager

    socket_dir = Path(f"/tmp/agency-cpu-pin-{uuid.uuid4().hex[:8]}")
    socket_dir.mkdir(parents=True)
    manager = HarnessManager(
        str(socket_dir / "sandbox.sock"),
        str(socket_dir / "host.sock"),
        "cpu-pin-agent",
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
        import shutil

        shutil.rmtree(socket_dir, ignore_errors=True)


@ptrace
@needs_three_cpus
class TestOverTheDaemonsSocket:
    def test_a_cap_sent_by_the_host_pins_the_next_traced_process(self, daemon_socket_client):
        daemon_socket_client.set_cpu_affinity(_DAEMONS_CPUS[:2])
        assert _affinity_printed_by(_PRINT_AFFINITY) == _DAEMONS_CPUS[:2]
        daemon_socket_client.set_cpu_affinity(None)
        assert _affinity_printed_by(_PRINT_AFFINITY) == _DAEMONS_CPUS

    def test_a_cap_sent_by_the_host_reaches_a_process_already_running(self, daemon_socket_client):
        handle = _launch(["/bin/sleep", "60"])
        try:
            daemon_socket_client.set_cpu_affinity(_DAEMONS_CPUS[:1])
            assert _allowed_list_of(handle.root_pid) == _DAEMONS_CPUS[:1]
        finally:
            handle.close()

    def test_a_chroot_jails_cpu_limit_reaches_its_traced_processes(
        self, daemon_socket_client, monkeypatch
    ):
        from tests.sandbox.conftest import make_backend

        monkeypatch.setattr("agency.sandbox.chroot.select_cgroup_factory", lambda: None)
        jail = make_backend("chroot")
        jail._agconfig.resources.idle_cpus = 2.0
        try:
            jail.set_cpu_pin_sink(daemon_socket_client.set_cpu_affinity)
            assert len(_affinity_printed_by(_PRINT_AFFINITY)) == 2
            jail.update_limits(cpus=3)
            assert len(_affinity_printed_by(_PRINT_AFFINITY)) == 3
            jail.update_limits(cpus=len(_DAEMONS_CPUS))
            assert _affinity_printed_by(_PRINT_AFFINITY) == _DAEMONS_CPUS
        finally:
            jail.destroy()


_BURN_ON_THREE_PROCESSES = r"""
import resource, subprocess, sys, time
burn = "import time; t = time.time()\nwhile time.time() - t < 1.5: pass"
started = time.time()
children = [subprocess.Popen([sys.executable, "-c", burn]) for _ in range(3)]
for child in children:
    child.wait()
used = resource.getrusage(resource.RUSAGE_CHILDREN).ru_utime
print(used / (time.time() - started))
"""


@ptrace
@needs_three_cpus
class TestTheCapLimitsRealParallelism:
    @staticmethod
    def _cpus_used_by_three_busy_processes() -> float:
        handle = _python(_BURN_ON_THREE_PROCESSES)
        stdout, stderr, returncode = handle.wait(timeout=60)
        assert returncode == 0, stderr
        return float(stdout)

    def test_three_busy_processes_use_about_as_many_cpus_as_the_cap_allows(self):
        cpu_affinity_cap.set_allowed(_DAEMONS_CPUS[:1])
        assert self._cpus_used_by_three_busy_processes() < 1.4
        cpu_affinity_cap.set_allowed(_DAEMONS_CPUS[:2])
        assert self._cpus_used_by_three_busy_processes() < 2.4

"""Time control reports every task it cannot serve and kills a process it cannot give a scratch mapping."""

from __future__ import annotations

import os
import select
import struct
import sys
import threading
import time

import pytest

from agency.configs.agconfig import agconfig, ptraceconfig
from agency.harness.ptrace import _ctypes_defs as pt
from agency.harness.ptrace.supervisor import agProxyPtrace
from agency.harness.ptrace.time_ctrl import ScratchMappingError, TimeController, _ScratchMapping

_LONG_SLEEP_PROGRAM = "import time; time.sleep(120)"
# Spins without system calls, so a pause always parks it at a stop that takes injected syscalls.
_SPIN_PROGRAM = "import os, sys; os.write(int(sys.argv[1]), b'r')\nwhile True: pass"


class _RecordingPolicy:
    """Allows every syscall and keeps the time-control events the tracer reports."""

    def __init__(self) -> None:
        self.time_control_events: "list[dict]" = []
        self.event_received = threading.Event()

    def check(self, _agent, _event) -> bool:
        return True

    def record_time_control_event(self, payload: dict) -> None:
        self.time_control_events.append(payload)
        self.event_received.set()


def _reported_controller() -> "tuple[TimeController, list[dict]]":
    reports: "list[dict]" = []
    return TimeController(report=reports.append), reports


def test_a_task_without_a_scratch_mapping_is_reported_once_per_operation():
    controller, reports = _reported_controller()
    pid = os.getpid()
    assert controller._scratch_slot(pid, "freeze_timers") is None
    assert controller._scratch_slot(pid, "freeze_timers") is None
    assert controller._scratch_slot(pid, "absolute_deadline_rewrite") is None
    assert [report["operation"] for report in reports] == [
        "freeze_timers",
        "absolute_deadline_rewrite",
    ]
    assert reports[0]["pid"] == pid
    assert reports[0]["reason"] == "the task has no scratch mapping"
    assert reports[0]["executable"] == os.path.realpath(sys.executable)


def test_a_task_is_reported_again_after_it_exits_and_its_pid_is_reused():
    controller, reports = _reported_controller()
    controller._scratch_slot(4242, "freeze_timers")
    controller.on_exit(4242)
    controller._scratch_slot(4242, "freeze_timers")
    assert len(reports) == 2


def test_a_mapping_without_a_free_slot_is_reported_with_its_own_reason():
    controller, reports = _reported_controller()
    mapping = _ScratchMapping(0x10000)
    mapping.slot_address = lambda task: None
    controller._scratch_mapping_of_task[7] = mapping
    assert controller._scratch_slot(7, "freeze_timers") is None
    assert reports[0]["reason"] == "the scratch mapping has no free slot"


def test_a_task_with_a_slot_is_not_reported():
    controller, reports = _reported_controller()
    controller._scratch_mapping_of_task[7] = _ScratchMapping(0x10000)
    assert controller._scratch_slot(7, "freeze_timers") == 0x10000
    assert reports == []


def test_reporting_is_optional():
    assert TimeController()._scratch_slot(1, "freeze_timers") is None


def test_an_absolute_deadline_wait_without_a_scratch_mapping_is_reported_and_left_alone(
    monkeypatch,
):
    controller, reports = _reported_controller()
    controller.paused_ns = 5 * 10**9
    deadline = struct.pack("<qq", 100, 0)
    monkeypatch.setattr(pt, "read_bytes", lambda pid, address, size: deadline)
    written: "list[tuple]" = []
    monkeypatch.setattr(pt, "write_bytes", lambda *arguments: written.append(arguments))
    monkeypatch.setattr(pt, "syscall_number", lambda _regs: pt.SYSCALL_NUMBERS["clock_nanosleep"])
    arguments = {0: time.CLOCK_MONOTONIC, 2: 0x7000}
    monkeypatch.setattr(pt, "arg", lambda _regs, index: arguments[index])
    controller.on_trap(os.getpid(), object())
    assert written == []
    assert [report["operation"] for report in reports] == ["absolute_deadline_rewrite"]


def _launch(policy: _RecordingPolicy, command: "list[str]"):
    return agProxyPtrace(agconfig(ptraceconfig(time_control=True)), allow_initial_exec=True).launch(
        command, dict(os.environ), policy=policy
    )


@pytest.mark.usefixtures("ptrace_required")
@pytest.mark.timeout(120)
def test_a_process_whose_scratch_mapping_fails_is_killed_and_reported(monkeypatch):
    def failing_mapping(self, pid):
        raise ScratchMappingError(f"the injected mmap failed in pid {pid}: ENOMEM")

    monkeypatch.setattr(TimeController, "_map_scratch", failing_mapping)
    policy = _RecordingPolicy()
    handle = _launch(policy, [sys.executable, "-c", _LONG_SLEEP_PROGRAM])
    try:
        _, _, returncode = handle.wait(timeout=60)
    finally:
        handle.close()
    assert returncode == -9
    assert policy.event_received.wait(15)
    event = policy.time_control_events[0]
    assert event["operation"] == "scratch_mapping"
    assert event["action"] == "the process was killed"
    assert "ENOMEM" in event["reason"]


@pytest.mark.usefixtures("ptrace_required")
@pytest.mark.timeout(120)
def test_a_freeze_of_a_task_without_a_scratch_mapping_is_reported_once(monkeypatch):
    monkeypatch.setattr(TimeController, "_map_scratch", lambda self, pid: None)
    ready_read, ready_write = os.pipe()
    os.set_inheritable(ready_write, True)
    policy = _RecordingPolicy()
    handle = _launch(policy, [sys.executable, "-c", _SPIN_PROGRAM, str(ready_write)])
    try:
        assert select.select([ready_read], [], [], 30)[0], "the program never started"
        controller = handle._loop._time
        frozen = threading.Event()
        original_freeze = controller.freeze

        def freeze_and_signal(injectable_pids):
            original_freeze(injectable_pids)
            frozen.set()

        controller.freeze = freeze_and_signal
        for _ in range(3):
            frozen.clear()
            handle.pause()
            assert handle.wait_paused(15)
            assert frozen.wait(15)
            handle.resume()
    finally:
        handle.close()
        os.close(ready_read)
        os.close(ready_write)
    freeze_events = [e for e in policy.time_control_events if e["operation"] == "freeze_timers"]
    assert len(freeze_events) == 1
    assert freeze_events[0]["reason"] == "the task has no scratch mapping"

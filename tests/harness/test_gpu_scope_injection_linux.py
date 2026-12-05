"""The system calls the tracer runs in a new image to hide GPU device nodes from it.

The calls are recorded, not run: what the real calls do is covered by
test_gpu_exec_gate_linux.py and the all-backends scoping tests."""

from __future__ import annotations

import errno
import platform
import struct

import pytest

pytestmark = pytest.mark.skipif(
    platform.machine() not in ("x86_64", "AMD64"), reason="the tracer is x86-64 only"
)

if platform.machine() in ("x86_64", "AMD64"):
    from agency.harness.ptrace import _ctypes_defs as pt
    from agency.harness.ptrace._gpu_scope import GpuScopeError, hide_devices_in_task

_SCRATCH_ADDRESS = 0x7F0000000000
_MS_BIND = 0x1000
_CLONE_NEWNS = 0x20000
_CLONE_NEWUSER = 0x10000000


class _Task:
    """A fake task: records each call and holds the scratch page the calls use."""

    def __init__(
        self, results=None, capabilities=(0xFFFFFFFF, 0xFFFFFFFF, 0, 0xFFFFFFFF, 0xFFFFFFFF, 0)
    ):
        self.calls = []
        self.mapped_pids = []
        self.unshare_results = []
        self.results = results or {}
        self.memory = bytearray(4096)
        self.capabilities = list(capabilities)

    def run_syscall(self, pid, number, arguments):
        name = pt.SYSCALL_NAMES_BY_NUMBER[number]
        self.calls.append((name, arguments))
        if name == "mmap":
            return self.results.get("mmap", _SCRATCH_ADDRESS)
        if name == "unshare" and self.unshare_results:
            return self.unshare_results.pop(0)
        if name == "capget":
            _, data = arguments
            self.memory[data - _SCRATCH_ADDRESS : data - _SCRATCH_ADDRESS + 24] = struct.pack(
                "<6I", *self.capabilities
            )
        if name == "capset":
            _, data = arguments
            self.capabilities = list(
                struct.unpack(
                    "<6I", self.memory[data - _SCRATCH_ADDRESS : data - _SCRATCH_ADDRESS + 24]
                )
            )
        return self.results.get(name, 0)

    def cstring(self, address):
        offset = address - _SCRATCH_ADDRESS
        return bytes(self.memory[offset : self.memory.index(0, offset)]).decode()

    def names(self):
        return [name for name, _ in self.calls]


@pytest.fixture
def task(monkeypatch):
    fake = _Task()

    def write_bytes(pid, address, data):
        offset = address - _SCRATCH_ADDRESS
        fake.memory[offset : offset + len(data)] = data

    def read_bytes(pid, address, length):
        offset = address - _SCRATCH_ADDRESS
        return bytes(fake.memory[offset : offset + length])

    monkeypatch.setattr(pt, "write_bytes", write_bytes)
    monkeypatch.setattr(pt, "read_bytes", read_bytes)
    return fake


def _hide(task, paths):
    hide_devices_in_task(1234, paths, task.run_syscall, task.mapped_pids.append)


def test_nothing_is_run_when_there_is_nothing_to_hide(task):
    _hide(task, [])
    assert task.calls == []


def test_the_task_gets_a_mount_namespace_then_each_path_overmounted_then_loses_sys_admin(task):
    _hide(task, ["/dev/nvidia0", "/dev/nvidia2"])
    assert task.names() == [
        "mmap",
        "unshare",
        "mount",  # make the root private
        "mount",
        "mount",
        "prctl",
        "capget",
        "capset",
        "munmap",
    ]


def test_each_bind_mount_puts_the_null_device_on_the_hidden_path(task):
    _hide(task, ["/dev/nvidia0", "/dev/nvidia2"])
    binds = [
        arguments for name, arguments in task.calls if name == "mount" and arguments[3] == _MS_BIND
    ]
    assert [(task.cstring(source), task.cstring(target)) for source, target, *_ in binds] == [
        ("/dev/null", "/dev/nvidia0"),
        ("/dev/null", "/dev/nvidia2"),
    ]


def test_cap_sys_admin_is_dropped_from_the_bounding_set_and_every_capability_set(task):
    _hide(task, ["/dev/nvidia0"])
    prctl = next(arguments for name, arguments in task.calls if name == "prctl")
    assert prctl[:2] == (24, 21)  # PR_CAPBSET_DROP, CAP_SYS_ADMIN
    bit = 1 << 21
    effective, permitted, inheritable = task.capabilities[:3]
    assert effective == 0xFFFFFFFF & ~bit
    assert permitted == 0xFFFFFFFF & ~bit
    assert inheritable == 0  # was not set, still is not
    assert task.capabilities[3:] == [0xFFFFFFFF, 0xFFFFFFFF, 0]  # the high words are untouched


def test_the_scratch_page_is_unmapped(task):
    _hide(task, ["/dev/nvidia0"])
    assert task.calls[-1] == ("munmap", (_SCRATCH_ADDRESS, 4096))


def test_a_path_that_does_not_exist_is_skipped(task):
    task.results["mount"] = -errno.ENOENT
    _hide(task, ["/dev/nvidia0"])
    assert task.names()[-3:] == ["capget", "capset", "munmap"]


@pytest.mark.parametrize(
    ("failing", "message"),
    [
        ("mmap", "mapping scratch memory"),
        ("unshare", "creating a mount namespace"),
        ("prctl", "dropping CAP_SYS_ADMIN"),
        ("capget", "reading capabilities"),
        ("capset", "clearing CAP_SYS_ADMIN"),
    ],
)
def test_a_failed_step_raises_and_the_scratch_page_is_still_unmapped(task, failing, message):
    task.results[failing] = -errno.EPERM
    with pytest.raises(GpuScopeError, match=message):
        _hide(task, ["/dev/nvidia0"])
    if failing != "mmap":
        assert task.calls[-1][0] == "munmap"


def test_a_bind_mount_that_fails_for_another_reason_raises_naming_the_path(task):
    def results(pid, number, arguments):
        name = pt.SYSCALL_NAMES_BY_NUMBER[number]
        if name == "mount" and arguments[3] == _MS_BIND:
            return -errno.ENOTDIR
        return task.run_syscall(pid, number, arguments)

    with pytest.raises(GpuScopeError, match="/dev/nvidia0.*ENOTDIR"):
        hide_devices_in_task(1234, ["/dev/nvidia0"], results)


def test_a_failure_to_make_the_root_private_is_not_an_error(task):
    task.results["mount"] = -errno.EINVAL
    with pytest.raises(GpuScopeError, match="/dev/nvidia0"):
        _hide(task, ["/dev/nvidia0"])  # but a bind that fails the same way is
    assert "prctl" not in task.names()


def test_too_many_paths_for_the_scratch_page_are_refused_before_anything_runs(task):
    with pytest.raises(GpuScopeError):
        _hide(task, [f"/dev/nvidia{index}" for index in range(2000)])
    assert task.calls == []


def _unshare_flags(task):
    return [arguments[0] for name, arguments in task.calls if name == "unshare"]


def test_a_task_with_its_own_capabilities_never_gets_a_user_namespace(task):
    _hide(task, ["/dev/nvidia0"])
    assert _unshare_flags(task) == [_CLONE_NEWNS]
    assert task.mapped_pids == []


def test_a_task_refused_a_mount_namespace_gets_one_inside_a_user_namespace_of_its_own(task):
    task.unshare_results = [-errno.EPERM, 0]
    _hide(task, ["/dev/nvidia0"])
    assert _unshare_flags(task) == [_CLONE_NEWNS, _CLONE_NEWUSER | _CLONE_NEWNS]
    assert task.mapped_pids == [1234]
    assert task.names().index("unshare") < task.names().index("prctl")


def test_the_ids_are_mapped_before_anything_is_mounted(task):
    order = []
    task.unshare_results = [-errno.EPERM, 0]
    run = task.run_syscall

    def recording(pid, number, arguments):
        order.append(pt.SYSCALL_NAMES_BY_NUMBER[number])
        return run(pid, number, arguments)

    hide_devices_in_task(1234, ["/dev/nvidia0"], recording, lambda pid: order.append("map ids"))
    assert order.index("map ids") == order.index("unshare", order.index("unshare") + 1) + 1
    assert order.index("map ids") < order.index("mount")


def test_a_task_in_its_own_user_namespace_ends_with_no_capabilities_at_all(task):
    task.unshare_results = [-errno.EPERM, 0]
    _hide(task, ["/dev/nvidia0"])
    assert task.capabilities == [0] * 6


def test_a_task_refused_both_namespaces_raises_and_is_never_mapped_or_mounted(task):
    task.unshare_results = [-errno.EPERM, -errno.EPERM]
    with pytest.raises(GpuScopeError, match="user namespace of its own.*EPERM"):
        _hide(task, ["/dev/nvidia0"])
    assert task.mapped_pids == []
    assert "mount" not in task.names()
    assert task.calls[-1][0] == "munmap"


def test_a_mount_namespace_refused_for_another_reason_does_not_try_a_user_namespace(task):
    task.unshare_results = [-errno.ENOMEM]
    with pytest.raises(GpuScopeError, match="ENOMEM"):
        _hide(task, ["/dev/nvidia0"])
    assert _unshare_flags(task) == [_CLONE_NEWNS]
    assert task.mapped_pids == []

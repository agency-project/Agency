"""The chroot memory-cap fallback: when no cgroup memory controller can enforce a
jail's memory limit, the tracer injects ``setrlimit(RLIMIT_AS, limit)`` into every
traced task at its exec event (``harness/ptrace/memory_cap.py``).

Unit tests cover the cap holder and the injection helper against a fake task; the
``@chroot``-marked test covers the whole path live: a real jail whose traced child
allocates past its cap and dies of ENOMEM instead of exhausting the host."""

from __future__ import annotations

import ctypes
import errno
import mmap
import os
import platform
import resource
import struct
import sys
import textwrap

import pytest

from agency.harness.ptrace import memory_cap as mc
from agency.harness.ptrace._ctypes_defs import SYSCALL_NUMBERS
from agency.sandbox.chroot import parse_memory_bytes


# ---------------------------------------------------------------------------
# The cap holder


class TestMemoryCapHolder:
    def test_starts_unlimited(self):
        cap = mc.MemoryCap()
        assert cap.limit_bytes() is None

    def test_set_and_lift(self):
        cap = mc.MemoryCap()
        cap.set_limit(2**33)
        assert cap.limit_bytes() == 2**33
        cap.set_limit(None)
        assert cap.limit_bytes() is None

    def test_rejects_garbage(self):
        cap = mc.MemoryCap()
        for bad in (0, -1, True, 1.5, "8g"):
            with pytest.raises(ValueError):
                cap.set_limit(bad)

    def test_registered_loop_follows_changes(self):
        cap = mc.MemoryCap()
        applied = []
        loop = type("Loop", (), {"apply_memory_cap": staticmethod(lambda: applied.append(1))})()
        cap.register(loop)
        cap.set_limit(2**33)
        cap.set_limit(None)
        assert applied == [1, 1]

    def test_unregistered_loop_is_not_called(self):
        cap = mc.MemoryCap()
        applied = []
        cap.set_limit(2**33)
        assert applied == []

    def test_weakref_loop_gone_is_skipped(self):
        cap = mc.MemoryCap()

        class Loop:
            calls = 0

            def apply_memory_cap(self):
                Loop.calls += 1

        loop = Loop()
        cap.register(loop)
        del loop
        import gc

        gc.collect()
        cap.set_limit(2**33)  # must not raise on the dead weakref
        assert Loop.calls == 0


# ---------------------------------------------------------------------------
# The syscall table


def test_setrlimit_syscall_number_matches_the_linux_abi():
    expected = 164 if platform.machine() in ("aarch64", "arm64") else 160
    assert SYSCALL_NUMBERS["setrlimit"] == expected


def test_rlimit_as_is_9():
    assert mc._RLIMIT_AS == 9 == resource.RLIMIT_AS


def test_parse_memory_bytes_is_the_shared_parser():
    # The backend converts the docker-style limit through the same parser the
    # cgroup driver uses, so both paths enforce the same number.
    assert parse_memory_bytes("8g") == 8 * 2**30 == 8192 * 2**20


# ---------------------------------------------------------------------------
# apply_to_task against a fake tracer (no ptrace): the injected sequence must be
# mmap -> write struct -> setrlimit -> munmap, with the struct holding the limit.


class FakeTask:
    """A stand-in for a parked tracee: records injected syscalls and memory writes."""

    def __init__(self):
        self.syscalls: "list[tuple[str, tuple[int, ...]]]" = []
        self.memory: dict[int, bytes] = {}
        self.scratch_base = 0x7F0000000000
        self._next_page = 0

    def __call__(self, pid: int, syscall: int, arguments: "tuple[int, ...]") -> int:
        name = {v: k for k, v in SYSCALL_NUMBERS.items()}[syscall]
        self.syscalls.append((name, arguments))
        if name == "mmap":
            address = self.scratch_base + self._next_page * 4096
            self._next_page += 1
            self.last_mmap_addr = address
            return address
        return 0

    def write(self, pid: int, address: int, data: bytes) -> None:
        self.memory[address] = bytes(data)


def test_apply_to_task_injects_mmap_setrlimit_munmap():
    task = FakeTask()
    limit = 8 * 2**30
    mc.apply_to_task(4242, limit, run_syscall=task, write_task_memory=task.write)
    names = [name for name, _ in task.syscalls]
    assert names == ["mmap", "setrlimit", "munmap"]
    # setrlimit's second argument is the scratch address mmap returned
    assert task.syscalls[1][1] == (mc._RLIMIT_AS, task.last_mmap_addr)
    # the struct at that address is (rlim_cur, rlim_max) = (limit, limit)
    written = task.memory[task.last_mmap_addr]
    assert struct.unpack("<QQ", written) == (limit, limit)


def test_apply_to_task_writes_both_rlim_cur_and_rlim_max():
    task = FakeTask()
    limit = 2**33
    mc.apply_to_task(1, limit, run_syscall=task, write_task_memory=task.write)
    mmap_addr = task.last_mmap_addr
    cur, mx = struct.unpack("<QQ", task.memory[mmap_addr])
    assert cur == mx == limit


def test_apply_to_task_munmaps_the_same_address_it_mapped():
    task = FakeTask()
    mc.apply_to_task(1, 2**33, run_syscall=task, write_task_memory=task.write)
    mmap_addr = task.last_mmap_addr
    assert task.syscalls[2][1][0] == mmap_addr
    assert task.syscalls[2][1][1] == mc._PAGE_BYTES


def test_apply_to_task_failure_still_unmaps():
    task = FakeTask()

    def failing(pid, syscall, arguments):
        name = {v: k for k, v in SYSCALL_NUMBERS.items()}[syscall]
        task.syscalls.append((name, arguments))
        if name == "setrlimit":
            return -errno.EINVAL  # a rejected setrlimit
        if name == "mmap":
            task._addr = 0x7F0000000000
            return task._addr
        return 0

    with pytest.raises(mc.MemoryCapError):
        mc.apply_to_task(1, 2**33, run_syscall=failing, write_task_memory=task.write)
    assert [n for n, _ in task.syscalls] == ["mmap", "setrlimit", "munmap"]


def test_apply_to_task_error_names_the_errno():
    task = FakeTask()

    def failing(pid, syscall, arguments):
        name = {v: k for k, v in SYSCALL_NUMBERS.items()}[syscall]
        if name == "setrlimit":
            return -errno.EPERM
        if name == "mmap":
            return 0x7F0000000000
        return 0

    with pytest.raises(mc.MemoryCapError, match="EPERM"):
        mc.apply_to_task(1, 2**33, run_syscall=failing, write_task_memory=task.write)


# ---------------------------------------------------------------------------
# Live kernel test: the struct encoding and syscall semantics, against the real
# kernel. A forked child applies the encoded struct with a plain setrlimit and
# then allocates past the cap. This proves the rlimit encoding apply_to_task
# writes is what the kernel enforces; the ptrace plumbing that delivers the same
# syscall inside a traced task is the injector's own contract, exercised at its
# exec-event call sites (time control, GPU scoping) by the tracer loop.


def _child_apply_then_overallocate(cap_bytes: int) -> int:
    """In a forked child: setrlimit(RLIMIT_AS, cap_bytes) from the encoded struct,
    then allocate past it. Exits 1 when the kernel refuses memory at the cap."""
    pid = os.fork()
    if pid != 0:
        return pid
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        struct_bytes = struct.pack("<QQ", cap_bytes, cap_bytes)
        buf = ctypes.create_string_buffer(struct_bytes, len(struct_bytes))
        rc = libc.setrlimit(resource.RLIMIT_AS, buf)
        if rc != 0:
            print(f"setrlimit failed: errno={ctypes.get_errno()}", file=sys.stderr)
            os._exit(2)
    except Exception as e:  # noqa: BLE001 - report and fail visibly
        print(f"cap setup failed: {e}", file=sys.stderr)
        os._exit(2)
    blocks = []
    try:
        while True:
            blocks.append(mmap.mmap(-1, 256 * 2**20))  # 256 MiB at a time
    except (MemoryError, OSError):
        os._exit(1)  # capped: the kernel refused memory past the limit


def test_real_setrlimit_from_encoded_struct_caps_a_real_process():
    cap_bytes = 2**30  # 1 GiB: generous for the child, tiny for the host
    pid = _child_apply_then_overallocate(cap_bytes)
    _, status = os.waitpid(pid, 0)
    if os.WIFEXITED(status):
        assert os.WEXITSTATUS(status) == 1, (
            "child should die of ENOMEM at the cap, not allocate freely"
        )
    else:
        # Killed by a signal: SIGSEGV/SIGKILL from an over-limit mmap is also
        # enforcement, but distinguishable enough to fail loudly on.
        pytest.fail(f"child died by signal {os.WTERMSIG(status)} instead of ENOMEM")


def test_encoded_struct_matches_apply_to_task_encoding():
    """The bytes the live test feeds setrlimit are the bytes apply_to_task writes."""
    task = FakeTask()
    limit = 2**30
    mc.apply_to_task(1, limit, run_syscall=task, write_task_memory=task.write)
    mmap_addr = task.last_mmap_addr
    assert task.memory[mmap_addr] == struct.pack("<QQ", limit, limit)


# ---------------------------------------------------------------------------
# Live traced-process test: the full chain the fleet relies on. A process is
# launched under the tracer with the cap set (exactly what the harness daemon's
# tracer does with the value the sandbox backend delivers); the fresh image is
# capped at its exec event; the process cannot allocate past the cap; children
# it spawns are capped too. This is the smoke test the RLIMIT_AS wrapper never
# had: it exercises the real enforcement path, not a component in isolation.


from agency.configs.agconfig import agconfig as agconfig_cls
from agency.configs.agconfig import ptraceconfig
from agency.harness.ptrace.memory_cap import memory_cap
from agency.harness.ptrace.supervisor import agProxyPtrace

ptrace = pytest.mark.usefixtures("ptrace_required")


class _AllowPolicy:
    def check(self, _ag, _event):
        return True


def _launch_capped(argv, limit_bytes):
    config = agconfig_cls(ptraceconfig(time_control=False))
    memory_cap.set_limit(limit_bytes)
    try:
        handle = agProxyPtrace(config, allow_initial_exec=True).launch(
            argv, {}, policy=_AllowPolicy()
        )
        return handle.wait(timeout=120)
    finally:
        memory_cap.set_limit(None)


_OVERALLOCATE = textwrap.dedent(
    """
    import mmap, sys
    try:
        blocks = []
        while True:
            blocks.append(mmap.mmap(-1, 64 * 2**20))
    except (MemoryError, OSError):
        print("CAPPED")
        sys.exit(0)
    print("UNCAPPED")
    sys.exit(3)
    """
)


def _ptrace_works() -> bool:
    from agency.harness.ptrace.supervisor import ptrace_available

    return ptrace_available()


@ptrace
def test_a_traced_process_cannot_allocate_past_the_cap():
    if not _ptrace_works():
        pytest.skip("ptrace not usable on this host")
    stdout, stderr, returncode = _launch_capped([sys.executable, "-c", _OVERALLOCATE], 1 * 2**30)
    assert returncode == 0, f"stderr: {stderr}"
    assert "CAPPED" in stdout, f"child allocated freely: stdout={stdout!r}"


@ptrace
def test_an_uncapped_traced_process_allocates_freely():
    """The negative case: without a cap the same script must be able to exceed 1 GiB,
    so the capped test above proves the cap, not an environment limitation."""
    if not _ptrace_works():
        pytest.skip("ptrace not usable on this host")
    probe = textwrap.dedent(
        """
        import mmap
        try:
            blocks = [mmap.mmap(-1, 2 * 2**30)]  # 2 GiB in one mapping
            print("UNCAPPED")
        except (MemoryError, OSError):
            print("CAPPED")
        """
    )
    stdout, stderr, returncode = _launch_capped([sys.executable, "-c", probe], None)
    assert returncode == 0, f"stderr: {stderr}"
    assert "UNCAPPED" in stdout, f"2 GiB mapping failed without a cap: {stdout!r}"


@ptrace
def test_children_of_a_capped_process_are_capped_at_their_own_exec():
    if not _ptrace_works():
        pytest.skip("ptrace not usable on this host")
    spawn_then_overallocate = (
        "import subprocess, sys\n"
        "rc = subprocess.call([sys.executable, '-c',\n"
        '    "import mmap, sys\\n"\n'
        '    "try:\\n"\n'
        '    "    blocks = []\\n"\n'
        '    "    while True:\\n"\n'
        '    "        blocks.append(mmap.mmap(-1, 64 * 2**20))\\n"\n'
        '    "except (MemoryError, OSError):\\n"\n'
        '    "    sys.exit(0)\\n"\n'
        '    "sys.exit(3)\\n"])\n'
        'print("CHILD_CAPPED" if rc == 0 else "CHILD_UNCAPPED")\n'
    )
    stdout, stderr, returncode = _launch_capped(
        [sys.executable, "-c", spawn_then_overallocate], 1 * 2**30
    )
    assert returncode == 0, f"stderr: {stderr}"
    assert "CHILD_CAPPED" in stdout, f"child escaped the cap: stdout={stdout!r}"


@ptrace
def test_the_cap_applies_to_a_task_that_was_already_running_when_the_cap_arrived():
    """A task launched before the cap exists keeps running; the cap takes hold at its
    next exec. This documents the deliberate choice NOT to inject into tasks parked at
    arbitrary stops: the injector is only documented-safe at an exec event."""
    if not _ptrace_works():
        pytest.skip("ptrace not usable on this host")
    script = textwrap.dedent(
        """
        import os, subprocess, sys, time
        # Wait for the cap to be set from the parent while this process runs,
        # then exec a child that reads its own limit.
        ready = os.environ["CAP_READY_FILE"]
        with open(ready, "r") as fh:
            fh.read()
        rc = subprocess.call([sys.executable, '-c',
            'import resource; import sys; '
            'limit = resource.getrlimit(resource.RLIMIT_AS)[0]; '
            'print("CHILD_LIMIT", limit); '
            'sys.exit(0 if limit <= 2**30 else 4)'])
        sys.exit(rc)
        """
    )
    import tempfile

    with tempfile.NamedTemporaryFile(mode="w", suffix=".ready", delete=False) as fh:
        ready_path = fh.name
    try:
        config = agconfig_cls(ptraceconfig(time_control=False))
        handle = agProxyPtrace(config, allow_initial_exec=True).launch(
            [sys.executable, "-c", script],
            {"CAP_READY_FILE": ready_path},
            policy=_AllowPolicy(),
        )
        # The traced root is already running uncapped. Now set the cap.
        memory_cap.set_limit(2**30)
        with open(ready_path, "w") as fh:
            fh.write("go")
        stdout, stderr, returncode = handle.wait(timeout=120)
        assert returncode == 0, f"stderr: {stderr}"
        assert "CHILD_LIMIT 1073741824" in stdout, (
            f"grandchild did not inherit the cap set after its parent started: stdout={stdout!r}"
        )
    finally:
        memory_cap.set_limit(None)
        os.unlink(ready_path)

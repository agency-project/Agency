"""Virtual monotonic clock for a ptrace-supervised process tree.

While every task is parked the clock stands still: reads return real time minus the total
frozen time, and timers armed in the kernel are disarmed for the freeze and re-armed after.

The syscalls run inside a parked task and the rewritten deadlines need user memory. That
memory is a private mapping this module injects into each new image at its exec event, never
a region below the task's stack pointer, which other tasks or live data may occupy.
"""

from __future__ import annotations

import ctypes
import errno
import os
import re
import struct
import time
from typing import Callable

from . import _ctypes_defs as pt

_SYSCALL = pt.SYSCALL_NUMBERS
_PROT_READ_WRITE = 0x3
_MAP_PRIVATE_ANONYMOUS = 0x22
# One 64-byte slot per task: a 32-byte timer value and the 32-byte previous value it replaces.
_SLOT_BYTES = 64
_SCRATCH_MAPPING_BYTES = 1 << 16
_SLOTS_PER_MAPPING = _SCRATCH_MAPPING_BYTES // _SLOT_BYTES
_MONOTONIC_CLOCKS = frozenset({1, 4, 6, 7})
_REALTIME_CLOCKS = frozenset({0, 5})
_NS_PER_SECOND = 10**9
_NO_SYSCALL = 2**64 - 1  # orig_rax value that makes the kernel skip the syscall
# Absolute-deadline waits: syscall -> (register holding the user pointer, struct size, timespec offset).
_ABSOLUTE_DEADLINE = {
    _SYSCALL["clock_nanosleep"]: ("rdx", 16, 0),
    _SYSCALL["futex"]: ("r10", 16, 0),
    _SYSCALL["timerfd_settime"]: ("rdx", 32, 16),
}
# Timed waits the kernel restarts on its own after a stop, against a stale real-time deadline.
_RESTARTED_TIMED_WAITS = frozenset(
    _SYSCALL[name] for name in ("poll", "nanosleep", "futex", "restart_syscall", "clock_nanosleep")
)


class ScratchMappingError(OSError):
    """The scratch mapping of a new image could not be created."""


class _ScratchMapping:
    """An injected anonymous mapping and the task that owns each of its slots.

    Every task that runs in the address space the mapping lives in, and in the copies
    forked from it, shares this object, so slots stay unique across all of them."""

    def __init__(self, base_address: int) -> None:
        self.base_address = base_address
        self._slot_of_task: "dict[int, int]" = {}
        self._free_slots = list(range(_SLOTS_PER_MAPPING - 1, -1, -1))

    def slot_address(self, task: int) -> "int | None":
        slot = self._slot_of_task.get(task)
        if slot is None:
            if not self._free_slots:
                return None
            slot = self._slot_of_task[task] = self._free_slots.pop()
        return self.base_address + slot * _SLOT_BYTES

    def release(self, task: int) -> None:
        slot = self._slot_of_task.pop(task, None)
        if slot is not None:
            self._free_slots.append(slot)


class TimeController:
    """Owns the virtual clock offset and the timer bookkeeping for one traced tree."""

    def __init__(
        self,
        virtualize_realtime: bool = False,
        report: "Callable[[dict], None] | None" = None,
    ) -> None:
        self.paused_ns = 0
        self.frozen = False
        self.virtualize_realtime = virtualize_realtime
        self._virtual_clocks = _MONOTONIC_CLOCKS | (
            _REALTIME_CLOCKS if virtualize_realtime else frozenset()
        )
        self._frozen_at_ns = 0
        self._disarmed_timers: "list[tuple[int, int, int, int, int]]" = []
        self._scratch_mapping_of_task: "dict[int, _ScratchMapping]" = {}
        # Called with a description whenever time control skips a task it could not serve.
        self._report = report
        self._reported: "set[tuple[int, str]]" = set()

    def _report_skipped(self, pid: int, operation: str, reason: str) -> None:
        """Report once per task and operation; a skipped trap would otherwise repeat on every wait."""
        if self._report is None or (pid, operation) in self._reported:
            return
        self._reported.add((pid, operation))
        try:
            executable = os.readlink(f"/proc/{pid}/exe")
        except OSError:
            executable = None
        self._report(
            {"operation": operation, "pid": pid, "executable": executable, "reason": reason}
        )

    def on_spawn(self, parent: int, child: int) -> None:
        """A task created without an exec runs in the parent's mapping or in a copy of it."""
        mapping = self._scratch_mapping_of_task.get(parent)
        if mapping is not None:
            self._scratch_mapping_of_task[child] = mapping

    def on_exit(self, pid: int) -> None:
        mapping = self._scratch_mapping_of_task.pop(pid, None)
        if mapping is not None:
            mapping.release(pid)
        self._reported = {key for key in self._reported if key[0] != pid}

    def on_exec(self, pid: int) -> None:
        """Give the new image its scratch mapping and hide its vDSO.

        Without the vDSO, libc and Go fall back to real, trappable syscalls. Raises
        ScratchMappingError if the mapping cannot be made, since the image would then run
        with timers that are not virtualized."""
        self.on_exit(pid)
        try:
            self._hide_vdso(pid)
        finally:
            self._map_scratch(pid)

    def _map_scratch(self, pid: int) -> None:
        arguments = (
            0,
            _SCRATCH_MAPPING_BYTES,
            _PROT_READ_WRITE,
            _MAP_PRIVATE_ANONYMOUS,
            2**64 - 1,
            0,
        )
        try:
            address = self._run_syscall_in_task(pid, _SYSCALL["mmap"], arguments)
        except (OSError, pt.PtraceError) as exc:
            if exc.errno == errno.ESRCH:
                return  # the task is already gone
            raise ScratchMappingError(f"could not inject an mmap into pid {pid}: {exc!r}") from exc
        if address <= 0:
            name = errno.errorcode.get(-address, f"result {address}")
            raise ScratchMappingError(f"the injected mmap failed in pid {pid}: {name}")
        self._scratch_mapping_of_task[pid] = _ScratchMapping(address)

    def _scratch_slot(self, pid: int, operation: str) -> "int | None":
        mapping = self._scratch_mapping_of_task.get(pid)
        if mapping is None:
            self._report_skipped(pid, operation, "the task has no scratch mapping")
            return None
        address = mapping.slot_address(pid)
        if address is None:
            self._report_skipped(pid, operation, "the scratch mapping has no free slot")
        return address

    def _hide_vdso(self, pid: int) -> None:
        address = pt.get_regs(pid).rsp
        argument_count = struct.unpack("<Q", pt.read_bytes(pid, address, 8))[0]
        address += 8 * (argument_count + 2)  # skip argc, argv[] and its NULL
        while struct.unpack("<Q", pt.read_bytes(pid, address, 8))[0]:
            address += 8
        address += 8
        while True:
            key = struct.unpack("<QQ", pt.read_bytes(pid, address, 16))[0]
            if key == 0:
                return
            if key == 33:  # AT_SYSINFO_EHDR becomes AT_IGNORE
                pt.write_bytes(pid, address, struct.pack("<QQ", 1, 0))
                return
            address += 16

    def on_trap(self, pid: int, regs: "pt.UserRegsStruct") -> None:
        """Answer a trapped clock read, or move an absolute deadline from virtual to real time."""
        syscall = regs.orig_rax
        return_value = None
        if syscall == _SYSCALL["clock_gettime"] and regs.rdi in self._virtual_clocks:
            virtual_ns = time.clock_gettime_ns(regs.rdi) - self.paused_ns
            pt.write_bytes(pid, regs.rsi, struct.pack("<qq", *divmod(virtual_ns, _NS_PER_SECOND)))
            return_value = 0
        elif syscall == _SYSCALL["gettimeofday"]:
            virtual_ns = time.time_ns() - self.paused_ns
            if regs.rdi:
                seconds, nanoseconds = divmod(virtual_ns, _NS_PER_SECOND)
                pt.write_bytes(pid, regs.rdi, struct.pack("<qq", seconds, nanoseconds // 1000))
            return_value = 0
        elif syscall == _SYSCALL["time"]:
            return_value = (time.time_ns() - self.paused_ns) // _NS_PER_SECOND
            if regs.rdi:
                pt.write_bytes(pid, regs.rdi, struct.pack("<q", return_value))
        elif syscall in _ABSOLUTE_DEADLINE and self.paused_ns:
            if syscall == _SYSCALL["clock_nanosleep"]:
                clock = regs.rdi
            elif syscall == _SYSCALL["futex"]:
                clock = 0 if regs.rsi & 256 else 1  # FUTEX_CLOCK_REALTIME
            else:
                try:
                    with open(f"/proc/{pid}/fdinfo/{regs.rdi}", encoding="utf-8") as fdinfo:
                        clock = int(re.search(r"clockid:\s*(\d+)", fdinfo.read())[1])
                except (OSError, TypeError):
                    return  # bad descriptor: let the kernel fail the call itself
            if clock in self._virtual_clocks:
                pointer_register, size, deadline_offset = _ABSOLUTE_DEADLINE[syscall]
                user_struct = bytearray(pt.read_bytes(pid, getattr(regs, pointer_register), size))
                seconds, nanoseconds = struct.unpack_from("<qq", user_struct, deadline_offset)
                real_ns = seconds * _NS_PER_SECOND + nanoseconds + self.paused_ns
                struct.pack_into(
                    "<qq", user_struct, deadline_offset, *divmod(real_ns, _NS_PER_SECOND)
                )
                scratch_address = self._scratch_slot(pid, "absolute_deadline_rewrite")
                if scratch_address is None:
                    return  # no scratch memory: the wait keeps its virtual deadline
                pt.write_bytes(pid, scratch_address, bytes(user_struct))
                setattr(regs, pointer_register, scratch_address)
                pt.set_regs(pid, regs)
        if return_value is not None:
            regs.orig_rax, regs.rax = _NO_SYSCALL, return_value
            pt.set_regs(pid, regs)

    def freeze(self, injectable_pids: "list[int]") -> None:
        """Stop the clock. Call with every task parked; *injectable_pids* are those parked outside a syscall."""
        injection_pid_by_tgid: "dict[int, int]" = {}
        unmapped_pid_by_tgid: "dict[int, int]" = {}
        for pid in injectable_pids:
            regs = pt.get_regs(pid)
            restart_code = -ctypes.c_longlong(regs.rax).value
            if regs.orig_rax in _RESTARTED_TIMED_WAITS and restart_code in (516, 514):
                # The kernel would restart this wait against a stale deadline; EINTR makes the program retry.
                regs.rax, regs.orig_rax = (-4) & _NO_SYSCALL, _NO_SYSCALL
                pt.set_regs(pid, regs)
            with open(f"/proc/{pid}/status", encoding="utf-8") as status_file:
                tgid = next(
                    int(line.split()[1]) for line in status_file if line.startswith("Tgid:")
                )
            if pid in self._scratch_mapping_of_task:
                injection_pid_by_tgid.setdefault(tgid, pid)
            else:
                unmapped_pid_by_tgid.setdefault(tgid, pid)
        for tgid, pid in unmapped_pid_by_tgid.items():
            if tgid not in injection_pid_by_tgid:
                self._scratch_slot(pid, "freeze_timers")  # reports why its timers are not frozen

        self._disarmed_timers = []
        for tgid, pid in injection_pid_by_tgid.items():
            timers = [(_SYSCALL["setitimer"], 0)]
            try:
                timers += [
                    (_SYSCALL["timerfd_settime"], int(fd))
                    for fd in os.listdir(f"/proc/{tgid}/fd")
                    if os.readlink(f"/proc/{tgid}/fd/{fd}") == "anon_inode:[timerfd]"
                ]
                with open(f"/proc/{tgid}/timers", encoding="utf-8") as timer_list:
                    timers += [
                        (_SYSCALL["timer_settime"], int(line.split()[1]))
                        for line in timer_list
                        if line.startswith("ID: ")
                    ]
            except OSError:
                pass
            for syscall, selector in timers:
                unit_ns = 1000 if syscall == _SYSCALL["setitimer"] else 1
                expired_unread = armed_before = False
                try:
                    if syscall == _SYSCALL["timerfd_settime"]:
                        # timerfd_settime() discards an expiration nobody has read yet.
                        with open(f"/proc/{tgid}/fdinfo/{selector}", encoding="utf-8") as fdinfo:
                            text = fdinfo.read()
                        expired_unread = int(re.search(r"ticks:\s*(\d+)", text)[1]) > 0
                        current_value, current_interval = [
                            tuple(map(int, pair)) for pair in re.findall(r"\((\d+), (\d+)\)", text)
                        ]
                        armed_before = any(current_value)
                        if expired_unread and not any(current_interval):
                            continue
                    old = struct.unpack("<qqqq", self._inject(pid, syscall, selector, bytes(32)))
                except (OSError, pt.PtraceError):
                    continue
                interval_ns = old[0] * _NS_PER_SECOND + old[1] * unit_ns
                value_ns = old[2] * _NS_PER_SECOND + old[3] * unit_ns
                if expired_unread or (armed_before and value_ns == 0):
                    value_ns = 1  # expired meanwhile: keep one expiration pending
                elif value_ns == 0:
                    value_ns = interval_ns  # periodic timer caught while reloading
                if value_ns > 0:
                    self._disarmed_timers.append((pid, syscall, selector, interval_ns, value_ns))
        self._frozen_at_ns = time.monotonic_ns()
        self.frozen = True

    def thaw(self) -> None:
        """Restart the clock and re-arm the timers. Call before any task resumes."""
        self.paused_ns += time.monotonic_ns() - self._frozen_at_ns
        for pid, syscall, selector, interval_ns, value_ns in self._disarmed_timers:
            unit_ns = 1000 if syscall == _SYSCALL["setitimer"] else 1
            fields = []
            for total_ns in (interval_ns, value_ns):
                fields += [total_ns // _NS_PER_SECOND, total_ns % _NS_PER_SECOND // unit_ns]
            if fields[2] == fields[3] == 0:
                fields[3] = 1
            try:
                self._inject(pid, syscall, selector, struct.pack("<qqqq", *fields))
            except (OSError, pt.PtraceError):
                pass
        self._disarmed_timers = []
        self.frozen = False

    def _inject(self, pid: int, syscall: int, selector: int, new_value: bytes) -> bytes:
        """Run one timer syscall inside parked task *pid*; return the timer's previous 32-byte value."""
        scratch_address = self._scratch_slot(pid, "freeze_timers")
        if scratch_address is None:
            raise OSError(f"pid {pid} has no scratch slot")
        pt.write_bytes(pid, scratch_address, new_value)
        old_address = scratch_address + 32
        arguments = (
            (selector, scratch_address, old_address, 0)
            if syscall == _SYSCALL["setitimer"]
            else (selector, 0, scratch_address, old_address)
        )
        self._run_syscall_in_task(pid, syscall, arguments)
        return pt.read_bytes(pid, old_address, 32)

    def _run_syscall_in_task(self, pid: int, syscall: int, arguments: "tuple[int, ...]") -> int:
        """Run *syscall* inside parked task *pid* and return its signed result."""
        saved_regs = pt.get_regs(pid)
        # Block every signal meanwhile: a pending one would push a handler frame onto the stack.
        previous_mask, all_signals = ctypes.c_uint64(), ctypes.c_uint64(2**64 - 1)
        pt.ptrace(pt.PTRACE_GETSIGMASK, pid, 8, ctypes.addressof(previous_mask))
        pt.ptrace(pt.PTRACE_SETSIGMASK, pid, 8, ctypes.addressof(all_signals))
        injected_regs = pt.get_regs(pid)
        injected_regs.rax, injected_regs.orig_rax = syscall, _NO_SYSCALL
        (
            injected_regs.rdi,
            injected_regs.rsi,
            injected_regs.rdx,
            injected_regs.r10,
            injected_regs.r8,
            injected_regs.r9,
        ) = (*arguments, 0, 0, 0, 0, 0, 0)[:6]
        with open(f"/proc/{pid}/mem", "r+b", buffering=0) as task_memory:
            task_memory.seek(saved_regs.rip)
            original_code = task_memory.read(2)
            try:
                task_memory.seek(saved_regs.rip)
                task_memory.write(b"\x0f\x05")  # a `syscall` instruction at the resume point
                pt.set_regs(pid, injected_regs)
                for _ in range(6):
                    pt.ptrace(pt.PTRACE_SINGLESTEP, pid, 0, 0)
                    _, status = os.waitpid(pid, pt.WAIT_ALL)
                    if (status >> 16) in (pt.PTRACE_EVENT_SECCOMP, pt.PTRACE_EVENT_STOP):
                        continue
                    stepped_regs = pt.get_regs(pid)
                    if stepped_regs.rip == saved_regs.rip + 2:
                        break
                    # Stopped inside a syscall (the exec event): the step only finished it.
                    pt.set_regs(pid, injected_regs)
                else:
                    raise OSError(f"injected syscall {syscall} did not run in pid {pid}")
                result = ctypes.c_longlong(stepped_regs.rax).value
            finally:
                task_memory.seek(saved_regs.rip)
                task_memory.write(original_code)
                # Leave the task as the kernel would after a handler-less stop, emulating a pending restart.
                pending_result = ctypes.c_longlong(saved_regs.rax).value
                if ctypes.c_longlong(saved_regs.orig_rax).value >= 0:
                    if pending_result in (-512, -513, -514):
                        saved_regs.rax, saved_regs.rip = saved_regs.orig_rax, saved_regs.rip - 2
                    elif pending_result == -516:
                        saved_regs.rax = _SYSCALL["restart_syscall"]
                        saved_regs.rip -= 2
                saved_regs.orig_rax = _NO_SYSCALL
                pt.set_regs(pid, saved_regs)
                pt.ptrace(pt.PTRACE_SETSIGMASK, pid, 8, ctypes.addressof(previous_mask))
        return result

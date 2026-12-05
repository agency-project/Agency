"""Run a system call inside a task the tracer holds stopped.

The task is parked at a stop with its registers readable: a ``syscall`` instruction is
written at its resume point, the registers are set up for the call, the task is stepped
over it, and everything is put back as it was. Time control and GPU scoping both use it
at a new image's exec event, where no user instruction has run yet."""

from __future__ import annotations

import ctypes
import os

from . import _ctypes_defs as pt

_SYSCALL = pt.SYSCALL_NUMBERS
NO_SYSCALL = 2**64 - 1  # orig_rax value that makes the kernel skip the syscall
_NO_SYSCALL = NO_SYSCALL


def run_syscall_in_task(pid: int, syscall: int, arguments: "tuple[int, ...]") -> int:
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

"""Run a system call inside a task the tracer holds stopped.

The task is parked at a stop with its registers readable: a ``syscall`` instruction is
written at its resume point, the registers are set up for the call, the task is stepped
over it, and everything is put back as it was. Time control and GPU scoping both use it
at a new image's exec event, where no user instruction has run yet."""

from __future__ import annotations

import ctypes
import os

from . import _ctypes_defs as pt


def run_syscall_in_task(pid: int, syscall: int, arguments: "tuple[int, ...]") -> int:
    """Run *syscall* inside parked task *pid* and return its signed result."""
    saved_regs = pt.get_regs(pid)
    # Block every signal meanwhile: a pending one would push a handler frame onto the stack.
    previous_mask, all_signals = ctypes.c_uint64(), ctypes.c_uint64(2**64 - 1)
    pt.ptrace(pt.PTRACE_GETSIGMASK, pid, 8, ctypes.addressof(previous_mask))
    pt.ptrace(pt.PTRACE_SETSIGMASK, pid, 8, ctypes.addressof(all_signals))
    try:
        injected_regs = pt.get_regs(pid)
        pt.prepare_injected_syscall(injected_regs, syscall)
        for index, arg in enumerate((*arguments, 0, 0, 0, 0, 0, 0)[:6]):
            pt.set_arg(injected_regs, index, arg)
        address = pt.syscall_patch_address(saved_regs)
        pt.set_instruction_pointer(injected_regs, address)
        opcode = pt.SYSCALL_INSTRUCTION
        with open(f"/proc/{pid}/mem", "r+b", buffering=0) as task_memory:
            task_memory.seek(address)
            original_code = task_memory.read(len(opcode))
            if len(original_code) != len(opcode):
                raise OSError("Could not read the full instruction at the tracee's resume point")
            try:
                task_memory.seek(address)
                task_memory.write(opcode)
                pt.set_regs(pid, injected_regs)
                for _ in range(6):
                    pt.ptrace(pt.PTRACE_SINGLESTEP, pid, 0, 0)
                    _, status = os.waitpid(pid, pt.WAIT_ALL)
                    if not os.WIFSTOPPED(status):
                        raise ProcessLookupError(
                            f"Tracee {pid} exited while applying a resource control"
                        )
                    if (status >> 16) in (pt.PTRACE_EVENT_SECCOMP, pt.PTRACE_EVENT_STOP):
                        continue
                    stepped_regs = pt.get_regs(pid)
                    if pt.instruction_pointer(stepped_regs) == address + len(opcode):
                        return pt.syscall_result(stepped_regs)
                    # At an exec stop, the first step may only finish that syscall.
                    pt.set_regs(pid, injected_regs)
                raise OSError(f"Could not apply syscall {syscall} in pid {pid}")
            finally:
                task_memory.seek(address)
                task_memory.write(original_code)
                pt.restore_injected_registers(pid, saved_regs)
    finally:
        pt.ptrace(pt.PTRACE_SETSIGMASK, pid, 8, ctypes.addressof(previous_mask))

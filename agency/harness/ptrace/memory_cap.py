"""The address-space cap this daemon's traced process trees run under.

A sandbox without a cgroup memory controller cannot limit a jail's total memory, so its
memory limit is applied as a cap on each traced task's address space: at every exec the
tracer injects ``setrlimit(RLIMIT_AS, cap)`` into the fresh image (see ``TracerLoop``),
and a task already running when the cap arrives is capped the next time it execs. One cap
serves every tracer loop the daemon starts, so a change reaches trees already running and
applies to ones started later.

Per-task address space, not a jail-wide total: an unbounded number of tasks could
sum past the cap. It stops the single runaway allocation that kills a host, which is
the failure mode cgroup-less jails otherwise have no defense against."""

from __future__ import annotations

import errno
import struct
import threading
import weakref
from typing import Callable

from . import _ctypes_defs as pt
from ._syscall_injection import run_syscall_in_task


class MemoryCap:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._limit_bytes: "int | None" = None
        self._loops: "weakref.WeakSet" = weakref.WeakSet()

    def limit_bytes(self) -> "int | None":
        """The per-task address-space cap in bytes; None when no cap is set."""
        with self._lock:
            return self._limit_bytes

    def register(self, loop) -> None:
        """Have *loop* apply every later change of the cap."""
        with self._lock:
            self._loops.add(loop)

    def set_limit(self, limit_bytes: "int | None") -> None:
        """Cap every traced task's address space to *limit_bytes* (None lifts the cap)."""
        if limit_bytes is not None and (
            isinstance(limit_bytes, bool) or not isinstance(limit_bytes, int) or limit_bytes <= 0
        ):
            raise ValueError(f"not a byte limit: {limit_bytes!r}")
        with self._lock:
            self._limit_bytes = limit_bytes
            loops = list(self._loops)
        for loop in loops:
            loop.apply_memory_cap()


# The daemon is one process serving one sandbox, so one cap is shared by all its loops.
memory_cap = MemoryCap()

__all__ = ["MemoryCap", "memory_cap"]


# --- tracer-side application -------------------------------------------------
#
# The cap is applied to each task at its exec event: the image has not run a
# user instruction yet, the task is parked at a stop with readable registers,
# and the syscall injector is documented-safe there (time control and GPU
# scoping inject at the same point). The rlimit struct ({cur, max}, two
# 64-bit words) needs task memory, so the sequence is the same one GPU scoping
# uses: map a scratch page, write the struct, run setrlimit, unmap.

_RLIMIT_AS = 9  # asm-generic/resource.h; same on every architecture that has it
_STRUCT_BYTES = 16
_PAGE_BYTES = 4096
_MMAP_SCRATCH = (
    0,
    _PAGE_BYTES,
    0x1 | 0x2,  # PROT_READ | PROT_WRITE
    0x02 | 0x20,  # MAP_PRIVATE | MAP_ANONYMOUS
    2**64 - 1,  # fd: -1 as size_t
    0,  # offset
)


class MemoryCapError(Exception):
    """Injecting the cap into a task failed; the caller decides fatal vs. logged."""


def _checked(result: int, what: str) -> int:
    if result < 0:
        name = errno.errorcode.get(-result, str(-result))
        raise MemoryCapError(f"{what}: {name}")
    return result


def apply_to_task(
    pid: int,
    limit_bytes: int,
    run_syscall: "Callable[[int, int, tuple[int, ...]], int]" = run_syscall_in_task,
    write_task_memory: "Callable[[int, int, bytes], None]" = pt.write_bytes,
) -> None:
    """Set task *pid*'s RLIMIT_AS to *limit_bytes*, stopped at a syscall stop.

    Lowering the limit below the task's current usage succeeds by design: the
    kernel allows rlimits to drop below what is already mapped, and later
    growth fails with ENOMEM -- which is the enforcement."""
    scratch = _checked(
        run_syscall(pid, pt.SYSCALL_NUMBERS["mmap"], _MMAP_SCRATCH), "mapping scratch memory"
    )
    try:
        write_task_memory(pid, scratch, struct.pack("<QQ", limit_bytes, limit_bytes))
        _checked(
            run_syscall(
                pid,
                pt.SYSCALL_NUMBERS["setrlimit"],
                (_RLIMIT_AS, scratch),
            ),
            f"setting RLIMIT_AS to {limit_bytes}",
        )
    finally:
        _checked(
            run_syscall(pid, pt.SYSCALL_NUMBERS["munmap"], (scratch, _PAGE_BYTES, 0, 0, 0, 0)),
            "unmapping scratch memory",
        )

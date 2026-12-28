"""Seccomp filter construction for agproxy_ptrace, via the `pyseccomp`
library (pure-Python ctypes bindings to libseccomp, API-compatible with
libseccomp's own Python bindings).

The filter's default action is ALLOW -- agproxy_ptrace does not sandbox the
traced process by denying syscalls wholesale, it only asks the kernel to
stop-and-report the specific syscalls the caller wants observed
(`SECCOMP_RET_TRACE`, i.e. pyseccomp's `TRACE` action). Every other syscall
runs untouched, at native speed, with no ptrace-stop overhead at all --
that's the whole point of installing a filter instead of full
PTRACE_SYSCALL single-stepping.
"""

from __future__ import annotations

import pyseccomp as seccomp

from . import _ctypes_defs as pt


def resolve_trace_syscalls(syscalls) -> dict[int, str]:
    """Reject syscall names with no native ABI number before starting a tracee."""
    names = {}
    for name in syscalls:
        number = seccomp.resolve_syscall(seccomp.Arch.NATIVE, name)
        if not isinstance(number, int) or number < 0:
            raise ValueError(f"Syscall {name!r} is unavailable on this Linux architecture")
        names[number] = name
    return names


def clock_syscalls(time_realtime: bool) -> tuple[str, ...]:
    names = ("clock_gettime", "clock_nanosleep", "timerfd_settime", "futex")
    if time_realtime:
        names += tuple(name for name in ("gettimeofday", "time") if name in pt.SYSCALL_NUMBERS)
    return names


def install_trace_filter(
    syscalls: "list[str] | tuple[str, ...]",
    time_control: bool = False,
    time_realtime: bool = False,
    cpu_pinning: bool = False,
) -> None:
    """Install a seccomp filter in the CALLING (traced) child, after
    PTRACE_TRACEME and before execve. The tracer must already have
    PTRACE_O_TRACESECCOMP set by then, or a filtered syscall fails with
    ENOSYS instead of trapping -- see agProxyPtrace.launch()'s SIGSTOP sync.

    With *time_control*, clock reads trap, and so do the timed waits that take an
    absolute deadline; relative waits never trap (see time_ctrl.py). With *cpu_pinning*,
    sched_setaffinity traps so a request can be kept inside the allowed CPUs."""
    filt = seccomp.SyscallFilter(defaction=seccomp.ALLOW)
    for name in syscalls:
        filt.add_rule(seccomp.TRACE(0), name)
    if cpu_pinning:
        filt.add_rule(seccomp.TRACE(0), "sched_setaffinity")
    if time_control:
        for name in ("clock_gettime", "gettimeofday", "time"):
            if name in clock_syscalls(time_realtime):
                filt.add_rule(seccomp.TRACE(0), name)
        absolute_flag = seccomp.Arg(1, seccomp.MASKED_EQ, 1, 1)
        filt.add_rule(seccomp.TRACE(0), "clock_nanosleep", absolute_flag)
        filt.add_rule(seccomp.TRACE(0), "timerfd_settime", absolute_flag)
        wait_bitset = seccomp.Arg(1, seccomp.MASKED_EQ, 0x7F, 9)
        filt.add_rule(seccomp.TRACE(0), "futex", wait_bitset, seccomp.Arg(3, seccomp.NE, 0))
    filt.load()

"""Resource counters for process trees visible to the current macOS user."""

from __future__ import annotations

import ctypes
import os
from functools import cache

from ...harness.process_info import darwin_libproc, process_info, related_processes

_MIB = 2**20
_RUSAGE_INFO_V4 = 4


class _RusageV4(ctypes.Structure):
    _fields_ = [
        ("uuid", ctypes.c_uint8 * 16),
        ("user_ticks", ctypes.c_uint64),
        ("system_ticks", ctypes.c_uint64),
        ("wakeups_pages_wired", ctypes.c_uint64 * 4),
        ("resident_bytes", ctypes.c_uint64),
        ("footprint_lifetime_child", ctypes.c_uint64 * 9),
        ("disk_read_bytes", ctypes.c_uint64),
        ("disk_write_bytes", ctypes.c_uint64),
        ("qos_and_other", ctypes.c_uint64 * 17),
    ]


class _MachTimebase(ctypes.Structure):
    _fields_ = [("numerator", ctypes.c_uint32), ("denominator", ctypes.c_uint32)]


@cache
def _nanoseconds_per_tick() -> float:
    """Length of the clock tick CPU times are counted in: 1 ns on Intel, 41.67 ns on Apple Silicon."""
    timebase = _MachTimebase()
    if ctypes.CDLL(None).mach_timebase_info(ctypes.byref(timebase)) != 0:
        raise OSError("mach_timebase_info failed")
    return timebase.numerator / timebase.denominator


def _usage(pid):
    lib = darwin_libproc()
    lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    usage = _RusageV4()
    if lib.proc_pid_rusage(pid, _RUSAGE_INFO_V4, ctypes.byref(usage)) != 0:
        return None
    return (
        (usage.user_ticks + usage.system_ticks) * _nanoseconds_per_tick() / 1e3,
        usage.resident_bytes / _MIB,
        usage.disk_read_bytes,
        usage.disk_write_bytes,
    )


class DarwinMetrics:
    def __init__(self, process_table, roots):
        self._process_table = process_table
        self._roots = roots
        self._root = process_info(os.getpid())
        self._previous = {}
        self._totals = {}

    def sample(self, timestamp, emit):
        roots = self._roots()
        if self._root is not None:
            roots[None] = self._root
        # Sample agent-owned trees before the host tree so each process's row
        # retains its agent identity while the workload total still sees it.
        seen = {}
        current = {}
        for scope, original in roots.items():
            root = process_info(original.pid)
            if root is None or root.zombie or root.started != original.started:
                continue
            totals = self._totals.setdefault(scope, [0.0, 0, 0])
            members = {root.pid: root}
            parents = {root.pid}
            while parents:
                discovered = {
                    child.pid: child
                    for child in related_processes(None, parents)
                    if not child.zombie and child.pid not in members
                }
                members.update(discovered)
                parents = set(discovered)
            memory = 0.0
            available = False
            for process in members.values():
                identity = f"{process.pid}-{process.started}"
                if identity not in seen:
                    values = _usage(process.pid)
                    verified = process_info(process.pid)
                    if verified is None or verified.started != process.started:
                        values = None
                    seen[identity] = values
                    if values is not None:
                        self._record_process(timestamp, identity, process, scope, values, emit)
                values = seen[identity]
                if values is None:
                    continue
                available = True
                cpu, rss, read, written = values
                memory += rss
                key = (scope, identity)
                cumulative = (cpu, read, written)
                current[key] = cumulative
                if (previous := self._previous.get(key)) is not None:
                    for i, value in enumerate(cumulative):
                        totals[i] += max(0, value - previous[i])
            if available:
                if scope is None:
                    emit("workload:memory_mb", memory)
                    prefix = "workload"
                else:
                    emit(f"sandbox:{scope}:mem_mb", memory)
                    # Cumulative counters use the same "cg" series names as Linux cgroups.
                    prefix = f"cg:{scope}"
                for name, value in zip(("cpu_us", "io_r", "io_w"), totals, strict=True):
                    emit(f"{prefix}:{name}", float(value))
        self._previous = current
        emit("host:cpu_count", float(os.cpu_count() or 1))
        emit("host:load1", os.getloadavg()[0])

    def _record_process(self, timestamp, identity, process, scope, values, emit):
        info = self._process_table.get(identity)
        if info is None:
            trace_pid = process.pid
            if any(row["pid"] == process.pid for row in self._process_table.values()):
                trace_pid = 1_000_000_000 + len(self._process_table)
            info = {
                "identity": identity,
                "pid": process.pid,
                "start_ticks": process.started,
                "ppid": process.parent,
                "comm": process.name,
                "display_name": process.name,
                "cmdline": "",
                "argv": [],
                "trace_pid": trace_pid,
                "first_seen_ns": timestamp,
                "sandbox": scope,
                "source": "libproc",
                "coverage": "sampled_processes",
            }
            self._process_table[identity] = info
        if scope is not None:
            info["sandbox"] = scope
        info["last_seen_ns"] = timestamp
        cpu, rss, read, written = values
        for name, value in (
            ("cpu_s", cpu / 1e6),
            ("rss_mb", rss),
            ("io_r", read),
            ("io_w", written),
        ):
            emit(f"proc:{identity}:{name}", float(value))

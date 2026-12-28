"""Process identity and discovery for native process supervision."""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ProcessInfo:
    pid: int
    parent: int
    group: int
    started: int
    stopped: bool
    zombie: bool
    name: str


class _BsdInfo(ctypes.Structure):
    # struct proc_bsdinfo from the macOS SDK.
    _fields_ = [
        ("flags", ctypes.c_uint32),
        ("status", ctypes.c_uint32),
        ("exit_status", ctypes.c_uint32),
        ("pid", ctypes.c_uint32),
        ("parent", ctypes.c_uint32),
        ("ids", ctypes.c_uint32 * 7),
        ("command", ctypes.c_char * 16),
        ("name", ctypes.c_char * 32),
        ("files", ctypes.c_uint32),
        ("group", ctypes.c_uint32),
        ("job_tty_nice", ctypes.c_uint32 * 4),
        ("seconds", ctypes.c_uint64),
        ("microseconds", ctypes.c_uint64),
    ]


class _KinfoProc(ctypes.Structure):
    # The used fields of struct kinfo_proc from the macOS SDK (648 bytes).
    _fields_ = [
        ("seconds", ctypes.c_int64),
        ("microseconds", ctypes.c_int32),
        ("_before_status", ctypes.c_char * 24),
        ("status", ctypes.c_uint8),
        ("pid", ctypes.c_int32),
        ("_before_command", ctypes.c_char * 199),
        ("command", ctypes.c_char * 17),
        ("_before_parent", ctypes.c_char * 300),
        ("parent", ctypes.c_int32),
        ("group", ctypes.c_int32),
        ("_rest", ctypes.c_char * 80),
    ]


@cache
def darwin_libproc():
    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    lib.proc_pidinfo.argtypes = [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    for name in ("proc_listpgrppids", "proc_listchildpids"):
        getattr(lib, name).argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    return lib


def process_info(pid: int) -> ProcessInfo | None:
    if sys.platform == "darwin":
        info = _BsdInfo()
        size = ctypes.sizeof(info)
        if darwin_libproc().proc_pidinfo(pid, 3, 0, ctypes.byref(info), size) != size:
            return _darwin_process_record(pid)
        return ProcessInfo(
            pid=info.pid,
            parent=info.parent,
            group=info.group,
            started=info.seconds * 1_000_000 + info.microseconds,
            stopped=info.status == 4,
            zombie=info.status == 5,
            name=(info.name or info.command).decode(errors="replace"),
        )
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
        begin, _, tail = raw.rpartition(")")
        fields = tail.split()
        return ProcessInfo(
            pid,
            int(fields[1]),
            int(fields[2]),
            int(fields[19]),
            fields[0] in ("T", "t"),
            fields[0] in ("Z", "X"),
            begin.split("(", 1)[1],
        )
    except (OSError, ValueError, IndexError):
        return None


def _darwin_process_record(pid: int) -> ProcessInfo | None:
    """Read a process libproc withholds: one running a set-user-ID program (ps, top, sudo)."""
    info = _KinfoProc()
    size = ctypes.c_size_t(ctypes.sizeof(info))
    query = (ctypes.c_int * 4)(1, 14, 1, pid)  # CTL_KERN, KERN_PROC, KERN_PROC_PID
    failed = ctypes.CDLL(None).sysctl(query, 4, ctypes.byref(info), ctypes.byref(size), None, 0)
    if failed or size.value != ctypes.sizeof(info) or info.pid != pid:
        return None
    return ProcessInfo(
        pid=pid,
        parent=info.parent,
        group=info.group,
        started=info.seconds * 1_000_000 + info.microseconds,
        stopped=info.status == 4,
        zombie=info.status == 5,
        name=info.command.decode(errors="replace"),
    )


def _darwin_list(function, pid: int) -> list[int]:
    size = 64
    while True:
        pids = (ctypes.c_int * size)()
        count = function(pid, pids, ctypes.sizeof(pids))
        if count < size:
            return [p for p in pids[: max(count, 0)] if p > 0]
        size *= 2


def related_processes(group: int | None, parents: set[int]) -> list[ProcessInfo]:
    if sys.platform == "darwin":
        lib = darwin_libproc()
        pids = set(_darwin_list(lib.proc_listpgrppids, group)) if group is not None else set()
        for parent in parents:
            pids.update(_darwin_list(lib.proc_listchildpids, parent))
        return [info for pid in pids if (info := process_info(pid)) is not None]
    return [
        info
        for path in Path("/proc").iterdir()
        if path.name.isdecimal()
        and (info := process_info(int(path.name))) is not None
        and (info.group == group or info.parent in parents)
    ]

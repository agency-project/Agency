"""Hide GPU device nodes from a freshly exec'd image, before its first instruction.

At PTRACE_EVENT_EXEC the task is single-threaded and has run no user code, so the
tracer can run the scoping system calls inside it: a mount namespace of its own, each
hidden node overmounted with ``/dev/null`` (see ``sandbox/gpu_scope.py`` for why), and
``CAP_SYS_ADMIN`` dropped for good so it cannot be undone. A task without
``CAP_SYS_ADMIN`` of its own gets the mount namespace inside a user namespace of its own,
with its user and group ids mapped to themselves and no capabilities left afterwards. The
same steps are taken by the container exec wrapper (``sandbox/_gpu_scope_exec.py``) for
commands that are not traced."""

from __future__ import annotations

import errno
import os
import struct
from pathlib import Path
from typing import Callable

from . import _ctypes_defs as pt
from ._syscall_injection import run_syscall_in_task

_SYSCALL = pt.SYSCALL_NUMBERS
_PAGE_BYTES = 4096
_PROT_READ_WRITE = 0x3
_MAP_PRIVATE_ANONYMOUS = 0x22
_CLONE_NEWNS = 0x20000
_CLONE_NEWUSER = 0x10000000
_MS_BIND = 0x1000
_MS_REC = 0x4000
_MS_PRIVATE = 0x40000
_PR_CAPBSET_DROP = 24
_CAP_SYS_ADMIN = 21
_CAP_SETPCAP = 8
_LINUX_CAPABILITY_VERSION_3 = 0x20080522
_NULL_DEVICE = b"/dev/null\x00"
_ROOT = b"/\x00"


class GpuScopeError(OSError):
    """A scoping step failed inside the task."""


def _run(
    pid: int,
    syscall: str,
    arguments: "tuple[int, ...]",
    run_syscall: "Callable[[int, int, tuple[int, ...]], int]",
) -> int:
    return run_syscall(pid, _SYSCALL[syscall], arguments)


def _checked(
    pid: int,
    syscall: str,
    arguments: "tuple[int, ...]",
    run_syscall: "Callable[[int, int, tuple[int, ...]], int]",
    what: str,
    tolerated: "frozenset[int]" = frozenset(),
) -> int:
    result = _run(pid, syscall, arguments, run_syscall)
    if result < 0 and -result not in tolerated:
        name = errno.errorcode.get(-result, str(-result))
        raise GpuScopeError(-result, f"{what}: {name}")
    return result


def map_ids_to_themselves(pid: int) -> None:
    """Map task *pid*'s user and group ids to themselves in the user namespace it has just
    entered, so it keeps seeing the ids it had. An unprivileged writer may map only the
    effective ids, and must give up ``setgroups`` before mapping the group."""
    effective: "dict[str, int]" = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith(("Uid:", "Gid:")):
            effective[line.split(":")[0]] = int(line.split()[2])
    for name, text in (
        ("setgroups", "deny"),
        ("gid_map", f"{effective['Gid']} {effective['Gid']} 1"),
        ("uid_map", f"{effective['Uid']} {effective['Uid']} 1"),
    ):
        with open(f"/proc/{pid}/{name}", "w") as handle:
            handle.write(text)


def _drop_sys_admin(
    pid: int,
    address: int,
    capability_offset: int,
    in_user_namespace: bool,
    run_syscall: "Callable[[int, int, tuple[int, ...]], int]",
) -> None:
    """Drop ``CAP_SYS_ADMIN`` from task *pid* for good, using its scratch memory at *address*.
    A task that was given it for GPU scoping loses ``CAP_SETPCAP``, given along with it, too."""
    given_for_scoping = holds_ambient_sys_admin(pid)
    _checked(
        pid,
        "prctl",
        (_PR_CAPBSET_DROP, _CAP_SYS_ADMIN, 0, 0, 0),
        run_syscall,
        "dropping CAP_SYS_ADMIN",
    )
    header = address + capability_offset
    data = header + 8
    pt.write_bytes(pid, header, struct.pack("<Ii", _LINUX_CAPABILITY_VERSION_3, 0))
    _checked(pid, "capget", (header, data), run_syscall, "reading capabilities")
    words = list(struct.unpack("<6I", pt.read_bytes(pid, data, 24)))
    bit = 1 << (_CAP_SYS_ADMIN % 32)
    word = _CAP_SYS_ADMIN // 32
    if in_user_namespace:
        # A new user namespace starts with every capability, which this task never had.
        words[:] = [0] * 6
    else:
        for field in range(3):  # effective, permitted, inheritable
            words[word * 3 + field] &= ~bit
            if given_for_scoping:
                words[field] &= ~(1 << _CAP_SETPCAP)
    pt.write_bytes(pid, data, struct.pack("<6I", *words))
    _checked(pid, "capset", (header, data), run_syscall, "clearing CAP_SYS_ADMIN")


def holds_ambient_sys_admin(pid: int) -> bool:
    """Whether task *pid* holds ``CAP_SYS_ADMIN`` as an ambient capability, which only a jail
    that was given it for GPU scoping does."""
    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return False
    for line in status.splitlines():
        if line.startswith("CapAmb:"):
            return bool(int(line.split()[1], 16) >> _CAP_SYS_ADMIN & 1)
    return False


def drop_sys_admin_in_task(
    pid: int,
    run_syscall: "Callable[[int, int, tuple[int, ...]], int]" = run_syscall_in_task,
) -> None:
    """Drop ``CAP_SYS_ADMIN`` from task *pid*, stopped at its exec event, hiding nothing."""
    address = _checked(
        pid,
        "mmap",
        (0, _PAGE_BYTES, _PROT_READ_WRITE, _MAP_PRIVATE_ANONYMOUS, 2**64 - 1, 0),
        run_syscall,
        "mapping scratch memory",
    )
    try:
        _drop_sys_admin(pid, address, 0, False, run_syscall)
    finally:
        _run(pid, "munmap", (address, _PAGE_BYTES), run_syscall)


def hide_devices_in_task(
    pid: int,
    hidden_paths: "list[str]",
    run_syscall: "Callable[[int, int, tuple[int, ...]], int]" = run_syscall_in_task,
    map_ids: "Callable[[int], None]" = map_ids_to_themselves,
) -> None:
    """Scope task *pid*, stopped at its exec event, so it cannot see *hidden_paths*.

    A hidden path that does not exist in the task's root is skipped. Raises ``GpuScopeError``
    (or the injection's own ``OSError``/``PtraceError``) if any other step fails; the task
    must then not be left to run, since it may still see what it should not."""
    if not hidden_paths:
        return
    encoded = [os.fsencode(path) + b"\x00" for path in hidden_paths]
    strings = bytearray(_NULL_DEVICE + _ROOT)
    offsets = []
    for item in encoded:
        offsets.append(len(strings))
        strings += item
    capability_offset = (len(strings) + 7) & ~7
    capability_bytes = 8 + 2 * 12
    if capability_offset + capability_bytes > _PAGE_BYTES:
        raise GpuScopeError(errno.E2BIG, "too many hidden device paths")
    address = _checked(
        pid,
        "mmap",
        (0, _PAGE_BYTES, _PROT_READ_WRITE, _MAP_PRIVATE_ANONYMOUS, 2**64 - 1, 0),
        run_syscall,
        "mapping scratch memory",
    )
    try:
        pt.write_bytes(pid, address, bytes(strings))
        null_device, root = address, address + len(_NULL_DEVICE)
        in_user_namespace = False
        unshared = _checked(
            pid,
            "unshare",
            (_CLONE_NEWNS,),
            run_syscall,
            "creating a mount namespace",
            tolerated=frozenset({errno.EPERM}),
        )
        if unshared == -errno.EPERM:
            # No CAP_SYS_ADMIN of its own: a user namespace of its own gives it one there.
            _checked(
                pid,
                "unshare",
                (_CLONE_NEWUSER | _CLONE_NEWNS,),
                run_syscall,
                "creating a mount namespace in a user namespace of its own",
            )
            map_ids(pid)
            in_user_namespace = True
        # Best effort: a root that is not a mount point (a chroot) has no propagation to change.
        _run(pid, "mount", (0, root, 0, _MS_REC | _MS_PRIVATE, 0), run_syscall)
        for path, offset in zip(hidden_paths, offsets, strict=True):
            _checked(
                pid,
                "mount",
                (null_device, address + offset, 0, _MS_BIND, 0),
                run_syscall,
                f"hiding {path}",
                tolerated=frozenset({errno.ENOENT}),
            )
        _drop_sys_admin(pid, address, capability_offset, in_user_namespace, run_syscall)
    finally:
        _run(pid, "munmap", (address, _PAGE_BYTES), run_syscall)

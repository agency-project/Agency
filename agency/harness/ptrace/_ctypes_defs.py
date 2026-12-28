"""Raw Linux ptrace bindings and register access for x86-64 and arm64.

Every raw ptrace() call site sets `restype`/`argtypes` explicitly -- ctypes
defaults an unconfigured foreign function's return type to `c_int` (32-bit),
which silently truncates the 64-bit word returned by `PTRACE_PEEKDATA` (the
actual data read from tracee memory), corrupting any string or
pointer read back through it. This was caught by hand during development
(see the design doc's implementation notes) and is exactly the kind of bug
that reproduces silently rather than raising, so it is asserted here once at
import time via `_configure_libc()` instead of trusting each call site.
"""

from __future__ import annotations

import ctypes
import os
import mmap
import platform
import socket
import struct
import sys


_MACHINE = platform.machine().lower()
_ARM64 = _MACHINE in ("aarch64", "arm64")
if sys.platform != "linux" or not (_ARM64 or _MACHINE in ("x86_64", "amd64")):
    raise RuntimeError(
        f"ptrace supervision requires Linux x86-64 or arm64 ({sys.platform} {_MACHINE})"
    )


libc = ctypes.CDLL(None, use_errno=True)


def _configure_libc() -> None:
    libc.ptrace.restype = ctypes.c_long
    libc.ptrace.argtypes = [ctypes.c_long, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p]
    libc.process_vm_readv.restype = ctypes.c_ssize_t
    libc.process_vm_writev.restype = ctypes.c_ssize_t
    libc.tgkill.restype = ctypes.c_int
    libc.tgkill.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int]


_configure_libc()

SYS_TGKILL = 131 if _ARM64 else 234


def tgkill(tgid: int, tid: int, sig: int) -> None:
    """Send *sig* to the single thread *tid* of process *tgid*.

    ``kill(tid)`` is process-directed: the kernel hands it to one arbitrary
    thread, so it cannot be used to signal every thread of a process."""
    ctypes.set_errno(0)
    if libc.syscall(ctypes.c_long(SYS_TGKILL), tgid, tid, sig) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))


# ---------------------------------------------------------------------------
# ptrace(2) request / option / event constants (Linux, from <sys/ptrace.h>)
# ---------------------------------------------------------------------------

PTRACE_TRACEME = 0
PTRACE_PEEKDATA = 2
PTRACE_CONT = 7
PTRACE_SYSCALL = 24
PTRACE_SINGLESTEP = 9
PTRACE_GETSIGMASK = 0x420A
PTRACE_SETSIGMASK = 0x420B
PTRACE_GETREGS = 12
PTRACE_SETREGS = 13
PTRACE_GETREGSET = 0x4204
PTRACE_SETREGSET = 0x4205
NT_PRSTATUS = 1
NT_ARM_SYSTEM_CALL = 0x404
PTRACE_SETOPTIONS = 0x4200
PTRACE_GETEVENTMSG = 0x4201
PTRACE_DETACH = 17
PTRACE_SEIZE = 0x4206
PTRACE_INTERRUPT = 0x4207
PTRACE_LISTEN = 0x4208

PTRACE_O_TRACEFORK = 0x00000002
PTRACE_O_TRACEVFORK = 0x00000004
PTRACE_O_TRACECLONE = 0x00000008
PTRACE_O_TRACEEXEC = 0x00000010
PTRACE_O_TRACEEXIT = 0x00000040
PTRACE_O_TRACESECCOMP = 0x00000080

PTRACE_EVENT_FORK = 1
PTRACE_EVENT_VFORK = 2
PTRACE_EVENT_CLONE = 3
PTRACE_EVENT_EXEC = 4
PTRACE_EVENT_EXIT = 6
PTRACE_EVENT_SECCOMP = 7
PTRACE_EVENT_STOP = 128

# Linux waitpid flags are not exposed by Python's os module.
WAIT_ALL = 0x40000000
WAIT_NOTHREAD = 0x20000000

# The full set of PTRACE_O_TRACE* lifecycle options agproxy_ptrace always
# requests -- every new thread/process a traced tree creates gets
# auto-attached, and PTRACE_O_TRACESECCOMP is what turns a SECCOMP_RET_TRACE
# action into a PTRACE_EVENT_SECCOMP stop instead of failing the syscall with
# ENOSYS (see seccomp(2)).
ALL_TRACE_OPTIONS = (
    PTRACE_O_TRACEFORK
    | PTRACE_O_TRACEVFORK
    | PTRACE_O_TRACECLONE
    | PTRACE_O_TRACEEXEC
    | PTRACE_O_TRACEEXIT
    | PTRACE_O_TRACESECCOMP
)

# x86_64 syscall numbers for the syscalls agproxy_ptrace knows how to filter
# on and resolve arguments for. Extend this table (and the resolver in
# _tracer_loop.py) to add more -- do not guess a number, verify against
# /usr/include/x86_64-linux-gnu/asm/unistd_64.h or the kernel's syscall table.
SYSCALL_NUMBERS: dict[str, int] = {
    "read": 0,
    "getpid": 39,
    "pread64": 17,
    "readv": 19,
    "mmap": 9,
    "munmap": 11,
    "execve": 59,
    "execveat": 322,
    "open": 2,
    "openat": 257,
    "connect": 42,
    "bind": 49,
    "sendto": 44,
    "getsockopt": 55,
    "unlink": 87,
    "unlinkat": 263,
    "rename": 82,
    "renameat2": 316,
    "poll": 7,
    "nanosleep": 35,
    "setitimer": 38,
    "gettimeofday": 96,
    "time": 201,
    "futex": 202,
    "capget": 125,
    "capset": 126,
    "mount": 165,
    "prctl": 157,
    "unshare": 272,
    "sched_setaffinity": 203,
    "setrlimit": 160,
    "restart_syscall": 219,
    "timer_settime": 223,
    "clock_gettime": 228,
    "clock_nanosleep": 230,
    "timerfd_settime": 286,
}
if _ARM64:
    # AArch64 uses asm-generic/unistd.h. Legacy x86 calls such as open and
    # time have no arm64 system call and must never be translated by name.
    SYSCALL_NUMBERS = {
        "read": 63,
        "getpid": 172,
        "pread64": 67,
        "readv": 65,
        "mmap": 222,
        "munmap": 215,
        "execve": 221,
        "execveat": 281,
        "openat": 56,
        "connect": 203,
        "bind": 200,
        "sendto": 206,
        "getsockopt": 209,
        "unlinkat": 35,
        "renameat": 38,
        "renameat2": 276,
        "ppoll": 73,
        "nanosleep": 101,
        "setitimer": 103,
        "gettimeofday": 169,
        "futex": 98,
        "capget": 90,
        "capset": 91,
        "mount": 40,
        "prctl": 167,
        "unshare": 97,
        "sched_setaffinity": 122,
        "setrlimit": 164,
        "prlimit64": 261,
        "restart_syscall": 128,
        "timer_settime": 110,
        "clock_gettime": 113,
        "clock_nanosleep": 115,
        "timerfd_settime": 86,
    }
SYSCALL_INSTRUCTION = b"\x01\x00\x00\xd4" if _ARM64 else b"\x0f\x05"
SYSCALL_NAMES_BY_NUMBER: dict[int, str] = {v: k for k, v in SYSCALL_NUMBERS.items()}


class UserRegsStruct(ctypes.Structure):
    """Mirrors x86_64 Linux's `struct user_regs_struct`
    (<sys/user.h>) -- field order matters, it is a raw memory layout."""

    _fields_ = [
        (name, ctypes.c_ulonglong)
        for name in (
            "r15",
            "r14",
            "r13",
            "r12",
            "rbp",
            "rbx",
            "r11",
            "r10",
            "r9",
            "r8",
            "rax",
            "rcx",
            "rdx",
            "rsi",
            "rdi",
            "orig_rax",
            "rip",
            "cs",
            "eflags",
            "rsp",
            "ss",
            "fs_base",
            "gs_base",
            "ds",
            "es",
            "fs",
            "gs",
        )
    ]


class _IoVec(ctypes.Structure):
    _fields_ = [("iov_base", ctypes.c_void_p), ("iov_len", ctypes.c_size_t)]


class PtraceError(OSError):
    """Raised when a ptrace(2) call fails; carries the raw errno."""


def ptrace(request: int, pid: int, addr: int = 0, data: int = 0) -> int:
    ctypes.set_errno(0)
    result = libc.ptrace(request, pid, ctypes.c_void_p(addr), ctypes.c_void_p(data))
    if result == -1 and ctypes.get_errno() != 0:
        errno = ctypes.get_errno()
        raise PtraceError(
            errno, f"ptrace(request={request}, pid={pid}) failed: {os_strerror(errno)}"
        )
    return result


def os_strerror(errno: int) -> str:
    import os

    return os.strerror(errno)


class _Arm64Regs(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_uint64 * 31),
        ("sp", ctypes.c_uint64),
        ("pc", ctypes.c_uint64),
        ("pstate", ctypes.c_uint64),
    ]


Registers = UserRegsStruct | _Arm64Regs
_X86_ARGUMENTS = ("rdi", "rsi", "rdx", "r10", "r8", "r9")


def _regset(request, pid, note, value) -> None:
    iovec = _IoVec(ctypes.addressof(value), ctypes.sizeof(value))
    ptrace(request, pid, note, ctypes.addressof(iovec))
    if iovec.iov_len != ctypes.sizeof(value):
        raise RuntimeError(f"Unexpected ptrace register set size for pid {pid}: {iovec.iov_len}")


def get_regs(pid: int) -> Registers:
    if _ARM64:
        regs = _Arm64Regs()
        number = ctypes.c_int()
        _regset(PTRACE_GETREGSET, pid, NT_PRSTATUS, regs)
        _regset(PTRACE_GETREGSET, pid, NT_ARM_SYSTEM_CALL, number)
        regs.syscall_number = number.value
        regs.syscall_changed = False
        return regs
    regs = UserRegsStruct()
    ptrace(PTRACE_GETREGS, pid, 0, ctypes.addressof(regs))
    return regs


def set_regs(pid: int, regs: Registers) -> None:
    if _ARM64:
        _regset(PTRACE_SETREGSET, pid, NT_PRSTATUS, regs)
        if regs.syscall_changed:
            _regset(PTRACE_SETREGSET, pid, NT_ARM_SYSTEM_CALL, ctypes.c_int(regs.syscall_number))
            regs.syscall_changed = False
    else:
        ptrace(PTRACE_SETREGS, pid, 0, ctypes.addressof(regs))


def arg(regs: Registers, index: int) -> int:
    return regs.x[index] if _ARM64 else getattr(regs, _X86_ARGUMENTS[index])


def set_arg(regs: Registers, index: int, value: int) -> None:
    if _ARM64:
        regs.x[index] = value
    else:
        setattr(regs, _X86_ARGUMENTS[index], value)


def syscall_number(regs: Registers) -> int:
    return regs.syscall_number if _ARM64 else ctypes.c_int64(regs.orig_rax).value


def set_syscall_number(regs: Registers, number: int) -> None:
    if _ARM64:
        regs.syscall_number = number
        regs.syscall_changed = True
    else:
        regs.orig_rax = number


def syscall_result(regs: Registers) -> int:
    return ctypes.c_int64(regs.x[0] if _ARM64 else regs.rax).value


def set_syscall_result(regs: Registers, value: int) -> None:
    if _ARM64:
        regs.x[0] = value
    else:
        regs.rax = value


def instruction_pointer(regs: Registers) -> int:
    return regs.pc if _ARM64 else regs.rip


def set_instruction_pointer(regs: Registers, value: int) -> None:
    if _ARM64:
        regs.pc = value
    else:
        regs.rip = value


def stack_pointer(regs: Registers) -> int:
    return regs.sp if _ARM64 else regs.rsp


def set_stack_pointer(regs: Registers, value: int) -> None:
    if _ARM64:
        regs.sp = value
    else:
        regs.rsp = value


def prepare_injected_syscall(regs: Registers, number: int) -> None:
    if _ARM64:
        regs.x[8] = number
    else:
        regs.rax = number
    set_syscall_number(regs, -1)


def finish_syscall(pid: int, regs: Registers, result: int) -> None:
    set_syscall_number(regs, -1)
    if not _ARM64:
        # Preserve the two register writes used by the x86-64 tracer.
        set_regs(pid, regs)
        regs = get_regs(pid)
    set_syscall_result(regs, result)
    set_regs(pid, regs)


def syscall_patch_address(regs: Registers) -> int:
    pc = instruction_pointer(regs)
    if not _ARM64:
        return pc
    # At a signal-delivery stop arm64 may have rewound the PC to a syscall
    # that it will restart. Moving the PC tells the kernel that the tracer
    # supplied a different continuation. Keep the replacement on the same page.
    size = len(SYSCALL_INSTRUCTION)
    return pc - size if (pc + size) % mmap.PAGESIZE == 0 else pc + size


def restore_injected_registers(pid: int, regs: Registers) -> None:
    number = syscall_number(regs)
    result = syscall_result(regs)
    if number >= 0 and result in (-512, -513, -514, -516):
        if _ARM64:
            # The interrupted syscall's original x0 is kernel-private and a
            # nested syscall overwrites it. Let userspace retry with its own args.
            set_syscall_result(regs, -4)
        else:
            regs.rax = SYSCALL_NUMBERS["restart_syscall"] if result == -516 else number
            regs.rip -= len(SYSCALL_INSTRUCTION)
    set_syscall_number(regs, -1)
    set_regs(pid, regs)


def protect_daemon_memory() -> None:
    if libc.prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE
        error = ctypes.get_errno()
        raise OSError(error, "Could not protect the daemon's credentials")


def drop_child_ptrace_capability() -> None:
    if libc.prctl(24, 19, 0, 0, 0) != 0:  # PR_CAPBSET_DROP, CAP_SYS_PTRACE
        error = ctypes.get_errno()
        raise OSError(error, "Could not remove the harness's ptrace capability")


def get_eventmsg(pid: int) -> int:
    msg = ctypes.c_ulong()
    ptrace(PTRACE_GETEVENTMSG, pid, 0, ctypes.addressof(msg))
    return msg.value


_PAGE_SIZE = mmap.PAGESIZE


def read_bytes(pid: int, addr: int, length: int) -> bytes:
    """Read *length* bytes from the tracee's memory at *addr*. Tries
    process_vm_readv first (no ptrace-stop overhead); falls back to
    word-at-a-time PTRACE_PEEKDATA if a stricter LSM denies it."""
    try:
        return _read_bytes_vm_readv(pid, addr, length)
    except OSError:
        return _read_bytes_peekdata(pid, addr, length)


def _read_bytes_vm_readv(pid: int, addr: int, length: int) -> bytes:
    buf = ctypes.create_string_buffer(length)
    local = _IoVec(ctypes.cast(buf, ctypes.c_void_p), length)
    remote = _IoVec(ctypes.c_void_p(addr), length)
    ctypes.set_errno(0)
    n = libc.process_vm_readv(pid, ctypes.byref(local), 1, ctypes.byref(remote), 1, 0)
    if n < 0:
        raise OSError(ctypes.get_errno(), "process_vm_readv failed")
    return buf.raw[:n]


def _read_bytes_peekdata(pid: int, addr: int, length: int) -> bytes:
    # Aligned words never straddle a page, so a read ending at a mapping's
    # last byte does not fault on the unmapped page after it.
    offset = addr % 8
    out = bytearray()
    a = addr - offset
    while len(out) < offset + length:
        ctypes.set_errno(0)
        word = libc.ptrace(PTRACE_PEEKDATA, pid, ctypes.c_void_p(a), None)
        if word == -1 and ctypes.get_errno() != 0:
            raise PtraceError(ctypes.get_errno(), "PTRACE_PEEKDATA failed")
        out += struct.pack("<q", word)
        a += 8
    return bytes(out[offset : offset + length])


def read_cstring(pid: int, addr: int, max_len: int = 4096) -> str:
    """Read a NUL-terminated C string from the tracee's memory."""
    if addr == 0:
        return ""
    out = bytearray()
    a = addr
    while len(out) < max_len:
        chunk = read_bytes(pid, a, min(_PAGE_SIZE - a % _PAGE_SIZE, max_len - len(out)))
        if not chunk:
            raise OSError(f"empty read from pid {pid} at {a:#x}")
        nul = chunk.find(b"\x00")
        if nul >= 0:
            out += chunk[:nul]
            break
        out += chunk
        a += len(chunk)
    return out.decode(errors="replace")


# sizeof(struct sockaddr_in6) -- the largest of the two shapes this decodes,
# so a single capped read covers either one.
_SOCKADDR_MAX_LEN = 28
_UNIX_SOCKADDR_MAX_LEN = 110  # sizeof(struct sockaddr_un)


def read_sockaddr(pid: int, addr: int, addrlen: int) -> "tuple[str | None, int | None]":
    """Decode a `struct sockaddr*` argument into (ip, port) -- IPv4/IPv6
    only. Deliberately reads only the address struct, never any data
    buffer a caller (e.g. sendto()) might pass alongside it: this is for
    connection metadata (who a syscall is talking to), not payload
    content. Returns (None, None) for a null pointer, an unreadable
    address, or any other address family (AF_UNIX, AF_NETLINK, ...)."""
    if not addr or addrlen <= 0:
        return None, None
    try:
        raw = read_bytes(pid, addr, min(addrlen, _SOCKADDR_MAX_LEN))
    except OSError:
        return None, None
    if len(raw) < 8:
        return None, None
    # sa_family is native byte order; the port that follows it is always
    # network (big-endian) byte order regardless of host endianness.
    (family,) = struct.unpack_from("<H", raw, 0)
    port = struct.unpack_from(">H", raw, 2)[0]
    if family == socket.AF_INET:
        return socket.inet_ntop(socket.AF_INET, raw[4:8]), port
    if family == socket.AF_INET6 and len(raw) >= 24:
        return socket.inet_ntop(socket.AF_INET6, raw[8:24]), port
    return None, None


def read_unix_socket_path(pid: int, addr: int, addrlen: int) -> "str | None":
    """Decode a `struct sockaddr*` argument naming an AF_UNIX socket into its path.

    An abstract socket (a name starting with a NUL byte) is shown as ``@name``. Returns
    None for a null or unreadable address, any other address family, or an unnamed socket."""
    if not addr or addrlen <= 2:
        return None
    try:
        raw = read_bytes(pid, addr, min(addrlen, _UNIX_SOCKADDR_MAX_LEN))
    except OSError:
        return None
    if len(raw) <= 2 or struct.unpack_from("<H", raw, 0)[0] != socket.AF_UNIX:
        return None
    name = raw[2:]
    if name[:1] == b"\0":
        return "@" + name[1:].decode("utf-8", errors="replace")
    return name.split(b"\0", 1)[0].decode("utf-8", errors="replace") or None


def resolve_argv(pid: int, argv_ptr: int, max_entries: int = 4096) -> list[str]:
    """Resolve a NULL-terminated `char *const argv[]` pointer array (as
    passed to execve(2)) into a list of strings."""
    if argv_ptr == 0:
        return []
    pointers: list[int] = []
    addr = argv_ptr
    for _ in range(max_entries):
        raw = read_bytes(pid, addr, 8)
        (ptr,) = struct.unpack("<Q", raw)
        if ptr == 0:
            break
        pointers.append(ptr)
        addr += 8
    return [read_cstring(pid, p) for p in pointers]


def resolve_envp(pid: int, envp_ptr: int, max_entries: int = 8192) -> dict[str, str]:
    """Resolve a NULL-terminated `char *const envp[]` array into a dict."""
    entries = resolve_argv(pid, envp_ptr, max_entries)
    result: dict[str, str] = {}
    for entry in entries:
        key, sep, value = entry.partition("=")
        if sep:
            result[key] = value
    return result


def write_bytes(pid: int, addr: int, data: bytes) -> None:
    buf = ctypes.create_string_buffer(data, len(data))
    local = _IoVec(ctypes.cast(buf, ctypes.c_void_p), len(data))
    remote = _IoVec(ctypes.c_void_p(addr), len(data))
    ctypes.set_errno(0)
    n = libc.process_vm_writev(pid, ctypes.byref(local), 1, ctypes.byref(remote), 1, 0)
    if n != len(data):
        raise OSError(ctypes.get_errno(), f"process_vm_writev wrote {n}/{len(data)} bytes")

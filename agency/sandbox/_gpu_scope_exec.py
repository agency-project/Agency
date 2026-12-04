"""Run a command with some device nodes hidden from it and from everything it starts.

    python3 -c "<this file>" HIDDEN_PATH... -- COMMAND [ARGUMENT...]

The command gets a mount namespace of its own in which each hidden path is overmounted
with ``/dev/null``, then loses ``CAP_SYS_ADMIN`` (for good: it is dropped from the
bounding set) so it cannot unmount them again. Any failure ends in exit status 97 with
the reason on stderr, never in running the command with the nodes still visible.

Only the standard library is used: this file is sent to a sandbox as the program text of
``python3 -c`` and runs there, where the agency package is not on the path."""

import ctypes
import os
import sys

_CLONE_NEWNS = 0x20000
_MS_BIND = 0x1000
_MS_REC = 0x4000
_MS_PRIVATE = 0x40000
_PR_CAPBSET_DROP = 24
_CAP_SYS_ADMIN = 21
_LINUX_CAPABILITY_VERSION_3 = 0x20080522
_SETUP_FAILED_STATUS = 97


class _CapabilityHeader(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]


class _CapabilityData(ctypes.Structure):
    _fields_ = [
        ("effective", ctypes.c_uint32),
        ("permitted", ctypes.c_uint32),
        ("inheritable", ctypes.c_uint32),
    ]


def _check(result, what):
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, f"{what}: {os.strerror(error)}")


def _drop_sys_admin(libc):
    _check(libc.prctl(_PR_CAPBSET_DROP, _CAP_SYS_ADMIN, 0, 0, 0), "dropping CAP_SYS_ADMIN")
    header = _CapabilityHeader(_LINUX_CAPABILITY_VERSION_3, 0)
    data = (_CapabilityData * 2)()
    _check(libc.capget(ctypes.byref(header), data), "reading capabilities")
    bit = 1 << (_CAP_SYS_ADMIN % 32)
    word = _CAP_SYS_ADMIN // 32
    data[word].effective &= ~bit
    data[word].permitted &= ~bit
    data[word].inheritable &= ~bit
    _check(libc.capset(ctypes.byref(header), data), "clearing CAP_SYS_ADMIN")


def scope_current_process(hidden_paths):
    """Hide *hidden_paths* from this process and its descendants; raises OSError on failure."""
    libc = ctypes.CDLL(None, use_errno=True)
    _check(libc.unshare(_CLONE_NEWNS), "creating a mount namespace")
    # Best effort: a root that is not a mount point (a chroot) has no propagation to change,
    # and then nothing the new namespace mounts can reach the old one anyway.
    libc.mount(None, b"/", None, _MS_REC | _MS_PRIVATE, None)
    for path in hidden_paths:
        if not os.path.lexists(path):
            continue
        _check(
            libc.mount(b"/dev/null", os.fsencode(path), None, _MS_BIND, None),
            f"hiding {path}",
        )
    _drop_sys_admin(libc)


def main(argv):
    if "--" not in argv:
        sys.stderr.write("agency GPU scoping: no command given\n")
        return _SETUP_FAILED_STATUS
    separator = argv.index("--")
    hidden_paths, command = argv[:separator], argv[separator + 1 :]
    if not command:
        sys.stderr.write("agency GPU scoping: no command given\n")
        return _SETUP_FAILED_STATUS
    try:
        scope_current_process(hidden_paths)
    except OSError as error:
        sys.stderr.write(f"agency GPU scoping failed: {error}\n")
        return _SETUP_FAILED_STATUS
    try:
        os.execvp(command[0], command)
    except OSError as error:
        sys.stderr.write(f"agency GPU scoping: cannot run {command[0]}: {error}\n")
        return 127


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

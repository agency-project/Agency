"""The per-agent-uid namespace supervisor for the chroot backend.

The jail's user namespace needs TWO uid ranges: inner uid 0 mapped to the
engine user (so the namespace's root can traverse every bind source, including
workspaces under a 0700/0750 home directory) and inner uids 1..N mapped to the
engine user's subuid range (so the jailed command can drop to its per-agent
uid with setpriv inside the namespace).

The engine process cannot write that multi-line map itself: the kernel seals a
uid_map after the first write, only ONE write() carrying every line is
accepted, and authorizing the subuid range requires either the newuidmap
setuid helper or real root -- neither of which the engine can rely on inside a
capability-dropped container. This supervisor therefore runs as root (through
passwordless sudo), creates the namespace child, writes both maps in one
syscall each, and enters the namespace to run the payload as inner root.

Usage (invoked by chroot._run_unshared through sudo):

    sudo -n <python> -m agency.sandbox._chroot_uid_supervisor \\
        <engine-uid> <subuid-base> <subuid-count> -- <command...>

The command runs inside the namespace as inner root (uid 0 = the engine uid).
"""

from __future__ import annotations

import subprocess
import sys
import time

MAP_SETTLE_SECONDS = 0.3


def _write_map(pid: int, path: str, lines: str) -> None:
    """Write a full multi-line uid/gid map in ONE write (the kernel seals the
    map after the first write, so partial writes are unrecoverable)."""
    with open(f"/proc/{pid}/{path}", "w") as handle:
        handle.write(lines)


def main(argv: "list[str]") -> int:
    if len(argv) < 6 or argv[4] != "--":
        print(
            "usage: _chroot_uid_supervisor <engine-uid> <subuid-base> "
            "<subuid-count> -- <command...>",
            file=sys.stderr,
        )
        return 2
    engine_uid, subuid_base, subuid_count = argv[1], argv[2], int(argv[3])
    command = argv[5:]

    child = subprocess.Popen(
        ["unshare", "--user", "--mount", "--", "sleep", "30"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        time.sleep(MAP_SETTLE_SECONDS)
        uid_lines = f"0 {engine_uid} 1\n1 {subuid_base} {subuid_count}\n"
        gid_lines = f"0 {engine_uid} 1\n1 {subuid_base} {subuid_count}\n"
        try:
            _write_map(child.pid, "uid_map", uid_lines)
            _write_map(child.pid, "gid_map", gid_lines)
        except OSError as error:
            print(f"uid/gid map write failed: {error}", file=sys.stderr)
            return 97
        inner = subprocess.run(
            [
                "nsenter",
                "-t",
                str(child.pid),
                "-U",
                "-m",
                "--",
                "setpriv",
                "--reuid",
                "0",
                "--regid",
                "0",
                "--clear-groups",
                "--",
                *command,
            ],
        )
        return inner.returncode
    finally:
        child.kill()
        child.wait()


if __name__ == "__main__":
    sys.exit(main(sys.argv))

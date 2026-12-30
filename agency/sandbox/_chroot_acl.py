"""Host-side POSIX ACL grants that give a chroot jail's per-agent uid access to its trees.

The calls run as root through passwordless sudo: a shared tree can hold files that another
agent's uid owns, and the engine cannot change the ACL of a file it does not own.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import shlex
import subprocess
from pathlib import Path

_TIMEOUT_S = 600


@contextlib.contextmanager
def _locked():
    """Concurrent setfacl calls on one inode overwrite each other's entries."""
    path = f"/tmp/agency-acl-{os.getuid()}.lock"
    with open(path, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _walk(tree: str, exempt: "list[str]") -> str:
    """The start of a find(1) command over *tree* that prunes the exempt paths and skips
    symlinks and sockets: a socket's own mode is its access policy."""
    parts = ["find", shlex.quote(tree)]
    for entry in exempt:
        if entry.startswith(tree + "/"):
            parts.append(f"-path {shlex.quote(entry)} -prune -o")
    parts.append("! -type l ! -type s")
    return " ".join(parts)


def _as_root(command: str) -> None:
    result = subprocess.run(
        ["sudo", "-n", "bash", "-c", command], capture_output=True, text=True, timeout=_TIMEOUT_S
    )
    if result.returncode == 0:
        return
    # a file that another process removed during the walk needs no permission change
    errors = [
        line for line in result.stderr.splitlines() if "No such file or directory" not in line
    ]
    if errors:
        raise RuntimeError(f"permission change failed: {' | '.join(errors[:5])}")


def _setfacl_tree(
    tree: str, exempt: "list[str]", operation: str, directory_entries: str, file_entries: str
) -> None:
    walk = _walk(tree, exempt)
    with _locked():
        _as_root(f"{walk} -type d -exec setfacl -P {operation} {directory_entries} {{}} +")
        _as_root(f"{walk} ! -type d -exec setfacl -P {operation} {file_entries} {{}} +")


def grant_tree(
    tree: "str | Path",
    access: "dict[int, str]",
    default: "dict[int, str]",
    exempt: "list[str]",
) -> None:
    """Give each uid of *access* its permissions on everything under *tree*, and give each uid
    of *default* an inherited entry on every directory, which covers files created later."""
    access_entries = [f"u:{uid}:{perms}" for uid, perms in access.items()]
    default_entries = [f"d:u:{uid}:{perms}" for uid, perms in default.items()]
    _setfacl_tree(
        str(Path(tree).resolve()),
        exempt,
        "-m",
        ",".join(access_entries + default_entries),
        ",".join(access_entries),
    )


def share_tree_with_group(tree: "str | Path", gid: int) -> None:
    """Give group *gid* rwX on everything under *tree*. The entry on *tree* itself is set last,
    so it shows that the whole tree was done."""
    tree = str(Path(tree).resolve())
    entry = f"g:{gid}:rwX"
    with _locked():
        listed = subprocess.run(
            ["getfacl", "-cpn", tree], capture_output=True, text=True, check=True
        )
        if f"group:{gid}:rwx" in listed.stdout.splitlines():
            return
        _as_root(
            f"{_walk(tree, [])} -mindepth 1 -exec setfacl -P -m {entry} {{}} + "
            f"&& setfacl -P -m {entry} {shlex.quote(tree)}"
        )


def grant_path(path: "str | Path", uid: int, perms: str) -> None:
    """Give *uid* its permissions on *path* alone."""
    with _locked():
        _as_root(f"setfacl -P -m u:{uid}:{perms} {shlex.quote(str(Path(path).resolve()))}")


def revoke_tree(tree: "str | Path", uid: int, exempt: "list[str]") -> None:
    """Remove every entry that names *uid* under *tree*."""
    _setfacl_tree(str(Path(tree).resolve()), exempt, "-x", f"u:{uid},d:u:{uid}", f"u:{uid}")


def return_ownership(tree: "str | Path", uid: int, owner: int, group: int) -> None:
    """Hand every file that *uid* owns under *tree* to *owner*, so that a later holder of the
    uid owns nothing."""
    _as_root(
        f"find {shlex.quote(str(Path(tree).resolve()))} -xdev -uid {uid} "
        f"-exec chown -h {owner}:{group} {{}} +"
    )

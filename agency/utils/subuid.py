"""Per-agent subuid allocation for the chroot backend's per-agent sandbox uid.

One daemon uid per live agent: the launcher asks this module for an unused uid
from the engine user's `/etc/subuid` range, assigns it to the agent's harness
daemon (agconfig.sandbox.daemon_uid), and releases it at teardown. A uid held by
a live daemon is never re-allocated; a released one is immediately reusable.

The allocation registry is a small state file under the system temp dir so
independent launcher processes (a fleet launcher, a CLI session, tests) do not
hand out the same uid twice. Writes are flock-guarded; a stale registry entry
whose daemon is gone is reclaimed by liveness check (its leader pid recorded at
allocation).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
from collections.abc import Iterator
from pathlib import Path


class SubuidError(RuntimeError):
    """No subuid range for this user, or no free uid left in it."""


def _subuid_range() -> "tuple[int, int] | None":
    """(base, count) for the current user from /etc/subuid; None when absent."""
    try:
        user = os.getlogin()
    except OSError:
        user = os.environ.get("USER", "")
    try:
        lines = Path("/etc/subuid").read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        parts = line.split(":")
        if len(parts) != 3:
            continue
        name, base, count = parts[0], parts[1], parts[2]
        if name == user and base.isdigit() and count.isdigit():
            return int(base), int(count)
    return None


def shared_jail_group() -> "int | None":
    """The group every jail with its own uid belongs to: the last id of the subuid range,
    which is never allocated to a jail. None without a range."""
    span = _subuid_range()
    return None if span is None else span[0] + span[1] - 1


def _registry_path() -> Path:
    return Path(os.environ.get("AGENCY_SUBUID_REGISTRY", f"/tmp/agency-subuid-{os.getuid()}.json"))


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # someone else's live process
    return True


@contextlib.contextmanager
def _locked_registry() -> "Iterator[dict[int, dict]]":
    """The registry's entries by uid, under its lock; changes are written back."""
    path = _registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0)
        try:
            held = {int(k): v for k, v in json.loads(handle.read() or "{}").items()}
        except ValueError:
            held = {}
        before = json.dumps(held)
        yield held
        after = json.dumps(held)
        if after != before:
            handle.seek(0)
            handle.truncate()
            handle.write(after)
            handle.flush()
            os.fsync(handle.fileno())


def allocate(preferred: "int | None" = None, *, owner: "str | None" = None) -> int:
    """One uid from this user's subuid range, not held by a live daemon.

    An *owner* (a sandbox name) that already holds a uid gets the same one again.
    `preferred` hands back a specific uid when free. Raises SubuidError when the
    user has no subuid range or every uid in it is live-held.
    """
    span = _subuid_range()
    if span is None:
        raise SubuidError(
            f"no subuid range for {os.environ.get('USER', os.getuid())} in /etc/subuid: "
            "a per-agent daemon uid cannot be allocated (add one, or unset sandbox.daemon_uid)"
        )
    base, count = span
    count -= 1  # the last id is shared_jail_group()
    with _locked_registry() as held:
        if owner is not None:
            for uid, entry in held.items():
                if entry.get("owner") == owner:
                    entry["pid"] = os.getpid()
                    return uid
        # reclaim entries whose holder died
        for uid, entry in list(held.items()):
            if not _pid_alive(int(entry.get("pid", 0))):
                del held[uid]
        order = ([preferred] if preferred is not None else []) + [
            base + i for i in range(count) if base + i != preferred
        ]
        for uid in order:
            if not base <= uid < base + count:
                raise SubuidError(f"preferred uid {uid} is outside this user's subuid range")
            if uid in held:
                continue
            held[uid] = {"pid": os.getpid()}
            if owner is not None:
                held[uid]["owner"] = owner
            return uid
        raise SubuidError(f"all {count} subuids in [{base}, {base + count}) are live-held")


def holds(uid: int, owner: str) -> bool:
    """Whether *owner* still holds *uid*."""
    with _locked_registry() as held:
        return held.get(uid, {}).get("owner") == owner


def record_granted_paths(uid: int, owner: str, paths: "list[tuple[str, str]]") -> None:
    """Remember the (host path, mount mode) pairs that *owner*'s uid was given access to."""
    with _locked_registry() as held:
        entry = held.get(uid)
        if entry is not None and entry.get("owner") == owner:
            known = {tuple(pair) for pair in entry.get("granted", [])}
            entry["granted"] = sorted(known | set(paths))


def granted_paths(uid: int, owner: str) -> "list[tuple[str, str]]":
    """The pairs recorded for *owner*'s uid by any process."""
    with _locked_registry() as held:
        entry = held.get(uid, {})
        if entry.get("owner") != owner:
            return []
        return [(host, mode) for host, mode in entry.get("granted", [])]


def release(uid: int, *, owner: "str | None" = None) -> None:
    """Return a uid to the pool (idempotent; unknown uids are ignored). With an *owner*,
    only that owner's hold is released."""
    if _registry_path().exists():
        with _locked_registry() as held:
            if owner is None or held.get(uid, {}).get("owner") == owner:
                held.pop(uid, None)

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

import json
import os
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


def _registry_path() -> Path:
    return Path(os.environ.get("AGENCY_SUBUID_REGISTRY", f"/tmp/agency-subuid-{os.getuid()}.json"))


def _load(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # someone else's live process
    return True


def allocate(preferred: "int | None" = None) -> int:
    """One uid from this user's subuid range, not held by a live daemon.

    `preferred` hands back a specific uid when free (teardown-and-restart of the
    same agent). Raises SubuidError when the user has no subuid range or every
    uid in it is live-held.
    """
    span = _subuid_range()
    if span is None:
        raise SubuidError(
            f"no subuid range for {os.environ.get('USER', os.getuid())} in /etc/subuid: "
            "a per-agent daemon uid cannot be allocated (add one, or unset sandbox.daemon_uid)"
        )
    base, count = span
    path = _registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    import fcntl

    with open(path, "a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0)
        try:
            held = {int(k): v for k, v in json.loads(handle.read() or "{}").items()}
        except ValueError:
            held = {}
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
            handle.seek(0)
            handle.truncate()
            handle.write(json.dumps(held))
            handle.flush()
            os.fsync(handle.fileno())
            return uid
        raise SubuidError(f"all {count} subuids in [{base}, {base + count}) are live-held")


def release(uid: int) -> None:
    """Return a uid to the pool (idempotent; unknown uids are ignored)."""
    path = _registry_path()
    import fcntl

    if path.exists():
        with open(path, "r+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                held = {int(k): v for k, v in json.loads(handle.read() or "{}").items()}
            except ValueError:
                held = {}
            if held.pop(uid, None) is not None:
                handle.seek(0)
                handle.truncate()
                handle.write(json.dumps(held))
                handle.flush()
                os.fsync(handle.fileno())

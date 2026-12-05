"""Which CPUs a chroot jail's traced processes are pinned to when no cgroup CPU controller
can cap them.

A jail's CPU limit (a float count of CPUs) becomes a set of that many CPUs, rounded up and
never below one. Jails are spread over the usable CPUs, least-claimed first, so that jails
with the same limit do not all land on the lowest-numbered CPUs. The daemon inside the jail
applies the set to its traced tasks (see harness/ptrace/cpu_affinity.py); this is a cap on
how many CPUs a jail can use, not a share of their time."""

from __future__ import annotations

import math
import threading


def parse_cpu_list(text: str) -> "set[int]":
    """Parse cpuset syntax such as ``0-3,8``."""
    cpus: "set[int]" = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        first, dash, last = part.partition("-")
        low, high = int(first), int(last) if dash else int(first)
        if low < 0 or high < low:
            raise ValueError(f"not a CPU list: {text!r}")
        cpus.update(range(low, high + 1))
    return cpus


def pinned_cpu_count(limit: "float | None", usable_cpus: int) -> "int | None":
    """How many CPUs to pin to for *limit*, or None when the limit leaves every usable CPU."""
    if limit is None:
        return None
    count = max(1, math.ceil(limit - 1e-9))
    return count if count < usable_cpus else None


class CpuPinPlanner:
    """Process-wide record of which CPUs each jail has been given."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._claims: "dict[str, list[int]]" = {}

    def claim(
        self, owner: str, limit: "float | None", usable_cpus: "frozenset[int]"
    ) -> "list[int] | None":
        """The CPUs *owner* is pinned to for *limit* (None: unpinned), replacing its last claim."""
        with self._lock:
            self._claims.pop(owner, None)
            count = pinned_cpu_count(limit, len(usable_cpus))
            if count is None:
                return None
            load = {cpu: 0 for cpu in usable_cpus}
            for claimed in self._claims.values():
                for cpu in claimed:
                    if cpu in load:
                        load[cpu] += 1
            chosen = sorted(sorted(usable_cpus, key=lambda cpu: (load[cpu], cpu))[:count])
            self._claims[owner] = chosen
            return list(chosen)

    def release(self, owner: str) -> None:
        with self._lock:
            self._claims.pop(owner, None)


cpu_pin_planner = CpuPinPlanner()

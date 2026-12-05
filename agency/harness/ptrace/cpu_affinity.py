"""The CPUs this daemon's traced process trees may run on.

A sandbox without a cgroup CPU controller cannot limit CPU time, so its CPU limit is
applied as a cap on how many CPUs the traced processes may use: every traced task is
pinned to the allowed set (see ``TracerLoop``). One cap serves every tracer loop the daemon
starts, so a change reaches trees already running and applies to ones started later."""

from __future__ import annotations

import threading
import weakref
from typing import Iterable


class CpuAffinityCap:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._allowed: "frozenset[int] | None" = None
        self._loops: "weakref.WeakSet" = weakref.WeakSet()

    def allowed(self) -> "frozenset[int] | None":
        """The CPUs traced tasks are limited to; None when no cap is set."""
        with self._lock:
            return self._allowed

    def register(self, loop) -> None:
        """Have *loop*'s tasks follow every later change of the cap."""
        with self._lock:
            self._loops.add(loop)

    def set_allowed(self, cpus: "Iterable[int] | None") -> None:
        """Cap traced tasks to *cpus* (None lifts the cap) and apply it to running ones."""
        if cpus is None:
            allowed = None
        else:
            allowed = frozenset(cpus)
            if not allowed or any(
                isinstance(cpu, bool) or not isinstance(cpu, int) or cpu < 0 for cpu in allowed
            ):
                raise ValueError(f"not a set of CPU numbers: {sorted(map(str, allowed))}")
        with self._lock:
            self._allowed = allowed
            loops = list(self._loops)
        for loop in loops:
            loop.apply_cpu_affinity()


# The daemon is one process serving one sandbox, so one cap is shared by all its loops.
cpu_affinity_cap = CpuAffinityCap()

__all__ = ["CpuAffinityCap", "cpu_affinity_cap"]

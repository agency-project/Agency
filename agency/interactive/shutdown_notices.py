"""Shutdown status lines for the components of an Agency session.

A launcher that wants them (the interactive CLI) installs a sink; without one
every announcement is dropped, so managed runs print nothing extra.
"""

from __future__ import annotations

import logging
import signal
from typing import Callable

_sink: "Callable[[str, str], None] | None" = None


def set_shutdown_notice_sink(sink: "Callable[[str, str], None] | None") -> None:
    """Receive every later announcement as (component, status); None stops delivery."""
    global _sink
    _sink = sink


def announce_shutdown(component: str, status: str) -> None:
    sink = _sink
    if sink is None:
        return
    try:
        sink(component, status)
    except Exception:  # noqa: BLE001 -- a status line must never break a shutdown
        logging.getLogger(__name__).warning(
            "shutdown notice for %s failed", component, exc_info=True
        )


def describe_process_exit(exit_code: int) -> str:
    """How a process ended, from the exit code a tracer reports (negative for a signal)."""
    if exit_code >= 0:
        return f"exited with status {exit_code}"
    try:
        return f"killed by {signal.Signals(-exit_code).name}"
    except ValueError:
        return f"killed by signal {-exit_code}"

"""Host side of exec through the harness daemon.

A backend's commands go to the harness daemon over its Unix socket once the daemon is up, and
through the container runtime (or the chroot jail) only when the daemon was never reached: there
is no daemon yet, its socket is missing or refuses the connection, or it answers that it does not
serve exec. A command the daemon accepted is never run a second time: a response lost afterwards,
or a timeout, is reported to the caller as an error.

The daemon reports every command it ran to the host, which writes it to the data log. The commands
that fall back have no daemon in the path, so they are recorded here in the same shape.
"""

from __future__ import annotations

import base64
import contextlib
import threading
import time
import uuid
from typing import Callable

import httpx

from ..harness.rpc_transport import rpc_client

from ..harness.daemon_exec import (
    EXEC_TOKEN_HEADER,
    TRANSPORT_HARNESS_DAEMON,
    build_exec_record,
    output_before_marker,
)

# How long a daemon that could not be used is left alone before the next command tries it again.
DAEMON_RETRY_INTERVAL_S = 5.0
# What the host waits for a response beyond the command's own timeout.
_RESPONSE_MARGIN_S = 30.0
_CONNECT_TIMEOUT_S = 2.0
# Shorter than the daemon's idle connection timeout, so the host drops an idle connection first.
_KEEPALIVE_EXPIRY_S = 20.0
# Answers that mean the daemon did not run the command.
_NOT_RUN_STATUSES = frozenset({400, 401, 404, 405, 503})
_UNAVAILABLE_STATUSES = frozenset({401, 404, 405, 503})

_state = threading.local()


@contextlib.contextmanager
def container_exec_only():
    """Run the sandbox commands made in this block through the container runtime only: the
    commands that must work when the harness daemon does not (teardown, liveness checks)."""
    _state.depth = getattr(_state, "depth", 0) + 1
    try:
        yield
    finally:
        _state.depth -= 1


def _container_only() -> bool:
    return getattr(_state, "depth", 0) > 0


class DaemonExecTransport:
    """One per backend. ``counts`` says how many commands each transport ran, by transport name."""

    def __init__(self, backend) -> None:
        self._backend = backend
        self._lock = threading.Lock()
        self._clients: "dict[str, httpx.Client]" = {}
        self._unavailable_until: "dict[str, float]" = {}
        self.counts: "dict[str, int]" = {}

    # -- the daemon's side of the choice -------------------------------------------------

    def _usable_handle(self):
        if _container_only() or not self._backend._agconfig.sandbox.daemon_exec_enabled:
            return None
        handles = getattr(self._backend, "_agency_harness_daemon_handles", None) or {}
        now = time.monotonic()
        with self._lock:
            for handle in reversed(list(handles.values())):
                token = getattr(handle, "exec_token", "")
                if token and self._unavailable_until.get(token, 0.0) <= now:
                    return handle
        return None

    def _client(self, handle) -> httpx.Client:
        with self._lock:
            client = self._clients.get(handle.exec_token)
            if client is None:
                client = rpc_client(
                    getattr(handle, "sandbox_network_peer", None) or handle.sandbox_uds_path,
                    local_url="http://agency-sandbox",
                    limits=httpx.Limits(keepalive_expiry=_KEEPALIVE_EXPIRY_S),
                )
                self._clients[handle.exec_token] = client
            return client

    def _mark_unavailable(self, handle) -> None:
        with self._lock:
            self._unavailable_until[handle.exec_token] = time.monotonic() + DAEMON_RETRY_INTERVAL_S

    def _send(
        self,
        handle,
        payload: dict,
        timeout,
        on_process_group: "Callable[[int], None] | None",
    ) -> "tuple[str, int] | None":
        """The command's ``(output, return code)``, or None when the daemon did not run it."""
        try:
            response = self._client(handle).post(
                "/exec",
                json=payload,
                headers={EXEC_TOKEN_HEADER: handle.exec_token},
                timeout=httpx.Timeout(
                    (timeout or 0) + _RESPONSE_MARGIN_S, connect=_CONNECT_TIMEOUT_S
                ),
            )
        except (httpx.ConnectError, httpx.ConnectTimeout):
            self._mark_unavailable(handle)
            return None
        except Exception as error:  # noqa: BLE001 - the daemon may have run it: never run it again
            return (
                f"harness daemon exec lost its response: {type(error).__name__}: {error}",
                -1,
            )
        if response.status_code in _NOT_RUN_STATUSES:
            if response.status_code in _UNAVAILABLE_STATUSES:
                self._mark_unavailable(handle)
            return None
        if response.status_code != 200:
            return (
                f"harness daemon exec failed: HTTP {response.status_code}: {response.text[:200]}",
                -1,
            )
        body = response.json()
        if on_process_group is not None and body.get("process_group") is not None:
            on_process_group(int(body["process_group"]))
        output = base64.b64decode(body["output_b64"]).decode("utf-8", errors="replace")
        return output, int(body["returncode"])

    # -- the choice ------------------------------------------------------------------------

    def run(
        self,
        command: str,
        workdir: str,
        timeout,
        stdin: "bytes | None",
        shell: str,
        *,
        fallback: "Callable[[], tuple[str, int]]",
        fallback_transport: str,
        daemon_command: "str | None" = None,
        daemon_workdir: "str | None" = None,
        record_command: "str | None" = None,
        record_output_end_marker: "str | None" = None,
        on_process_group: "Callable[[int], None] | None" = None,
        daemon_allowed: bool = True,
    ) -> "tuple[str, int]":
        """Run *command* through the harness daemon when it can be reached, else through
        *fallback*. *daemon_command* and *daemon_workdir* are what the daemon runs when that
        differs from what *fallback* runs; *record_command* is what the data log shows, and the
        recorded output ends where *record_output_end_marker* first appears from the end.
        With *daemon_allowed* false the command always runs through *fallback* and is recorded."""
        exec_id = uuid.uuid4().hex
        started_at = time.time()
        started = time.monotonic()
        handle = self._usable_handle() if daemon_allowed else None
        if handle is not None:
            payload = {
                "command": daemon_command if daemon_command is not None else command,
                "workdir": daemon_workdir if daemon_workdir is not None else workdir,
                "shell": shell,
                "timeout_s": timeout,
                "stdin_b64": (
                    base64.b64encode(stdin).decode("ascii") if stdin is not None else None
                ),
                "exec_id": exec_id,
                "report_command": record_command if record_command is not None else command,
                "report_workdir": workdir,
                "report_output_end_marker": record_output_end_marker,
            }
            result = self._send(handle, payload, timeout, on_process_group)
            if result is not None:
                self._count(TRANSPORT_HARNESS_DAEMON)
                return result
        output, returncode = fallback()
        self._count(fallback_transport)
        self._record_fallback(
            exec_id=exec_id,
            command=record_command if record_command is not None else command,
            workdir=workdir,
            shell=shell,
            returncode=returncode,
            started_at=started_at,
            duration_s=time.monotonic() - started,
            transport=fallback_transport,
            output=output_before_marker(
                output.encode("utf-8", errors="replace"), record_output_end_marker
            ),
            stdin_bytes=len(stdin) if stdin is not None else 0,
            timeout=timeout,
        )
        return output, returncode

    def _count(self, transport: str) -> None:
        with self._lock:
            self.counts[transport] = self.counts.get(transport, 0) + 1

    def _record_fallback(self, *, output: bytes, timeout, stdin_bytes: int, **fields) -> None:
        recorder = getattr(self._backend, "exec_recorder", None)
        if recorder is None:
            return
        try:
            recorder(
                build_exec_record(
                    **fields,
                    output=output,
                    maximum_output_bytes=(
                        self._backend._agconfig.sandbox.exec_report_output_max_bytes
                    ),
                    stdin_bytes=stdin_bytes,
                    timeout_s=timeout,
                )
            )
        except Exception as error:  # noqa: BLE001 - a record that fails never changes a result
            print(f"[sandbox] WARNING: recording an exec failed: {type(error).__name__}: {error}")


__all__ = ["DAEMON_RETRY_INTERVAL_S", "DaemonExecTransport", "container_exec_only"]

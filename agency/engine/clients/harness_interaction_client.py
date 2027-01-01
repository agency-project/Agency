"""Host-side client for the sandbox Harness Manager interaction server."""

from __future__ import annotations

from dataclasses import asdict

import httpx

from ...harness.protocol import HarnessAttemptRequest, HarnessAttemptResult
from ...harness.rpc_transport import NetworkPeer, rpc_client
from ...observability.profiler import agprof


_PAUSE_RPC_MARGIN_S = 5.0


class HarnessInteractionClient:
    def __init__(
        self, uds_path: str, timeout_s: float | None = 300.0, *, peer: NetworkPeer | None = None
    ) -> None:
        self._uds_path = uds_path
        self._client = rpc_client(
            peer or uds_path, local_url="http://agency-sandbox", timeout=timeout_s
        )

    def resource_sample(self) -> dict:
        response = self._client.get("/resource_sample")
        response.raise_for_status()
        return response.json()

    def run_harness_attempt(self, request: HarnessAttemptRequest) -> HarnessAttemptResult:
        # Envelope: includes daemon/CLI/model/tool work. Never attribute its
        # whole duration to socket overhead or idle time.
        with agprof.span("harness:attempt_rpc"):
            response = self._client.post("/harness_attempt", json=asdict(request))
            response.raise_for_status()
        with agprof.span("agency:decode_harness_result"):
            return HarnessAttemptResult(**response.json())

    def capabilities(self) -> dict:
        response = self._client.get("/capabilities", timeout=10)
        if response.status_code == 404:
            return {}
        response.raise_for_status()
        return response.json()

    def pause_harness(self, wait_timeout_s: "float | None" = None) -> dict:
        """Pause the harness. With ``wait_timeout_s`` this returns only once
        it is actually stopped: ``{"ok": True, "parked": bool}`` (``parked``
        False if it did not stop in time). Without it the call just requests
        the pause and returns ``{"ok": True}``."""
        if wait_timeout_s is None:
            response = self._client.post("/control/pause")
        else:
            # The RPC must outlive the wait it asks the daemon to perform.
            response = self._client.post(
                "/control/pause",
                json={"wait_timeout_s": wait_timeout_s},
                timeout=wait_timeout_s + _PAUSE_RPC_MARGIN_S,
            )
        self._remember_control(response)
        try:
            return response.json()
        except (ValueError, TypeError):
            return {}

    def _raise_for_control_status(self, response) -> None:
        if response.status_code in (403, 501):
            message = None
            try:
                payload = response.json()
                if isinstance(payload, dict):
                    message = payload.get("error")
            except (ValueError, TypeError):
                pass
            if response.status_code == 403:
                raise PermissionError(message or "control action was denied")
            raise NotImplementedError(message or "control action is unsupported")
        response.raise_for_status()

    def _remember_control(self, response) -> None:
        self._last_control_observation = None
        self._raise_for_control_status(response)
        try:
            payload = response.json()
        except (ValueError, TypeError):
            return
        observation = payload.get("observation") if isinstance(payload, dict) else None
        if isinstance(observation, dict) and isinstance(observation.get("id"), str):
            self._last_control_observation = {**observation, "uds_path": self._uds_path}

    def _control_observation(self, identifier: str) -> dict:
        response = self._client.get(f"/control_observation/{identifier}")
        response.raise_for_status()
        return response.json()

    def redirect_harness(self, request_id: str, message: str) -> bool:
        response = self._client.post(
            "/redirect", json={"request_id": request_id, "message": message}
        )
        response.raise_for_status()
        return response.json()["delivered"] is True

    def resume_harness(self) -> None:
        self._remember_control(self._client.post("/control/resume"))

    def cancel_harness(self, request_id: str, *, force: bool = True) -> None:
        self._remember_control(
            self._client.post(
                "/control/cancel", json={"request_id": request_id, "force": force}, timeout=10
            )
        )

    def set_cpu_affinity(self, cpus: "list[int] | None") -> None:
        """Cap the harness's processes to *cpus*; None lifts the cap."""
        response = self._client.post("/control/cpu_affinity", json={"cpus": cpus}, timeout=10)
        self._raise_for_control_status(response)

    def set_memory_cap(self, limit_bytes: "int | None") -> None:
        """Cap each traced task's address space to *limit_bytes*; None lifts the cap."""
        response = self._client.post(
            "/control/memory_cap", json={"limit_bytes": limit_bytes}, timeout=10
        )
        self._raise_for_control_status(response)

    def is_ready(self) -> bool:
        response = self._client.get("/health")
        response.raise_for_status()
        return response.json() == {"ready": True}

    def shutdown_daemon(self) -> bool:
        """Ask the daemon process to exit (SIGTERM via its own signal path).

        The engine may have no signal permission over a daemon running under a
        per-agent uid (agconfig.sandbox.daemon_uid) — this socket route is its
        stop button. Returns False when the daemon is already gone."""
        try:
            response = self._client.post("/shutdown", timeout=15.0)
            response.raise_for_status()
            return True
        except (httpx.HTTPError, OSError):
            return False

    def daemon_identity(self) -> "tuple[int, int] | None":
        response = self._client.get("/health")
        response.raise_for_status()
        value = response.headers.get("X-Agency-Daemon-Pid")
        start = response.headers.get("X-Agency-Daemon-Start-Ticks")
        if (
            value is None
            or not value.isdecimal()
            or int(value) <= 0
            or start is None
            or not start.isdecimal()
        ):
            return None
        return int(value), int(start)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "HarnessInteractionClient":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()


__all__ = ["HarnessInteractionClient"]

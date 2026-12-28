"""Mockable sandbox-side RPC server for one harness attempt."""

from __future__ import annotations

import asyncio
import threading
import os
import signal
import time
import stat
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from ...utils.serialized_server_construction import build_uvicorn_config
from ..daemon_exec import EXEC_TOKEN_HEADER, ExecService
from ..protocol import HarnessAttemptRequest, HarnessAttemptResult, PromptPayload
from ..rpc_transport import authenticate_transport


# Longer than the host's idle connection expiry, so the host always drops an idle connection first.
_KEEP_ALIVE_TIMEOUT_S = 60


def _unlink_socket(path: Path) -> None:
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(mode):
        raise FileExistsError(f"refusing to replace non-socket path: {path}")
    path.unlink()


def _exec_request_problem(payload: dict) -> "str | None":
    """What is wrong with an exec request body, or None."""
    for key in ("command", "workdir", "shell"):
        if not isinstance(payload.get(key), str) or not payload[key]:
            return f"{key} must be a non-empty string"
    timeout_s = payload.get("timeout_s")
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or timeout_s <= 0:
        return "timeout_s must be a positive number"
    stdin = payload.get("stdin_b64")
    if stdin is not None and not isinstance(stdin, str):
        return "stdin_b64 must be a string or null"
    marker = payload.get("report_output_end_marker")
    if marker is not None and not isinstance(marker, str):
        return "report_output_end_marker must be a string or null"
    return None


class HarnessInteractionServer:
    def __init__(
        self,
        uds_path: str,
        attempt_handler: Callable[[HarnessAttemptRequest], HarnessAttemptResult],
        *,
        control_handler: "Callable[..., dict | None] | None" = None,
        observation_handler: "Callable[[str], dict] | None" = None,
        redirect_handler: "Callable[[str, str], bool] | None" = None,
        exec_service: "ExecService | None" = None,
        capabilities: Callable[[], dict] | None = None,
        tcp_port: int | None = None,
        transport_token: str = "",
        startup_timeout_s: float = 10.0,
        shutdown_timeout_s: float = 10.0,
    ) -> None:
        self.uds_path = uds_path
        self._attempt_handler = attempt_handler
        self._control_handler = control_handler
        self._observation_handler = observation_handler
        self._redirect_handler = redirect_handler
        self._exec_service = exec_service
        self._capabilities = capabilities
        if tcp_port is not None and not transport_token:
            raise ValueError("A TCP daemon listener requires a transport token")
        self._tcp_port = tcp_port
        self._transport_token = transport_token
        self._startup_timeout_s = startup_timeout_s
        self._shutdown_timeout_s = shutdown_timeout_s
        self._server: "uvicorn.Server | None" = None
        self._server_thread: "threading.Thread | None" = None

    def _dispatch_control_action(self, action: str, payload: dict) -> dict:
        if action == "cancel":
            request_id = payload.get("request_id")
            if not isinstance(request_id, str) or not request_id:
                raise ValueError("missing request_id")
            force = payload.get("force", True)
            if not isinstance(force, bool):
                raise ValueError("force must be a boolean")
            observation = self._control_handler(action, request_id=request_id, force=force)
        else:
            wait_timeout_s = payload.get("wait_timeout_s") if action == "pause" else None
            if wait_timeout_s is not None:
                # Synchronous pause: reply only once the harness is stopped.
                result = self._control_handler(action, wait_timeout_s=float(wait_timeout_s))
                if isinstance(result, dict) and "parked" in result:
                    observation = result.get("observation")
                    return {
                        "ok": True,
                        "parked": result["parked"],
                        **({"observation": observation} if isinstance(observation, dict) else {}),
                    }
                observation = result
            else:
                observation = self._control_handler(action)
        return {
            "ok": True,
            **({"observation": observation} if isinstance(observation, dict) else {}),
        }

    def build_app(self) -> FastAPI:
        app = FastAPI()
        if self._tcp_port is not None:

            @app.middleware("http")
            async def authenticate(request: Request, call_next):
                if not authenticate_transport(request.scope, self._transport_token):
                    return JSONResponse({"error": "invalid transport credential"}, status_code=401)
                return await call_next(request)

            @app.get("/resource_sample")
            def _resource_sample() -> JSONResponse:
                from ...observability.profiler.agprof import _current_cgroup_dir
                from ...observability.profiler.guest_metrics import sample_linux_cgroup

                try:
                    return JSONResponse(sample_linux_cgroup(_current_cgroup_dir()))
                except (OSError, RuntimeError, ValueError):
                    return JSONResponse(
                        {"error": "guest resource counters unavailable"}, status_code=503
                    )

        @app.get("/health")
        def _health() -> JSONResponse:
            # Keep the health payload compatible while identifying the owned
            # daemon in its sandbox PID namespace for process monitoring.
            headers = {"X-Agency-Daemon-Pid": str(os.getpid())}
            try:
                raw = Path("/proc/self/stat").read_text()
                headers["X-Agency-Daemon-Start-Ticks"] = raw.rsplit(")", 1)[1].split()[19]
            except (OSError, IndexError):
                pass  # Non-Linux health checks remain supported; identity is unavailable.
            return JSONResponse({"ready": True}, headers=headers)

        @app.get("/capabilities")
        def _capabilities() -> JSONResponse:
            return JSONResponse(self._capabilities() if self._capabilities else {})

        @app.post("/harness_attempt")
        def _harness_attempt(payload: dict) -> JSONResponse:
            prompt = PromptPayload(**payload["prompt"])
            request = HarnessAttemptRequest(
                prompt=prompt,
                harness=payload["harness"],
                request_id=payload.get("request_id"),
                max_turns=payload.get("max_turns"),
                resume_session_id=payload.get("resume_session_id"),
                prior_session_blob_b64=payload.get("prior_session_blob_b64"),
                attempt_token=payload.get("attempt_token"),
                sandbox_mcp_tools_b64=payload.get("sandbox_mcp_tools_b64"),
                tool_timeout_s=payload.get("tool_timeout_s"),
                syscall_default_to_deny=payload.get("syscall_default_to_deny", False),
                syscall_hooked_names=payload.get("syscall_hooked_names"),
                require_exec_environment=payload.get("require_exec_environment", False),
            )
            return JSONResponse(asdict(self._attempt_handler(request)))

        @app.post("/exec")
        async def _exec(payload: dict, request: Request) -> JSONResponse:
            service = self._exec_service
            if service is None:
                return JSONResponse({"error": "exec unavailable"}, status_code=503)
            if not service.token_matches(request.headers.get(EXEC_TOKEN_HEADER)):
                return JSONResponse({"error": "invalid exec token"}, status_code=401)
            problem = _exec_request_problem(payload)
            if problem is not None:
                return JSONResponse({"error": problem}, status_code=400)
            loop = asyncio.get_running_loop()
            return JSONResponse(await loop.run_in_executor(service.workers, service.run, payload))

        @app.post("/redirect")
        def _redirect(payload: dict) -> JSONResponse:
            request_id, message = payload.get("request_id"), payload.get("message")
            if not isinstance(request_id, str) or not request_id:
                return JSONResponse({"error": "missing request_id"}, status_code=400)
            if not isinstance(message, str) or not message.strip():
                return JSONResponse({"error": "missing message"}, status_code=400)
            delivered = (
                self._redirect_handler(request_id, message)
                if self._redirect_handler is not None
                else False
            )
            return JSONResponse({"delivered": delivered})

        @app.post("/control/cpu_affinity")
        def _cpu_affinity(payload: dict | None = None) -> JSONResponse:
            if self._control_handler is None:
                return JSONResponse({"error": "no control handler configured"}, status_code=501)
            cpus = (payload or {}).get("cpus")
            if cpus is not None and (
                not isinstance(cpus, list)
                or not cpus
                or any(isinstance(cpu, bool) or not isinstance(cpu, int) or cpu < 0 for cpu in cpus)
            ):
                return JSONResponse(
                    {"error": "cpus must be null or a non-empty list of CPU numbers"},
                    status_code=400,
                )
            try:
                self._control_handler("cpu_affinity", cpus=cpus)
            except NotImplementedError as exc:
                return JSONResponse({"error": str(exc)}, status_code=501)
            except PermissionError as exc:
                return JSONResponse({"error": str(exc)}, status_code=403)
            return JSONResponse({"ok": True})

        @app.post("/control/memory_cap")
        def _memory_cap(payload: dict | None = None) -> JSONResponse:
            if self._control_handler is None:
                return JSONResponse({"error": "no control handler configured"}, status_code=501)
            limit_bytes = (payload or {}).get("limit_bytes")
            if limit_bytes is not None and (
                isinstance(limit_bytes, bool)
                or not isinstance(limit_bytes, int)
                or limit_bytes <= 0
            ):
                return JSONResponse(
                    {"error": "limit_bytes must be null or a positive integer"},
                    status_code=400,
                )
            try:
                self._control_handler("memory_cap", limit_bytes=limit_bytes)
            except NotImplementedError as exc:
                return JSONResponse({"error": str(exc)}, status_code=501)
            except PermissionError as exc:
                return JSONResponse({"error": str(exc)}, status_code=403)
            return JSONResponse({"ok": True})

        @app.post("/control/{action}")
        def _control(action: str, payload: dict | None = None) -> JSONResponse:
            # A sync route -- like /harness_attempt above -- runs in
            # Starlette's threadpool, so this is served concurrently even
            # while /harness_attempt's handler is still blocked in its own
            # worker thread for a different in-flight attempt.
            if self._control_handler is None:
                return JSONResponse({"error": "no control handler configured"}, status_code=501)
            if action not in ("pause", "resume", "cancel"):
                return JSONResponse({"error": f"unknown action {action!r}"}, status_code=404)
            try:
                body = self._dispatch_control_action(action, payload or {})
            except ValueError as exc:
                return JSONResponse({"error": str(exc)}, status_code=400)
            except NotImplementedError as exc:
                return JSONResponse({"error": str(exc)}, status_code=501)
            except PermissionError as exc:
                return JSONResponse({"error": str(exc)}, status_code=403)
            return JSONResponse(body)

        @app.post("/shutdown")
        def _shutdown() -> JSONResponse:
            # Ask the daemon process to exit: SIGTERM to itself, so the daemon's
            # existing signal path (graceful stop, lifecycle pings) runs. The
            # engine cannot signal a daemon running under a per-agent uid
            # (agconfig.sandbox.daemon_uid) — this route is its stop button.
            os.kill(os.getpid(), signal.SIGTERM)
            return JSONResponse({"ok": True})

        @app.get("/control_observation/{identifier}")
        def _observation(identifier: str) -> JSONResponse:
            if self._observation_handler is None:
                return JSONResponse({"id": identifier, "state": "unavailable"})
            if len(identifier) != 32 or any(c not in "0123456789abcdef" for c in identifier):
                return JSONResponse({"error": "invalid observation identifier"}, status_code=400)
            return JSONResponse(self._observation_handler(identifier))

        return app

    def start(self) -> str:
        if self._server is not None:
            return self.uds_path

        socket_path = Path(self.uds_path)
        if self._tcp_port is None:
            socket_path.parent.mkdir(parents=True, exist_ok=True)
            _unlink_socket(socket_path)
            bind = {"uds": self.uds_path}
        else:
            bind = {"host": "0.0.0.0", "port": self._tcp_port}
        server = uvicorn.Server(
            build_uvicorn_config(
                self.build_app(),
                **bind,
                log_level="warning",
                timeout_keep_alive=_KEEP_ALIVE_TIMEOUT_S,
            )
        )
        self._server = server
        self._server_thread = threading.Thread(
            target=server.run,
            daemon=True,
            name="sandbox-interaction-server",
        )
        self._server_thread.start()

        deadline = time.monotonic() + self._startup_timeout_s
        while time.monotonic() < deadline and not server.started:
            time.sleep(0.01)
        # A daemon running under a per-agent uid (agconfig.sandbox.daemon_uid) binds
        # this socket as that uid; the ENGINE (a different uid) must be able to
        # connect to it, so open it up to everyone. Unix connect permission is
        # write permission on the socket inode.
        if self._tcp_port is None:
            try:
                socket_path.chmod(0o666)
            except OSError:
                pass
        if not server.started:
            self.stop()
            raise RuntimeError("HarnessInteractionServer did not start within timeout")
        return self.uds_path

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._server_thread is not None:
            self._server_thread.join(timeout=self._shutdown_timeout_s)
        self._server = None
        self._server_thread = None
        if self._tcp_port is None:
            _unlink_socket(Path(self.uds_path))


__all__ = ["HarnessInteractionServer"]

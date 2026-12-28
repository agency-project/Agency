"""Long-lived sandbox-side Harness Manager process.

The daemon owns orchestration and transport only. Harness selection remains
in ``harness.adapters`` and final attempt results are returned on the same
HTTP-over-UDS request that submitted them.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import concurrent.futures
import errno
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import Callable

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from ..utils.serialized_server_construction import build_uvicorn_config
from ..configs.agconfig import (
    DEFAULT_HARNESS_API_PORT,
    agconfig as agconfig_cls,
    agentconfig,
    harnessadapterconfig,
    llmconfig,
    ptraceconfig,
    sandboxconfig,
)
from . import interaction_router, mcp_proxy, sandbox_mcp
from .mcp_tool_listing import McpRequestObserver, tool_listings
from .adapters.base import AdapterRuntime, AttemptResult, HarnessAdapter
from .clients.host_services_client import HostServicesClient
from .common import extract_bearer_token
from .control_observation import ControlObservations
from .daemon_exec import EXEC_TOKEN_HEADER, ExecService, ProtectedUnixSockets
from .executable import prepare_harness_executable_local
from .protocol import HarnessAttemptRequest, HarnessAttemptResult
from .rpc_transport import NetworkPeer, rpc_client
from .servers import HarnessInteractionServer
from .supervision import (
    process_launcher,
    require_syscall_policy,
    resolve_supervision_mode,
    supervision_capabilities,
    validate_supervision,
)

_HARNESS_API_PORT = DEFAULT_HARNESS_API_PORT
# Lazily populated on first ptrace CPU-affinity / memory-cap use so importing this
# module never pulls in ptrace/pyseccomp; tests may still monkeypatch these attributes.
cpu_affinity_cap = None
memory_cap = None

# How long a redirect for the running attempt waits for that attempt to accept
# redirects (its CLI acknowledged the prompt) before falling back to the queue.
_REDIRECT_REGISTRATION_TIMEOUT_S = 60.0

# Backs _HostSyscallPolicy's fire-and-forget admission logging (see its
# docstring). Module-level and shared for the daemon process's whole life --
# a pool per attempt would leak idle worker threads, since
# ThreadPoolExecutor workers never self-terminate.
_SYSCALL_LOG_POOL = concurrent.futures.ThreadPoolExecutor(
    max_workers=4, thread_name_prefix="syscall-admission-log"
)

# The tracer thread blocks on these calls, so a lost host connection is
# retried a few times and then fails the one syscall instead of the tracer.
_HOST_CALL_RETRY_DELAYS_S = (0.05, 0.2, 0.8)
_retry_wait = time.sleep


def _syscall_error_name(return_value: "int | None") -> "str | None":
    """The errno name of a failed syscall's return value, or None when it did not fail.

    EINPROGRESS is how a non-blocking connect normally starts, so it is not a failure."""
    if return_value is None or not -4095 <= return_value < 0 or -return_value == errno.EINPROGRESS:
        return None
    return errno.errorcode.get(-return_value, f"errno {-return_value}")


class _HostSyscallPolicy:
    """Ptrace policy adapter backed by the host interaction service.

    Only syscalls this attempt's policy actually hooks (plus exec-family
    ones, see below) need the synchronous host round-trip -- every other
    syscall has a decision that is fully known before the harness even
    launches (``not default_to_deny``), so it never sits on the traced
    process's critical path. The same ``/interaction/check_syscall`` call
    still fires for those, just in the background and with its result
    discarded, purely so the admission still gets logged (tool_call/
    agent_state events, the "SYSCALL" line) exactly like a hooked call's
    does. The call id is chosen here, so the tracer can report the
    syscall's real return value under it when the syscall returns; that
    completion is sent in the background too, after the admission. A
    syscall denied by default never runs, so its admission is closed out
    at once with an "unknown" outcome.

    ``execve``/``execveat`` are always forced onto the real synchronous
    path regardless of ``hooked_syscalls`` -- the host uses exactly this
    admission to lease GPUs to the exec (or report it must wait, see
    ``wait_for_gpus``) and to name the GPU device nodes the process about to
    run must not see, neither of which the short-circuit's
    "decision known before launch" premise holds for.
    """

    _ALWAYS_SYNCHRONOUS = frozenset({"execve", "execveat"})

    def __init__(
        self,
        host_services: HostServicesClient,
        attempt_token: str,
        *,
        default_to_deny: bool = False,
        hooked_syscalls: "frozenset[str] | None" = None,
        protected_sockets: "ProtectedUnixSockets | None" = None,
    ) -> None:
        self._host_services = host_services
        self._attempt_token = attempt_token
        self._stale_outcome_warned = False
        self._protected_sockets = protected_sockets
        self._default_to_deny = default_to_deny
        self._hooked_syscalls = hooked_syscalls or frozenset()
        # call id -> the background admission whose completion the tracer has not reported yet.
        self._background_admissions: "dict[str, concurrent.futures.Future]" = {}
        self._background_admissions_lock = threading.Lock()

    def record_file_access(self, payload):
        self._host_services.record_file_access(self._attempt_token, payload)

    def record_connection_outcome(self, payload):
        """Record, in the background and best effort, how a started connect turned out."""
        _SYSCALL_LOG_POOL.submit(self._record_connection_outcome_best_effort, payload)

    def _record_connection_outcome_best_effort(self, payload) -> None:
        try:
            self._host_services.record_connection_outcome(self._attempt_token, payload)
        except RuntimeError as error:
            # A stale attempt token is EXPECTED for outcome reports: the traced
            # process's getsockopt observations are queued on the background
            # pool and drained after the attempt ended (its token cleared), so
            # a cancel-time burst re-raises this per queued report — 262k
            # tracebacks across one fleet's daemon logs, the bulk of their
            # lines. The event is genuinely unrecordable then (the host has
            # retired the attempt too), so say so once per token at debug
            # level and skip the traceback.
            if "bearer token" in str(error) or "active upstream" in str(error):
                logger = logging.getLogger(__name__)
                if self._stale_outcome_warned:
                    logger.debug("connection outcome dropped (attempt token retired)")
                else:
                    self._stale_outcome_warned = True
                    logger.warning(
                        "connection outcomes dropped from here: the attempt token is retired "
                        "(queued reports drained after the attempt ended); further drops are "
                        "debug-level"
                    )
            else:
                logging.getLogger(__name__).warning(
                    "recording a connection outcome failed", exc_info=True
                )
        except Exception:
            logging.getLogger(__name__).warning(
                "recording a connection outcome failed", exc_info=True
            )

    def record_time_control_event(self, payload):
        """Record, in the background and best effort, a task time control could not serve."""
        _SYSCALL_LOG_POOL.submit(self._record_time_control_event_best_effort, payload)

    def _record_time_control_event_best_effort(self, payload) -> None:
        try:
            self._host_services.record_time_control_degraded(self._attempt_token, payload)
        except Exception:
            logging.getLogger(__name__).warning(
                "recording a time-control event failed", exc_info=True
            )

    def check(self, _agent, syscall):
        if (
            self._protected_sockets is not None
            and syscall.syscall == "connect"
            and self._protected_sockets.covers(syscall.pid, syscall.path)
        ):
            # Decided here, not by the host: a traced process must never run commands outside
            # the supervisor through the daemon's exec route, whatever the policy says.
            return (
                False,
                "connecting to the sandbox daemon's socket is not allowed",
                None,
                None,
                None,
                None,
            )
        if syscall.syscall in self._hooked_syscalls or syscall.syscall in self._ALWAYS_SYNCHRONOUS:
            # One key for every attempt: the host admits the syscall once even
            # when a retry follows a response that was lost in transit.
            idempotency_key = uuid.uuid4().hex
            transport_error = None
            for delay in (*_HOST_CALL_RETRY_DELAYS_S, None):
                try:
                    return self._host_services.check_syscall_policy(
                        self._attempt_token, syscall, idempotency_key
                    )
                except Exception as exc:
                    if not self._host_services.validate_token(self._attempt_token):
                        # A retained CLI can reach another exec stop as its
                        # completed attempt is revoked. Deny it without killing
                        # the tracer that must still quiesce the tree for
                        # checkpointing.
                        return False, "inactive harness attempt", None, None, None, None
                    if not isinstance(exc, httpx.TransportError):
                        raise
                    transport_error = exc
                if delay is not None:
                    _retry_wait(delay)
            # The host could not be reached: this one syscall fails, the tracer
            # and the rest of the attempt carry on.
            reason = (
                f"host unreachable after {len(_HOST_CALL_RETRY_DELAYS_S) + 1} attempts: "
                f"{transport_error!r}"
            )
            print(
                f"[harness_daemon] WARNING: denying {syscall.syscall} (pid {syscall.pid}): {reason}",
                file=sys.stderr,
            )
            return False, reason, None, None, None, None
        if self._default_to_deny:
            # A denied syscall never runs, so there is no result to wait for.
            _SYSCALL_LOG_POOL.submit(self._log_denied_admission_best_effort, syscall)
            return (False, None, None, None, None, None)
        # The tracer reports the syscall's real result under this id when it returns.
        call_id = uuid.uuid4().hex
        admission = _SYSCALL_LOG_POOL.submit(self._log_admission_best_effort, syscall, call_id)
        with self._background_admissions_lock:
            self._background_admissions[call_id] = admission
        return (True, None, call_id, None, None, None)

    def wait_for_gpus(self, pid: int) -> "list[str] | None":
        return self._host_services.wait_for_gpus(self._attempt_token, pid)

    def gpu_holder_exited(self, pid: int) -> None:
        _SYSCALL_LOG_POOL.submit(self._host_services.gpu_holder_exited, self._attempt_token, pid)

    def _log_admission_best_effort(self, syscall, call_id: str) -> "str | None":
        """Record the admission under *call_id*; the host call id, or None if it was not recorded."""
        try:
            _allowed, _reason, host_call_id, *_ = self._host_services.check_syscall_policy(
                self._attempt_token, syscall, call_id=call_id
            )
        except Exception:
            return None  # best-effort logging only -- never affects the syscall's outcome
        return host_call_id

    def _log_denied_admission_best_effort(self, syscall) -> None:
        try:
            _allowed, _reason, call_id, *_ = self._host_services.check_syscall_policy(
                self._attempt_token, syscall
            )
        except Exception:
            return  # best-effort logging only -- never affects the syscall's outcome
        if not call_id:
            return
        try:
            self._host_services.complete_syscall_policy(
                self._attempt_token, call_id, return_value=None
            )
        except Exception:  # noqa: S110 - best-effort logging cleanup only, never the syscall's outcome
            pass

    def _complete_background_admission(
        self, admission: "concurrent.futures.Future", return_value: "int | None"
    ) -> None:
        host_call_id = admission.result()
        if not host_call_id:
            return
        try:
            self._host_services.complete_syscall_policy(
                self._attempt_token,
                host_call_id,
                return_value,
                **self._error_argument(return_value),
            )
        except Exception:  # noqa: S110 - best-effort logging only, never the syscall's outcome
            pass

    @staticmethod
    def _error_argument(return_value: "int | None") -> dict:
        error = _syscall_error_name(return_value)
        return {} if error is None else {"error": error}

    def check_completion(self, _agent, call_id: "str | None", return_value: "int | None") -> None:
        # A denied (never admitted) syscall has no call_id -- the ptrace
        # exit-hook only fires for admitted syscalls anyway (see
        # _tracer_loop.py), but stay defensive here too.
        if not call_id:
            return
        with self._background_admissions_lock:
            admission = self._background_admissions.pop(call_id, None)
        if admission is not None:
            # The admission was logged in the background; so is its completion, after it.
            _SYSCALL_LOG_POOL.submit(self._complete_background_admission, admission, return_value)
            return
        for delay in (*_HOST_CALL_RETRY_DELAYS_S, None):
            try:
                self._host_services.complete_syscall_policy(
                    self._attempt_token, call_id, return_value, **self._error_argument(return_value)
                )
                return
            except Exception as exc:
                if not self._host_services.validate_token(self._attempt_token):
                    # The syscall was already admitted. Its late completion
                    # cannot report into a retired host attempt or fail the
                    # retained tracer.
                    return
                if not isinstance(exc, httpx.TransportError):
                    raise
                transport_error = exc
            if delay is not None:
                _retry_wait(delay)
        # The syscall already ran; an unreported completion only loses telemetry.
        print(
            f"[harness_daemon] WARNING: dropping completion of call {call_id}: {transport_error!r}",
            file=sys.stderr,
        )


class _LocalSandboxBackend:
    IMAGE_KIND = "container"

    def ingest_ptrace_pids(self, **_changes) -> None:
        return None


class _LocalSandbox:
    """The adapter sandbox surface when it already runs inside the sandbox."""

    def __init__(self, workspace: str = "/workspace") -> None:
        self._backend = _LocalSandboxBackend()
        self._workspace = workspace

    def exec(self, cmd: str, workdir: str = "/workspace", timeout: int = 600):
        completed = subprocess.run(
            cmd,
            shell=True,
            executable="/bin/bash",
            cwd=self._workspace if workdir == "/workspace" else workdir,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        output = (completed.stdout + completed.stderr).decode("utf-8", errors="replace")
        return output, completed.returncode

    def read_file(self, path: str) -> str:
        return Path(path).read_text(encoding="utf-8")

    def read_file_bytes(self, path: str) -> bytes:
        return Path(path).read_bytes()

    def write_file_bytes(self, path: str, data: bytes) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)


class _HarnessApiServer:
    def __init__(
        self,
        host_uds_path: str | NetworkPeer,
        port: int,
        harness_backend: HarnessAdapter,
        *,
        ports: "list[int] | None" = None,
    ) -> None:
        self._bridge = HostServicesClient(host_uds_path)
        self._port = port
        # Candidate ports for the harness-facing API, tried in order; a
        # single candidate keeps the old bind-or-fail behavior.
        self._ports = list(ports) if ports else [port]
        self._harness_backend = harness_backend
        self._server: "uvicorn.Server | None" = None
        self._thread: "threading.Thread | None" = None
        self._loop: "asyncio.AbstractEventLoop | None" = None
        self._sandbox_mcp_app = None
        # Set by the manager when the daemon serves exec commands.
        self.protected_sockets: "ProtectedUnixSockets | None" = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._port}"

    def change_config(self, agconfig: "agconfig_cls") -> None:
        self._harness_backend.change_config(agconfig)

    def start(self, timeout_s: float = 10.0) -> None:
        @asynccontextmanager
        async def lifespan(app):
            self._loop = asyncio.get_running_loop()
            try:
                yield
            finally:
                self._loop = None

        app = FastAPI(lifespan=lifespan)
        app.add_middleware(
            McpRequestObserver,
            recorder=lambda token, payload: self._bridge.record_mcp_request(token, payload),
        )
        self._harness_backend.register(app, self._bridge)
        app.include_router(interaction_router.build_router(self._bridge))
        app.include_router(mcp_proxy.build_router(self._bridge))
        app.mount("/sandbox", self._sandbox_mcp_endpoint)
        sock = self._bind_harness_api_socket()
        server = uvicorn.Server(build_uvicorn_config(app, log_level="warning"))
        self._server = server
        # Bound here, not inside uvicorn, so a taken candidate port is
        # skipped instead of exiting the daemon on the bind failure.
        self._thread = threading.Thread(
            target=server.run,
            kwargs={"sockets": [sock]},
            daemon=True,
            name="harness-facing-api",
        )
        self._thread.start()
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline and not server.started:
            time.sleep(0.01)
        if not server.started:
            sock.close()
            self.stop()
            raise RuntimeError("harness-facing API did not start within timeout")
        self._port = sock.getsockname()[1]

    def _bind_harness_api_socket(self) -> socket.socket:
        """Bind the first free candidate port and return the socket.
        SO_REUSEADDR re-binds over TIME_WAIT, never over a live listener."""
        errors: "list[str]" = []
        for port in self._ports:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", port))
            except OSError as exc:
                errors.append(f"port {port}: {exc}")
                sock.close()
            else:
                return sock
        raise RuntimeError("no harness-facing API port could be bound: " + "; ".join(errors))

    async def _sandbox_mcp_endpoint(self, scope, receive, send) -> None:
        token = extract_bearer_token(Request(scope))
        app = self._sandbox_mcp_app
        if app is None or not token or not self._bridge.validate_token(token):
            response = JSONResponse({"error": "inactive sandbox MCP attempt"}, status_code=401)
            await response(scope, receive, send)
            return
        await app(scope, receive, send)

    async def run_sandbox_attempt(self, request, handler) -> HarnessAttemptResult:
        # Enter and exit MCP's task-group lifespan in the same API-loop task.
        # Closing it drains admitted tool calls before another attempt can start.
        accepted_token = request.attempt_token
        async with AsyncExitStack() as stack:
            try:
                app = sandbox_mcp.build_app(
                    request.sandbox_mcp_tools_b64,
                    lambda: (
                        self._sandbox_mcp_app is app and self._bridge.validate_token(accepted_token)
                    ),
                    request.tool_timeout_s,
                )
                await stack.enter_async_context(app.router.lifespan_context(app))
            except Exception as exc:
                message = (
                    str(exc)
                    if isinstance(exc, sandbox_mcp.SandboxMcpSetupError)
                    else (f"sandbox MCP setup failed starting server ({type(exc).__name__})")
                )
                return HarnessAttemptResult(ok=False, error_message=message)
            self._sandbox_mcp_app = app
            try:
                return await asyncio.to_thread(handler, request)
            finally:
                self._sandbox_mcp_app = None

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=10.0)
        self._bridge.close()
        self._server = None
        self._thread = None

    def register_attempt_token(self, token: str, *, local_token: "str | None" = None) -> None:
        self._bridge.register_attempt_token(token, local_token=local_token)

    def clear_attempt_token(self, token: str) -> bool:
        return self._bridge.clear_attempt_token(token)

    def resolve_model(self, token: str) -> str:
        return self._bridge.resolve_model(token)

    def context_limit(self, token: str) -> "int | None":
        return self._bridge.context_limit(token)

    def record_harness_cli_log(self, token: str, payload: dict) -> None:
        self._bridge.record_harness_cli_log(token, payload)

    def syscall_policy(
        self,
        token: str,
        *,
        default_to_deny: bool = False,
        hooked_syscalls: "frozenset[str] | None" = None,
    ) -> _HostSyscallPolicy:
        return _HostSyscallPolicy(
            self._bridge,
            token,
            default_to_deny=default_to_deny,
            hooked_syscalls=hooked_syscalls,
            protected_sockets=self.protected_sockets,
        )


def _render_attempt_prompt(request: HarnessAttemptRequest) -> str:
    user_content = request.prompt.user_content
    if not isinstance(user_content, str):
        user_content = json.dumps(user_content)
    parts = (
        [user_content]
        if request.resume_session_id
        else [request.prompt.system_instruction, user_content]
    )
    if request.prompt.output_instruction:
        parts.append(request.prompt.output_instruction)
    return "\n\n".join(part for part in parts if part)


def _run_adapter_attempt(
    request: HarnessAttemptRequest,
    agconfig: agconfig_cls,
    harness_base_url: str,
    model: str,
    engine_name: str,
    syscall_policy,
    register_control_handle: "Callable[[object], None]",
    register_redirect: "Callable[[Callable[[str], bool]], None]",
    on_job_stop: "Callable[[int], None] | None" = None,
    *,
    record_harness_cli_log: "Callable[[str, dict], None] | None" = None,
    launch_process: Callable | None = None,
) -> HarnessAttemptResult:
    attempt_token = request.attempt_token
    if not isinstance(attempt_token, str) or not attempt_token:
        return HarnessAttemptResult(ok=False, error_message="missing harness attempt token")
    try:
        adapter = HarnessAdapter.for_config(request.harness, agconfig)
        if type(adapter).run_daemon_attempt is HarnessAdapter.run_daemon_attempt:
            return HarnessAttemptResult(
                ok=False,
                error_message=(
                    f"harness adapter {request.harness!r} has not adopted the single-attempt "
                    "daemon seam yet"
                ),
            )

        # The daemon is already inside the sandbox. Native uses a local
        # filesystem facade; external CLIs launch directly in this process's
        # namespace. No host-side agent or skill object crosses this boundary.
        runtime = AdapterRuntime(
            agconfig=agconfig,
            model=model,
            engine_name=engine_name,
            harness_base_url=harness_base_url,
            token=attempt_token,
            syscall_policy=syscall_policy,
            process_launcher=launch_process or process_launcher(agconfig),
            sandbox=(
                _LocalSandbox(agconfig.sandbox.host_workspace or "/workspace")
                if request.harness == "native"
                else None
            ),
            has_sandbox_mcp_tools=request.sandbox_mcp_tools_b64 is not None,
            mcp_tool_listing_answered=lambda server_path: tool_listings.answered(
                attempt_token, server_path
            ),
            register_control_handle=register_control_handle,
            register_redirect=register_redirect,
            **(
                {"record_cli_log": lambda payload: record_harness_cli_log(attempt_token, payload)}
                if record_harness_cli_log is not None
                else {}
            ),
            **({"on_job_stop": on_job_stop} if on_job_stop is not None else {}),
        )
        result: AttemptResult = adapter.run_daemon_attempt(
            runtime,
            prompt=_render_attempt_prompt(request),
            resume_session_id=request.resume_session_id,
            prior_session_blob=(
                base64.b64decode(request.prior_session_blob_b64)
                if request.prior_session_blob_b64 is not None
                else None
            ),
            max_turns=request.max_turns,
        )
    except Exception as exc:
        return HarnessAttemptResult(ok=False, error_message=f"{type(exc).__name__}: {exc}")
    return HarnessAttemptResult(
        ok=result.ok,
        final_text=result.final_text,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        session_id=result.session_id,
        session_blob_b64=(
            base64.b64encode(result.session_blob).decode("ascii")
            if result.session_blob is not None
            else None
        ),
        error_message=result.error_message,
        exit_code=result.exit_code,
        leftover_processes_killed=result.leftover_processes_killed,
        launch_files_removed=result.launch_files_removed,
    )


class HarnessManager:
    def __init__(
        self,
        sandbox_uds_path: str,
        host_uds_path: str | NetworkPeer,
        engine_name: str,
        harness: str,
        *,
        agconfig: "agconfig_cls | None" = None,
        attempt_handler: "Callable[[HarnessAttemptRequest], HarnessAttemptResult] | None" = None,
        harness_api_port: "int | None" = None,
        harness_api_ports: "list[int] | None" = None,
        exec_token: "str | None" = None,
        control_port: int | None = None,
        transport_token: str = "",
    ) -> None:
        self._agconfig = agconfig if agconfig is not None else agconfig_cls()
        self._unsupervised = resolve_supervision_mode(self._agconfig) == "posix"
        self._protect_daemon = control_port is not None
        self._host_uds_path = host_uds_path
        self._engine_name = engine_name
        self._harness = harness
        self._bootstrapped = False
        harness_backend = HarnessAdapter.for_config(harness, self._agconfig)
        # A port the caller passes explicitly (0 = system-chosen) always wins;
        # else the candidate list, else the fixed default port.
        self._agconfig.sandbox.validate_harness_api_ports()
        if harness_api_port is not None:
            ports = [harness_api_port]
        elif harness_api_ports:
            ports = list(harness_api_ports)
        elif self._agconfig.sandbox.harness_api_ports:
            ports = list(self._agconfig.sandbox.harness_api_ports)
        else:
            ports = [_HARNESS_API_PORT]
        self._harness_api = _HarnessApiServer(
            host_uds_path,
            ports[0],
            harness_backend,
            ports=ports,
        )
        self._exec_service: "ExecService | None" = None
        if exec_token:
            self._exec_service = ExecService(
                exec_token,
                lambda record: _report_sandbox_exec(host_uds_path, exec_token, record),
                maximum_output_bytes=self._agconfig.sandbox.exec_report_output_max_bytes,
            )
            self._harness_api.protected_sockets = ProtectedUnixSockets([sandbox_uds_path])
        self._attempt_handler = (
            attempt_handler if attempt_handler is not None else self._run_adapter_request
        )
        self._attempt_lock = threading.Lock()
        self._current_attempt_token: "str | None" = None
        # Separate from _attempt_lock, which is held for an attempt's ENTIRE
        # duration (see _dispatch_attempt()) -- a /control/* request must be
        # served concurrently with an in-flight attempt, not block behind it.
        self._control_lock = threading.Lock()
        # Signalled whenever the redirect handler or the current request changes.
        self._redirect_changed = threading.Condition(self._control_lock)
        # Only PTY adapters register a redirect handler; for the rest a
        # redirect falls back to the queue at once.
        self._accepts_redirects = getattr(harness_backend, "_PTY_DRIVER", None) is not None
        self._redirect_registration_pending = False
        self._current_control_handle: object = None
        self._launching = False
        self._current_request_cancelled = False
        self._current_cancel_force = True
        self._current_request_id: "str | None" = None
        self._redirect_handler: "Callable[[str], bool] | None" = None
        # Sticky: persists across attempts for this daemon's whole life, so
        # a pause requested between attempts (or before the first one ever
        # ran) still applies the instant the next harness process exists --
        # see _register_control_handle().
        self._agent_paused = False
        # Set whenever the main thread has work: shutdown, or a keyboard job
        # stop of the CLI in CLI mode, whose terminal handoff must run there.
        self.main_thread_wake = threading.Event()
        self._job_stop_pending = False
        self._interaction_server = HarnessInteractionServer(
            sandbox_uds_path,
            self._dispatch_attempt,
            control_handler=self.control,
            observation_handler=self._control_observation,
            redirect_handler=self.redirect,
            exec_service=self._exec_service,
            capabilities=lambda: supervision_capabilities(self._agconfig),
            tcp_port=control_port,
            transport_token=transport_token,
        )

    def change_config(self, agconfig: "agconfig_cls") -> None:
        capabilities = supervision_capabilities(agconfig)
        validate_supervision(agconfig, capabilities)
        self._agconfig = agconfig
        self._unsupervised = capabilities["backend"] == "posix"
        self._harness_api.change_config(self._agconfig)

    def _launch_process(self, argv, env, **options):
        with self._redirect_changed:
            self._redirect_changed.wait_for(
                lambda: not self._agent_paused or self._current_request_cancelled
            )
            if self._current_request_cancelled:
                raise RuntimeError("The harness launch was cancelled")
            self._launching = True
        try:
            new_launcher = (
                process_launcher(self._agconfig, protect_daemon=True)
                if self._protect_daemon
                else process_launcher(self._agconfig)
            )
            handle = new_launcher(argv, env, **options)
            try:
                self._register_control_handle(handle)
            except BaseException:
                handle.close()
                raise
            return handle
        finally:
            with self._redirect_changed:
                self._launching = False
                self._redirect_changed.notify_all()

    def _register_control_handle(self, handle: object) -> None:
        """Publish the handle and apply control requests that raced startup."""
        with self._control_lock:
            if self._current_control_handle is handle:
                return
            self._current_control_handle = handle
            if self._current_request_cancelled:
                (handle.kill if self._current_cancel_force else handle.terminate)()
            elif self._agent_paused:
                handle.pause()
            self._notify_redirect_changed()

    def _request_job_stop(self, _signal: int) -> None:
        """Called from the tracer when the CLI's process group is stopped in CLI mode."""
        with self._control_lock:
            self._job_stop_pending = True
        self.main_thread_wake.set()

    def handle_job_stop(self) -> None:
        """Run on the main thread: forward a keyboard stop to the shell."""
        with self._control_lock:
            pending, self._job_stop_pending = self._job_stop_pending, False
            handle = self._current_control_handle
        if pending and handle is not None:
            handle.suspend_terminal()

    def _clear_control_handle(self) -> None:
        with self._control_lock:
            self._current_control_handle = None
            self._current_request_id = None
            self._redirect_handler = None
            self._redirect_registration_pending = False
            self._notify_redirect_changed()

    def _notify_redirect_changed(self) -> None:
        """Caller holds _control_lock."""
        changed = getattr(self, "_redirect_changed", None)
        if changed is not None:
            changed.notify_all()

    def _register_redirect(self, handler: "Callable[[str], bool]") -> None:
        with self._control_lock:
            self._redirect_handler = handler
            self._redirect_registration_pending = False
            self._notify_redirect_changed()

    def redirect(self, request_id: str, message: str) -> bool:
        # Hold the existing control lock through delivery and terminal cleanup.
        # _attempt_lock keeps the next attempt from starting before that cleanup.
        # The adapter also fences its native completion against prompt acceptance.
        with self._control_lock:
            changed = getattr(self, "_redirect_changed", None)
            if changed is not None and request_id == self._current_request_id:
                # The attempt is running but its CLI has not acknowledged the
                # prompt yet. Waiting releases the lock, so control stays live.
                changed.wait_for(
                    lambda: (
                        request_id != self._current_request_id
                        or not getattr(self, "_redirect_registration_pending", False)
                    ),
                    timeout=_REDIRECT_REGISTRATION_TIMEOUT_S,
                )
            if request_id != self._current_request_id or self._redirect_handler is None:
                return False
            try:
                return self._redirect_handler(message)
            except Exception as exc:
                print(f"[harness_daemon] WARNING: redirect delivery failed: {exc}")
                return False

    def _control_observation(self, identifier: str) -> dict:
        with self._control_lock:
            registry = getattr(self, "_control_observations", None)
            return registry.get(identifier) if registry else {"id": identifier, "state": "unknown"}

    def control(
        self,
        action: str,
        *,
        request_id: str | None = None,
        force: bool = True,
        wait_timeout_s: "float | None" = None,
        cpus: "list[int] | None" = None,
        limit_bytes: "int | None" = None,
    ) -> "dict | None":
        """Backs HarnessInteractionServer's /control/{action} route.
        No-op (not an error) when nothing is currently registered -- see
        agent.py's cancel()/pause()/resume() for why that's safe.

        ``cpu_affinity`` caps the traced process trees to *cpus* (None lifts the cap);
        it also applies to trees launched later.

        ``memory_cap`` caps each traced task's address space to *limit_bytes* (None
        lifts the cap); tasks already running get it at their next exec.

        ``pause`` with a ``wait_timeout_s`` is synchronous: it returns only
        once the harness is actually stopped, as ``{"parked": bool}``."""
        unsupervised = getattr(self, "_unsupervised", False)
        if action == "cpu_affinity":
            if unsupervised:
                raise NotImplementedError(
                    "CPU pinning is unavailable when ptrace supervision is disabled"
                )
            cap = cpu_affinity_cap
            if cap is None:
                from .ptrace.cpu_affinity import cpu_affinity_cap as cap

            cap.set_allowed(cpus)
            return None
        if action == "memory_cap":
            if unsupervised:
                raise NotImplementedError(
                    "memory capping is unavailable when ptrace supervision is disabled"
                )
            cap = memory_cap
            if cap is None:
                from .ptrace.memory_cap import memory_cap as cap

            cap.set_limit(limit_bytes)
            return None
        with self._control_lock:
            if action == "cancel" and (
                request_id is None or request_id != self._current_request_id
            ):
                return None
            if action == "cancel":
                self._current_cancel_force = force or (
                    self._current_request_cancelled and self._current_cancel_force
                )
                self._current_request_cancelled = True
                self._agent_paused = False
            handle = self._current_control_handle
            if action == "pause":
                if handle is not None:
                    handle.pause()
                self._agent_paused = True
            elif action == "resume":
                if handle is not None:
                    handle.resume()
                self._agent_paused = False
                self._notify_redirect_changed()
            elif action == "cancel":
                self._notify_redirect_changed()
                if handle is not None:
                    (handle.kill if self._current_cancel_force else handle.terminate)()
            else:
                raise ValueError(f"unknown harness control action {action!r}")
            if not hasattr(self, "_control_observations"):
                self._control_observations = ControlObservations()
            observation = self._control_observations.add(
                action,
                handle,
                self._current_request_id,
                getattr(self, "_current_attempt_token", None),
            )
        if action == "pause" and wait_timeout_s is not None:
            # Outside the control lock: cancel and resume must stay deliverable
            # while this waits.
            return {**self._await_pause(handle, wait_timeout_s), "observation": observation}
        return observation

    def _await_pause(self, handle: object, timeout_s: float) -> dict:
        deadline = time.monotonic() + timeout_s
        if handle is None:
            with self._redirect_changed:
                self._redirect_changed.wait_for(
                    lambda: (
                        not self._launching
                        or self._current_control_handle is not None
                        or not self._agent_paused
                    ),
                    max(0, deadline - time.monotonic()),
                )
                if not self._agent_paused:
                    return {"parked": False}
                handle = self._current_control_handle
                if handle is None:
                    return {"parked": not self._launching}
        waiter = getattr(handle, "wait_paused", None)
        return {
            "parked": bool(waiter(max(0, deadline - time.monotonic())))
            if callable(waiter)
            else False
        }

    def _dispatch_attempt(self, request: HarnessAttemptRequest) -> HarnessAttemptResult:
        token = request.attempt_token
        if not isinstance(token, str) or not token:
            return HarnessAttemptResult(ok=False, error_message="missing harness attempt token")
        with self._attempt_lock:
            try:
                self._validate_attempt(request)
                self._harness_api.register_attempt_token(token)
            except Exception as exc:
                return HarnessAttemptResult(
                    ok=False,
                    error_message=f"{type(exc).__name__}: {exc}",
                )
            self._current_attempt_token = token
            with self._control_lock:
                self._current_request_id = request.request_id
                self._current_request_cancelled = False
                self._current_cancel_force = True
                self._redirect_handler = None
                self._redirect_registration_pending = getattr(self, "_accepts_redirects", False)
                self._notify_redirect_changed()
            _ping_daemon_lifecycle(
                getattr(self, "_host_uds_path", ""),
                "harness_daemon_dispatching_attempt",
                getattr(self, "_engine_name", ""),
                request_id=request.request_id,
            )
            try:
                if request.sandbox_mcp_tools_b64 is not None:
                    result = asyncio.run_coroutine_threadsafe(
                        self._harness_api.run_sandbox_attempt(request, self._attempt_handler),
                        self._harness_api._loop,
                    ).result()
                else:
                    result = self._attempt_handler(request)
            finally:
                self._clear_control_handle()
                self._current_attempt_token = None
                self._harness_api.clear_attempt_token(token)
            # Fires only once an actual result exists -- an attempt_handler
            # exception propagates straight through the finally above
            # instead of reaching here, so this never claims "completed" for
            # a request that actually failed to even return.
            _ping_daemon_lifecycle(
                getattr(self, "_host_uds_path", ""),
                "harness_daemon_attempt_completed",
                getattr(self, "_engine_name", ""),
                request_id=request.request_id,
                ok=result.ok,
                error=result.error_message or None,
            )
            return result

    def _validate_attempt(self, request: HarnessAttemptRequest) -> None:
        capabilities = supervision_capabilities(self._agconfig)
        validate_supervision(self._agconfig, capabilities)
        require_syscall_policy(
            capabilities,
            names=request.syscall_hooked_names or (),
            default_to_deny=request.syscall_default_to_deny,
            exec_environment=request.require_exec_environment,
        )

    def _run_adapter_request(self, request: HarnessAttemptRequest) -> HarnessAttemptResult:
        token = self._current_attempt_token
        if token is None or request.attempt_token != token:
            return HarnessAttemptResult(ok=False, error_message="no active harness attempt token")
        try:
            self._validate_attempt(request)
            if not self._bootstrapped:
                # Runs once, on the first real attempt, so a failure here is
                # reported the exact same way any other attempt failure is:
                # caught below and returned as this request's
                # HarnessAttemptResult.
                prepare_harness_executable_local(self._harness, self._agconfig)
                self._bootstrapped = True
            arguments = (
                request,
                self._agconfig,
                self._harness_api.base_url,
                self._harness_api.resolve_model(token),
                self._engine_name,
                self._harness_api.syscall_policy(
                    token,
                    default_to_deny=request.syscall_default_to_deny,
                    hooked_syscalls=frozenset(request.syscall_hooked_names or ()),
                ),
                self._register_control_handle,
                self._register_redirect,
            )
            if self._agconfig.agent.cli_mode:
                return _run_adapter_attempt(
                    *arguments,
                    on_job_stop=self._request_job_stop,
                    launch_process=self._launch_process,
                )
            return _run_adapter_attempt(
                *arguments,
                record_harness_cli_log=self._harness_api.record_harness_cli_log,
                launch_process=self._launch_process,
            )
        except Exception as exc:
            return HarnessAttemptResult(ok=False, error_message=f"{type(exc).__name__}: {exc}")

    def start(self) -> str:
        resolve_supervision_mode(self._agconfig, check_available=True)
        validate_supervision(self._agconfig, supervision_capabilities(self._agconfig))
        _ping_daemon_lifecycle(
            getattr(self, "_host_uds_path", ""),
            "harness_daemon_starting",
            getattr(self, "_engine_name", ""),
        )
        self._harness_api.start()
        try:
            return self._interaction_server.start()
        except BaseException:
            self._harness_api.stop()
            raise

    def stop(self) -> None:
        with self._redirect_changed:
            self._current_request_cancelled = True
            self._current_cancel_force = True
            self._agent_paused = False
            self._redirect_changed.notify_all()
            if self._current_control_handle is not None:
                try:
                    self._current_control_handle.kill()
                except OSError as exc:
                    print(f"[harness_daemon] Could not stop active process: {exc}")
        self._interaction_server.stop()
        self._harness_api.stop()
        if self._exec_service is not None:
            self._exec_service.stop()


def _parse_args(argv: "list[str] | None" = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Agency sandbox Harness Manager")
    parser.add_argument("--sandbox-uds", required=True)
    parser.add_argument("--host-uds", required=True)
    parser.add_argument("--engine-name", required=True)
    parser.add_argument("--harness", required=True)
    parser.add_argument("--config-json", default="{}")
    parser.add_argument("--harness-api-port", type=int, default=None)
    parser.add_argument("--exec-token-file", default=None)
    parser.add_argument("--transport-file", default=None)
    parser.add_argument("--control-port", type=int, default=None)
    parser.add_argument("--execution-target", default=None)
    return parser.parse_args(argv)


def _ping_daemon_lifecycle(
    host_uds_path: str | NetworkPeer,
    event_type: str,
    engine_name: str,
    *,
    reason: "str | None" = None,
    **extra,
) -> None:
    """Best-effort /record_event ping marking one state change in this
    daemon PROCESS's own lifecycle (env setup, harness startup/readiness,
    each attempt's dispatch/completion, the teardown signal arriving, the
    final exit) -- distinct from the harness:* spans in pty/execution.py,
    which describe one attempt's CLI subprocess lifecycle, not this
    long-lived daemon's. Previously there was no signal anywhere for any of
    this, so a daemon that died mid-attempt (observed live: three
    claude_code daemons vanished with no crash trace) left nothing to
    explain it after the fact -- not even which of these states it was in.
    A ping failing must never affect the daemon's own lifecycle -- same
    philosophy as the pre-exec bootstrap pings this mirrors (see
    harness_daemon_launcher.py's _package_bootstrap_command).

    `event_type` is conventionally ``"harness_daemon_<state>"``; the
    ``<state>`` part becomes the printed label (underscores -> spaces).
    `reason` is folded into both the payload and the printed line; any other
    keyword becomes an extra payload field only (e.g. ``ok=``, ``error=``).
    """
    label = event_type.removeprefix("harness_daemon_").replace("_", " ")
    term_message = f"[{engine_name}] DAEMON {label}" + (f": {reason}" if reason else "")
    payload = {"engine": engine_name, "pid": os.getpid(), **extra}
    if reason is not None:
        payload["reason"] = reason
    try:
        with rpc_client(host_uds_path, local_url="http://agency-host", timeout=3) as client:
            response = client.post(
                "/interaction/daemon_ping",
                json={
                    "type": event_type,
                    "payload": payload,
                    "term_message": term_message,
                    "print_to_terminal": True,
                },
            )
            if response.status_code != 200:
                print(f"daemon ping rejected: HTTP {response.status_code}", file=sys.stderr)
    except Exception as exc:  # never the daemon's own outcome
        print(f"daemon ping failed: {exc}", file=sys.stderr)


def _report_sandbox_exec(host_uds_path: str | NetworkPeer, token: str, record: dict) -> None:
    """Send the record of one command to the host, which writes it to the data log. The route
    takes no attempt token (commands run between attempts); the exec token authenticates it."""
    with rpc_client(host_uds_path, local_url="http://agency-host", timeout=10) as client:
        response = client.post(
            "/interaction/record_sandbox_exec", json=record, headers={EXEC_TOKEN_HEADER: token}
        )
        response.raise_for_status()


def _read_exec_token(path: "str | None") -> "str | None":
    """The exec token the host left in *path*; None, with a warning, when it cannot be read."""
    if not path:
        return None
    try:
        token = Path(path).read_text(encoding="utf-8").strip()
    except OSError as error:
        print(f"[harness_daemon] WARNING: exec over the daemon is off, token unreadable: {error}")
        return None
    return token or None


def _redirect_python_output_to_log() -> None:
    """Move this process's own prints off the terminal it shares with the
    CLI of a CLI mode session. File descriptors 1 and 2 stay as inherited for that CLI."""
    log_path = os.environ.get("AGENCY_DAEMON_LOG")
    if log_path:
        log = open(log_path, "a", buffering=1, encoding="utf-8")  # noqa: SIM115
        sys.stdout = log
        sys.stderr = log


def main(argv: "list[str] | None" = None) -> None:
    _redirect_python_output_to_log()
    args = _parse_args(argv)
    host_peer = args.host_uds
    transport_token = ""
    if args.transport_file:
        from .ptrace._ctypes_defs import protect_daemon_memory

        protect_daemon_memory()
        credentials = json.loads(Path(args.transport_file).read_text(encoding="utf-8"))
        host_peer = NetworkPeer(args.host_uds, credentials["host"])
        transport_token = credentials["daemon"]
    if args.execution_target:
        from .pins import host_target

        actual = "-".join(host_target() or ("unknown",))
        if actual != args.execution_target:
            raise RuntimeError(f"Harness target {actual} differs from {args.execution_target}")
    _ping_daemon_lifecycle(host_peer, "harness_daemon_setting_up_env", args.engine_name)
    payload = json.loads(args.config_json)
    manager = HarnessManager(
        args.sandbox_uds,
        host_peer,
        args.engine_name,
        args.harness,
        agconfig=agconfig_cls(
            llmconfig(provider=payload.get("llm_provider")),
            agentconfig(**payload.get("agent", {})),
            harnessadapterconfig(**payload.get("harness_adapter", {})),
            ptraceconfig(**payload.get("ptrace", {})),
            sandboxconfig(**payload.get("sandbox", {})),
        ),
        harness_api_port=args.harness_api_port,
        exec_token=_read_exec_token(args.exec_token_file),
        control_port=args.control_port,
        transport_token=transport_token,
    )
    stopped = threading.Event()
    received_signal: "list[int]" = []

    def _stop(signum, _frame) -> None:
        received_signal.append(signum)
        _ping_daemon_lifecycle(
            host_peer,
            "harness_daemon_signal_received",
            args.engine_name,
            reason=f"signal {signum}",
        )
        stopped.set()
        manager.main_thread_wake.set()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    manager.start()
    _ping_daemon_lifecycle(host_peer, "harness_daemon_started", args.engine_name)
    try:
        while not stopped.is_set():
            manager.main_thread_wake.wait()
            manager.main_thread_wake.clear()
            manager.handle_job_stop()
    finally:
        exc = sys.exc_info()[1]
        reason = (
            f"{type(exc).__name__}: {exc}"
            if exc is not None
            else (f"signal {received_signal[0]}" if received_signal else "stopped")
        )
        _ping_daemon_lifecycle(host_peer, "harness_daemon_exiting", args.engine_name, reason=reason)
        manager.stop()


if __name__ == "__main__":
    main()


__all__ = ["HarnessManager", "main"]

"""Client for the host services exposed to this sandbox over ``host.sock``.

Everything the container-side process cannot decide on its own (real LLM
dispatch, policy decisions, logging, pause/inbox state) goes through
`HostServicesClient`, never a second, separately-credentialed path. Used by the
harness-facing LLM, interaction, and MCP routes."""

from __future__ import annotations

import hmac
import json
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from typing import TYPE_CHECKING, AsyncIterator, Mapping

import httpx

from ...llm.message_store import extract_native_auth_headers, forwardable_headers
from ...native_harness.guarded_call import guarded_call, may_be_repeated
from ..protocol import ATTEMPT_TOKEN_HEADER

if TYPE_CHECKING:
    from .._syscall_event import agsyscallevent


# Pooled host connections are dropped well before uvicorn's 5 s keep-alive
# closes them, and before the last retry's 0.8 s backoff (daemon.py) ends.
_HOST_CONNECTION_KEEPALIVE_EXPIRY_S = 0.5


def _host_http_client(uds_path: str, timeout_s: "float | None") -> httpx.Client:
    return httpx.Client(
        transport=httpx.HTTPTransport(
            uds=uds_path,
            limits=httpx.Limits(
                max_connections=100,
                max_keepalive_connections=20,
                keepalive_expiry=_HOST_CONNECTION_KEEPALIVE_EXPIRY_S,
            ),
        ),
        base_url="http://agmanager-host",
        timeout=timeout_s,
    )


class HostDispatchError(RuntimeError):
    """Preserve retryability across the host/daemon protocol boundary."""

    def __init__(self, item):
        super().__init__(item["message"])
        self.status_code = item.get("status_code", 500)
        self.transient = item.get("transient", False)
        self.provider_error = item.get("provider_error")
        self.provider_headers = item.get("provider_headers")


class HostServicesClient:
    """Thin client wrapping this agent's one bridged connection to its
    `agmanager_host` instance -- the single UDS path any harness (or a
    harness's own profiler) uses to reach the host."""

    def __init__(self, uds_path: str, timeout_s: float = 0) -> None:
        self._uds_path = uds_path
        # 0 = wait indefinitely: the host sends nothing until a response is final.
        self._timeout_s = None if timeout_s == 0 else timeout_s
        self.client = _host_http_client(uds_path, self._timeout_s)
        self._attempt_token_lock = threading.Lock()
        self._active_attempt_token: "str | None" = None
        self._upstream_attempt_token: "str | None" = None

    def register_attempt_token(self, token: str, *, local_token: "str | None" = None) -> None:
        """Map one process-local credential to the current host attempt."""
        if not isinstance(token, str) or not token:
            raise ValueError("attempt token must be a non-empty string")
        accepted = local_token if local_token is not None else token
        if not isinstance(accepted, str) or not accepted:
            raise ValueError("local attempt token must be a non-empty string")
        with self._attempt_token_lock:
            if self._active_attempt_token is not None:
                raise RuntimeError("another harness attempt token is already active")
            self._active_attempt_token = accepted
            self._upstream_attempt_token = token

    def clear_attempt_token(self, token: str) -> bool:
        """Revoke only the matching credential, making stale cleanup harmless."""
        if not isinstance(token, str) or not token:
            return False
        with self._attempt_token_lock:
            upstream = self._upstream_attempt_token
            if upstream is None or not self._attempt_tokens_match(upstream, token):
                return False
            self._active_attempt_token = None
            self._upstream_attempt_token = None
            return True

    def validate_token(self, token: str) -> bool:
        if not isinstance(token, str) or not token:
            return False
        with self._attempt_token_lock:
            active = self._active_attempt_token
            return active is not None and self._attempt_tokens_match(active, token)

    @staticmethod
    def _attempt_tokens_match(active: str, candidate: str) -> bool:
        try:
            return hmac.compare_digest(active.encode(), candidate.encode())
        except UnicodeEncodeError:
            return False

    def _attempt_headers(self, token: str) -> dict[str, str]:
        if not self.validate_token(token):
            raise RuntimeError("unknown or missing bearer token")
        with self._attempt_token_lock:
            upstream = self._upstream_attempt_token
        if upstream is None:
            raise RuntimeError("no active upstream attempt token")
        return {ATTEMPT_TOKEN_HEADER: upstream}

    def _dispatch_headers(
        self,
        token: str,
        native_auth_headers: "Mapping[str, str] | None" = None,
    ) -> dict[str, str]:
        # Keep the CLI local token, host attempt token, and provider credentials
        # separate: validate the local token first, forward only provider auth
        # headers over UDS outside JSON, and always own ATTEMPT_TOKEN_HEADER.
        headers = dict(extract_native_auth_headers(native_auth_headers))
        headers.update(self._attempt_headers(token))
        return headers

    def _get_repeatable(self, token: str, path: str) -> httpx.Response:
        """A read-only host call, sent again after a dropped connection, timeout or 5xx answer."""

        def attempt(_number: int) -> httpx.Response:
            response = self.client.get(path, headers=self._attempt_headers(token))
            response.raise_for_status()
            return response

        return guarded_call(attempt, retry_if=may_be_repeated)

    def resolve_model(self, token: str, *, mount: str = "llm") -> str:
        return self._get_repeatable(token, f"/{mount}/resolve_model").json()["model"]

    def context_limit(self, token: str, *, mount: str = "llm") -> "int | None":
        """This agent's model's context window, for a caller that runs its
        own ReAct loop and needs to know when to compact (native_harness's
        `compaction.py`)."""
        try:
            resp = self._get_repeatable(token, f"/{mount}/context_limit")
            if resp.status_code != 200:
                return None
            return resp.json().get("context_limit")
        except Exception:
            return None

    def log_warning(self, token: str, message: str) -> None:
        # DATACOLLECTOR: append -- the one existing production call already wired through
        # record_event(type="warning"); model other emission points after this shape.
        self.client.post(
            "/interaction/record_event",
            json={"type": "warning", "payload": {"message": message}},
            headers=self._attempt_headers(token),
        )

    def record_file_access(self, token: str, payload: dict) -> None:
        response = self.client.post(
            "/interaction/record_event",
            json={"type": "checkpoint_file_access", "payload": payload},
            headers=self._attempt_headers(token),
            timeout=2,
        )
        response.raise_for_status()

    def record_mcp_request(self, token: str, payload: dict) -> None:
        """Record one request a harness CLI made to an MCP server, and its answer."""
        response = self.client.post(
            "/interaction/record_event",
            json={"type": "mcp_request", "payload": payload},
            headers=self._attempt_headers(token),
            timeout=2,
        )
        response.raise_for_status()

    def record_harness_cli_log(self, token: str, payload: dict) -> None:
        """Record a part of the log a harness CLI wrote itself."""
        response = self.client.post(
            "/interaction/record_event",
            json={"type": "harness_cli_log", "payload": payload},
            headers=self._attempt_headers(token),
            timeout=10,
        )
        response.raise_for_status()

    def record_connection_outcome(self, token: str, payload: dict) -> None:
        """Record how a connect that returned before its result was known turned out."""
        response = self.client.post(
            "/interaction/record_event",
            json={"type": "connection_outcome", "payload": payload},
            headers=self._attempt_headers(token),
            timeout=2,
        )
        response.raise_for_status()

    def record_time_control_degraded(self, token: str, payload: dict) -> None:
        """Record a task that time control could not serve, or a process it killed."""
        response = self.client.post(
            "/interaction/record_event",
            json={"type": "time_control_degraded", "payload": payload},
            headers=self._attempt_headers(token),
            timeout=2,
        )
        response.raise_for_status()

    def record_hook_admission_failure(self, payload: dict) -> None:
        """Record why a policy hook's admission request did not get a normal answer.

        Uses the active attempt's host credential, because the failure may be that the
        hook's own credential was not accepted."""
        with self._attempt_token_lock:
            upstream = self._upstream_attempt_token
        if upstream is None:
            raise RuntimeError("no active upstream attempt token")
        response = self.client.post(
            "/interaction/record_event",
            json={"type": "hook_admission_failure", "payload": payload},
            headers={ATTEMPT_TOKEN_HEADER: upstream},
            timeout=2,
        )
        response.raise_for_status()

    def check_tool_policy(
        self,
        token: str,
        tool_name: str,
        tool_input: dict,
        annotation: dict | None = None,
        model_tool_call_id: str | None = None,
    ) -> dict:
        # Admission is policy-only: GPU waits happen at exec (see wait_for_gpus), not here.
        # No client timeout, as for engine.py's run_harness_attempt.
        resp = self.client.post(
            "/interaction/check_tool",
            json={
                "tool_name": tool_name,
                "tool_input": tool_input,
                **({"annotation": annotation} if annotation is not None else {}),
                **({"model_tool_call_id": model_tool_call_id} if model_tool_call_id else {}),
            },
            headers=self._attempt_headers(token),
            timeout=None,
        )
        resp.raise_for_status()
        result = resp.json()
        return {
            "decision": "allow" if result.get("allowed") else "deny",
            "reason": result.get("reason"),
            "call_id": result.get("call_id"),
        }

    def complete_tool_policy(
        self,
        token: str,
        call_id: str,
        result: object = None,
        error: "str | None" = None,
        duration_ns: int | None = None,
        started_wall_ns: int | None = None,
    ) -> None:
        response = self.client.post(
            "/interaction/complete_tool",
            json={
                "call_id": call_id,
                "result": result,
                "error": error,
                **({"duration_ns": duration_ns} if duration_ns is not None else {}),
                **({"started_wall_ns": started_wall_ns} if started_wall_ns is not None else {}),
            },
            headers=self._attempt_headers(token),
        )
        response.raise_for_status()

    def check_syscall_policy(
        self,
        token: str,
        syscall: "agsyscallevent",
        idempotency_key: "str | None" = None,
        call_id: "str | None" = None,
    ) -> "tuple[bool, str | None, str | None, dict[str, str] | None, str | None, list[str] | None]":
        response = self.client.post(
            "/interaction/check_syscall",
            json={
                **asdict(syscall),
                **({"idempotency_key": idempotency_key} if idempotency_key else {}),
                **({"call_id": call_id} if call_id else {}),
            },
            headers=self._attempt_headers(token),
            timeout=None,
        )
        response.raise_for_status()
        result = response.json()
        return (
            bool(result.get("allowed")),
            result.get("reason"),
            result.get("call_id"),
            result.get("env_overrides"),
            result.get("gpu_state"),
            result.get("hidden_devices"),
        )

    def wait_for_gpus(self, token: str, pid: int) -> "list[str] | None":
        # Blocks for as long as other agents hold every GPU, so no client timeout applies.
        response = self.client.post(
            "/interaction/gpu_wait",
            json={"pid": pid},
            headers=self._attempt_headers(token),
            timeout=None,
        )
        response.raise_for_status()
        return response.json().get("hidden_devices")

    def gpu_holder_exited(self, token: str, pid: int) -> None:
        response = self.client.post(
            "/interaction/gpu_holder_exit",
            json={"pid": pid},
            headers=self._attempt_headers(token),
        )
        response.raise_for_status()

    def complete_syscall_policy(
        self,
        token: str,
        call_id: str,
        return_value: "int | None" = None,
        error: "str | None" = None,
    ) -> None:
        response = self.client.post(
            "/interaction/complete_syscall",
            json={"call_id": call_id, "return_value": return_value, "error": error},
            headers=self._attempt_headers(token),
        )
        response.raise_for_status()

    def dispatch(
        self,
        token: str,
        agency_context: dict,
        *,
        mount: str = "llm",
        native_auth_headers: "Mapping[str, str] | None" = None,
    ) -> dict:
        resp = self.client.post(
            f"/{mount}/dispatch",
            json=agency_context,
            headers=self._dispatch_headers(token, native_auth_headers),
        )
        if resp.status_code != 200:
            try:
                error = resp.json()["error"]
            except (ValueError, KeyError, TypeError):
                error = {}
            if not isinstance(error, dict):
                error = {}
            raise HostDispatchError(
                {
                    "message": error.get(
                        "message", f"host dispatch failed: {resp.status_code} {resp.text}"
                    ),
                    "status_code": resp.status_code,
                    "transient": error.get("transient", resp.status_code >= 500),
                    "provider_error": error.get("provider_error"),
                    "provider_headers": error.get("provider_headers"),
                }
            )
        return resp.json()

    def dispatch_stream(
        self,
        token: str,
        agency_context: dict,
        *,
        mount: str = "llm",
        native_auth_headers: "Mapping[str, str] | None" = None,
    ):
        with self.client.stream(
            "POST",
            f"/{mount}/dispatch",
            json={**agency_context, "stream": True},
            headers=self._dispatch_headers(token, native_auth_headers),
        ) as resp:
            if resp.status_code != 200:
                resp.read()
                try:
                    error = resp.json()["error"]
                except (ValueError, KeyError, TypeError):
                    error = {}
                if not isinstance(error, dict):
                    error = {}
                raise HostDispatchError(
                    {
                        "message": error.get(
                            "message", f"host dispatch failed: {resp.status_code} {resp.text}"
                        ),
                        "status_code": resp.status_code,
                        "transient": error.get("transient", resp.status_code >= 500),
                        "provider_error": error.get("provider_error"),
                        "provider_headers": error.get("provider_headers"),
                    }
                )
            for line in resp.iter_lines():
                if not line:
                    continue
                item = json.loads(line)
                if item["type"] == "error":
                    raise HostDispatchError(item)
                yield item
                if item["type"] == "done":
                    return

    async def dispatch_stream_async(
        self,
        token: str,
        agency_context: dict,
        *,
        mount: str = "llm",
        native_auth_headers: "Mapping[str, str] | None" = None,
    ):
        async with httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(uds=self._uds_path),
            base_url="http://agency-host",
            timeout=None,
        ) as client:
            async with client.stream(
                "POST",
                f"/{mount}/dispatch",
                json={**agency_context, "stream": True},
                headers=self._dispatch_headers(token, native_auth_headers),
            ) as response:
                if response.is_error:
                    await response.aread()
                    try:
                        error = response.json()["error"]
                    except (ValueError, KeyError, TypeError):
                        response.raise_for_status()
                    raise HostDispatchError(
                        {
                            "message": error.get("message", "host dispatch failed"),
                            "status_code": response.status_code,
                            "transient": error.get("transient", response.status_code >= 500),
                            "provider_error": error.get("provider_error"),
                            "provider_headers": error.get("provider_headers"),
                        }
                    )
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    item = json.loads(line)
                    if item["type"] == "error":
                        raise HostDispatchError(item)
                    yield item
                    if item["type"] == "done":
                        return

    def native_http(
        self,
        token: str,
        method: str,
        path: str,
        *,
        query: str = "",
        headers: "Mapping[str, str] | None" = None,
        content: bytes = b"",
        native_auth_headers: "Mapping[str, str] | None" = None,
        mount: str = "llm",
    ) -> "tuple[int, dict[str, str], bytes]":
        """Forward one authenticated auxiliary native CLI request through the host."""
        outbound = forwardable_headers(headers)
        if headers:
            for key, value in headers.items():
                if key.lower() == "content-type" and value:
                    outbound["content-type"] = value
                    break
        outbound.update(self._dispatch_headers(token, native_auth_headers))
        resp = self.client.post(
            f"/{mount}/native_http",
            params={"method": method, "path": path, "query": query},
            content=content,
            headers=outbound,
        )
        return resp.status_code, dict(resp.headers), resp.content

    @asynccontextmanager
    async def forward_mcp_request(
        self,
        token: str,
        method: str,
        *,
        content: bytes,
        headers: dict[str, str],
        params: dict[str, str],
    ) -> AsyncIterator[httpx.Response]:
        """Stream MCP while replacing any sandbox-supplied attempt header.

        A streamable-HTTP GET may stay open for the lifetime of an MCP client.
        Keeping the async response context open lets the proxy forward chunks
        immediately and, critically, cancel the UDS request when that client
        disconnects.
        """
        upstream_headers = {
            key: value
            for key, value in headers.items()
            if key.lower() != ATTEMPT_TOKEN_HEADER.lower()
        }
        upstream_headers.update(self._attempt_headers(token))
        async with self._new_mcp_async_client() as client:
            async with client.stream(
                method,
                "/mcp",
                content=content,
                headers=upstream_headers,
                params=params,
            ) as response:
                yield response

    def _new_mcp_async_client(self) -> httpx.AsyncClient:
        transport = httpx.AsyncHTTPTransport(uds=self._uds_path)
        return httpx.AsyncClient(
            transport=transport,
            base_url="http://agmanager-host",
            timeout=self._timeout_s,
        )

    def record_profiler_span(self, token: str, payload: dict) -> dict:
        """Report one span -- open (no ``end_ts``), closing, or already
        complete -- via the same canonical route any host-observed span
        goes through. See ``HostInteractionServer.record_span``."""
        response = self.client.post(
            "/interaction/record_span",
            json=payload,
            headers=self._attempt_headers(token),
            timeout=5.0,
        )
        response.raise_for_status()
        return response.json()

    def record_profiler_samples(self, token: str, samples: list) -> dict:
        """Report a batch of already-measured function-call samples."""
        response = self.client.post(
            "/interaction/record_samples",
            json={"samples": samples},
            headers=self._attempt_headers(token),
            timeout=5.0,
        )
        response.raise_for_status()
        return response.json()

    def profiler_settings(self, token: str) -> dict:
        """Whether profiling is on, and automatic-function-sampling settings."""
        response = self.client.post(
            "/interaction/profile_settings",
            json={},
            headers=self._attempt_headers(token),
            timeout=5.0,
        )
        response.raise_for_status()
        return response.json()

    def close(self) -> None:
        with self._attempt_token_lock:
            self._active_attempt_token = None
            self._upstream_attempt_token = None
        self.client.close()


__all__ = ["HostServicesClient"]

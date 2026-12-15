"""Native-login LLM backends for Claude Code and Codex.

Used by ``LlmHandlerServer`` when ``agconfig.llm.provider == "harness_default"``.
Caller authentication and account headers are supplied strictly in memory via
``native_auth_context`` and are never written into ``MessageStore``, logs,
profiler metadata, or error strings.
"""

from __future__ import annotations

import contextvars
import json
from contextlib import contextmanager
from typing import Mapping
from urllib.parse import urlencode, urlsplit

import httpx

from ..harness.native_auth import (
    CodexNativeRouting,
    resolve_claude_native_upstream,
    resolve_codex_native_routing,
)
from .agllm import _METADATA_BLOCK_INDEX, agllm
from .anthropic_translator import (
    NATIVE_REQUEST as ANTHROPIC_NATIVE_REQUEST,
    native_result_to_agency as anthropic_result_to_agency,
    native_stream_to_agency as anthropic_stream_to_agency,
    request_from_agency as anthropic_request_from_agency,
)
from .message_store import CREDENTIAL_HEADER_NAMES, auxiliary_headers, split_request_envelope
from .responses_translator import NATIVE_REQUEST as RESPONSES_NATIVE_REQUEST
from .responses_translator import (
    native_result_to_agency,
    native_stream_to_agency as responses_stream_to_agency,
)
from .responses_translator import request_from_agency as responses_request_from_agency

_NATIVE_AUTH_HEADERS: "contextvars.ContextVar[dict[str, str] | None]" = contextvars.ContextVar(
    "agency_native_auth_headers", default=None
)

_HOP_RESPONSE_HEADERS = frozenset(
    {
        "host",
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "content-length",
        "content-encoding",
    }
)


@contextmanager
def native_auth_context(auth_headers: "Mapping[str, str] | None"):
    """Bind caller native auth headers in memory for one upstream dispatch."""
    token = _NATIVE_AUTH_HEADERS.set(dict(auth_headers) if auth_headers else None)
    try:
        yield
    finally:
        _NATIVE_AUTH_HEADERS.reset(token)


class NativeUpstreamError(RuntimeError):
    """Exact upstream HTTP error passed straight back to a native CLI."""

    def __init__(
        self,
        status_code: int,
        *,
        provider_error=None,
        provider_headers: "dict[str, str] | None" = None,
    ) -> None:
        super().__init__(f"native upstream returned HTTP {status_code}")
        self.status_code = int(status_code)
        self.transient = self.status_code in {408, 409, 425, 429} or self.status_code >= 500
        self.provider_error = provider_error
        self.provider_headers = dict(provider_headers) if provider_headers else {}


def safe_response_headers(headers) -> "dict[str, str]":
    excluded = CREDENTIAL_HEADER_NAMES | _HOP_RESPONSE_HEADERS
    items = headers.items() if hasattr(headers, "items") else headers
    return {k: v for k, v in (items or ()) if k.lower() not in excluded}


def _reject_redirect(response: httpx.Response) -> None:
    if 300 <= response.status_code < 400:
        raise NativeUpstreamError(
            502,
            provider_error={
                "error": {
                    "type": "upstream_redirect_rejected",
                    "message": "native auth upstream redirects are not allowed",
                }
            },
        )


def _upstream_error_from_response(response: httpx.Response) -> NativeUpstreamError:
    raw = response.read()
    body = None
    if raw:
        try:
            parsed = json.loads(raw)
            body = parsed if isinstance(parsed, dict) else raw.decode("utf-8", errors="replace")
        except (ValueError, UnicodeDecodeError):
            body = raw.decode("utf-8", errors="replace")
    return NativeUpstreamError(
        response.status_code,
        provider_error=body,
        provider_headers=safe_response_headers(response.headers),
    )


def _is_loopback_url(url: str) -> bool:
    return urlsplit(url).hostname in {"127.0.0.1", "::1", "localhost"}


def _merge_outbound_headers(
    safe_headers: Mapping[str, str],
    auth_headers: "Mapping[str, str] | None",
    *,
    content_type: "str | None" = "application/json",
) -> "dict[str, str]":
    merged = {
        k: v for k, v in (safe_headers or {}).items() if k.lower() not in CREDENTIAL_HEADER_NAMES
    }
    if content_type is not None:
        merged.setdefault("content-type", content_type)
    if auth_headers:
        for k, v in auth_headers.items():
            if v:
                merged[k] = v
    return merged


def _iter_sse_frames(lines):
    """Yield ``(event_name, payload)`` for each non-empty, non-[DONE] SSE frame."""
    event_name: str | None = None
    data_lines: list[str] = []
    for line in lines:
        if not line:
            if data_lines:
                payload = "\n".join(data_lines)
                data_lines = []
                name = event_name
                event_name = None
                if payload != "[DONE]":
                    yield name, payload
            else:
                event_name = None
        elif line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].removeprefix(" "))
    if data_lines:
        payload = "\n".join(data_lines)
        if payload != "[DONE]":
            yield event_name, payload


class _ManagedRawSseStream:
    """Idempotently close both the streaming response context and its httpx client."""

    def __init__(self, response: httpx.Response, owner, client: httpx.Client) -> None:
        self.response = response
        self._owner = owner
        self._client = client
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._owner.__exit__(None, None, None)
            finally:
                self._client.close()


class AnthropicRawSseStream(_ManagedRawSseStream):
    """Raw Anthropic SSE stream over httpx without SDK retries or auth mutation."""

    def __iter__(self):
        for event_name, payload in _iter_sse_frames(self.response.iter_lines()):
            try:
                parsed = json.loads(payload)
            except ValueError:
                continue
            if isinstance(parsed, dict):
                yield event_name or parsed.get("type"), parsed


class _ResponsesRawSseStream(_ManagedRawSseStream):
    """Raw Responses SSE stream over httpx with shared framing and client cleanup."""

    def __iter__(self):
        for _event_name, payload in _iter_sse_frames(self.response.iter_lines()):
            yield json.loads(payload)


class _NativeHttpMixin:
    """Share HTTP transport while each provider owns routing and translation."""

    def fetch_context_limit(self):
        return None

    def _client(self, url: str) -> httpx.Client:
        return httpx.Client(
            timeout=self._client_timeout(),
            follow_redirects=False,
            trust_env=not _is_loopback_url(url),
        )

    def _aux_client(self, url: str) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=self._client_timeout(),
            follow_redirects=False,
            trust_env=not _is_loopback_url(url),
        )

    async def passthrough_http(
        self,
        method: str,
        path: str,
        *,
        query: str = "",
        headers: Mapping[str, str] | None = None,
        content: bytes = b"",
        native_auth_headers: Mapping[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        # Only explicitly supported auxiliary calls may bypass recorded inference.
        if (method.upper(), path) != self._aux_route:
            return 404, {"content-type": "application/json"}, b'{"error":"unsupported endpoint"}'
        outbound = _merge_outbound_headers(
            auxiliary_headers(headers), native_auth_headers, content_type=None
        )
        url = self._aux_url(outbound, path, query)
        async with self._aux_client(url) as client:
            response = await client.request(method, url, headers=outbound, content=content)
            if 300 <= response.status_code < 400:
                return (
                    502,
                    {"content-type": "application/json"},
                    b'{"error":"native auth upstream redirects are not allowed"}',
                )
            return response.status_code, safe_response_headers(response.headers), response.content

    def _call_backend(self, backend_request):
        url, headers = self._url_and_headers(backend_request)
        with self._client(url) as client:
            response = client.post(url, json=backend_request["body"], headers=headers)
            _reject_redirect(response)
            if response.status_code >= 400:
                raise _upstream_error_from_response(response)
            return response.json(), safe_response_headers(response.headers)

    def _format_context_backend_to_agency(self, raw_result):
        body, headers = raw_result
        result = self._translate(body)
        if headers:
            result["provider_headers"] = headers
        return result

    def _call_backend_stream(self, backend_request: dict, on_client=None):
        url, headers = self._url_and_headers(backend_request)
        client = self._client(url)
        if on_client is not None:
            on_client(client)
        body = {**backend_request["body"], "stream": True}
        owner = client.stream("POST", url, json=body, headers=headers)
        try:
            response = owner.__enter__()
            _reject_redirect(response)
            if response.status_code >= 400:
                raise _upstream_error_from_response(response)
        except BaseException:
            try:
                owner.__exit__(None, None, None)
            except Exception:  # noqa: S110 - best-effort stream cleanup after setup failure
                pass
            client.close()
            raise
        raw_stream = self._stream_type(response, owner, client)
        if on_client is not None:
            on_client(raw_stream)
        return raw_stream, raw_stream


class _NativeAnthropicPassthroughBackend(_NativeHttpMixin, agllm):
    """Native-login Anthropic Messages backend for Claude Code."""

    def _validate_config(self) -> None:
        super()._validate_config()
        self._api_base_url = resolve_claude_native_upstream()

    def _format_context_agency_to_backend(self, request: dict) -> dict:
        messages, envelope = split_request_envelope(request["messages"])
        native = envelope["extra"].get(ANTHROPIC_NATIVE_REQUEST)
        if native is None:
            raise ValueError("native Anthropic passthrough requires anthropic_native_request")
        kwargs = anthropic_request_from_agency(
            messages,
            envelope["tools"],
            envelope["tool_choice"],
            native,
            self.agconfig.llm,
        )
        body = dict(kwargs.pop("extra_body", {}) or {})
        for key in ("model", "messages", "max_tokens"):
            if key in kwargs:
                body[key] = kwargs[key]
        return {
            "body": body,
            "headers": kwargs.get("extra_headers") or {},
            "query": kwargs.get("extra_query") or {},
        }

    def _url(self, path: str, query) -> str:
        query_str = urlencode(query) if isinstance(query, Mapping) else str(query or "")
        return (
            self._api_base_url.rstrip("/")
            + "/"
            + path.lstrip("/")
            + ("?" + query_str if query_str else "")
        )

    _stream_type = AnthropicRawSseStream
    _aux_route = ("POST", "/v1/messages/count_tokens")
    _translate = staticmethod(anthropic_result_to_agency)

    def _aux_url(self, headers, path, query):
        return self._url(path, query)

    def _url_and_headers(self, backend_request):
        url = self._url("/v1/messages", backend_request.get("query"))
        return url, _merge_outbound_headers(
            backend_request.get("headers") or {}, _NATIVE_AUTH_HEADERS.get()
        )

    def _format_stream_to_agency(self, raw_stream):
        return anthropic_stream_to_agency(
            raw_stream,
            metadata_block_index=_METADATA_BLOCK_INDEX,
            on_error=lambda event: NativeUpstreamError(502, provider_error=event),
        )


class _NativeResponsesPassthroughBackend(_NativeHttpMixin, agllm):
    """Native-login OpenAI/ChatGPT Responses backend for Codex."""

    def _validate_config(self) -> None:
        super()._validate_config()
        self._routing: CodexNativeRouting = resolve_codex_native_routing(
            self.agconfig.agent.cli_arguments
        )

    def ws_upstream_target(self, headers: Mapping[str, str], path: str, query: str = "") -> str:
        url = self._routing.upstream(headers, path, query)
        parts = urlsplit(url)
        ws_scheme = "wss" if parts.scheme == "https" else "ws"
        return parts._replace(scheme=ws_scheme).geturl()

    def _format_context_agency_to_backend(self, request: dict) -> dict:
        messages, envelope = split_request_envelope(request["messages"])
        native = envelope["extra"].get(RESPONSES_NATIVE_REQUEST)
        if native is None:
            raise ValueError(
                "native Responses passthrough requires openai_responses_native_request"
            )
        kwargs = responses_request_from_agency(
            messages,
            envelope["tools"],
            envelope["tool_choice"],
            native,
            self.agconfig.llm,
        )
        body = dict(kwargs.get("extra_body") or {})
        if kwargs.get("model"):
            body["model"] = kwargs["model"]
        return {
            "body": body,
            "headers": kwargs.get("extra_headers") or {},
            "query": kwargs.get("extra_query") or {},
        }

    _stream_type = _ResponsesRawSseStream
    _aux_route = ("GET", "/v1/models")
    _translate = staticmethod(native_result_to_agency)

    def _aux_url(self, headers, path, query):
        return self._routing.upstream(headers, path, query)

    def _url_and_headers(self, backend_request: dict, path: str = "v1/responses"):
        auth_headers = _NATIVE_AUTH_HEADERS.get()
        headers = _merge_outbound_headers(backend_request.get("headers") or {}, auth_headers)
        query = backend_request.get("query") or {}
        query_str = urlencode(query) if isinstance(query, Mapping) else str(query)
        url = self._routing.upstream(headers, path, query_str)
        return url, headers

    def _format_stream_to_agency(self, raw_stream):
        return responses_stream_to_agency(raw_stream)

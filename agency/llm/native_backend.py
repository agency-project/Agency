"""Native-login LLM backends for Claude Code and Codex.

Used by ``LlmHandlerServer`` when ``agconfig.llm.provider == "harness_default"``.
Caller authentication and account headers are supplied strictly in memory via
``native_auth_context`` and are never written into ``MessageStore``, logs,
profiler metadata, or error strings.
"""

from __future__ import annotations

import contextvars
import json
from contextlib import ExitStack, contextmanager
from typing import Mapping
from urllib.parse import urlencode, urlsplit

import httpx

from ..harness.native_auth import (
    resolve_claude_native_upstream,
    resolve_codex_native_routing,
)
from .agllm import _METADATA_BLOCK_INDEX, StreamInterruptedError, agllm
from .anthropic_translator import (
    NATIVE_REQUEST as ANTHROPIC_NATIVE_REQUEST,
    native_result_to_agency as anthropic_result_to_agency,
    native_stream_to_agency as anthropic_stream_to_agency,
    request_body_from_agency as anthropic_request_body,
)
from .message_store import (
    CREDENTIAL_HEADER_NAMES,
    auxiliary_headers,
    safe_response_headers,
    split_request_envelope,
)
from .responses_translator import (
    NATIVE_REQUEST as RESPONSES_NATIVE_REQUEST,
    native_result_to_agency as responses_result_to_agency,
    native_stream_to_agency as responses_stream_to_agency,
    request_body_from_agency as responses_request_body,
)

_NATIVE_AUTH_HEADERS: "contextvars.ContextVar[dict[str, str] | None]" = contextvars.ContextVar(
    "agency_native_auth_headers", default=None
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


_REDIRECT_REJECTED = {
    "error": {
        "type": "upstream_redirect_rejected",
        "message": "native auth upstream redirects are not allowed",
    }
}


def _raise_for_status(response: httpx.Response) -> None:
    if 300 <= response.status_code < 400:
        raise NativeUpstreamError(502, provider_error=_REDIRECT_REJECTED)
    if response.status_code >= 400:
        raise _upstream_error_from_response(response)


def _upstream_error_from_response(response: httpx.Response) -> NativeUpstreamError:
    raw = response.read()
    body = ""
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


def _json_object(payload: str) -> dict:
    """Strict SSE data decoding: a malformed frame interrupts the stream."""
    try:
        parsed = json.loads(payload)
    except ValueError:
        raise StreamInterruptedError("Malformed SSE data") from None
    if not isinstance(parsed, dict):
        raise StreamInterruptedError("Invalid SSE event")
    return parsed


class RawSseStream:
    """Raw SSE ``(event_name, data)`` frames over httpx, without SDK retries or
    auth mutation. ``close()`` releases the response and its client, once."""

    def __init__(self, response, cleanup: ExitStack, decode=json.loads) -> None:
        self.response = response
        self._cleanup = cleanup
        self._decode = decode

    def __iter__(self):
        for event_name, payload in _iter_sse_frames(self.response.iter_lines()):
            yield event_name, self._decode(payload)

    def close(self) -> None:
        self._cleanup.close()


def open_sse_stream(client, owner, *, decode=json.loads, check=None) -> RawSseStream:
    """Enter *owner*, a streaming-response context of *client*. On success the
    returned stream owns both; if entering or *check* fails, both are released."""
    with ExitStack() as cleanup:
        cleanup.callback(client.close)
        response = cleanup.enter_context(owner)
        if check is not None:
            check(response)
        return RawSseStream(response, cleanup.pop_all(), decode)


class _NativeHttpMixin:
    """Share HTTP transport while each provider owns routing and translation."""

    def fetch_context_limit(self):
        return None

    def _format_context_agency_to_backend(self, request: dict) -> dict:
        messages, envelope = split_request_envelope(request["messages"])
        native = envelope["extra"].get(self._native_request_key)
        if native is None:
            raise ValueError(f"native passthrough requires {self._native_request_key}")
        body, headers, query = self._request_body(
            messages, envelope["tools"], envelope["tool_choice"], native, self.agconfig.llm
        )
        return {"body": body, "headers": headers, "query": query}

    def _url(self, path: str, query) -> str:
        query_str = urlencode(query) if isinstance(query, Mapping) else str(query or "")
        return self._api_base_url + path + ("?" + query_str if query_str else "")

    def _url_and_headers(self, backend_request):
        url = self._url(self._inference_path, backend_request.get("query"))
        return url, _merge_outbound_headers(
            backend_request.get("headers") or {}, _NATIVE_AUTH_HEADERS.get()
        )

    def _client_options(self, url: str) -> dict:
        return {
            "timeout": self._client_timeout(),
            "follow_redirects": False,
            "trust_env": not _is_loopback_url(url),
        }

    def _client(self, url: str) -> httpx.Client:
        return httpx.Client(**self._client_options(url))

    def _aux_client(self, url: str) -> httpx.AsyncClient:
        return httpx.AsyncClient(**self._client_options(url))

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
        url = self._url(self._aux_path, query)
        async with self._aux_client(url) as client:
            response = await client.request(method, url, headers=outbound, content=content)
            if 300 <= response.status_code < 400:
                return (
                    502,
                    {"content-type": "application/json"},
                    json.dumps(_REDIRECT_REJECTED).encode(),
                )
            return response.status_code, safe_response_headers(response.headers), response.content

    def _call_backend(self, backend_request):
        url, headers = self._url_and_headers(backend_request)
        with self._client(url) as client:
            response = client.post(url, json=backend_request["body"], headers=headers)
            _raise_for_status(response)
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
        raw_stream = open_sse_stream(
            client,
            client.stream("POST", url, json=body, headers=headers),
            decode=self._decode_event,
            check=_raise_for_status,
        )
        if on_client is not None:
            on_client(raw_stream)
        return raw_stream, raw_stream


class _NativeAnthropicPassthroughBackend(_NativeHttpMixin, agllm):
    """Native-login Anthropic Messages backend for Claude Code."""

    _native_request_key = ANTHROPIC_NATIVE_REQUEST
    _request_body = staticmethod(anthropic_request_body)
    _inference_path = "/v1/messages"
    _decode_event = staticmethod(_json_object)
    _aux_route = ("POST", "/v1/messages/count_tokens")
    _aux_path = _aux_route[1]
    _translate = staticmethod(anthropic_result_to_agency)

    def _validate_config(self) -> None:
        super()._validate_config()
        self._api_base_url = resolve_claude_native_upstream()

    def _format_stream_to_agency(self, raw_stream):
        return anthropic_stream_to_agency(
            raw_stream,
            metadata_block_index=_METADATA_BLOCK_INDEX,
            strict_termination=self.agconfig.llm.strict_stream_termination,
            on_error=lambda event: NativeUpstreamError(502, provider_error=event),
        )


class _NativeResponsesPassthroughBackend(_NativeHttpMixin, agllm):
    """Native-login OpenAI/ChatGPT Responses backend for Codex."""

    _native_request_key = RESPONSES_NATIVE_REQUEST
    _request_body = staticmethod(responses_request_body)
    _inference_path = "/responses"
    _decode_event = staticmethod(json.loads)
    _aux_route = ("GET", "/v1/models")
    _aux_path = "/models"
    _translate = staticmethod(responses_result_to_agency)

    def _validate_config(self) -> None:
        super()._validate_config()
        self._api_base_url = resolve_codex_native_routing(self.agconfig.agent.cli_arguments)

    def _format_stream_to_agency(self, raw_stream):
        return responses_stream_to_agency(raw_stream)

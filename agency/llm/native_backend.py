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
    AnthropicRawSseStream,
    native_result_to_agency as anthropic_result_to_agency,
    native_stream_to_agency as anthropic_stream_to_agency,
    request_from_agency as anthropic_request_from_agency,
)
from .message_store import CREDENTIAL_HEADER_NAMES, forwardable_headers, split_request_envelope
from .responses_translator import NATIVE_REQUEST as RESPONSES_NATIVE_REQUEST
from .responses_translator import NativeResult, NativeStream, native_result_to_agency
from .responses_translator import request_from_agency as responses_request_from_agency

_NATIVE_AUTH_HEADERS: "contextvars.ContextVar[dict[str, str] | None]" = contextvars.ContextVar(
    "agency_native_auth_headers", default=None
)

# Exact auxiliary (method, path) pairs demonstrated by the pinned CLIs in commit 06.
# Inference (/v1/messages, /v1/responses) must always stay on normal host dispatch,
# and account/login/unknown routes are rejected here.
_ANTHROPIC_AUX_ROUTES: "frozenset[tuple[str, str]]" = frozenset(
    {
        ("POST", "/v1/messages/count_tokens"),
    }
)
_CODEX_AUX_ROUTES: "frozenset[tuple[str, str]]" = frozenset(
    {
        ("GET", "/v1/models"),
        ("POST", "/v1/responses/compact"),
    }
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


def _safe_response_headers(headers) -> "dict[str, str]":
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
        provider_headers=_safe_response_headers(response.headers),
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


class _ResponsesRawSseStream(NativeStream):
    """Idempotently close both the streaming response context and its httpx client."""

    def __init__(self, response: httpx.Response, owner, client: httpx.Client) -> None:
        super().__init__(response, owner)
        self._client = client
        self._closed = False

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                super().close()
            finally:
                self._client.close()


class _NativeAnthropicPassthroughBackend(agllm):
    """Native-login Anthropic Messages backend for Claude Code."""

    def _validate_config(self) -> None:
        super()._validate_config()
        self._api_base_url = resolve_claude_native_upstream()

    def fetch_context_limit(self):
        return None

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

    def _client(self, url: str) -> httpx.Client:
        return httpx.Client(
            timeout=self._client_timeout(),
            follow_redirects=False,
            trust_env=not _is_loopback_url(url),
        )

    def _call_backend(self, backend_request: dict):
        url = self._url("/v1/messages", backend_request.get("query"))
        headers = _merge_outbound_headers(
            backend_request.get("headers") or {},
            _NATIVE_AUTH_HEADERS.get(),
        )
        with self._client(url) as client:
            response = client.post(url, json=backend_request["body"], headers=headers)
            _reject_redirect(response)
            if response.status_code >= 400:
                raise _upstream_error_from_response(response)
            return {
                "body": response.json(),
                "provider_headers": _safe_response_headers(response.headers),
            }

    def _format_context_backend_to_agency(self, raw_result: dict) -> dict:
        if "body" in raw_result and isinstance(raw_result["body"], dict):
            result = anthropic_result_to_agency(raw_result["body"])
            headers = raw_result.get("provider_headers") or {}
            if headers:
                result["provider_headers"] = headers
            return result
        return anthropic_result_to_agency(raw_result)

    def _call_backend_stream(self, backend_request: dict, on_client=None):
        url = self._url("/v1/messages", backend_request.get("query"))
        headers = _merge_outbound_headers(
            backend_request.get("headers") or {},
            _NATIVE_AUTH_HEADERS.get(),
        )
        client = self._client(url)
        if on_client is not None:
            on_client(client)
        body = {**backend_request["body"], "stream": True}
        owner = client.stream("POST", url, json=body, headers=headers)
        try:
            response = owner.__enter__()
            _reject_redirect(response)
            if response.status_code >= 400:
                error = _upstream_error_from_response(response)
                owner.__exit__(None, None, None)
                client.close()
                raise error
        except BaseException:
            try:
                owner.__exit__(None, None, None)
            except Exception:  # noqa: S110 - best-effort stream cleanup after setup failure
                pass
            client.close()
            raise
        raw_stream = AnthropicRawSseStream(response, owner, client)
        if on_client is not None:
            on_client(raw_stream)
        return raw_stream, raw_stream

    def _format_stream_to_agency(self, raw_stream):
        resp_headers = _safe_response_headers(
            getattr(getattr(raw_stream, "response", None), "headers", None)
        )
        attached = False
        for item in anthropic_stream_to_agency(
            raw_stream,
            metadata_block_index=_METADATA_BLOCK_INDEX,
            on_error=lambda event: NativeUpstreamError(502, provider_error=event),
        ):
            if resp_headers and item.get("type") == "usage" and not attached:
                item = {**item, "provider_headers": resp_headers}
                attached = True
            yield item
        if resp_headers and not attached:
            yield {
                "type": "usage",
                "usage": None,
                "stop_reason": None,
                "provider_headers": resp_headers,
            }

    def passthrough_http(
        self,
        method: str,
        path: str,
        *,
        query: str = "",
        headers: "Mapping[str, str] | None" = None,
        content: bytes = b"",
        native_auth_headers: "Mapping[str, str] | None" = None,
    ) -> "tuple[int, dict[str, str], bytes]":
        if (method.upper(), path) not in _ANTHROPIC_AUX_ROUTES:
            return 404, {"content-type": "application/json"}, b'{"error":"unsupported endpoint"}'
        url = self._url(path, query)
        safe = forwardable_headers(headers)
        content_type = (headers or {}).get("content-type")
        outbound = _merge_outbound_headers(
            safe,
            native_auth_headers,
            content_type=content_type if content else None,
        )
        with self._client(url) as client:
            response = client.request(method, url, headers=outbound, content=content)
            if 300 <= response.status_code < 400:
                return (
                    502,
                    {"content-type": "application/json"},
                    b'{"error":"native auth upstream redirects are not allowed"}',
                )
            return response.status_code, _safe_response_headers(response.headers), response.content


class _NativeResponsesPassthroughBackend(agllm):
    """Native-login OpenAI/ChatGPT Responses backend for Codex."""

    def _validate_config(self) -> None:
        super()._validate_config()
        self._routing: CodexNativeRouting = resolve_codex_native_routing(
            self.agconfig.agent.cli_arguments
        )

    def fetch_context_limit(self):
        return None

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

    def _client(self, url: str) -> httpx.Client:
        return httpx.Client(
            timeout=self._client_timeout(),
            follow_redirects=False,
            trust_env=not _is_loopback_url(url),
        )

    def _url_and_headers(self, backend_request: dict, path: str = "v1/responses"):
        auth_headers = _NATIVE_AUTH_HEADERS.get()
        headers = _merge_outbound_headers(backend_request.get("headers") or {}, auth_headers)
        query = backend_request.get("query") or {}
        query_str = urlencode(query) if isinstance(query, Mapping) else str(query)
        url = self._routing.upstream(headers, path, query_str)
        return url, headers

    def _call_backend(self, backend_request: dict):
        url, headers = self._url_and_headers(backend_request)
        with self._client(url) as client:
            response = client.post(url, json=backend_request["body"], headers=headers)
            _reject_redirect(response)
            if response.status_code >= 400:
                raise _upstream_error_from_response(response)
            return NativeResult(response.json()), _safe_response_headers(response.headers)

    def _format_context_backend_to_agency(self, raw_result) -> dict:
        if isinstance(raw_result, tuple):
            native_result, resp_headers = raw_result
            result = native_result_to_agency(native_result.value)
            if resp_headers:
                result["provider_headers"] = resp_headers
            return result
        return native_result_to_agency(raw_result.value)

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
                error = _upstream_error_from_response(response)
                owner.__exit__(None, None, None)
                client.close()
                raise error
        except BaseException:
            try:
                owner.__exit__(None, None, None)
            except Exception:  # noqa: S110 - best-effort stream cleanup after setup failure
                pass
            client.close()
            raise
        raw_stream = _ResponsesRawSseStream(response, owner, client)
        if on_client is not None:
            on_client(raw_stream)
        return raw_stream, raw_stream

    def _format_stream_to_agency(self, raw_stream):
        events = []
        body = {}
        for data in raw_stream:
            events.append(data)
            if data.get("type") in {
                "response.completed",
                "response.incomplete",
                "response.failed",
                "response.cancelled",
                "error",
            }:
                if isinstance(data.get("response"), dict):
                    body = data["response"]
        result = native_result_to_agency(body, events)
        for block in result["message"]["blocks"]:
            yield {
                "type": "block_delta",
                "block_type": block["type"],
                **{k: v for k, v in block.items() if k != "type"},
            }
        resp_headers = _safe_response_headers(
            getattr(getattr(raw_stream, "response", None), "headers", None)
        )
        usage_item = {
            "type": "usage",
            "usage": result["usage"],
            "stop_reason": result["stop_reason"],
        }
        if resp_headers:
            usage_item["provider_headers"] = resp_headers
        yield usage_item

    def passthrough_http(
        self,
        method: str,
        path: str,
        *,
        query: str = "",
        headers: "Mapping[str, str] | None" = None,
        content: bytes = b"",
        native_auth_headers: "Mapping[str, str] | None" = None,
    ) -> "tuple[int, dict[str, str], bytes]":
        if (method.upper(), path) not in _CODEX_AUX_ROUTES:
            return 404, {"content-type": "application/json"}, b'{"error":"unsupported endpoint"}'
        safe = forwardable_headers(headers)
        content_type = (headers or {}).get("content-type")
        outbound = _merge_outbound_headers(
            safe,
            native_auth_headers,
            content_type=content_type if content else None,
        )
        url = self._routing.upstream(outbound, path, query)
        with self._client(url) as client:
            response = client.request(method, url, headers=outbound, content=content)
            if 300 <= response.status_code < 400:
                return (
                    502,
                    {"content-type": "application/json"},
                    b'{"error":"native auth upstream redirects are not allowed"}',
                )
            return response.status_code, _safe_response_headers(response.headers), response.content

"""Native-login LLM passthrough backends for Claude Code and Codex.

Used by ``LlmHandlerServer`` when ``agconfig.llm.auth_mode == "native"``.
Caller authentication and account headers are supplied strictly in memory via
``native_auth_context`` and are never written into ``MessageStore``, logs,
profiler metadata, or error strings.
"""

from __future__ import annotations

import contextvars
import json
import os
import re
import ssl
from contextlib import contextmanager
from typing import Mapping
from urllib.parse import urlencode, urlsplit
from urllib.request import proxy_bypass_environment

import certifi
import httpx

from ..harness.native_auth import (
    CLAUDE_API_BASE_URL,
    CodexNativeRouting,
    claude_network_environment,
    resolve_codex_native_routing,
    validate_native_upstream,
)
from .agllm import _METADATA_BLOCK_INDEX, agllm
from .anthropic_native import NATIVE_REQUEST as ANTHROPIC_NATIVE_REQUEST
from .anthropic_native import request_from_agency as anthropic_request_from_agency
from .message_store import CREDENTIAL_HEADER_NAMES, forwardable_headers, split_request_envelope
from .responses_native import NATIVE_REQUEST as RESPONSES_NATIVE_REQUEST
from .responses_native import NativeResult, NativeStream, native_result
from .responses_native import request_from_agency as responses_request_from_agency

_NATIVE_AUTH_HEADERS: "contextvars.ContextVar[dict[str, str] | None]" = contextvars.ContextVar(
    "agency_native_auth_headers", default=None
)

_ANTHROPIC_PASSTHROUGH_PATHS = frozenset({"/v1/messages/count_tokens"})
_CODEX_PASSTHROUGH_PATH_RE = re.compile(
    r"^/v1/(?:responses(?:/compact|/[A-Za-z0-9_-]+(?:/cancel)?)?|models)$"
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


def claude_upstream_tls(env: Mapping[str, str]) -> ssl.SSLContext:
    """Build upstream TLS context from the user's original CA/client-cert env.

    Never trusts Agency's ephemeral interception CA.
    """
    try:
        stores = {
            s.strip()
            for s in str(env.get("CLAUDE_CODE_CERT_STORE", "bundled,system")).split(",")
            if s.strip()
        }
        if not stores or not stores <= {"bundled", "system"}:
            raise ValueError("unsupported Claude certificate store selection")
        context = (
            ssl.create_default_context(cafile=env.get("SSL_CERT_FILE"))
            if "system" in stores
            else ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        )
        if "bundled" in stores:
            context.load_verify_locations(certifi.where())
        if env.get("NODE_EXTRA_CA_CERTS"):
            context.load_verify_locations(env["NODE_EXTRA_CA_CERTS"])
        if env.get("CLAUDE_CODE_CLIENT_CERT"):
            context.load_cert_chain(
                env["CLAUDE_CODE_CLIENT_CERT"],
                env.get("CLAUDE_CODE_CLIENT_KEY"),
                env.get("CLAUDE_CODE_CLIENT_KEY_PASSPHRASE"),
            )
        return context
    except OSError as exc:
        raise ValueError("cannot load Claude native CA or client certificate") from exc


def proxy_url_for_host(env: Mapping[str, str], host: "str | None") -> "str | None":
    if not host:
        return None
    bypass = (env.get("no_proxy") or env.get("NO_PROXY") or "").replace(" ", ",")
    if proxy_bypass_environment(host, {"no": bypass}):
        return None
    return (
        env.get("https_proxy")
        or env.get("HTTPS_PROXY")
        or env.get("http_proxy")
        or env.get("HTTP_PROXY")
    )


def claude_upstream_client_options(url: str, env: Mapping[str, str], tls: ssl.SSLContext) -> dict:
    host = urlsplit(url).hostname
    if host in {"127.0.0.1", "::1", "localhost"}:
        return {"trust_env": False, "verify": tls, "proxy": None}
    proxy = proxy_url_for_host(env, host)
    if proxy and urlsplit(proxy).scheme == "https":
        proxy = httpx.Proxy(proxy, ssl_context=tls)
    return {"trust_env": False, "verify": tls, "proxy": proxy}


def codex_upstream_tls(env: Mapping[str, str]) -> ssl.SSLContext:
    try:
        return ssl.create_default_context(
            cafile=env.get("CODEX_CA_CERTIFICATE") or env.get("SSL_CERT_FILE")
        )
    except OSError as exc:
        raise ValueError("cannot load Codex native CA bundle") from exc


def codex_upstream_client_options(url: str, tls: ssl.SSLContext) -> dict:
    host = urlsplit(url).hostname
    if host in {"127.0.0.1", "::1", "localhost"}:
        return {"trust_env": False, "verify": tls}
    return {"trust_env": True, "verify": tls}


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


def _anthropic_usage_from_raw(raw_usage: "dict | None") -> dict:
    usage_acc = dict(raw_usage or {})
    input_tokens = usage_acc.get("input_tokens") or 0
    output_tokens = usage_acc.get("output_tokens") or 0
    usage = dict(usage_acc)
    usage["prompt_tokens"] = input_tokens
    usage["completion_tokens"] = output_tokens
    usage["total_tokens"] = input_tokens + output_tokens
    usage["cache_read_tokens"] = usage_acc.get("cache_read_input_tokens") or 0
    usage["cache_write_tokens"] = usage_acc.get("cache_creation_input_tokens") or 0
    return usage


def _merge_anthropic_usage(target: dict, update: dict) -> None:
    for key, value in update.items():
        if value is not None:
            target[key] = value


class _AnthropicRawSseStream:
    """Raw Anthropic SSE stream over httpx without SDK retries or auth mutation."""

    def __init__(self, response: httpx.Response, owner, client: httpx.Client) -> None:
        self.response = response
        self._owner = owner
        self._client = client
        self._closed = False

    def __iter__(self):
        event_name: "str | None" = None
        data_lines: "list[str]" = []
        for line in self.response.iter_lines():
            if not line:
                if data_lines:
                    payload = "\n".join(data_lines)
                    data_lines = []
                    name = event_name
                    event_name = None
                    if payload != "[DONE]":
                        try:
                            parsed = json.loads(payload)
                        except ValueError:
                            continue
                        if isinstance(parsed, dict):
                            yield name or parsed.get("type"), parsed
                else:
                    event_name = None
            elif line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].removeprefix(" "))
        if data_lines:
            payload = "\n".join(data_lines)
            if payload != "[DONE]":
                try:
                    parsed = json.loads(payload)
                except ValueError:
                    return
                if isinstance(parsed, dict):
                    yield event_name or parsed.get("type"), parsed

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._owner.__exit__(None, None, None)
            finally:
                self._client.close()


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
    """Native-login Anthropic Messages passthrough backend for Claude Code."""

    def _validate_config(self) -> None:
        super()._validate_config()
        self._api_base_url = validate_native_upstream(CLAUDE_API_BASE_URL)
        self._network_env = claude_network_environment(os.environ, os.getcwd())
        self._tls = claude_upstream_tls(self._network_env)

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
            **claude_upstream_client_options(url, self._network_env, self._tls),
        )

    def _call_backend(self, backend_request: dict):
        url = self._url("/v1/messages", backend_request.get("query"))
        headers = _merge_outbound_headers(
            backend_request.get("headers") or {},
            _NATIVE_AUTH_HEADERS.get(),
        )
        with self._client(url) as client:
            response = client.post(url, json=backend_request["body"], headers=headers)
            if response.status_code >= 400:
                raise _upstream_error_from_response(response)
            return response.json()

    def _format_context_backend_to_agency(self, raw_result: dict) -> dict:
        blocks: "list[dict]" = []
        for idx, block in enumerate(raw_result.get("content") or []):
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                entry = {"type": "text", "index": idx, "text": block.get("text", "")}
                if block.get("citations"):
                    entry["citations"] = block["citations"]
                blocks.append(entry)
            elif btype == "thinking":
                blocks.append(
                    {
                        "type": "thinking",
                        "index": idx,
                        "text": block.get("thinking", ""),
                        "signature": block.get("signature", ""),
                    }
                )
            elif btype == "tool_use":
                blocks.append(
                    {
                        "type": "tool_use",
                        "index": idx,
                        "id": block.get("id", ""),
                        "name": block.get("name", ""),
                        "arguments": json.dumps(block.get("input", {})),
                    }
                )
            elif btype:
                blocks.append({"type": f"anthropic_{btype}", "index": idx, "data": dict(block)})
        usage = _anthropic_usage_from_raw(raw_result.get("usage"))
        stop_reason = raw_result.get("stop_reason")
        blocks.append(
            {
                "type": "metadata",
                "index": len(blocks),
                "usage": usage,
                "stop_reason": stop_reason,
                "data": dict(raw_result),
            }
        )
        return {
            "message": {"role": "assistant", "blocks": blocks},
            "usage": usage,
            "stop_reason": stop_reason,
        }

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
        raw_stream = _AnthropicRawSseStream(response, owner, client)
        if on_client is not None:
            on_client(raw_stream)
        return raw_stream, raw_stream

    def _format_stream_to_agency(self, raw_stream):
        usage_acc: dict = {}
        stop_reason = None
        tool_blocks: "dict[int, dict]" = {}
        unknown_blocks: "dict[int, dict]" = {}
        metadata_events: "list[dict]" = []

        for event_name, event in raw_stream:
            etype = event.get("type") or event_name
            if etype == "message_start":
                metadata_events.append({"event": "message_start", "data": event})
                message = event.get("message") or {}
                if isinstance(message.get("usage"), dict):
                    _merge_anthropic_usage(usage_acc, message["usage"])
            elif etype == "content_block_start":
                index = int(event.get("index", 0))
                block = event.get("content_block") or {}
                btype = block.get("type")
                if btype == "tool_use":
                    tool_blocks[index] = {
                        "id": block.get("id", ""),
                        "name": block.get("name", ""),
                        "json_parts": [],
                    }
                elif btype and btype not in ("text", "thinking"):
                    unknown_blocks[index] = {
                        "native_type": btype,
                        "start": dict(block),
                        "deltas": [],
                    }
            elif etype == "content_block_delta":
                index = int(event.get("index", 0))
                delta = event.get("delta") or {}
                kind = delta.get("type")
                if index in unknown_blocks:
                    unknown_blocks[index]["deltas"].append(dict(delta))
                elif kind == "text_delta":
                    yield {
                        "type": "block_delta",
                        "index": index,
                        "block_type": "text",
                        "text": delta.get("text", ""),
                    }
                elif kind == "thinking_delta":
                    yield {
                        "type": "block_delta",
                        "index": index,
                        "block_type": "thinking",
                        "text": delta.get("thinking", ""),
                    }
                elif kind == "signature_delta":
                    yield {
                        "type": "block_delta",
                        "index": index,
                        "block_type": "thinking",
                        "signature": delta.get("signature", ""),
                    }
                elif kind == "input_json_delta":
                    block = tool_blocks.get(index)
                    if block is not None:
                        block["json_parts"].append(delta.get("partial_json") or "")
                elif kind == "citations_delta":
                    yield {
                        "type": "block_delta",
                        "index": index,
                        "block_type": "text",
                        "citations": [delta.get("citation")],
                    }
            elif etype == "content_block_stop":
                index = int(event.get("index", 0))
                block = tool_blocks.pop(index, None)
                if block is not None:
                    yield {
                        "type": "block_delta",
                        "index": index,
                        "block_type": "tool_use",
                        "id": block["id"],
                        "name": block["name"],
                        "arguments": "".join(block["json_parts"]),
                    }
                unknown = unknown_blocks.pop(index, None)
                if unknown is not None:
                    yield {
                        "type": "block_delta",
                        "index": index,
                        "block_type": f"anthropic_{unknown['native_type']}",
                        "data": {"start": unknown["start"], "deltas": unknown["deltas"]},
                    }
            elif etype == "message_delta":
                if isinstance(event.get("usage"), dict):
                    _merge_anthropic_usage(usage_acc, event["usage"])
                delta = event.get("delta") or {}
                if delta.get("stop_reason") is not None:
                    stop_reason = delta["stop_reason"]
                metadata_events.append({"event": "message_delta", "data": event})
            elif etype == "error":
                raise NativeUpstreamError(502, provider_error=event)

        for index in sorted(tool_blocks):
            block = tool_blocks[index]
            yield {
                "type": "block_delta",
                "index": index,
                "block_type": "tool_use",
                "id": block["id"],
                "name": block["name"],
                "arguments": "".join(block["json_parts"]),
            }
        for index in sorted(unknown_blocks):
            unknown = unknown_blocks[index]
            yield {
                "type": "block_delta",
                "index": index,
                "block_type": f"anthropic_{unknown['native_type']}",
                "data": {"start": unknown["start"], "deltas": unknown["deltas"]},
            }

        usage = _anthropic_usage_from_raw(usage_acc)
        yield {
            "type": "block_delta",
            "index": _METADATA_BLOCK_INDEX,
            "block_type": "metadata",
            "data": {
                "usage": usage,
                "stop_reason": stop_reason,
                "raw_events": metadata_events,
            },
        }
        yield {"type": "usage", "usage": usage, "stop_reason": stop_reason}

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
        if path not in _ANTHROPIC_PASSTHROUGH_PATHS:
            return 404, {"content-type": "application/json"}, b'{"error":"unsupported endpoint"}'
        url = self._url(path, query)
        safe = forwardable_headers(headers)
        outbound = _merge_outbound_headers(
            safe,
            native_auth_headers,
            content_type=(headers or {}).get("content-type") or "application/json",
        )
        with self._client(url) as client:
            response = client.request(method, url, headers=outbound, content=content)
            return response.status_code, _safe_response_headers(response.headers), response.content


class _NativeResponsesPassthroughBackend(agllm):
    """Native-login OpenAI/ChatGPT Responses passthrough backend for Codex."""

    def _validate_config(self) -> None:
        super()._validate_config()
        self._routing: CodexNativeRouting = resolve_codex_native_routing(
            self.agconfig.agent.cli_arguments
        )
        self._tls = codex_upstream_tls(os.environ)

    def fetch_context_limit(self):
        return None

    def ws_upstream_target(
        self, headers: Mapping[str, str], path: str, query: str = ""
    ) -> "tuple[str, ssl.SSLContext | None]":
        url = self._routing.upstream(headers, path, query)
        parts = urlsplit(url)
        ws_scheme = "wss" if parts.scheme == "https" else "ws"
        ws_url = parts._replace(scheme=ws_scheme).geturl()
        return ws_url, (self._tls if ws_scheme == "wss" else None)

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
            **codex_upstream_client_options(url, self._tls),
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
            if response.status_code >= 400:
                raise _upstream_error_from_response(response)
            return NativeResult(response.json())

    def _format_context_backend_to_agency(self, raw_result) -> dict:
        return native_result(raw_result.value)

    def _call_backend_stream(self, backend_request: dict, on_client=None):
        url, headers = self._url_and_headers(backend_request)
        client = self._client(url)
        if on_client is not None:
            on_client(client)
        body = {**backend_request["body"], "stream": True}
        owner = client.stream("POST", url, json=body, headers=headers)
        try:
            response = owner.__enter__()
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
        result = native_result(body, events)
        for block in result["message"]["blocks"]:
            yield {
                "type": "block_delta",
                "block_type": block["type"],
                **{k: v for k, v in block.items() if k != "type"},
            }
        yield {"type": "usage", "usage": result["usage"], "stop_reason": result["stop_reason"]}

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
        if not _CODEX_PASSTHROUGH_PATH_RE.fullmatch(path):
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
            return response.status_code, _safe_response_headers(response.headers), response.content

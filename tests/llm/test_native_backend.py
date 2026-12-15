"""Unit tests for credential hygiene and native LLM backends."""

from __future__ import annotations

import json

import httpx
import pytest

from agency.configs.agconfig import agconfig, agentconfig, llmconfig
from agency.llm.agllm import agllm
from agency.llm.anthropic_translator import request_to_agency as anthropic_request_to_agency
from agency.llm.message_store import (
    CREDENTIAL_HEADER_NAMES,
    MessageBlock,
    MessageStore,
    extract_native_auth_headers,
    forwardable_headers,
)
from agency.llm import native_backend
from agency.llm.native_backend import (
    NativeUpstreamError,
    _NativeAnthropicPassthroughBackend,
    _NativeResponsesPassthroughBackend,
    native_auth_context,
)
from agency.llm.responses_translator import request_to_agency as responses_request_to_agency


def _mock_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def _mock_clients(monkeypatch, backend, handler):
    monkeypatch.setattr(backend, "_client", lambda url: _mock_client(handler))
    monkeypatch.setattr(
        backend,
        "_aux_client",
        lambda url: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def test_credential_hygiene_strips_secrets_and_extracts_upstream_auth():
    raw = {
        "Authorization": "Bearer sk-ant-oat01-secret",
        "ChatGPT-Account-Id": "acct_secret",
        "X-Agency-Token": "agency-local-token",
        "X-Agency-Attempt-Token": "attempt-token",
        "Cookie": "session=abc",
        "Accept-Encoding": "zstd, gzip",
        "Anthropic-Beta": "oauth-2025-04-20",
        "User-Agent": "claude-cli/2.1.311",
    }
    safe = forwardable_headers(raw)
    assert safe == {
        "anthropic-beta": "oauth-2025-04-20",
        "user-agent": "claude-cli/2.1.311",
    }
    for key in safe:
        assert key not in CREDENTIAL_HEADER_NAMES

    extracted = extract_native_auth_headers(raw)
    assert extracted == {
        "Authorization": "Bearer sk-ant-oat01-secret",
        "ChatGPT-Account-Id": "acct_secret",
        "Cookie": "session=abc",
    }
    assert "X-Agency-Token" not in extracted
    assert "X-Agency-Attempt-Token" not in extracted


def test_agllm_for_config_selects_native_passthrough_backends(monkeypatch, tmp_path):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    claude_backend = agllm.for_config(
        agconfig(llmconfig(provider="harness_default"), agentconfig(harness="claude_code"))
    )
    assert isinstance(claude_backend, _NativeAnthropicPassthroughBackend)
    assert claude_backend.fetch_context_limit() is None

    codex_backend = agllm.for_config(
        agconfig(llmconfig(provider="harness_default"), agentconfig(harness="codex"))
    )
    assert isinstance(codex_backend, _NativeResponsesPassthroughBackend)
    assert codex_backend.fetch_context_limit() is None

    with pytest.raises(ValueError, match="only supported for claude_code and codex"):
        agllm.for_config(
            agconfig(llmconfig(provider="harness_default"), agentconfig(harness="native"))
        )


def test_claude_native_dispatch_preserves_oauth_and_applies_message_store_patch(monkeypatch):
    monkeypatch.setattr(
        native_backend, "resolve_claude_native_upstream", lambda: "http://127.0.0.1:4100"
    )
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "done"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 10, "output_tokens": 4},
            },
        )

    backend = _NativeAnthropicPassthroughBackend(
        agconfig(llmconfig(provider="harness_default"), agentconfig(harness="claude_code"))
    )
    _mock_clients(monkeypatch, backend, handler)

    raw_body = {
        "model": "claude-opus-5-5",
        "max_tokens": 1024,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "original tool output"}]}
        ],
    }
    raw_headers = {
        "Authorization": "Bearer sk-ant-oat01-live",
        "anthropic-beta": "oauth-2025-04-20",
        "x-agency-token": "local-token",
    }
    agency_req = anthropic_request_to_agency(raw_body, raw_headers, {"beta": "true"})

    # Verify OAuth token never enters MessageStore, then apply a block patch.
    store = MessageStore()
    hashes = store.add_messages(agency_req["messages"])
    assert "sk-ant-oat01-live" not in json.dumps(agency_req)
    for msg_hash in hashes:
        for block_hash, payload in store.payloads(msg_hash):
            if payload.get("text") == "original tool output":
                replacement = store.add_block(
                    MessageBlock("user", {"type": "text", "text": "compacted"})
                )
                store.add_patch(block_hash, [replacement])
    patched_req = {"messages": store.materialize(hashes)}

    with native_auth_context(extract_native_auth_headers(raw_headers)):
        result = backend.dispatch(patched_req)

    assert captured["url"] == "http://127.0.0.1:4100/v1/messages?beta=true"
    assert captured["headers"]["authorization"] == "Bearer sk-ant-oat01-live"
    assert captured["headers"]["anthropic-beta"] == "oauth-2025-04-20"
    assert "x-agency-token" not in captured["headers"]
    assert captured["body"]["messages"][0]["content"][0]["text"] == "compacted"
    assert result["message"]["blocks"][0]["text"] == "done"
    assert result["usage"]["prompt_tokens"] == 10
    assert result["usage"]["completion_tokens"] == 4


@pytest.mark.anyio
async def test_claude_native_stream_and_error_and_passthrough_http(monkeypatch):
    monkeypatch.setattr(
        native_backend, "resolve_claude_native_upstream", lambda: "http://127.0.0.1:4101"
    )
    sse_payload = (
        'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":7}}}\n\n'
        'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
        'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}\n\n'
        'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
        'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}\n\n'
    ).encode()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/messages/count_tokens":
            assert request.headers["authorization"] == "Bearer tok"
            return httpx.Response(
                200, json={"input_tokens": 42}, headers={"set-cookie": "secret=1"}
            )
        if request.headers.get("x-force-err") == "1":
            return httpx.Response(
                429,
                json={
                    "type": "error",
                    "error": {"type": "rate_limit_error", "message": "slow down"},
                },
                headers={"retry-after": "5", "set-cookie": "secret=2"},
            )
        return httpx.Response(
            200, content=sse_payload, headers={"content-type": "text/event-stream"}
        )

    backend = _NativeAnthropicPassthroughBackend(
        agconfig(llmconfig(provider="harness_default"), agentconfig(harness="claude_code"))
    )
    _mock_clients(monkeypatch, backend, handler)

    agency_req = anthropic_request_to_agency(
        {
            "model": "claude-opus-5-5",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
        },
        {"Authorization": "Bearer tok"},
    )
    with native_auth_context({"Authorization": "Bearer tok"}):
        items = list(backend.dispatch_stream(agency_req))
    assert any(i.get("type") == "block_delta" and i.get("text") == "hi" for i in items)
    assert any(i.get("type") == "usage" and i["usage"]["prompt_tokens"] == 7 for i in items)

    # Error passthrough strips credential response headers.
    err_req = anthropic_request_to_agency(
        {
            "model": "claude-opus-5-5",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
        },
        {"x-force-err": "1"},
    )
    with native_auth_context({"Authorization": "Bearer tok"}):
        with pytest.raises(NativeUpstreamError) as exc_info:
            backend.dispatch(err_req)
    assert exc_info.value.status_code == 429
    assert exc_info.value.transient is True
    assert exc_info.value.provider_headers.get("retry-after") == "5"
    assert "set-cookie" not in exc_info.value.provider_headers

    # Auxiliary passthrough_http allows /v1/... and blocks path traversal.
    status, headers, body = await backend.passthrough_http(
        "POST",
        "/v1/messages/count_tokens",
        headers={"content-type": "application/json"},
        content=b"{}",
        native_auth_headers={"Authorization": "Bearer tok"},
    )
    assert status == 200
    assert json.loads(body) == {"input_tokens": 42}
    assert "set-cookie" not in headers

    bad_status, _, _ = await backend.passthrough_http("GET", "/v1/../secret")
    assert bad_status == 404


@pytest.mark.anyio
async def test_codex_native_dispatch_stream_routing_ws_and_passthrough(monkeypatch, tmp_path):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    captured = []

    sse_payload = (
        'data: {"type":"response.completed","response":{"id":"resp_1","status":"completed",'
        '"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}],'
        '"usage":{"input_tokens":12,"output_tokens":5,"total_tokens":17}}}\n\n'
    ).encode()

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append((str(request.url), dict(request.headers)))
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "gpt-6"}]})
        if request.method == "POST" and json.loads(request.content).get("stream"):
            return httpx.Response(
                200, content=sse_payload, headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(
            200,
            headers={"x-codex-usage-remaining": "80", "set-cookie": "drop"},
            json={
                "id": "resp_1",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "ok"}],
                    }
                ],
                "usage": {"input_tokens": 12, "output_tokens": 5, "total_tokens": 17},
            },
        )

    backend = _NativeResponsesPassthroughBackend(
        agconfig(llmconfig(provider="harness_default"), agentconfig(harness="codex"))
    )
    _mock_clients(monkeypatch, backend, handler)

    # ChatGPT account header routes to chatgpt.com/backend-api/codex.
    req = responses_request_to_agency(
        {"model": "gpt-6", "input": "hello"},
        {"Authorization": "Bearer oauth", "ChatGPT-Account-Id": "acct_1"},
    )
    with native_auth_context({"Authorization": "Bearer oauth", "ChatGPT-Account-Id": "acct_1"}):
        res = backend.dispatch(req)
        stream_items = list(backend.dispatch_stream(req))
    assert captured[0][0] == "https://chatgpt.com/backend-api/codex/responses"
    assert captured[0][1]["chatgpt-account-id"] == "acct_1"
    assert res["provider_headers"]["x-codex-usage-remaining"] == "80"
    assert "set-cookie" not in res["provider_headers"]
    assert res["usage"]["total_tokens"] == 17
    assert any(i.get("type") == "usage" and i["usage"]["total_tokens"] == 17 for i in stream_items)

    # ws_upstream_target switches https -> wss and honors account header.
    assert (
        backend.ws_upstream_target({"ChatGPT-Account-Id": "acct_1"}, "/v1/responses")
        == "wss://chatgpt.com/backend-api/codex/responses"
    )
    # Missing ChatGPT-Account-Id still stays on ChatGPT Codex, never api.openai.com.
    assert (
        backend.ws_upstream_target({"Authorization": "Bearer oauth"}, "/v1/responses")
        == "wss://chatgpt.com/backend-api/codex/responses"
    )

    # Auxiliary passthrough_http supports /v1/models and rejects unknown routes.
    status, _, body = await backend.passthrough_http(
        "GET",
        "/v1/models",
        native_auth_headers={"Authorization": "Bearer oauth", "ChatGPT-Account-Id": "acct_1"},
    )
    assert status == 200
    assert json.loads(body) == {"data": [{"id": "gpt-6"}]}
    assert captured[-1][0] == "https://chatgpt.com/backend-api/codex/models"

    bad_status, _, _ = await backend.passthrough_http("GET", "/v1/admin")
    assert bad_status == 404


@pytest.mark.anyio
async def test_native_backends_reject_upstream_redirects(monkeypatch, tmp_path):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    def redirect_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "https://evil.example/steal"})

    claude = _NativeAnthropicPassthroughBackend(
        agconfig(llmconfig(provider="harness_default"), agentconfig(harness="claude_code"))
    )
    _mock_clients(monkeypatch, claude, redirect_handler)
    claude_req = anthropic_request_to_agency(
        {
            "model": "claude-opus-5-5",
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "hi"}],
        },
        {"Authorization": "Bearer tok"},
    )
    with native_auth_context({"Authorization": "Bearer tok"}):
        with pytest.raises(NativeUpstreamError) as exc_info:
            claude.dispatch(claude_req)
        assert exc_info.value.status_code == 502
        with pytest.raises(NativeUpstreamError) as stream_exc:
            list(claude.dispatch_stream(claude_req))
        assert stream_exc.value.status_code == 502
    pt_status, pt_headers, _ = await claude.passthrough_http("POST", "/v1/messages/count_tokens")
    assert pt_status == 502
    assert "location" not in pt_headers

    codex = _NativeResponsesPassthroughBackend(
        agconfig(llmconfig(provider="harness_default"), agentconfig(harness="codex"))
    )
    _mock_clients(monkeypatch, codex, redirect_handler)
    codex_req = responses_request_to_agency(
        {"model": "gpt-6", "input": "hi"},
        {"Authorization": "Bearer oauth", "ChatGPT-Account-Id": "acct_1"},
    )
    with native_auth_context({"Authorization": "Bearer oauth", "ChatGPT-Account-Id": "acct_1"}):
        with pytest.raises(NativeUpstreamError) as exc_info:
            codex.dispatch(codex_req)
        assert exc_info.value.status_code == 502
        with pytest.raises(NativeUpstreamError) as stream_exc:
            list(codex.dispatch_stream(codex_req))
        assert stream_exc.value.status_code == 502
    pt_status, pt_headers, _ = await codex.passthrough_http("GET", "/v1/models")
    assert pt_status == 502
    assert "location" not in pt_headers


class _FakeLinesResponse:
    def __init__(self, lines):
        self._lines = list(lines)

    def iter_lines(self):
        return iter(self._lines)


class _CountingCloseOwner:
    def __init__(self):
        self.exits = 0

    def __exit__(self, exc_type, exc, tb):
        self.exits += 1


class _CountingCloseClient:
    def __init__(self):
        self.closes = 0

    def close(self):
        self.closes += 1


def test_raw_sse_streams_handle_multiline_eof_done_and_idempotent_close():
    from agency.llm.native_backend import AnthropicRawSseStream, _ResponsesRawSseStream

    anthropic_lines = [
        "event: content_block_delta",
        'data: {"type": "content_block_delta",',
        'data:  "index": 0, "delta": {"type": "text_delta", "text": "hi"}}',
        "",
        "data: [DONE]",
        "",
        "event: message_stop",
        'data: {"type": "message_stop"}',  # final frame without trailing blank line
    ]
    owner_a, client_a = _CountingCloseOwner(), _CountingCloseClient()
    stream_a = AnthropicRawSseStream(_FakeLinesResponse(anthropic_lines), owner_a, client_a)
    assert list(stream_a) == [
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "hi"},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    stream_a.close()
    stream_a.close()
    assert owner_a.exits == 1
    assert client_a.closes == 1

    responses_lines = [
        "event: response.completed",
        'data: {"type": "response.completed",',
        'data:  "response": {"id": "resp_1", "status": "completed", "output": []}}',
        "",
        "data: [DONE]",
        "",
        'data: {"type": "response.output_text.delta", "delta": "tail"}',  # no trailing blank line
    ]
    owner_r, client_r = _CountingCloseOwner(), _CountingCloseClient()
    stream_r = _ResponsesRawSseStream(_FakeLinesResponse(responses_lines), owner_r, client_r)
    assert list(stream_r) == [
        {
            "type": "response.completed",
            "response": {"id": "resp_1", "status": "completed", "output": []},
        },
        {"type": "response.output_text.delta", "delta": "tail"},
    ]
    stream_r.close()
    stream_r.close()
    assert owner_r.exits == 1
    assert client_r.closes == 1

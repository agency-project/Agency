"""Unit tests for credential hygiene and harness_default LLM backends."""

from __future__ import annotations


import httpx
import pytest

from agency.configs.agconfig import agconfig, agentconfig, llmconfig
from agency.llm.agllm import agllm
from agency.llm.anthropic_translator import request_to_agency as anthropic_request_to_agency
from agency.llm.message_store import (
    CREDENTIAL_HEADER_NAMES,
    extract_native_auth_headers,
    forwardable_headers,
)
from agency.llm.harness_default import (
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
        "authorization": "Bearer sk-ant-oat01-secret",
        "chatgpt-account-id": "acct_secret",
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


@pytest.mark.anyio
async def test_harness_default_backends_reject_upstream_redirects(monkeypatch, tmp_path):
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
    def __init__(self, response):
        self.response = response
        self.exits = 0

    def __enter__(self):
        return self.response

    def __exit__(self, exc_type, exc, tb):
        self.exits += 1


class _CountingCloseClient:
    def __init__(self):
        self.closes = 0

    def close(self):
        self.closes += 1


def test_raw_sse_streams_handle_multiline_eof_done_and_idempotent_close():
    from agency.llm.harness_default import _json_object
    from agency.llm.sse import open_sse_stream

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
    owner_a = _CountingCloseOwner(_FakeLinesResponse(anthropic_lines))
    client_a = _CountingCloseClient()
    stream_a = open_sse_stream(client_a, owner_a, decode=_json_object)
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
    owner_r = _CountingCloseOwner(_FakeLinesResponse(responses_lines))
    client_r = _CountingCloseClient()
    stream_r = open_sse_stream(client_r, owner_r)
    assert list(stream_r) == [
        (
            "response.completed",
            {
                "type": "response.completed",
                "response": {"id": "resp_1", "status": "completed", "output": []},
            },
        ),
        (None, {"type": "response.output_text.delta", "delta": "tail"}),
    ]
    stream_r.close()
    stream_r.close()
    assert owner_r.exits == 1
    assert client_r.closes == 1

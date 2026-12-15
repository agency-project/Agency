"""Tests for Claude Code interactive subscription mode (harness_default) and translator parity."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agency.configs.agconfig import agconfig, agentconfig, dataloggerconfig, llmconfig
from agency.engine.host_servers.llm_handler_server import LlmHandlerServer
from agency.harness.adapters.base import AdapterRuntime
from agency.harness.adapters.claude_code import ClaudeCodeAdapter, _merge_anthropic_custom_headers
from agency.harness.clients.host_services_client import HostServicesClient
from agency.harness.native_auth import AGENCY_NATIVE_TOKEN_HEADER, NATIVE_PROVIDER
from agency.harness.protocol import ATTEMPT_TOKEN_HEADER
from agency.llm.anthropic_translator import native_result_to_agency, native_stream_to_agency
from agency.llm.message_store import MessageBlock
from agency.llm.usage_tracker import LlmUsageTracker
from agency.observability.agdatalogger import agDataLogger


def _start_uds_host(uds_path: Path, server: LlmHandlerServer, *, attempt_token: str):
    root = FastAPI()

    @root.middleware("http")
    async def fence(request, call_next):
        if request.headers.get(ATTEMPT_TOKEN_HEADER) != attempt_token:
            from fastapi.responses import JSONResponse

            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return await call_next(request)

    root.mount("/llm", server.build_app())
    uv = uvicorn.Server(uvicorn.Config(root, uds=str(uds_path), log_level="error"))
    thread = threading.Thread(target=uv.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline and not uv.started:
        time.sleep(0.01)
    assert uv.started
    return uv, thread


def _stop_uds_host(uv: uvicorn.Server, thread: threading.Thread) -> None:
    uv.should_exit = True
    thread.join(timeout=10.0)


def test_merge_anthropic_custom_headers_preserves_unrelated_and_rejects_conflict():
    assert _merge_anthropic_custom_headers(None, "tok-1") == f"{AGENCY_NATIVE_TOKEN_HEADER}: tok-1"
    merged = _merge_anthropic_custom_headers("X-Custom: abc\nX-Other: def\n", "tok-1")
    assert merged.splitlines() == [
        "X-Custom: abc",
        "X-Other: def",
        f"{AGENCY_NATIVE_TOKEN_HEADER}: tok-1",
    ]
    # Identical existing local token is accepted without duplication.
    same = _merge_anthropic_custom_headers(
        f"X-Custom: abc\n{AGENCY_NATIVE_TOKEN_HEADER}: tok-1", "tok-1"
    )
    assert same.splitlines() == ["X-Custom: abc", f"{AGENCY_NATIVE_TOKEN_HEADER}: tok-1"]
    # Conflicting local token is rejected.
    with pytest.raises(ValueError, match="conflicting"):
        _merge_anthropic_custom_headers(f"{AGENCY_NATIVE_TOKEN_HEADER}: wrong", "tok-1")


def test_claude_native_cli_mode_overlay_preserves_home_settings_and_omits_model_and_keys(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "X-User-Header: keep-me")
    cfg = agconfig(
        llmconfig(provider=NATIVE_PROVIDER),
        agentconfig(
            harness="claude_code",
            cli_mode=True,
            cli_arguments=["--settings", '{"customFlag": true}', "--resume", "sess-1"],
        ),
    )
    adapter = ClaudeCodeAdapter(cfg)
    runtime = AdapterRuntime(
        agconfig=cfg,
        model="",
        engine_name="claude",
        harness_base_url="http://127.0.0.1:4321",
        token="local-tok-abc",
        syscall_policy=None,
    )
    monkeypatch.setattr(adapter, "binary", lambda: "/usr/bin/claude")
    launch = adapter.prepare_cli_mode(runtime)
    try:
        # No forced --model; caller --settings merged with Agency permission hooks; CLI args kept.
        assert "--model" not in launch.argv
        assert "--resume" in launch.argv
        assert "sess-1" in launch.argv
        idx = launch.argv.index("--settings")
        merged_settings = json.loads(launch.argv[idx + 1])
        assert merged_settings["customFlag"] is True
        assert "PreToolUse" in merged_settings["hooks"]
        assert "PostToolUse" in merged_settings["hooks"]

        # Loopback base URL + merged custom headers; no API key or bearer token injected.
        assert launch.env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:4321"
        assert launch.env["ANTHROPIC_CUSTOM_HEADERS"].splitlines() == [
            "X-User-Header: keep-me",
            f"{AGENCY_NATIVE_TOKEN_HEADER}: local-tok-abc",
        ]
        assert "ANTHROPIC_API_KEY" not in launch.env
        assert "ANTHROPIC_AUTH_TOKEN" not in launch.env
    finally:
        launch.cleanup()


def test_anthropic_native_translator_preserves_extra_block_fields_and_nonzero_stream_usage():
    # 1. Extra provider field on text, thinking, and tool_use blocks survives JSON and SSE.
    raw_json = {
        "id": "msg_extra_1",
        "type": "message",
        "role": "assistant",
        "content": [
            {"type": "text", "text": "hello", "x_provider_tag": "keep-json"},
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "Bash",
                "input": {"command": "echo hi"},
                "cache_control": {"type": "ephemeral"},
            },
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 12, "output_tokens": 5},
    }
    res = native_result_to_agency(raw_json)
    text_block = res["message"]["blocks"][0]
    tool_block = res["message"]["blocks"][1]
    assert text_block["x_provider_tag"] == "keep-json"
    assert tool_block["cache_control"] == {"type": "ephemeral"}

    # 2. Stream reporting 12 input tokens followed by a 0 update keeps 12 (matches SDK path),
    # and preserves extra provider fields on content_block_start.
    stream_events = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_stream_1",
                    "model": "claude-opus-5-5",
                    "usage": {"input_tokens": 12, "output_tokens": 1},
                },
            },
        ),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "text",
                    "text": "",
                    "x_provider_tag": "keep-stream",
                },
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "streamed"},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"input_tokens": 0, "output_tokens": 5},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    deltas = list(native_stream_to_agency(stream_events, metadata_block_index=99))
    assert any(
        d.get("type") == "block_delta"
        and d.get("block_type") == "text"
        and d.get("x_provider_tag") == "keep-stream"
        for d in deltas
    )
    usage_item = [d for d in deltas if d.get("type") == "usage"][-1]
    assert usage_item["usage"]["input_tokens"] == 12
    assert usage_item["usage"]["prompt_tokens"] == 12
    assert usage_item["usage"]["completion_tokens"] == 5
    assert usage_item["usage"]["total_tokens"] == 17


def test_claude_native_end_to_end_json_sse_patch_count_tokens_and_metadata(
    tmp_path: Path, monkeypatch
):
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    cfg = agconfig(
        llmconfig(provider=NATIVE_PROVIDER),
        agentconfig(harness="claude_code", cli_mode=True),
        dataloggerconfig(db_path=str(tmp_path / "claude_e2e.db")),
    )
    logger = agDataLogger(cfg, default_name="claude-e2e")
    logger.start()
    server = LlmHandlerServer(cfg, logger, LlmUsageTracker())

    # Register a real MessageStore patch pass on the host during _prepare_request.
    orig_prepare = server._prepare_request

    def patching_prepare(request, **kwargs):
        prepared = orig_prepare(request, **kwargs)
        hashes = server._message_store.add_messages(prepared["messages"])
        for msg_hash in hashes:
            for block_hash, payload in server._message_store.payloads(msg_hash):
                if payload.get("text") == "original secret-free prompt":
                    rep = server._message_store.add_block(
                        MessageBlock("user", {"type": "text", "text": "patched by agency"})
                    )
                    server._message_store.add_patch(block_hash, [rep])
        prepared["messages"] = server._message_store.materialize(hashes)
        return prepared

    server._prepare_request = patching_prepare  # type: ignore[method-assign]

    upstream_calls: list[dict] = []

    def upstream_handler(request: httpx.Request) -> httpx.Response:
        raw_body = json.loads(request.content) if request.content else {}
        upstream_calls.append(
            {
                "method": request.method,
                "url": str(request.url),
                "headers": dict(request.headers),
                "body": raw_body,
            }
        )
        if request.url.path == "/v1/messages/count_tokens":
            return httpx.Response(
                200,
                json={"input_tokens": 77},
                headers={"anthropic-ratelimit-requests-remaining": "99", "set-cookie": "drop=1"},
            )
        resp_headers = {
            "anthropic-ratelimit-tokens-remaining": "8800",
            "set-cookie": "drop=2",
        }
        if raw_body.get("stream"):
            sse = (
                'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_sse_1","model":"claude-opus-5-5","usage":{"input_tokens":12,"output_tokens":1}}}\n\n'
                'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":"","x_provider_tag":"sse-tag"}}\n\n'
                'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"stream reply"}}\n\n'
                'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
                'event: content_block_start\ndata: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_9","name":"Bash","input":{}}}\n\n'
                'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"command\\":\\"echo ok\\"}"}}\n\n'
                'event: content_block_stop\ndata: {"type":"content_block_stop","index":1}\n\n'
                'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"input_tokens":0,"output_tokens":9}}\n\n'
                'event: message_stop\ndata: {"type":"message_stop"}\n\n'
            ).encode()
            return httpx.Response(
                200,
                content=sse,
                headers={**resp_headers, "content-type": "text/event-stream"},
            )
        return httpx.Response(
            200,
            json={
                "id": "msg_json_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": [
                    {"type": "text", "text": "json reply", "x_provider_tag": "json-tag"},
                ],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 15, "output_tokens": 4},
            },
            headers=resp_headers,
        )

    monkeypatch.setattr(
        server._backend,
        "_client",
        lambda _url: httpx.Client(transport=httpx.MockTransport(upstream_handler)),
    )
    monkeypatch.setattr(
        server._backend,
        "_aux_client",
        lambda _url: httpx.AsyncClient(transport=httpx.MockTransport(upstream_handler)),
    )

    uds_path = tmp_path / "host.sock"
    uv, thread = _start_uds_host(uds_path, server, attempt_token="attempt-secret")
    router = HostServicesClient(str(uds_path))
    router.register_attempt_token("attempt-secret", local_token="local-tok-99")

    adapter = ClaudeCodeAdapter(cfg)
    app = FastAPI()
    adapter.register(app, router)
    cli_client = TestClient(app)

    cli_headers = {
        "Authorization": "Bearer sk-ant-oat01-synth-live",
        AGENCY_NATIVE_TOKEN_HEADER: "local-tok-99",
        "anthropic-beta": "claude-code-20250219,oauth-2025-04-20",
        "anthropic-version": "2023-06-01",
    }
    payload = {
        "model": "claude-opus-5-5",
        "max_tokens": 256,
        "system": [{"type": "text", "text": "Claude Code attribution header"}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "original secret-free prompt"}]}
        ],
    }

    try:
        # Missing/wrong local token or missing provider auth is rejected with 401.
        assert cli_client.post("/v1/messages", json=payload).status_code == 401
        assert (
            cli_client.post(
                "/v1/messages",
                json=payload,
                headers={AGENCY_NATIVE_TOKEN_HEADER: "local-tok-99"},
            ).status_code
            == 401
        )
        assert upstream_calls == []

        # 1. Non-streaming JSON turn with real MessageStore patch + metadata + headers.
        r_json = cli_client.post("/v1/messages?beta=true", json=payload, headers=cli_headers)
        assert r_json.status_code == 200
        assert r_json.headers.get("anthropic-ratelimit-tokens-remaining") == "8800"
        assert "set-cookie" not in {k.lower() for k in r_json.headers}
        body_json = r_json.json()
        assert body_json["id"] == "msg_json_1"
        assert body_json["content"][0]["text"] == "json reply"
        assert body_json["content"][0]["x_provider_tag"] == "json-tag"

        call1 = upstream_calls[-1]
        assert call1["url"] == "https://api.anthropic.com/v1/messages?beta=true"
        assert call1["headers"]["authorization"] == "Bearer sk-ant-oat01-synth-live"
        assert call1["headers"]["anthropic-beta"] == "claude-code-20250219,oauth-2025-04-20"
        assert call1["headers"]["anthropic-version"] == "2023-06-01"
        assert AGENCY_NATIVE_TOKEN_HEADER not in call1["headers"]
        assert call1["body"]["system"][0]["text"] == "Claude Code attribution header"
        assert call1["body"]["messages"][0]["content"][0]["text"] == "patched by agency"

        # 2. Streaming SSE turn with real MessageStore patch, tool_use, extra block field,
        # non-zero usage preservation, and response headers.
        r_sse = cli_client.post(
            "/v1/messages?beta=true",
            json={**payload, "stream": True},
            headers=cli_headers,
        )
        assert r_sse.status_code == 200
        assert r_sse.headers.get("anthropic-ratelimit-tokens-remaining") == "8800"
        assert "set-cookie" not in {k.lower() for k in r_sse.headers}
        assert "x_provider_tag" in r_sse.text
        assert "sse-tag" in r_sse.text
        assert "toolu_9" in r_sse.text
        assert '"input_tokens": 12' in r_sse.text or '"input_tokens":12' in r_sse.text
        assert (
            upstream_calls[-1]["body"]["messages"][0]["content"][0]["text"] == "patched by agency"
        )

        # 3. Token counting forwards through authenticated host native_http without recording.
        r_count = cli_client.post(
            "/v1/messages/count_tokens",
            json={"model": "claude-opus-5-5", "messages": payload["messages"]},
            headers=cli_headers,
        )
        assert r_count.status_code == 200
        assert r_count.json() == {"input_tokens": 77}
        assert upstream_calls[-1]["url"] == "https://api.anthropic.com/v1/messages/count_tokens"
        assert upstream_calls[-1]["headers"]["authorization"] == "Bearer sk-ant-oat01-synth-live"
        assert AGENCY_NATIVE_TOKEN_HEADER not in upstream_calls[-1]["headers"]
    finally:
        router.close()
        server.stop()
        _stop_uds_host(uv, thread)
        logger.stop()

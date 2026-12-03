"""Tests for shared credential hygiene and native-auth passthrough backends."""

from __future__ import annotations

import base64
import json
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from fastapi.testclient import TestClient

from agency.configs.agconfig import agconfig, agentconfig, dataloggerconfig, llmconfig
from agency.engine.host_servers.llm_handler_server import LlmHandlerServer
from agency.llm.agllm import agllm
from agency.llm.anthropic_native import request_to_agency as anthropic_request_to_agency
from agency.llm.message_store import (
    MessageBlock,
    extract_native_auth_headers,
    forwardable_headers,
)
from agency.llm.native_passthrough import (
    _NativeAnthropicPassthroughBackend,
    _NativeResponsesPassthroughBackend,
)
from agency.llm.responses_native import context_from_request as responses_context_from_request
from agency.llm.usage_tracker import LlmUsageTracker
from agency.observability.agdatalogger import agDataLogger


class _FakeUpstream:
    """Minimal local HTTP server recording incoming requests and returning scripted responses."""

    def __init__(self, handler_fn):
        self.received: list[dict] = []
        self._handler_fn = handler_fn
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                pass

            def _handle(self):
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length else b""
                record = {
                    "method": self.command,
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": raw,
                }
                parent.received.append(record)
                status, resp_headers, body = parent._handler_fn(record)
                self.send_response(status)
                for key, value in resp_headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_POST = _handle
            do_GET = _handle

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def test_credential_headers_are_stripped_across_native_projections():
    raw_headers = {
        "Authorization": "Bearer secret-oauth-token",
        "x-api-key": "sk-ant-secret",
        "api-key": "sk-alt-secret",
        "ChatGPT-Account-Id": "acct_secret_123",
        "OpenAI-Organization": "org-secret",
        "OpenAI-Project": "proj-secret",
        "Cookie": "session=secret",
        "Proxy-Authorization": "Basic c2VjcmV0",
        "x-agency-token": "agency-local-secret",
        "x-agency-attempt-token": "agency-attempt-secret",
        "anthropic-beta": "claude-code-20250219",
        "anthropic-version": "2023-06-01",
        "openai-beta": "responses=v1",
    }

    safe = forwardable_headers(raw_headers)
    assert safe == {
        "anthropic-beta": "claude-code-20250219",
        "anthropic-version": "2023-06-01",
        "openai-beta": "responses=v1",
    }

    auth_only = extract_native_auth_headers(raw_headers)
    assert auth_only["Authorization"] == "Bearer secret-oauth-token"
    assert auth_only["x-api-key"] == "sk-ant-secret"
    assert auth_only["ChatGPT-Account-Id"] == "acct_secret_123"
    assert "Proxy-Authorization" not in auth_only
    assert "x-agency-token" not in auth_only
    assert "x-agency-attempt-token" not in auth_only

    anth = anthropic_request_to_agency(
        {
            "model": "claude-sonnet-4-6",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hi"}],
        },
        headers=raw_headers,
    )
    resp = responses_context_from_request(
        {"model": "gpt-5", "input": [{"role": "user", "content": "hi"}]},
        headers=raw_headers,
    )
    for blob in (json.dumps(anth), json.dumps(resp)):
        for secret in (
            "secret-oauth-token",
            "sk-ant-secret",
            "sk-alt-secret",
            "acct_secret_123",
            "org-secret",
            "proj-secret",
            "agency-local-secret",
            "agency-attempt-secret",
        ):
            assert secret not in blob


def test_agllm_for_config_selects_native_passthrough_backends(tmp_path, monkeypatch):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "empty-codex"))
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    claude_cfg = agconfig(llmconfig(auth_mode="native"), agentconfig(harness="claude_code"))
    claude_backend = agllm.for_config(claude_cfg)
    assert isinstance(claude_backend, _NativeAnthropicPassthroughBackend)
    assert claude_backend.fetch_context_limit() is None

    codex_cfg = agconfig(llmconfig(auth_mode="native"), agentconfig(harness="codex"))
    codex_backend = agllm.for_config(codex_cfg)
    assert isinstance(codex_backend, _NativeResponsesPassthroughBackend)
    assert codex_backend.fetch_context_limit() is None


def test_claude_native_passthrough_streams_records_patches_and_keeps_credentials_out_of_disk(
    tmp_path,
):
    secrets = ["oauth-claude-secret-999", "sk-ant-secret-888", "cookie-secret-777"]
    sse_payload = (
        "event: message_start\n"
        'data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant",'
        '"model":"claude-sonnet-4-6","content":[],"usage":{"input_tokens":12,"output_tokens":0}}}\n\n'
        "event: content_block_start\n"
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
        "event: content_block_delta\n"
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}\n\n'
        "event: content_block_stop\n"
        'data: {"type":"content_block_stop","index":0}\n\n'
        "event: content_block_start\n"
        'data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"Bash","input":{}}}\n\n'
        "event: content_block_delta\n"
        'data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"cmd\\":\\"ls\\"}"}}\n\n'
        "event: content_block_stop\n"
        'data: {"type":"content_block_stop","index":1}\n\n'
        "event: message_delta\n"
        'data: {"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"output_tokens":7}}\n\n'
        "event: message_stop\n"
        'data: {"type":"message_stop"}\n\n'
    ).encode()

    def handle(req):
        if req["path"].startswith("/v1/messages/count_tokens"):
            return 200, {"content-type": "application/json"}, b'{"input_tokens":42}'
        if req["headers"].get("authorization") == "Bearer expired-token":
            return (
                401,
                {"content-type": "application/json", "x-request-id": "req_401"},
                b'{"type":"error","error":{"type":"authentication_error","message":"expired"}}',
            )
        return 200, {"content-type": "text/event-stream", "request-id": "req_ok"}, sse_payload

    upstream = _FakeUpstream(handle)
    db_path = tmp_path / "claude_native.sqlite3"
    cfg = agconfig(
        llmconfig(auth_mode="native"),
        agentconfig(harness="claude_code"),
        dataloggerconfig(db_path=str(db_path)),
    )
    logger = agDataLogger(agconfig=cfg, default_name="claude")
    logger.start()
    server = LlmHandlerServer(cfg, logger, LlmUsageTracker())
    server._backend._api_base_url = upstream.base_url
    client = TestClient(server.build_app())

    try:
        # Context limit stays None so native CLI keeps its own window.
        assert client.get("/context_limit").json() == {"context_limit": None}

        # 1) Streaming /v1/messages with native bearer + cookie headers.
        raw_req = {
            "model": "claude-sonnet-4-6",
            "max_tokens": 128,
            "messages": [{"role": "user", "content": "run ls"}],
        }
        agency_ctx = anthropic_request_to_agency(
            raw_req,
            headers={
                "Authorization": f"Bearer {secrets[0]}",
                "x-api-key": secrets[1],
                "Cookie": f"sid={secrets[2]}",
                "anthropic-beta": "claude-code-20250219",
            },
            query_params={"beta": "true"},
        )
        # Verify MessageStore patching applies seamlessly to native requests.
        msg_hashes = server.message_store.add_messages(agency_ctx["messages"])
        user_msg_hash = next(h for h in msg_hashes if server.message_store.role(h) == "user")
        user_block_hash = server.message_store.payloads(user_msg_hash)[0][0]
        patched_block_hash = server.message_store.add_block(
            MessageBlock("user", {"type": "text", "index": 0, "text": "run ls -la"})
        )
        server.message_store.add_patch(user_block_hash, [patched_block_hash])

        resp = client.post(
            "/dispatch",
            json={
                **agency_ctx,
                "stream": True,
                "native_auth_headers": {
                    "Authorization": f"Bearer {secrets[0]}",
                    "x-api-key": secrets[1],
                    "Cookie": f"sid={secrets[2]}",
                },
            },
        )
        assert resp.status_code == 200
        items = [json.loads(line) for line in resp.text.splitlines() if line]
        done = items[-1]
        assert done["type"] == "done"
        assert done["stop_reason"] == "tool_use"
        block_types = [b["type"] for b in done["message"]["blocks"]]
        assert "text" in block_types
        assert "tool_use" in block_types

        # Upstream received native auth headers + patched message text + beta query/header.
        sent = upstream.received[-1]
        assert sent["path"] == "/v1/messages?beta=true"
        assert sent["headers"]["authorization"] == f"Bearer {secrets[0]}"
        assert sent["headers"]["x-api-key"] == secrets[1]
        assert sent["headers"]["anthropic-beta"] == "claude-code-20250219"
        sent_body = json.loads(sent["body"])
        assert sent_body["messages"][0]["content"] == "run ls -la"

        # 2) 401 passes straight back without retry.
        count_before = len(upstream.received)
        err_resp = client.post(
            "/dispatch",
            json={
                **agency_ctx,
                "stream": True,
                "native_auth_headers": {"Authorization": "Bearer expired-token"},
            },
        )
        assert err_resp.status_code == 401
        assert len(upstream.received) == count_before + 1
        err_json = err_resp.json()["error"]
        assert err_json["provider_error"]["error"]["type"] == "authentication_error"
        assert err_json["provider_headers"]["x-request-id"] == "req_401"

        # 3) /native_passthrough forwards /v1/messages/count_tokens with in-memory auth.
        ct_body = json.dumps({"model": "claude-sonnet-4-6", "messages": []}).encode()
        ct_resp = client.post(
            "/native_passthrough",
            json={
                "method": "POST",
                "path": "/v1/messages/count_tokens",
                "query": "",
                "headers": {"anthropic-version": "2023-06-01"},
                "native_auth_headers": {"Authorization": f"Bearer {secrets[0]}"},
                "body_b64": base64.b64encode(ct_body).decode("ascii"),
            },
        )
        assert ct_resp.status_code == 200
        assert ct_resp.json() == {"input_tokens": 42}
        assert upstream.received[-1]["headers"]["authorization"] == f"Bearer {secrets[0]}"

        # Disallowed path on /native_passthrough returns 404.
        bad_resp = client.post(
            "/native_passthrough",
            json={"method": "GET", "path": "/v1/organizations", "query": "", "headers": {}},
        )
        assert bad_resp.status_code == 404

        logger.stop()
        # Credential hygiene sweep across SQLite and in-memory transcripts.
        db_bytes = db_path.read_bytes()
        transcript_text = json.dumps(server.get_all_transcripts())
        for secret in secrets + ["expired-token"]:
            assert secret.encode() not in db_bytes
            assert secret not in transcript_text
        # Confirm exchange, blocks, and patch were recorded into SQLite.
        with sqlite3.connect(db_path) as conn:
            exchanges = conn.execute(
                "SELECT COUNT(DISTINCT call_label) FROM per_exchange_messages"
            ).fetchone()[0]
            block_count = conn.execute("SELECT COUNT(*) FROM message_block_lookup").fetchone()[0]
            patch_count = conn.execute("SELECT COUNT(*) FROM message_patch_lookup").fetchone()[0]
        assert exchanges >= 1
        assert block_count >= 2
        assert patch_count >= 1
    finally:
        server.stop()
        upstream.close()


def test_codex_native_passthrough_routes_chatgpt_vs_api_and_strips_credentials(
    tmp_path, monkeypatch
):
    secrets = [
        "codex-bearer-secret-111",
        "acct_chatgpt_secret_222",
        "org-secret-333",
        "proj-secret-444",
    ]
    sse_events = [
        {"type": "response.created", "response": {"id": "resp_1", "status": "in_progress"}},
        {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "status": "completed",
                "output": [
                    {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_1",
                        "name": "shell",
                        "arguments": '{"cmd":"pwd"}',
                        "status": "completed",
                    }
                ],
                "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            },
        },
    ]
    sse_payload = "".join(
        f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n" for ev in sse_events
    ).encode()

    def make_handler(tag):
        def handle(req):
            if req["headers"].get("authorization") == "Bearer expired-codex":
                return 401, {"content-type": "application/json"}, b'{"error":{"message":"invalid"}}'
            if req["path"].endswith("/models"):
                return 200, {"content-type": "application/json"}, json.dumps({"tag": tag}).encode()
            return 200, {"content-type": "text/event-stream", "x-upstream": tag}, sse_payload

        return handle

    api_upstream = _FakeUpstream(make_handler("api"))
    chatgpt_upstream = _FakeUpstream(make_handler("chatgpt"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    db_path = tmp_path / "codex_native.sqlite3"
    cfg = agconfig(
        llmconfig(auth_mode="native"),
        agentconfig(harness="codex"),
        dataloggerconfig(db_path=str(db_path)),
    )
    logger = agDataLogger(agconfig=cfg, default_name="codex")
    logger.start()
    server = LlmHandlerServer(cfg, logger, LlmUsageTracker())
    from agency.harness.native_auth import CodexNativeRouting

    server._backend._routing = CodexNativeRouting(
        api_base_url=f"{api_upstream.base_url}/v1",
        chatgpt_base_url=f"{chatgpt_upstream.base_url}/backend-api/codex",
    )
    client = TestClient(server.build_app())

    try:
        raw_req = {
            "model": "gpt-5.2-codex",
            "instructions": "be helpful",
            "input": [{"role": "user", "content": "pwd"}],
        }
        agency_ctx = responses_context_from_request(
            raw_req,
            headers={
                "Authorization": f"Bearer {secrets[0]}",
                "ChatGPT-Account-Id": secrets[1],
                "OpenAI-Organization": secrets[2],
                "OpenAI-Project": secrets[3],
                "openai-beta": "responses=v1",
            },
        )

        # 1) ChatGPT-Account-Id routes to chatgpt_base_url.
        r1 = client.post(
            "/dispatch",
            json={
                **agency_ctx,
                "stream": True,
                "native_auth_headers": {
                    "Authorization": f"Bearer {secrets[0]}",
                    "ChatGPT-Account-Id": secrets[1],
                    "OpenAI-Organization": secrets[2],
                    "OpenAI-Project": secrets[3],
                },
            },
        )
        assert r1.status_code == 200
        done1 = [json.loads(line) for line in r1.text.splitlines() if line][-1]
        assert done1["stop_reason"] == "tool_calls"
        assert len(chatgpt_upstream.received) == 1
        assert len(api_upstream.received) == 0
        assert chatgpt_upstream.received[0]["path"] == "/backend-api/codex/responses"
        assert chatgpt_upstream.received[0]["headers"]["chatgpt-account-id"] == secrets[1]

        # 2) Without ChatGPT-Account-Id routes to api_base_url.
        r2 = client.post(
            "/dispatch",
            json={
                **agency_ctx,
                "stream": True,
                "native_auth_headers": {"Authorization": f"Bearer {secrets[0]}"},
            },
        )
        assert r2.status_code == 200
        assert len(api_upstream.received) == 1
        assert api_upstream.received[0]["path"] == "/v1/responses"

        # 3) 401 passes straight back without retry.
        r401 = client.post(
            "/dispatch",
            json={
                **agency_ctx,
                "stream": True,
                "native_auth_headers": {"Authorization": "Bearer expired-codex"},
            },
        )
        assert r401.status_code == 401
        assert len(api_upstream.received) == 2

        # 4) Auxiliary /v1/models passthrough respects account-header routing.
        m_resp = client.post(
            "/native_passthrough",
            json={
                "method": "GET",
                "path": "/v1/models",
                "query": "",
                "headers": {},
                "native_auth_headers": {
                    "Authorization": f"Bearer {secrets[0]}",
                    "ChatGPT-Account-Id": secrets[1],
                },
            },
        )
        assert m_resp.status_code == 200
        assert m_resp.json() == {"tag": "chatgpt"}

        logger.stop()
        db_bytes = db_path.read_bytes()
        transcript_text = json.dumps(server.get_all_transcripts())
        for secret in secrets + ["expired-codex"]:
            assert secret.encode() not in db_bytes
            assert secret not in transcript_text
    finally:
        server.stop()
        api_upstream.close()
        chatgpt_upstream.close()

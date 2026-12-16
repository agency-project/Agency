"""End-to-end integration tests for default subscription auth (Claude Code & Codex)
and a managed-config regression through the real adapter routes, host server,
router, and mock HTTP/SSE providers on a real socket.
"""

from __future__ import annotations

import http.server
import json
import socketserver
import sqlite3
import threading
from contextlib import closing
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agency.configs.agconfig import agconfig, agentconfig, dataloggerconfig, llmconfig
from agency.harness.native_auth import (
    AGENCY_NATIVE_TOKEN_HEADER,
    NATIVE_PROVIDER,
)
from agency.llm.message_store import MessageBlock
from tests.product_space import SUBSCRIPTION_HARNESSES
from tests.native_host import native_stack
from agency.observability.agdatalogger import read_llm_exchanges

pytestmark = pytest.mark.timeout(240)


class _MockUpstreamServer:
    """Thread-safe local HTTP/SSE mock provider recording all received requests."""

    def __init__(self, handler_fn):
        self.requests: list[dict] = []
        self._lock = threading.Lock()
        self._handler_fn = handler_fn
        parent = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                pass

            def _dispatch(self, method: str):
                length = int(self.headers.get("Content-Length") or "0")
                raw_body = self.rfile.read(length) if length else b""
                headers = {k.lower(): v for k, v in self.headers.items()}
                record = {
                    "method": method,
                    "path": self.path,
                    "headers": headers,
                    "body": json.loads(raw_body.decode("utf-8")) if raw_body else None,
                }
                with parent._lock:
                    parent.requests.append(record)
                parent._handler_fn(self, record)

            def do_GET(self):  # noqa: N802
                self._dispatch("GET")

            def do_POST(self):  # noqa: N802
                self._dispatch("POST")

        class _TCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
            allow_reuse_address = True

        self._server = _TCPServer(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)


def _anthropic_sse_payload(reply_text: str, *, model: str = "claude-sonnet-4-6") -> bytes:
    events = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_e2e_1",
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": None,
                    "usage": {"input_tokens": 14, "output_tokens": 0},
                },
            },
        ),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": reply_text},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": 6},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events).encode(
        "utf-8"
    )


def _responses_sse_payload(reply_text: str, *, model: str = "gpt-5.4") -> bytes:
    response_obj = {
        "id": "resp_e2e_1",
        "object": "response",
        "status": "completed",
        "model": model,
        "output": [
            {
                "id": "msg_out_1",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": reply_text, "annotations": []}],
            }
        ],
        "usage": {
            "input_tokens": 18,
            "output_tokens": 7,
            "total_tokens": 25,
            "input_tokens_details": {"cached_tokens": 4},
        },
    }
    events = [
        {"type": "response.output_text.delta", "output_index": 0, "delta": reply_text},
        {"type": "response.completed", "response": response_obj},
    ]
    return "".join(f"data: {json.dumps(ev)}\n\n" for ev in events).encode("utf-8")


def _send_sse(handler, payload: bytes, **headers) -> None:
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    for name, value in headers.items():
        handler.send_header(name.replace("_", "-"), value)
    handler.end_headers()
    handler.wfile.write(payload)


@pytest.mark.parametrize("harness", SUBSCRIPTION_HARNESSES)
def test_subscription_patch_usage_and_credential_isolation(
    harness: str, tmp_path: Path, monkeypatch
):
    """A subscription turn and its MessageStore-patched replay, end to end through
    the adapter routes, host server, router and a real-socket provider: the patch
    reaches the provider, usage is logged, and no credential reaches the log DB.
    """
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    local_token = f"local-agency-token-{harness}-secret"
    attempt_token = f"attempt-token-{harness}-secret"
    bearer_secret = (
        "sk-ant-oat01-super-secret-oauth-token"
        if harness == "claude_code"
        else "eyJ-chatgpt-super-secret-bearer-token"
    )
    account_id = "acct_codex_test_99"
    reply_text = f"authoritative-{harness}-reply"

    def handle_upstream(handler, record):
        if harness == "claude_code":
            _send_sse(
                handler,
                _anthropic_sse_payload(reply_text),
                anthropic_ratelimit_requests_remaining="42",
            )
        else:
            _send_sse(
                handler, _responses_sse_payload(reply_text), x_codex_turn_state="turn-state-e2e"
            )

    upstream = _MockUpstreamServer(handle_upstream)
    if harness == "claude_code":
        monkeypatch.setattr(
            "agency.llm.harness_default.resolve_claude_native_upstream",
            lambda: upstream.base_url,
        )
        path, headers = "/v1/messages", {"anthropic-version": "2023-06-01"}
        body = {
            "model": "claude-sonnet-4-6",
            "max_tokens": 128,
            "stream": True,
            "messages": [{"role": "user", "content": "Say ORIGINAL-PROMPT"}],
        }
        provider_header = ("anthropic-ratelimit-requests-remaining", "42")
    else:
        monkeypatch.setattr(
            "agency.llm.harness_default.resolve_codex_native_routing",
            lambda cli_args=None: upstream.base_url,
        )
        path, headers = "/v1/responses", {"ChatGPT-Account-Id": account_id}
        body = {
            "model": "gpt-5.4",
            "stream": True,
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Say ORIGINAL-PROMPT"}],
                }
            ],
        }
        provider_header = ("x-codex-turn-state", "turn-state-e2e")
    headers = {
        **headers,
        AGENCY_NATIVE_TOKEN_HEADER: local_token,
        "Authorization": f"Bearer {bearer_secret}",
    }

    db_path = tmp_path / f"{harness}_e2e.db"
    cfg = agconfig(
        llmconfig(provider=NATIVE_PROVIDER),
        agentconfig(harness=harness, cli_mode=True),
        dataloggerconfig(db_path=str(db_path)),
    )
    patched_marker = f"PATCHED-PROMPT-{harness}"
    try:
        with native_stack(
            cfg, tmp_path, attempt_token=attempt_token, local_token=local_token
        ) as stack:
            client = TestClient(stack.app)
            server = stack.server
            resp = client.post(path, headers=headers, json=body)
            assert resp.status_code == 200
            assert resp.headers.get(provider_header[0]) == provider_header[1]
            assert reply_text in resp.text

            store = server.message_store
            ((block_hash, payload),) = [
                (key, block)
                for message in server.latest_request()["harness_message_hashes"]
                for key, block in store.payloads(message)
                if "ORIGINAL-PROMPT" in json.dumps(block)
            ]
            edited = json.loads(json.dumps(payload).replace("ORIGINAL-PROMPT", patched_marker))
            store.add_patch(block_hash, [store.add_block(MessageBlock("user", edited))])
            second = client.post(path, headers=headers, json=body)
            assert second.status_code == 200 and reply_text in second.text
            assert block_hash in server.latest_request()["applied_patch_keys"]

            original, up = upstream.requests
            assert "ORIGINAL-PROMPT" in json.dumps(original["body"])
            assert patched_marker in json.dumps(up["body"])
            assert "ORIGINAL-PROMPT" not in json.dumps(up["body"])
            assert up["headers"]["authorization"] == f"Bearer {bearer_secret}"
            assert AGENCY_NATIVE_TOKEN_HEADER not in up["headers"]

            stack.logger.stop()
            exchanges = read_llm_exchanges(str(db_path))
            assert len(exchanges) == 2
            expected = (
                ("claude-sonnet-4-6", 14, 6) if harness == "claude_code" else ("gpt-5.4", 18, 7)
            )
            for exchange in exchanges:
                (metadata,) = [b for b in exchange["response"] if b["type"] == "metadata"]
                usage = metadata["usage"]
                assert (
                    metadata["model"],
                    usage["prompt_tokens"],
                    usage["completion_tokens"],
                ) == expected
            with closing(sqlite3.connect(db_path)) as db:
                db_blob = "\n".join(db.iterdump())
            for secret in (bearer_secret, account_id, local_token, attempt_token):
                assert secret not in db_blob
    finally:
        upstream.close()


def test_managed_cli_mode_session_sends_its_own_key_not_the_agency_token(tmp_path, monkeypatch):
    """A managed Anthropic config under Claude Code CLI mode authenticates with
    the configured key; the Agency token the CLI presents never goes upstream."""
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    managed_secret = "sk-ant-api03-managed-key"

    def handle(handler, record):
        auth = record["headers"].get("authorization") or record["headers"].get("x-api-key") or ""
        _send_sse(handler, _anthropic_sse_payload(f"saw:{auth}"))

    upstream = _MockUpstreamServer(handle)
    cfg = agconfig(
        llmconfig(
            provider="anthropic",
            model="claude-sonnet-4-6",
            api_key=managed_secret,
            base_url=upstream.base_url,
        ),
        agentconfig(harness="claude_code", cli_mode=True),
        dataloggerconfig(db_path=str(tmp_path / "m.db")),
    )
    try:
        with native_stack(cfg, tmp_path, attempt_token="att-m", local_token="tok-m") as stack:
            r = TestClient(stack.app).post(
                "/v1/messages",
                headers={"Authorization": "Bearer tok-m", "anthropic-version": "2023-06-01"},
                json={
                    "model": "claude-sonnet-4-6",
                    "max_tokens": 64,
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
        assert r.status_code == 200 and f"saw:{managed_secret}" in r.text
        ((request,),) = [upstream.requests]
        assert "tok-m" not in json.dumps(request["headers"])
    finally:
        upstream.close()

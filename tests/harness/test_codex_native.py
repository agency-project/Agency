"""Tests for Codex native authentication over HTTP/SSE on the shared daemon/host path."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import uvicorn
from fastapi import FastAPI

from agency.configs.agconfig import agconfig, agentconfig, dataloggerconfig, llmconfig
from agency.engine.host_servers.llm_handler_server import LlmHandlerServer
from agency.harness.adapters.codex import CodexAdapter
from agency.harness.clients.host_services_client import HostServicesClient
from agency.harness.native_auth import CodexNativeRouting
from agency.llm.message_store import MessageBlock
from agency.llm.usage_tracker import LlmUsageTracker
from agency.observability.agdatalogger import agDataLogger


class _FakeResponsesServer:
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


def _start_uvicorn(app: FastAPI, *, uds: str | None = None, port: int = 0):
    kwargs = {"uds": uds} if uds else {"host": "127.0.0.1", "port": port}
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", **kwargs))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline and not server.started:
        time.sleep(0.01)
    assert server.started
    bound_port = None if uds else server.servers[0].sockets[0].getsockname()[1]
    return server, thread, bound_port


def _stop_uvicorn(server, thread):
    server.should_exit = True
    thread.join(timeout=10.0)


def test_codex_native_http_sse_routes_chatgpt_and_api_with_refresh_and_hygiene(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    attempt_token = "codex-local-attempt-token-secret"
    bearer_v1 = "codex-oauth-v1-secret"
    bearer_v2 = "codex-oauth-v2-refreshed-secret"
    account_id = "acct_codex_chatgpt_secret"
    org_id = "org-codex-secret"
    proj_id = "proj-codex-secret"

    sse_events = [
        {"type": "response.created", "response": {"id": "resp_codex_1", "status": "in_progress"}},
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_shell_1",
                "name": "shell",
                "arguments": '{"command":"git status"}',
                "status": "completed",
            },
        },
        {
            "type": "response.completed",
            "response": {
                "id": "resp_codex_1",
                "status": "completed",
                "output": [
                    {
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_shell_1",
                        "name": "shell",
                        "arguments": '{"command":"git status"}',
                        "status": "completed",
                    }
                ],
                "usage": {"input_tokens": 20, "output_tokens": 8, "total_tokens": 28},
            },
        },
    ]
    sse_bytes = "".join(
        f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in sse_events
    ).encode()

    def make_handler(tag):
        def handle(req):
            if req["headers"].get("authorization") == f"Bearer {bearer_v1}":
                return (
                    401,
                    {"content-type": "application/json", "x-request-id": f"{tag}_401"},
                    b'{"error":{"message":"token expired","code":"token_expired"}}',
                )
            if req["path"].endswith("/responses/compact"):
                return (
                    200,
                    {"content-type": "application/json"},
                    b'{"output":[{"type":"compaction"}]}',
                )
            if req["path"].endswith("/models"):
                return (
                    200,
                    {"content-type": "application/json"},
                    json.dumps({"source": tag}).encode(),
                )
            return 200, {"content-type": "text/event-stream"}, sse_bytes

        return handle

    api_upstream = _FakeResponsesServer(make_handler("api"))
    chatgpt_upstream = _FakeResponsesServer(make_handler("chatgpt"))

    db_path = tmp_path / "codex_http.sqlite3"
    host_uds = str(tmp_path / "host.sock")
    cfg = agconfig(
        llmconfig(auth_mode="native"),
        agentconfig(harness="codex", cli_mode=True),
        dataloggerconfig(db_path=str(db_path)),
    )
    logger = agDataLogger(agconfig=cfg, default_name="codex")
    logger.start()
    llm_server = LlmHandlerServer(cfg, logger, LlmUsageTracker())
    llm_server._backend._routing = CodexNativeRouting(
        api_base_url=f"{api_upstream.base_url}/v1",
        chatgpt_base_url=f"{chatgpt_upstream.base_url}/backend-api/codex",
    )

    host_app = FastAPI()
    host_app.mount("/llm", llm_server.build_app())
    host_uv, host_thread, _ = _start_uvicorn(host_app, uds=host_uds)

    bridge = HostServicesClient(host_uds)
    bridge.register_attempt_token(attempt_token)
    daemon_app = FastAPI()
    CodexAdapter(cfg).register(daemon_app, bridge)
    daemon_uv, daemon_thread, daemon_port = _start_uvicorn(daemon_app)

    try:
        base = f"http://127.0.0.1:{daemon_port}"
        with httpx.Client(timeout=10.0) as client:
            # Missing x-agency-token is rejected even with valid Authorization header.
            unauth = client.post(
                f"{base}/v1/responses",
                json={"model": "gpt-5.2-codex", "input": "hi", "stream": True},
                headers={"Authorization": f"Bearer {bearer_v2}"},
            )
            assert unauth.status_code == 401
            assert len(api_upstream.received) == 0
            assert len(chatgpt_upstream.received) == 0

            # 1) Expired token receives 401 straight back (no Agency retry), then refreshed token succeeds.
            r401 = client.post(
                f"{base}/v1/responses",
                json={
                    "model": "gpt-5.2-codex",
                    "input": [{"role": "user", "content": "status"}],
                    "stream": True,
                },
                headers={
                    "Authorization": f"Bearer {bearer_v1}",
                    "ChatGPT-Account-Id": account_id,
                    "x-agency-token": attempt_token,
                },
            )
            assert r401.status_code == 401
            assert r401.json()["error"]["code"] == "token_expired"
            assert len(chatgpt_upstream.received) == 1
            assert "x-agency-token" not in chatgpt_upstream.received[0]["headers"]

            # 2) Refreshed bearer with ChatGPT-Account-Id routes to chatgpt_base_url and streams SSE.
            r_chatgpt = client.post(
                f"{base}/v1/responses",
                json={
                    "model": "gpt-5.2-codex",
                    "input": [{"role": "user", "content": "status"}],
                    "stream": True,
                },
                headers={
                    "Authorization": f"Bearer {bearer_v2}",
                    "ChatGPT-Account-Id": account_id,
                    "OpenAI-Organization": org_id,
                    "OpenAI-Project": proj_id,
                    "x-agency-token": attempt_token,
                },
            )
            assert r_chatgpt.status_code == 200
            assert "response.completed" in r_chatgpt.text
            assert "call_shell_1" in r_chatgpt.text
            sent = chatgpt_upstream.received[-1]
            assert sent["path"] == "/backend-api/codex/responses"
            assert sent["headers"]["authorization"] == f"Bearer {bearer_v2}"
            assert sent["headers"]["chatgpt-account-id"] == account_id
            assert "x-agency-token" not in sent["headers"]

            # 3) API-key request (no ChatGPT-Account-Id) routes to api_base_url + supports MessageStore patch.
            raw_api_req = {
                "model": "gpt-5.2-codex",
                "instructions": "orig instructions",
                "input": [{"role": "user", "content": "run tests"}],
                "stream": True,
            }
            # Patch instructions block in MessageStore before sending.
            from agency.llm.responses_native import context_from_request

            seeded = context_from_request(raw_api_req)
            hashes = llm_server.message_store.add_messages(seeded["messages"])
            sys_hash = next(h for h in hashes if llm_server.message_store.role(h) == "system")
            sys_block_hash = llm_server.message_store.payloads(sys_hash)[0][0]
            patched_hash = llm_server.message_store.add_block(
                MessageBlock("system", {"type": "text", "index": 0, "text": "patched instructions"})
            )
            llm_server.message_store.add_patch(sys_block_hash, [patched_hash])

            r_api = client.post(
                f"{base}/v1/responses",
                json=raw_api_req,
                headers={
                    "Authorization": f"Bearer {bearer_v2}",
                    "x-agency-token": attempt_token,
                },
            )
            assert r_api.status_code == 200
            assert len(api_upstream.received) == 1
            assert api_upstream.received[0]["path"] == "/v1/responses"
            assert (
                json.loads(api_upstream.received[0]["body"])["instructions"]
                == "patched instructions"
            )

            # 4) Auxiliary endpoints (/v1/responses/compact and /v1/models) forward cleanly.
            r_compact = client.post(
                f"{base}/v1/responses/compact",
                json={"model": "gpt-5.2-codex", "input": []},
                headers={
                    "Authorization": f"Bearer {bearer_v2}",
                    "ChatGPT-Account-Id": account_id,
                    "x-agency-token": attempt_token,
                },
            )
            assert r_compact.status_code == 200
            assert r_compact.json() == {"output": [{"type": "compaction"}]}

            r_models = client.get(
                f"{base}/v1/models",
                headers={
                    "Authorization": f"Bearer {bearer_v2}",
                    "x-agency-token": attempt_token,
                },
            )
            assert r_models.status_code == 200
            assert r_models.json() == {"source": "api"}

        logger.stop()
        db_bytes = db_path.read_bytes()
        transcript_text = json.dumps(llm_server.get_all_transcripts())
        for secret in (attempt_token, bearer_v1, bearer_v2, account_id, org_id, proj_id):
            assert secret.encode() not in db_bytes
            assert secret not in transcript_text
        with sqlite3.connect(db_path) as conn:
            exchanges = conn.execute(
                "SELECT COUNT(DISTINCT call_label) FROM per_exchange_messages"
            ).fetchone()[0]
        assert exchanges == 3
    finally:
        _stop_uvicorn(daemon_uv, daemon_thread)
        bridge.close()
        _stop_uvicorn(host_uv, host_thread)
        llm_server.stop()
        api_upstream.close()
        chatgpt_upstream.close()

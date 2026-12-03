"""Tests for Codex native authentication over HTTP/SSE on the shared daemon/host path."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import uvicorn
from fastapi import FastAPI, WebSocket
from fastapi.responses import JSONResponse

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


def test_codex_native_websocket_multiturn_routing_401_patching_and_hygiene(tmp_path, monkeypatch):
    import asyncio

    from starlette.websockets import WebSocketDisconnect
    from websockets.asyncio.client import connect as ws_connect
    from websockets.exceptions import InvalidStatus

    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex-home"))
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    attempt_token = "codex-ws-attempt-secret"
    bearer_expired = "codex-ws-expired-secret"
    bearer_valid = "codex-ws-valid-secret"
    account_id = "acct_ws_chatgpt_secret"
    org_id = "org-ws-secret"
    proj_id = "proj-ws-secret"

    received_ws: list[dict] = []

    def _make_ws_upstream(tag: str):
        app = FastAPI()

        @app.websocket("/v1/responses")
        @app.websocket("/backend-api/codex/responses")
        async def ws_endpoint(ws: WebSocket):
            hdrs = {k.lower(): v for k, v in ws.headers.items()}
            if hdrs.get("authorization") == f"Bearer {bearer_expired}":
                await ws.send_denial_response(
                    JSONResponse(
                        {"error": {"message": "ws token expired", "code": "token_expired"}},
                        status_code=401,
                    )
                )
                return
            await ws.accept()
            turn_num = 0
            try:
                while True:
                    raw = await ws.receive_text()
                    body = json.loads(raw)
                    received_ws.append(
                        {"tag": tag, "path": ws.url.path, "headers": hdrs, "body": body}
                    )
                    if body.get("generate") is False:
                        await ws.send_text(json.dumps({"type": "response.prewarmed"}))
                        continue
                    turn_num += 1
                    rid = f"resp_{tag}_{turn_num}"
                    if body.get("metadata", {}).get("hang"):
                        await ws.send_text(
                            json.dumps(
                                {
                                    "type": "response.created",
                                    "response": {"id": rid, "status": "in_progress"},
                                }
                            )
                        )
                        await asyncio.sleep(5)
                        continue
                    output = (
                        [
                            {
                                "type": "function_call",
                                "id": f"fc_{turn_num}",
                                "call_id": f"call_{turn_num}",
                                "name": "shell",
                                "arguments": '{"cmd":"ls"}',
                                "status": "completed",
                            }
                        ]
                        if turn_num == 1
                        else [
                            {
                                "type": "message",
                                "id": f"msg_{turn_num}",
                                "status": "completed",
                                "role": "assistant",
                                "content": [
                                    {
                                        "type": "output_text",
                                        "text": f"reply-{tag}-{turn_num}",
                                        "annotations": [],
                                    }
                                ],
                            }
                        ]
                    )
                    await ws.send_text(
                        json.dumps(
                            {
                                "type": "response.created",
                                "response": {"id": rid, "status": "in_progress"},
                            }
                        )
                    )
                    await ws.send_text(
                        json.dumps(
                            {
                                "type": "response.completed",
                                "response": {
                                    "id": rid,
                                    "status": "completed",
                                    "output": output,
                                    "usage": {
                                        "input_tokens": 12,
                                        "output_tokens": 6,
                                        "total_tokens": 18,
                                    },
                                },
                            }
                        )
                    )
            except WebSocketDisconnect:
                pass

        return _start_uvicorn(app)

    api_uv, api_thread, api_port = _make_ws_upstream("api")
    chatgpt_uv, chatgpt_thread, chatgpt_port = _make_ws_upstream("chatgpt")

    db_path = tmp_path / "codex_ws.sqlite3"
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
        api_base_url=f"http://127.0.0.1:{api_port}/v1",
        chatgpt_base_url=f"http://127.0.0.1:{chatgpt_port}/backend-api/codex",
    )

    host_app = FastAPI()
    host_app.mount("/llm", llm_server.build_app())
    host_uv, host_thread, _ = _start_uvicorn(host_app, uds=host_uds)

    bridge = HostServicesClient(host_uds)
    bridge.register_attempt_token(attempt_token)
    daemon_app = FastAPI()
    CodexAdapter(cfg).register(daemon_app, bridge)
    daemon_uv, daemon_thread, daemon_port = _start_uvicorn(daemon_app)

    async def exercise():
        ws_uri = f"ws://127.0.0.1:{daemon_port}/v1/responses"

        # 1) Missing x-agency-token -> 401 denial.
        try:
            async with ws_connect(
                ws_uri, additional_headers={"Authorization": f"Bearer {bearer_valid}"}
            ):
                raise AssertionError("expected 401 denial without x-agency-token")
        except InvalidStatus as exc:
            assert exc.response.status_code == 401

        # 2) Expired native bearer -> upstream 401 handshake denial passed straight back.
        try:
            async with ws_connect(
                ws_uri,
                additional_headers={
                    "Authorization": f"Bearer {bearer_expired}",
                    "ChatGPT-Account-Id": account_id,
                    "x-agency-token": attempt_token,
                },
            ):
                raise AssertionError("expected upstream 401 denial")
        except InvalidStatus as exc:
            assert exc.response.status_code == 401
            assert b"token_expired" in (exc.response.body or b"")

        # 3) Persistent ChatGPT WebSocket: prewarm + turn 1 (tool call) + turn 2 (patched prompt).
        async with ws_connect(
            ws_uri,
            additional_headers={
                "Authorization": f"Bearer {bearer_valid}",
                "ChatGPT-Account-Id": account_id,
                "OpenAI-Organization": org_id,
                "OpenAI-Project": proj_id,
                "x-agency-token": attempt_token,
            },
        ) as ws:
            # Non-generating prewarm should not record an exchange.
            await ws.send(
                json.dumps({"type": "response.create", "generate": False, "model": "gpt-5.2-codex"})
            )
            prewarm = json.loads(await ws.recv())
            assert prewarm["type"] == "response.prewarmed"

            # Turn 1: tool call.
            turn1_req = {
                "type": "response.create",
                "model": "gpt-5.2-codex",
                "input": [{"role": "user", "content": "list files"}],
            }
            await ws.send(json.dumps(turn1_req))
            ev1 = json.loads(await ws.recv())
            ev2 = json.loads(await ws.recv())
            assert ev1["type"] == "response.created"
            assert ev2["type"] == "response.completed"
            assert ev2["response"]["output"][0]["name"] == "shell"

            # Turn 2: seed a MessageStore patch on the user input item and verify upstream receives patched item.
            turn2_req = {
                "type": "response.create",
                "model": "gpt-5.2-codex",
                "input": [{"role": "user", "content": "original turn 2"}],
            }
            from agency.llm.responses_native import context_from_request

            seeded = context_from_request(turn2_req)
            hashes = llm_server.message_store.add_messages(seeded["messages"])
            user_hash = next(h for h in hashes if llm_server.message_store.role(h) == "user")
            user_block_hash = llm_server.message_store.payloads(user_hash)[0][0]
            patched_hash = llm_server.message_store.add_block(
                MessageBlock(
                    "user",
                    {
                        "type": "openai_responses_item",
                        "index": 0,
                        "data": {"role": "user", "content": "patched turn 2"},
                    },
                )
            )
            llm_server.message_store.add_patch(user_block_hash, [patched_hash])

            await ws.send(json.dumps(turn2_req))
            _ = json.loads(await ws.recv())
            ev_done = json.loads(await ws.recv())
            assert ev_done["type"] == "response.completed"
            assert ev_done["response"]["output"][0]["content"][0]["text"] == "reply-chatgpt-2"

        # 4) API-key WebSocket (no ChatGPT-Account-Id) routes to api_base_url and handles client disconnect mid-turn.
        async with ws_connect(
            ws_uri,
            additional_headers={
                "Authorization": f"Bearer {bearer_valid}",
                "x-agency-token": attempt_token,
            },
        ) as ws:
            await ws.send(
                json.dumps(
                    {
                        "type": "response.create",
                        "model": "gpt-5.2-codex",
                        "input": [{"role": "user", "content": "cancel me"}],
                        "metadata": {"hang": True},
                    }
                )
            )
            created = json.loads(await ws.recv())
            assert created["type"] == "response.created"
            # Disconnect before response.completed.

        # Allow host finally-cleanup to flush the cancelled turn.
        await asyncio.sleep(0.15)

    try:
        asyncio.run(exercise())

        # Verify routing & header stripping.
        chatgpt_msgs = [m for m in received_ws if m["tag"] == "chatgpt"]
        api_msgs = [m for m in received_ws if m["tag"] == "api"]
        assert len(chatgpt_msgs) == 3  # prewarm + turn 1 + turn 2
        assert chatgpt_msgs[0]["path"] == "/backend-api/codex/responses"
        assert chatgpt_msgs[0]["headers"]["chatgpt-account-id"] == account_id
        assert "x-agency-token" not in chatgpt_msgs[0]["headers"]
        assert chatgpt_msgs[2]["body"]["input"][0]["content"] == "patched turn 2"
        assert len(api_msgs) == 1
        assert api_msgs[0]["path"] == "/v1/responses"
        assert "x-agency-token" not in api_msgs[0]["headers"]

        logger.stop()
        db_bytes = db_path.read_bytes()
        transcript_text = json.dumps(llm_server.get_all_transcripts())
        for secret in (
            attempt_token,
            bearer_expired,
            bearer_valid,
            account_id,
            org_id,
            proj_id,
        ):
            assert secret.encode() not in db_bytes
            assert secret not in transcript_text

        with sqlite3.connect(db_path) as conn:
            exchanges = conn.execute(
                "SELECT COUNT(DISTINCT call_label) FROM per_exchange_messages"
            ).fetchone()[0]
        # 2 completed ChatGPT turns + 1 cancelled API turn (prewarm excluded).
        assert exchanges == 3
    finally:
        _stop_uvicorn(daemon_uv, daemon_thread)
        bridge.close()
        _stop_uvicorn(host_uv, host_thread)
        llm_server.stop()
        _stop_uvicorn(api_uv, api_thread)
        _stop_uvicorn(chatgpt_uv, chatgpt_thread)


def test_attempt_fence_middleware_fences_websocket_connections(tmp_path):
    import asyncio
    from types import SimpleNamespace

    from websockets.asyncio.client import unix_connect
    from websockets.exceptions import InvalidStatus

    from agency.engine.host_servers.host_server_manager import _AttemptFenceMiddleware
    from agency.harness.protocol import ATTEMPT_TOKEN_HEADER

    leases: list[str] = []

    class _FakeManager:
        def __init__(self):
            self.active = "valid-attempt-token"
            self.interaction_server = SimpleNamespace(
                _profile_attributes={},
                current_open_context=lambda: None,
            )

        def _acquire_attempt_lease(self, token):
            if token == self.active:
                leases.append("acquired")
                return True
            return False

        def _release_attempt_lease(self, token):
            leases.append("released")

    app = FastAPI()

    @app.websocket("/llm/ws/responses")
    async def ws_echo(ws: WebSocket):
        await ws.accept()
        msg = await ws.receive_text()
        await ws.send_text(f"ok:{msg}")
        await ws.close()

    app.add_middleware(_AttemptFenceMiddleware, manager=_FakeManager())
    uds = str(tmp_path / "fenced.sock")
    uv, thread, _ = _start_uvicorn(app, uds=uds)

    async def exercise():
        # Wrong attempt token -> 401 denial before reaching route.
        try:
            async with unix_connect(
                uds,
                uri="ws://agmanager-host/llm/ws/responses",
                additional_headers={ATTEMPT_TOKEN_HEADER: "wrong"},
            ):
                raise AssertionError("expected 401")
        except InvalidStatus as exc:
            assert exc.response.status_code == 401

        # Valid attempt token -> acquires lease for WS lifetime and releases on close.
        async with unix_connect(
            uds,
            uri="ws://agmanager-host/llm/ws/responses",
            additional_headers={ATTEMPT_TOKEN_HEADER: "valid-attempt-token"},
        ) as ws:
            await ws.send("ping")
            assert await ws.recv() == "ok:ping"

    try:
        asyncio.run(exercise())
        assert leases == ["acquired", "released"]
    finally:
        _stop_uvicorn(uv, thread)

"""End-to-end integration tests for default subscription auth (Claude Code & Codex)
and managed-config regressions through the real host server, router,
mock HTTP/SSE providers, and PTY interactive launcher.
"""

from __future__ import annotations

import http.server
import json
import os
import pty
import select
import signal
import socketserver
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from agency.configs.agconfig import agconfig, agentconfig, dataloggerconfig, llmconfig
from agency.engine.host_servers.llm_handler_server import LlmHandlerServer
from agency.harness.adapters.claude_code import ClaudeCodeAdapter
from agency.harness.adapters.codex import CodexAdapter
from agency.harness.clients.host_services_client import HostServicesClient
from agency.harness.native_auth import (
    AGENCY_NATIVE_TOKEN_HEADER,
    NATIVE_PROVIDER,
    CodexNativeRouting,
)
from agency.harness.protocol import ATTEMPT_TOKEN_HEADER
from agency.llm.message_store import MessageBlock
from agency.llm.usage_tracker import LlmUsageTracker
from agency.observability.agdatalogger import agDataLogger

from .helpers import (
    agency_command,
    agency_environment,
    free_port,
    run_on_terminal,
    run_with_keyboard_stop,
    write_fake_cli,
)

pytestmark = pytest.mark.timeout(240)


def _start_uds_host(uds_path: Path, server: LlmHandlerServer, *, attempt_token: str):
    root = FastAPI()

    @root.middleware("http")
    async def fence(request, call_next):
        if request.headers.get(ATTEMPT_TOKEN_HEADER) != attempt_token:
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return await call_next(request)

    root.mount("/llm", server.build_app())
    uv = uvicorn.Server(uvicorn.Config(root, uds=str(uds_path), log_level="error"))
    thread = threading.Thread(target=uv.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if uds_path.exists():
            time.sleep(0.05)
            return uv, thread
        time.sleep(0.02)
    raise RuntimeError(f"UDS host did not start at {uds_path}")


def _stop_uds_host(uv, thread):
    uv.should_exit = True
    thread.join(timeout=5.0)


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


def _dump_sqlite_text(db_path: Path) -> tuple[str, int]:
    conn = sqlite3.connect(str(db_path))
    try:
        tables = [
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        ]
        chunks = []
        llm_exchange_rows = 0
        for table in tables:
            rows = conn.execute(f'SELECT * FROM "{table}"').fetchall()
            if table == "exchanges":
                llm_exchange_rows = len(rows)
            chunks.append(json.dumps(rows, default=str))
        return "\n".join(chunks), llm_exchange_rows
    finally:
        conn.close()


@pytest.mark.parametrize("harness", ["claude_code", "codex"])
def test_subscription_paths_patch_usage_single_exchange_and_zero_credential_leak(
    harness: str, tmp_path: Path, monkeypatch
):
    """Exercise both default subscription paths end to end through the real
    LlmHandlerServer, HostServicesClient, adapter routes, MessageStore patch,
    and mock HTTP/SSE provider.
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
            if record["path"].startswith("/v1/messages/count_tokens"):
                body = json.dumps({"input_tokens": 11}).encode("utf-8")
                handler.send_response(200)
                handler.send_header("Content-Type", "application/json")
                handler.send_header("Content-Length", str(len(body)))
                handler.end_headers()
                handler.wfile.write(body)
                return
            sse = _anthropic_sse_payload(reply_text)
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("anthropic-ratelimit-requests-remaining", "42")
            handler.end_headers()
            handler.wfile.write(sse)
        else:
            if record["path"].startswith("/models") or record["path"].startswith("/v1/models"):
                body = json.dumps({"models": [{"slug": "gpt-5.4"}]}).encode("utf-8")
                handler.send_response(200)
                handler.send_header("Content-Type", "application/json")
                handler.send_header("Content-Length", str(len(body)))
                handler.end_headers()
                handler.wfile.write(body)
                return
            sse = _responses_sse_payload(reply_text)
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("x-codex-turn-state", "turn-state-e2e")
            handler.end_headers()
            handler.wfile.write(sse)

    upstream = _MockUpstreamServer(handle_upstream)
    if harness == "claude_code":
        monkeypatch.setattr(
            "agency.llm.native_backend.resolve_claude_native_upstream",
            lambda: upstream.base_url,
        )
    else:
        monkeypatch.setattr(
            "agency.llm.native_backend.resolve_codex_native_routing",
            lambda cli_args=None: CodexNativeRouting(
                chatgpt_base_url=upstream.base_url, allow_loopback=True
            ),
        )

    db_path = tmp_path / f"{harness}_e2e.db"
    cfg = agconfig(
        llmconfig(provider=NATIVE_PROVIDER),
        agentconfig(harness=harness, cli_mode=True),
        dataloggerconfig(db_path=str(db_path)),
    )
    logger = agDataLogger(cfg, default_name=f"e2e-{harness}")
    logger.start()
    usage_tracker = LlmUsageTracker()
    server = LlmHandlerServer(cfg, logger, usage_tracker=usage_tracker)

    patched_marker = f"PATCHED-PROMPT-{harness}"
    seen_hashes: dict[str, list[str]] = {}
    orig_prepare = server._prepare_request

    def patching_prepare(request, **kwargs):
        prepared = orig_prepare(request, **kwargs)
        orig_hashes = server._message_store.add_messages(prepared["messages"])
        seen_hashes["original"] = list(orig_hashes)
        for msg_hash in orig_hashes:
            for block_hash, payload in server._message_store.payloads(msg_hash):
                if isinstance(payload.get("text"), str) and "ORIGINAL-PROMPT" in payload["text"]:
                    rep = server._message_store.add_block(
                        MessageBlock(
                            "user",
                            {
                                **payload,
                                "text": payload["text"].replace("ORIGINAL-PROMPT", patched_marker),
                            },
                        )
                    )
                    server._message_store.add_patch(block_hash, [rep])
                elif payload.get(
                    "type"
                ) == "openai_responses_item" and "ORIGINAL-PROMPT" in json.dumps(
                    payload.get("data", {})
                ):
                    patched_data = json.loads(
                        json.dumps(payload["data"]).replace("ORIGINAL-PROMPT", patched_marker)
                    )
                    rep = server._message_store.add_block(
                        MessageBlock("user", {**payload, "data": patched_data})
                    )
                    server._message_store.add_patch(block_hash, [rep])
        materialized = server._message_store.materialize(orig_hashes)
        seen_hashes["patched"] = server._message_store.add_messages(materialized)
        prepared["messages"] = materialized
        return prepared

    server._prepare_request = patching_prepare  # type: ignore[method-assign]

    uds_path = tmp_path / f"{harness}.sock"
    uv, thread = _start_uds_host(uds_path, server, attempt_token=attempt_token)
    router = HostServicesClient(str(uds_path))
    router.register_attempt_token(attempt_token, local_token=local_token)
    adapter = ClaudeCodeAdapter(cfg) if harness == "claude_code" else CodexAdapter(cfg)
    app = FastAPI()
    adapter.register(app, router)

    try:
        client = TestClient(app)
        if harness == "claude_code":
            aux = client.post(
                "/v1/messages/count_tokens",
                headers={
                    AGENCY_NATIVE_TOKEN_HEADER: local_token,
                    "Authorization": f"Bearer {bearer_secret}",
                    "anthropic-version": "2023-06-01",
                },
                json={
                    "model": "claude-sonnet-4-6",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert aux.status_code == 200
            assert aux.json() == {"input_tokens": 11}

            resp = client.post(
                "/v1/messages",
                headers={
                    AGENCY_NATIVE_TOKEN_HEADER: local_token,
                    "Authorization": f"Bearer {bearer_secret}",
                    "anthropic-version": "2023-06-01",
                    "anthropic-beta": "oauth-2025-04-20",
                },
                json={
                    "model": "claude-sonnet-4-6",
                    "max_tokens": 128,
                    "stream": True,
                    "messages": [{"role": "user", "content": "Say ORIGINAL-PROMPT"}],
                },
            )
            assert resp.status_code == 200
            assert resp.headers.get("anthropic-ratelimit-requests-remaining") == "42"
            assert reply_text in resp.text
        else:
            aux = client.get(
                "/v1/models?client_version=0.172.0",
                headers={
                    AGENCY_NATIVE_TOKEN_HEADER: local_token,
                    "Authorization": f"Bearer {bearer_secret}",
                    "ChatGPT-Account-Id": account_id,
                },
            )
            assert aux.status_code == 200
            assert aux.json()["models"][0]["slug"] == "gpt-5.4"

            resp = client.post(
                "/v1/responses",
                headers={
                    AGENCY_NATIVE_TOKEN_HEADER: local_token,
                    "Authorization": f"Bearer {bearer_secret}",
                    "ChatGPT-Account-Id": account_id,
                },
                json={
                    "model": "gpt-5.4",
                    "stream": True,
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "Say ORIGINAL-PROMPT"}],
                        }
                    ],
                },
            )
            assert resp.status_code == 200
            assert resp.headers.get("x-codex-turn-state") == "turn-state-e2e"
            assert reply_text in resp.text

        # Verify patched payload & provider auth reached upstream (and local token did NOT).
        inference_reqs = [
            r
            for r in upstream.requests
            if r["method"] == "POST" and "count_tokens" not in r["path"]
        ]
        assert len(inference_reqs) == 1
        up = inference_reqs[0]
        assert patched_marker in json.dumps(up["body"])
        assert "ORIGINAL-PROMPT" not in json.dumps(up["body"])
        assert up["headers"]["authorization"] == f"Bearer {bearer_secret}"
        assert AGENCY_NATIVE_TOKEN_HEADER not in up["headers"]

        # Verify original vs patched hashes differ.
        assert seen_hashes["original"] != seen_hashes["patched"]

        # Flush data logger and verify exactly 1 recorded exchange, usage recorded,
        # and zero credentials in DB.
        logger.stop()
        db_blob, exchange_count = _dump_sqlite_text(db_path)
        assert exchange_count == 1
        assert (
            ("14" in db_blob and "6" in db_blob)
            if harness == "claude_code"
            else ("18" in db_blob and "7" in db_blob)
        )
        for secret in (bearer_secret, local_token, attempt_token):
            assert secret not in db_blob
    finally:
        logger.stop()
        router.close()
        _stop_uds_host(uv, thread)
        upstream.close()


def test_concurrent_mixed_subscription_and_managed_sessions_isolated(tmp_path: Path, monkeypatch):
    """Run Claude subscription, Codex subscription, and managed Anthropic sessions
    concurrently and verify strict credential and response isolation."""
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    claude_secret = "sk-ant-oat01-concurrent-claude"
    codex_secret = "eyJ-concurrent-codex"
    managed_secret = "sk-ant-api03-managed-key"

    def handle_claude(handler, record):
        auth = record["headers"].get("authorization") or record["headers"].get("x-api-key") or ""
        sse = _anthropic_sse_payload(f"claude-saw:{auth}")
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        handler.wfile.write(sse)

    def handle_codex(handler, record):
        auth = record["headers"].get("authorization", "")
        sse = _responses_sse_payload(f"codex-saw:{auth}")
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        handler.wfile.write(sse)

    up_claude = _MockUpstreamServer(handle_claude)
    up_codex = _MockUpstreamServer(handle_codex)
    monkeypatch.setattr(
        "agency.llm.native_backend.resolve_claude_native_upstream",
        lambda: up_claude.base_url,
    )
    monkeypatch.setattr(
        "agency.llm.native_backend.resolve_codex_native_routing",
        lambda cli_args=None: CodexNativeRouting(
            chatgpt_base_url=up_codex.base_url, allow_loopback=True
        ),
    )

    sessions = []
    try:
        # 1. Claude subscription
        cfg_c = agconfig(
            llmconfig(provider=NATIVE_PROVIDER),
            agentconfig(harness="claude_code", cli_mode=True),
            dataloggerconfig(db_path=str(tmp_path / "c.db")),
        )
        log_c = agDataLogger(cfg_c, default_name="c")
        log_c.start()
        srv_c = LlmHandlerServer(cfg_c, log_c, usage_tracker=LlmUsageTracker())
        uv_c, th_c = _start_uds_host(tmp_path / "c.sock", srv_c, attempt_token="att-c")
        rtr_c = HostServicesClient(str(tmp_path / "c.sock"))
        rtr_c.register_attempt_token("att-c", local_token="tok-c")
        app_c = FastAPI()
        ClaudeCodeAdapter(cfg_c).register(app_c, rtr_c)
        sessions.append((uv_c, th_c, rtr_c, log_c))

        # 2. Codex subscription
        cfg_x = agconfig(
            llmconfig(provider=NATIVE_PROVIDER),
            agentconfig(harness="codex", cli_mode=True),
            dataloggerconfig(db_path=str(tmp_path / "x.db")),
        )
        log_x = agDataLogger(cfg_x, default_name="x")
        log_x.start()
        srv_x = LlmHandlerServer(cfg_x, log_x, usage_tracker=LlmUsageTracker())
        uv_x, th_x = _start_uds_host(tmp_path / "x.sock", srv_x, attempt_token="att-x")
        rtr_x = HostServicesClient(str(tmp_path / "x.sock"))
        rtr_x.register_attempt_token("att-x", local_token="tok-x")
        app_x = FastAPI()
        CodexAdapter(cfg_x).register(app_x, rtr_x)
        sessions.append((uv_x, th_x, rtr_x, log_x))

        # 3. Managed Anthropic API-key session
        cfg_m = agconfig(
            llmconfig(
                provider="anthropic",
                model="claude-sonnet-4-6",
                api_key=managed_secret,
                base_url=up_claude.base_url,
            ),
            agentconfig(harness="claude_code", cli_mode=True),
            dataloggerconfig(db_path=str(tmp_path / "m.db")),
        )
        log_m = agDataLogger(cfg_m, default_name="m")
        log_m.start()
        srv_m = LlmHandlerServer(cfg_m, log_m, usage_tracker=LlmUsageTracker())
        uv_m, th_m = _start_uds_host(tmp_path / "m.sock", srv_m, attempt_token="att-m")
        rtr_m = HostServicesClient(str(tmp_path / "m.sock"))
        rtr_m.register_attempt_token("att-m", local_token="tok-m")
        app_m = FastAPI()
        ClaudeCodeAdapter(cfg_m).register(app_m, rtr_m)
        sessions.append((uv_m, th_m, rtr_m, log_m))

        def call_claude_sub():
            r = TestClient(app_c).post(
                "/v1/messages",
                headers={
                    AGENCY_NATIVE_TOKEN_HEADER: "tok-c",
                    "Authorization": f"Bearer {claude_secret}",
                    "anthropic-version": "2023-06-01",
                },
                json={
                    "model": "claude-sonnet-4-6",
                    "max_tokens": 64,
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            return r.status_code, r.text

        def call_codex_sub():
            r = TestClient(app_x).post(
                "/v1/responses",
                headers={
                    AGENCY_NATIVE_TOKEN_HEADER: "tok-x",
                    "Authorization": f"Bearer {codex_secret}",
                    "ChatGPT-Account-Id": "acct_x",
                },
                json={
                    "model": "gpt-5.4",
                    "stream": True,
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_text", "text": "hi"}],
                        }
                    ],
                },
            )
            return r.status_code, r.text

        def call_managed():
            r = TestClient(app_m).post(
                "/v1/messages",
                headers={
                    "Authorization": "Bearer tok-m",
                    "anthropic-version": "2023-06-01",
                },
                json={
                    "model": "claude-sonnet-4-6",
                    "max_tokens": 64,
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            return r.status_code, r.text

        with ThreadPoolExecutor(max_workers=3) as pool:
            fc = pool.submit(call_claude_sub)
            fx = pool.submit(call_codex_sub)
            fm = pool.submit(call_managed)
            sc, tc = fc.result(timeout=20)
            sx, tx = fx.result(timeout=20)
            sm, tm = fm.result(timeout=20)

        assert sc == 200 and f"claude-saw:Bearer {claude_secret}" in tc
        assert sx == 200 and f"codex-saw:Bearer {codex_secret}" in tx
        assert sm == 200 and f"claude-saw:{managed_secret}" in tm
        assert codex_secret not in tc and managed_secret not in tc
        assert claude_secret not in tx and managed_secret not in tx
        assert claude_secret not in tm and codex_secret not in tm
    finally:
        for uv, th, rtr, lg in sessions:
            lg.stop()
            rtr.close()
            _stop_uds_host(uv, th)
        up_claude.close()
        up_codex.close()


@pytest.mark.parametrize("command,harness", [("claude", "claude_code"), ("codex", "codex")])
def test_default_subscription_cli_mode_launch_ctrl_z_and_sigterm_cleanup(
    command: str, harness: str, tmp_path: Path
):
    """Run `agency claude` / `agency codex` with NO --llmconfig.model (default
    harness_default auth) on a real PTY: verify clean exit, Ctrl-Z/fg, and SIGTERM."""
    project = tmp_path / "project"
    project.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    record = tmp_path / "launch.json"
    binary = write_fake_cli(tmp_path / f"fake-{harness}", harness)

    # 1. Normal launch with default subscription auth (no --llmconfig.model)
    argv = agency_command(
        "--cwd",
        str(project),
        "--port",
        str(free_port()),
        f"--harnessadapterconfig.binary_path={binary}",
        command,
    )
    shown, status = run_on_terminal(
        argv,
        cwd=project,
        env=agency_environment(home, FAKE_OUT=str(record)),
        timeout=60.0,
    )
    assert status == 7, f"unexpected status {status}, output={shown!r}"
    assert b"GOT:hello" in shown
    launched = json.loads(record.read_text())
    if harness == "claude_code":
        assert "ANTHROPIC_BASE_URL" in launched["env"]
        assert "x-agency-token:" in launched["env"].get("ANTHROPIC_CUSTOM_HEADERS", "")
        assert "ANTHROPIC_AUTH_TOKEN" not in launched["env"]
        assert "--model" not in launched["argv"]
    else:
        assert "AGENCY_PROXY_TOKEN" in launched["env"]
        assert "AGENCY_PROXY_API_KEY" not in launched["env"]
        assert not any(a.startswith("model=") for a in launched["argv"])

    # 2. Ctrl-Z stop and fg resume
    shown_z, status_z, stopped_sig = run_with_keyboard_stop(
        agency_command(
            "--cwd",
            str(project),
            "--port",
            str(free_port()),
            f"--harnessadapterconfig.binary_path={binary}",
            command,
        ),
        cwd=project,
        env=agency_environment(home),
        timeout=60.0,
    )
    assert stopped_sig == signal.SIGSTOP
    assert b"GOT:hello" in shown_z
    assert status_z == 7

    # 3. SIGTERM clean shutdown
    pid, fd = pty.fork()
    if pid == 0:
        os.chdir(project)
        os.execvpe(
            argv[0],
            agency_command(
                "--cwd",
                str(project),
                "--port",
                str(free_port()),
                f"--harnessadapterconfig.binary_path={binary}",
                command,
            ),
            agency_environment(home),
        )
    buf = b""
    sent_term = False
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        ready, _, _ = select.select([fd], [], [], 0.2)
        if ready:
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            if b"FAKE-CLI-READY" in buf and not sent_term:
                os.kill(pid, signal.SIGTERM)
                sent_term = True
    else:
        os.kill(pid, signal.SIGKILL)
    _, wait_status = os.waitpid(pid, 0)
    os.close(fd)
    assert sent_term
    assert os.waitstatus_to_exitcode(wait_status) != 0

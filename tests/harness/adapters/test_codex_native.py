"""Tests for Codex ChatGPT subscription routing (harness_default) over HTTP/SSE."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agency.configs.agconfig import agconfig, agentconfig, dataloggerconfig, llmconfig
from agency.engine.host_servers.llm_handler_server import LlmHandlerServer
from agency.harness.adapters.base import AdapterRuntime
from agency.harness.adapters.codex import CodexAdapter
from agency.harness.clients.host_services_client import HostServicesClient
from agency.harness.native_auth import (
    AGENCY_NATIVE_TOKEN_HEADER,
    CODEX_NATIVE_PROVIDER_NAME,
    NATIVE_PROVIDER,
)
from agency.harness.protocol import ATTEMPT_TOKEN_HEADER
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


def test_codex_native_cli_mode_overlay_uses_agency_native_without_model_or_catalog(
    tmp_path: Path, monkeypatch
):
    cfg = agconfig(
        llmconfig(provider=NATIVE_PROVIDER),
        agentconfig(harness="codex", cli_mode=True, cli_arguments=["-p", "work"]),
    )
    adapter = CodexAdapter(cfg)
    runtime = AdapterRuntime(
        agconfig=cfg,
        model="",
        engine_name="codex",
        harness_base_url="http://127.0.0.1:4322",
        token="local-codex-tok",
        syscall_policy=None,
    )
    monkeypatch.setattr(adapter, "binary", lambda: "/usr/bin/codex")
    launch = adapter.prepare_cli_mode(runtime)
    try:
        argv_str = " ".join(launch.argv)
        assert f'model_provider="{CODEX_NATIVE_PROVIDER_NAME}"' in argv_str
        assert f'model_providers.{CODEX_NATIVE_PROVIDER_NAME}.wire_api="responses"' in argv_str
        assert f"model_providers.{CODEX_NATIVE_PROVIDER_NAME}.requires_openai_auth=true" in argv_str
        assert f"model_providers.{CODEX_NATIVE_PROVIDER_NAME}.supports_websockets=false" in argv_str
        assert (
            f'model_providers.{CODEX_NATIVE_PROVIDER_NAME}.env_http_headers={{"{AGENCY_NATIVE_TOKEN_HEADER}"="AGENCY_PROXY_TOKEN"}}'
            in argv_str
        )
        # No forced model, no env_key, no synthetic model_catalog_json, and hook trust stays intact.
        assert "env_key" not in argv_str
        assert "model_catalog_json" not in argv_str
        assert "-c model=" not in argv_str
        assert "--dangerously-bypass-hook-trust" not in launch.argv
        assert "hooks.PreToolUse=" in argv_str
        assert "-p" in launch.argv and "work" in launch.argv
        assert launch.env["AGENCY_PROXY_TOKEN"] == "local-codex-tok"
        assert "AGENCY_PROXY_API_KEY" not in launch.env
    finally:
        launch.cleanup()


def test_codex_native_end_to_end_responses_http_sse_and_models_discovery(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex_home"))
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    cfg = agconfig(
        llmconfig(provider=NATIVE_PROVIDER),
        agentconfig(harness="codex", cli_mode=True),
        dataloggerconfig(db_path=str(tmp_path / "codex_e2e.db")),
    )
    logger = agDataLogger(cfg, default_name="codex-e2e")
    logger.start()
    server = LlmHandlerServer(cfg, logger, LlmUsageTracker())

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
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={"models": [{"slug": "gpt-6.2-sol"}]},
                headers={"x-codex-models": "ok", "set-cookie": "drop=1"},
            )
        resp_headers = {"x-codex-usage-remaining": "75", "set-cookie": "drop=2"}
        if raw_body.get("stream"):
            sse = (
                'event: response.completed\ndata: {"type":"response.completed","response":{'
                '"id":"resp_sse_1","status":"completed","output":[{"id":"msg_1","type":"message",'
                '"role":"assistant","status":"completed","content":[{"type":"output_text","text":"codex sse ok","annotations":[]}]}],'
                '"usage":{"input_tokens":10,"output_tokens":4,"total_tokens":14}}}\n\n'
            ).encode()
            return httpx.Response(
                200,
                content=sse,
                headers={**resp_headers, "content-type": "text/event-stream"},
            )
        return httpx.Response(
            200,
            json={
                "id": "resp_json_1",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_0",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {"type": "output_text", "text": "codex json ok", "annotations": []}
                        ],
                    }
                ],
                "usage": {"input_tokens": 8, "output_tokens": 3, "total_tokens": 11},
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
    uv, thread = _start_uds_host(uds_path, server, attempt_token="attempt-codex")
    router = HostServicesClient(str(uds_path))
    router.register_attempt_token("attempt-codex", local_token="local-codex-tok")

    adapter = CodexAdapter(cfg)
    app = FastAPI()
    adapter.register(app, router)
    cli_client = TestClient(app)

    cli_headers = {
        "Authorization": "Bearer synth-chatgpt-jwt",
        "ChatGPT-Account-Id": "acct_synth_plus_001",
        AGENCY_NATIVE_TOKEN_HEADER: "local-codex-tok",
    }
    req_body = {
        "model": "gpt-6.2-sol",
        "input": [
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}
        ],
    }

    try:
        # Signed-out `codex exec` (x-agency-token without Authorization) is rejected with 401.
        assert (
            cli_client.post(
                "/v1/responses",
                json=req_body,
                headers={AGENCY_NATIVE_TOKEN_HEADER: "local-codex-tok"},
            ).status_code
            == 401
        )
        assert upstream_calls == []

        # 1. Model discovery (`GET /v1/models?client_version=0.172.0`).
        r_models = cli_client.get("/v1/models?client_version=0.172.0", headers=cli_headers)
        assert r_models.status_code == 200
        assert r_models.json() == {"models": [{"slug": "gpt-6.2-sol"}]}
        assert (
            upstream_calls[-1]["url"]
            == "https://chatgpt.com/backend-api/codex/models?client_version=0.172.0"
        )
        assert upstream_calls[-1]["headers"]["authorization"] == "Bearer synth-chatgpt-jwt"
        assert upstream_calls[-1]["headers"]["chatgpt-account-id"] == "acct_synth_plus_001"
        assert AGENCY_NATIVE_TOKEN_HEADER not in upstream_calls[-1]["headers"]

        # 2. Streaming SSE Responses turn (with optional account header omitted: still ChatGPT Codex!).
        r_sse = cli_client.post(
            "/v1/responses",
            json={**req_body, "stream": True},
            headers={
                "Authorization": "Bearer synth-chatgpt-jwt",
                AGENCY_NATIVE_TOKEN_HEADER: "local-codex-tok",
            },
        )
        assert r_sse.status_code == 200
        assert r_sse.headers.get("x-codex-usage-remaining") == "75"
        assert "set-cookie" not in {k.lower() for k in r_sse.headers}
        assert "codex sse ok" in r_sse.text
        assert upstream_calls[-1]["url"] == "https://chatgpt.com/backend-api/codex/responses"
        assert upstream_calls[-1]["headers"]["authorization"] == "Bearer synth-chatgpt-jwt"
        assert AGENCY_NATIVE_TOKEN_HEADER not in upstream_calls[-1]["headers"]

        # 3. Non-streaming JSON Responses turn with ChatGPT-Account-Id.
        r_json = cli_client.post("/v1/responses", json=req_body, headers=cli_headers)
        assert r_json.status_code == 200
        assert r_json.headers.get("x-codex-usage-remaining") == "75"
        assert r_json.json()["id"] == "resp_json_1"
        assert upstream_calls[-1]["headers"]["chatgpt-account-id"] == "acct_synth_plus_001"
    finally:
        router.close()
        server.stop()
        _stop_uds_host(uv, thread)
        logger.stop()

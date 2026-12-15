"""Tests for per-request native auth credential propagation and isolation across UDS host dispatch."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from agency.harness.adapters.claude_code import ClaudeCodeAdapter
from agency.harness.adapters.codex import CodexAdapter

from agency.configs.agconfig import agconfig, agentconfig, dataloggerconfig, llmconfig
from agency.engine.host_servers.llm_handler_server import LlmHandlerServer
from agency.harness.adapters.streaming import stream_response
from agency.harness.clients.host_services_client import HostDispatchError, HostServicesClient
from agency.harness.native_auth import AGENCY_NATIVE_TOKEN_HEADER
from agency.harness.protocol import ATTEMPT_TOKEN_HEADER
from agency.llm.anthropic_translator import request_to_agency as anthropic_request_to_agency
from agency.llm.native_backend import _NATIVE_AUTH_HEADERS
from agency.llm.usage_tracker import LlmUsageTracker
from tests.native_host import start_uds_host, stop_uds_host
from agency.observability.agdatalogger import agDataLogger
from agency.observability.profiler import agprof


class _RecordingBackend:
    """Fake backend that records the in-memory native_auth_context seen per call."""

    model = "claude-sonnet-4-6"

    def __init__(self, *, barrier: threading.Barrier | None = None) -> None:
        self.seen_sync: list[dict | None] = []
        self.seen_stream: list[dict | None] = []
        self.barrier = barrier
        self.fail_next_sync: BaseException | None = None
        self.fail_next_stream_setup: BaseException | None = None
        self.fail_next_stream_mid: BaseException | None = None
        self.block_stream_event: threading.Event | None = None
        self.stream_started = threading.Event()
        self._lock = threading.Lock()

    def fetch_context_limit(self):
        return None

    def output_token_cap(self):
        return None

    def dispatch(self, request: dict) -> dict:
        auth = _NATIVE_AUTH_HEADERS.get()
        snapshot = {k.lower(): v for k, v in auth.items()} if auth is not None else None
        with self._lock:
            self.seen_sync.append(snapshot)
            exc = self.fail_next_sync
            self.fail_next_sync = None
        if exc is not None:
            raise exc
        label = (snapshot or {}).get("authorization", "unauthenticated")
        return {
            "message": {"role": "assistant", "blocks": [{"type": "text", "text": f"sync:{label}"}]},
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            "stop_reason": "end_turn",
        }

    def dispatch_stream(self, request: dict, on_client=None):
        auth_start = _NATIVE_AUTH_HEADERS.get()
        snapshot = {k.lower(): v for k, v in auth_start.items()} if auth_start is not None else None
        if self.barrier is not None:
            self.barrier.wait(timeout=5.0)
        with self._lock:
            self.seen_stream.append(snapshot)
            setup_exc = self.fail_next_stream_setup
            self.fail_next_stream_setup = None
            mid_exc = self.fail_next_stream_mid
            self.fail_next_stream_mid = None
        if setup_exc is not None:
            raise setup_exc

        self.stream_started.set()
        label = (snapshot or {}).get("authorization", "unauthenticated")
        yield {"type": "block_delta", "index": 0, "block_type": "text", "text": f"stream:{label}"}
        if self.block_stream_event is not None:
            self.block_stream_event.wait(timeout=5.0)
        if mid_exc is not None:
            raise mid_exc
        # Verify context is still identical while consuming later stream frames.
        assert _NATIVE_AUTH_HEADERS.get() == auth_start
        yield {
            "type": "usage",
            "usage": {"prompt_tokens": 6, "completion_tokens": 3, "total_tokens": 9},
            "stop_reason": "end_turn",
        }


def _make_server(
    tmp_path: Path, backend: _RecordingBackend
) -> tuple[LlmHandlerServer, agDataLogger]:
    cfg = agconfig(
        llmconfig(provider="harness_default"),
        agentconfig(harness="claude_code"),
        dataloggerconfig(db_path=str(tmp_path / "logs.db")),
    )
    logger = agDataLogger(cfg, default_name="agent-native-auth-test")
    logger.start()
    tracker = LlmUsageTracker()
    server = LlmHandlerServer(cfg, logger, tracker)
    server._backend = backend
    return server, logger


def _sample_agency_request(text: str = "hello", model="claude-sonnet-4-6") -> dict:
    return anthropic_request_to_agency(
        {
            "model": model,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": [{"type": "text", "text": text}]}],
        },
        {
            "Authorization": "Bearer should-never-enter-envelope",
            AGENCY_NATIVE_TOKEN_HEADER: "local-should-never-enter-envelope",
            "anthropic-beta": "oauth-2025-04-20",
        },
    )


def test_host_client_separates_local_attempt_and_provider_tokens_over_uds(tmp_path: Path):
    backend = _RecordingBackend()
    server, logger = _make_server(tmp_path, backend)
    uds_path = tmp_path / "host.sock"
    captured_uds: list[dict] = []
    local_token = "cli-local-tok-111"
    attempt_token = "host-attempt-tok-222"
    provider_bearer = "Bearer sk-synth-provider-333"
    account_id = "acct-synth-444"

    uv, thread = start_uds_host(
        uds_path, server, attempt_token=attempt_token, captured_uds_requests=captured_uds
    )
    client = HostServicesClient(str(uds_path))
    client.register_attempt_token(attempt_token, local_token=local_token)
    try:
        # Wrong CLI local token is rejected before touching UDS.
        with pytest.raises(RuntimeError, match="unknown or missing bearer token"):
            client.dispatch("wrong-local-token", _sample_agency_request())
        assert captured_uds == []

        # Attempt to spoof ATTEMPT_TOKEN_HEADER or smuggle local token via native_auth_headers.
        raw_provider_headers = {
            "Authorization": provider_bearer,
            "ChatGPT-Account-Id": account_id,
            AGENCY_NATIVE_TOKEN_HEADER: local_token,
            ATTEMPT_TOKEN_HEADER: "spoofed-attempt-token",
            "X-Unrelated": "dropped",
        }
        req = _sample_agency_request("sync turn")

        # 1. Sync dispatch.
        sync_res = client.dispatch(local_token, req, native_auth_headers=raw_provider_headers)
        assert sync_res["message"]["blocks"][0]["text"] == f"sync:{provider_bearer}"
        assert backend.seen_sync[-1] == {
            "authorization": provider_bearer,
            "chatgpt-account-id": account_id,
        }

        # 2. Sync streaming dispatch.
        stream_items = list(
            client.dispatch_stream(local_token, req, native_auth_headers=raw_provider_headers)
        )
        done = [item for item in stream_items if item["type"] == "done"][0]
        assert done["message"]["blocks"][0]["text"] == f"stream:{provider_bearer}"
        assert backend.seen_stream[-1] == {
            "authorization": provider_bearer,
            "chatgpt-account-id": account_id,
        }

        # 3. Async streaming dispatch & stream_response(**dispatch_kwargs).
        async def _run_async():
            async_items = [
                item
                async for item in client.dispatch_stream_async(
                    local_token, req, native_auth_headers=raw_provider_headers
                )
            ]
            assert any(
                item.get("type") == "done"
                and item["message"]["blocks"][0]["text"] == f"stream:{provider_bearer}"
                for item in async_items
            )

            frames = [
                frame
                async for frame in stream_response(
                    client,
                    local_token,
                    req,
                    "claude-sonnet-4-6",
                    lambda items, _model: [items[0]["message"]["blocks"][0]["text"]],
                    native_auth_headers=raw_provider_headers,
                )
            ]
            assert frames == [f"stream:{provider_bearer}"]

        asyncio.run(_run_async())

        # Every UDS request carried the real attempt token + provider auth in headers,
        # NEVER in the JSON body, and NEVER leaked local_token or X-Unrelated.
        assert len(captured_uds) == 4
        for rec in captured_uds:
            assert rec["headers"][ATTEMPT_TOKEN_HEADER.lower()] == attempt_token
            assert rec["headers"]["authorization"] == provider_bearer
            assert rec["headers"]["chatgpt-account-id"] == account_id
            assert AGENCY_NATIVE_TOKEN_HEADER not in rec["headers"]
            assert "x-unrelated" not in rec["headers"]
            assert provider_bearer not in rec["body"]
            assert account_id not in rec["body"]
            assert local_token not in rec["body"]
            assert attempt_token not in rec["body"]

        # Host boundary rejects wrong attempt token even if someone posts directly to UDS.
        import httpx

        with httpx.Client(
            transport=httpx.HTTPTransport(uds=str(uds_path)),
            base_url="http://agmanager-host",
        ) as raw_client:
            bad_resp = raw_client.post(
                "/llm/dispatch",
                json=req,
                headers={
                    ATTEMPT_TOKEN_HEADER: "wrong-host-attempt-token",
                    "Authorization": provider_bearer,
                },
            )
            assert bad_resp.status_code == 401
    finally:
        client.close()
        server.stop()
        stop_uds_host(uv, thread)
        logger.stop()


def test_concurrent_accounts_in_stream_producer_threads_stay_isolated(tmp_path: Path):
    barrier = threading.Barrier(2)
    backend = _RecordingBackend(barrier=barrier)
    server, logger = _make_server(tmp_path, backend)
    uds_path = tmp_path / "host.sock"
    captured_uds: list[dict] = []
    uv, thread = start_uds_host(
        uds_path, server, attempt_token="attempt-tok", captured_uds_requests=captured_uds
    )
    client = HostServicesClient(str(uds_path))
    client.register_attempt_token("attempt-tok", local_token="local-tok")
    try:
        results: dict[str, str] = {}
        errors: list[BaseException] = []

        def run_account(name: str, bearer: str, acct: str) -> None:
            try:
                items = list(
                    client.dispatch_stream(
                        "local-tok",
                        _sample_agency_request(f"hello from {name}"),
                        native_auth_headers={
                            "Authorization": bearer,
                            "ChatGPT-Account-Id": acct,
                        },
                    )
                )
                done = [item for item in items if item["type"] == "done"][0]
                results[name] = done["message"]["blocks"][0]["text"]
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=run_account, args=("A", "Bearer sk-synth-acct-A", "acct_A"))
        t2 = threading.Thread(target=run_account, args=("B", "Bearer sk-synth-acct-B", "acct_B"))
        t1.start()
        t2.start()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)

        assert not errors
        assert results == {
            "A": "stream:Bearer sk-synth-acct-A",
            "B": "stream:Bearer sk-synth-acct-B",
        }
        assert sorted(backend.seen_stream, key=lambda d: d["authorization"]) == [
            {"authorization": "Bearer sk-synth-acct-A", "chatgpt-account-id": "acct_A"},
            {"authorization": "Bearer sk-synth-acct-B", "chatgpt-account-id": "acct_B"},
        ]
        assert _NATIVE_AUTH_HEADERS.get() is None
    finally:
        client.close()
        server.stop()
        stop_uds_host(uv, thread)
        logger.stop()


def test_cancellation_exceptions_and_unauthenticated_followup_never_reuse_credentials(
    tmp_path: Path,
):
    backend = _RecordingBackend()
    server, logger = _make_server(tmp_path, backend)
    try:
        auth_a = {"Authorization": "Bearer sk-synth-ephemeral"}

        # 1. Sync exception clears context.
        backend.fail_next_sync = RuntimeError("boom sync")
        with pytest.raises(RuntimeError, match="boom sync"):
            server.dispatch(_sample_agency_request("fail sync"), native_auth_headers=auth_a)
        assert _NATIVE_AUTH_HEADERS.get() is None

        # 2. Stream setup exception clears context.
        backend.fail_next_stream_setup = RuntimeError("boom stream setup")
        h_setup = server.start_stream(
            _sample_agency_request("fail setup"), native_auth_headers=auth_a
        )
        first_err = h_setup.first()
        assert first_err["type"] == "error"
        h_setup.cancel_and_join()
        assert _NATIVE_AUTH_HEADERS.get() is None

        # 3. Mid-stream cancellation clears context.
        gate = threading.Event()
        backend.block_stream_event = gate
        backend.stream_started.clear()
        abort = threading.Event()
        h_cancel = server.start_stream(
            _sample_agency_request("cancel mid"),
            abort_event=abort,
            native_auth_headers=auth_a,
        )
        assert backend.stream_started.wait(timeout=5.0)
        h_cancel.cancel()
        gate.set()
        h_cancel.cancel_and_join()
        backend.block_stream_event = None
        assert _NATIVE_AUTH_HEADERS.get() is None

        # 4. Subsequent unauthenticated sync and streaming calls see None.
        res_unauth = server.dispatch(_sample_agency_request("unauth sync"))
        assert res_unauth["message"]["blocks"][0]["text"] == "sync:unauthenticated"
        assert backend.seen_sync[-1] is None

        h_unauth = server.start_stream(_sample_agency_request("unauth stream"))
        item = h_unauth.first()
        assert item["type"] == "done"
        assert item["message"]["blocks"][0]["text"] == "stream:unauthenticated"
        h_unauth.cancel_and_join()
        assert backend.seen_stream[-1] is None
    finally:
        server.stop()
        logger.stop()


def test_prepare_request_and_agency_originated_calls_never_inherit_native_auth(tmp_path: Path):
    backend = _RecordingBackend()
    server, logger = _make_server(tmp_path, backend)
    observed_during_prepare: list[dict | None] = []
    orig_prepare = server._prepare_request
    helper_called = False

    def spying_prepare(request, **kwargs):
        nonlocal helper_called
        observed_during_prepare.append(_NATIVE_AUTH_HEADERS.get())
        # Simulate a plugin/pass making an Agency-originated call during preparation.
        if not helper_called:
            helper_called = True
            server.dispatch(_sample_agency_request("agency-originated helper"))
        return orig_prepare(request, **kwargs)

    server._prepare_request = spying_prepare  # type: ignore[method-assign]
    try:
        res = server.dispatch(
            _sample_agency_request("user turn"),
            native_auth_headers={"Authorization": "Bearer sk-synth-user-only"},
        )
        assert res["message"]["blocks"][0]["text"] == "sync:Bearer sk-synth-user-only"
        # Both _prepare_request invocations saw None.
        assert observed_during_prepare == [None, None]
        # First backend call was the Agency-originated helper (no credentials),
        # second was the originating user turn (with credentials).
        assert backend.seen_sync == [None, {"authorization": "Bearer sk-synth-user-only"}]
    finally:
        server.stop()
        logger.stop()


def test_synthetic_secrets_absent_from_body_store_db_errors_and_profiler(tmp_path: Path):
    backend = _RecordingBackend()
    server, logger = _make_server(tmp_path, backend)
    uds_path = tmp_path / "host.sock"
    captured_uds: list[dict] = []

    secrets = {
        "bearer": "sk-synth-secret-bearer-999",
        "account": "acct-synth-secret-999",
        "local": "cli-local-tok-999",
        "attempt": "host-attempt-tok-999",
    }

    uv, thread = start_uds_host(
        uds_path,
        server,
        attempt_token=secrets["attempt"],
        captured_uds_requests=captured_uds,
    )
    client = HostServicesClient(str(uds_path))
    client.register_attempt_token(secrets["attempt"], local_token=secrets["local"])

    recorded_spans: list[dict] = []
    orig_annotate = getattr(agprof, "detail_metadata", None)

    def _capture_detail(name, payload):
        res = orig_annotate(name, payload) if orig_annotate else {}
        recorded_spans.append({"name": name, "res": res})
        return res

    agprof.detail_metadata = _capture_detail  # type: ignore[method-assign]
    try:
        # Use a custom backend response that doesn't echo the bearer back as text.
        def clean_dispatch(request: dict) -> dict:
            auth = {k.lower(): v for k, v in (_NATIVE_AUTH_HEADERS.get() or {}).items()}
            assert auth.get("authorization") == f"Bearer {secrets['bearer']}"
            assert secrets["local"] not in json.dumps(auth)
            assert secrets["attempt"] not in json.dumps(auth)
            if "trigger_error" in json.dumps(request):
                raise RuntimeError("upstream failed cleanly")
            return {
                "message": {"role": "assistant", "blocks": [{"type": "text", "text": "clean ok"}]},
                "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6},
                "stop_reason": "end_turn",
            }

        backend.dispatch = clean_dispatch  # type: ignore[method-assign]
        provider_headers = {
            "Authorization": f"Bearer {secrets['bearer']}",
            "ChatGPT-Account-Id": secrets["account"],
            AGENCY_NATIVE_TOKEN_HEADER: secrets["local"],
        }

        # 1. Successful turn.
        ok = client.dispatch(
            secrets["local"],
            _sample_agency_request("hello clean"),
            native_auth_headers=provider_headers,
        )
        assert ok["message"]["blocks"][0]["text"] == "clean ok"

        # 2. Error turn.
        with pytest.raises(HostDispatchError) as err_info:
            client.dispatch(
                secrets["local"],
                _sample_agency_request("trigger_error"),
                native_auth_headers=provider_headers,
            )
        error_dump = json.dumps(
            {
                "message": str(err_info.value),
                "provider_error": err_info.value.provider_error,
                "provider_headers": err_info.value.provider_headers,
            }
        )

        # Scan UDS JSON bodies, MessageStore, transcripts, error output, profiler metadata, and SQLite DB.
        artifacts: list[tuple[str, str]] = [
            ("uds_bodies", "\n".join(r["body"] for r in captured_uds)),
            (
                "message_store",
                json.dumps(getattr(server._message_store, "_blocks", {}), default=str),
            ),
            ("transcripts", json.dumps(server._transcript, default=str)),
            ("error_output", error_dump),
            ("profiler_metadata", json.dumps(recorded_spans, default=str)),
        ]

        # Flush and scan every table in the SQLite log database.
        logger.stop()
        db_files = list(tmp_path.rglob("*.db"))
        assert db_files
        for db_path in db_files:
            conn = sqlite3.connect(str(db_path))
            try:
                tables = [
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                ]
                db_rows = []
                for table in tables:
                    db_rows.extend(conn.execute(f"SELECT * FROM {table}").fetchall())
                artifacts.append((f"sqlite:{db_path.name}", json.dumps(db_rows, default=str)))
            finally:
                conn.close()

        for artifact_name, blob in artifacts:
            for secret_name, secret_val in secrets.items():
                assert secret_val not in blob, f"secret {secret_name} leaked into {artifact_name}"
    finally:
        if orig_annotate is not None:
            agprof.detail_metadata = orig_annotate  # type: ignore[method-assign]
        client.close()
        server.stop()
        stop_uds_host(uv, thread)
        logger.stop()


_AUTH = {"Authorization": "Bearer tok"}


@pytest.fixture
def native_host(tmp_path, monkeypatch, request):
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "codex_home"))
    cfg = agconfig(
        llmconfig(provider="harness_default"),
        agentconfig(harness=getattr(request, "param", "claude_code"), cli_mode=True),
        dataloggerconfig(db_path=str(tmp_path / "logs.db")),
    )
    logger = agDataLogger(cfg, default_name="native")
    logger.start()
    server = LlmHandlerServer(cfg, logger, LlmUsageTracker())
    path = tmp_path / "host.sock"
    uv, thread = start_uds_host(path, server, attempt_token="att")
    client = HostServicesClient(str(path))
    client.register_attempt_token("att", local_token="loc")

    def install(handler):
        transport = httpx.MockTransport(handler)
        monkeypatch.setattr(
            server._backend, "_client", lambda url: httpx.Client(transport=transport)
        )
        monkeypatch.setattr(
            server._backend, "_aux_client", lambda url: httpx.AsyncClient(transport=transport)
        )

    try:
        yield server, client, install
    finally:
        client.close()
        server.stop()
        stop_uds_host(uv, thread)
        logger.stop()


def test_native_model_changes_and_usage_headers(native_host, tmp_path, monkeypatch):
    from agency.engine.host_servers.llm_handler_server import _StreamHandle

    server, client, install = native_host
    published = []
    register = _StreamHandle.register_stream_exchange

    def capture_publication(handle, item=None, **fields):
        if item and item["type"] == "done":
            # Snapshot before the producer can mutate the queued message.
            published.append(json.loads(json.dumps(item["message"])))
        return register(handle, item, **fields)

    monkeypatch.setattr(_StreamHandle, "register_stream_exchange", capture_publication)

    def anth_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        model = body["model"]
        resp_headers = {
            "anthropic-ratelimit-tokens-remaining": "9500",
            "set-cookie": "session=drop-me",
        }
        if body.get("stream"):
            sse = (
                f'event: message_start\ndata: {{"type":"message_start","message":{{"id":"m1","model":"{model}","usage":{{"input_tokens":8}}}}}}\n\n'
                'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
                f'event: content_block_delta\ndata: {{"type":"content_block_delta","index":0,"delta":{{"type":"text_delta","text":"hi {model}"}}}}\n\n'
                'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
                'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":4}}\n\n'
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
                "id": "m0",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [{"type": "text", "text": f"sync {model}"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 6, "output_tokens": 3},
            },
            headers=resp_headers,
        )

    install(anth_handler)
    assert server.context_limit() is None
    assert client.resolve_model("loc") == ""
    models = ["claude-sonnet-4-6", "claude-opus-5-5"]
    for stream, model in enumerate(models):
        req = _sample_agency_request(model=model)
        if stream:
            result = list(client.dispatch_stream("loc", req, native_auth_headers=_AUTH))[-1]
        else:
            result = client.dispatch("loc", req, native_auth_headers=_AUTH)
        assert result["provider_headers"]["anthropic-ratelimit-tokens-remaining"] == "9500"
        assert "set-cookie" not in result["provider_headers"]
        assert (
            next(b for b in result["message"]["blocks"] if b["type"] == "metadata")["model"]
            == model
        )
    assert next(b for b in published[0]["blocks"] if b["type"] == "metadata")["model"] == models[1]
    conn = sqlite3.connect(tmp_path / "logs.db")
    try:
        rows = conn.execute("SELECT payload FROM events WHERE type='agent_state' ORDER BY id")
        assert [json.loads(r[0])["model"] for r in rows] == models
    finally:
        conn.close()


@pytest.mark.parametrize("native_host", ["codex"], indirect=True)
def test_codex_stream_headers(native_host):
    from agency.llm.responses_translator import request_to_agency

    _, client, install = native_host

    def codex_handler(request: httpx.Request) -> httpx.Response:
        sse = (
            'data: {"type":"response.completed","response":{"id":"r1","status":"completed",'
            '"output":[{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ok"}]}],'
            '"usage":{"input_tokens":5,"output_tokens":2,"total_tokens":7}}}\n\n'
        ).encode()
        return httpx.Response(
            200,
            content=sse,
            headers={
                "content-type": "text/event-stream",
                "x-codex-usage-remaining": "80",
                "set-cookie": "secret=1",
            },
        )

    install(codex_handler)
    req = request_to_agency({"model": "gpt-6.2-sol", "input": "hi"})
    done = list(client.dispatch_stream("loc", req, native_auth_headers=_AUTH))[-1]
    assert done["provider_headers"]["x-codex-usage-remaining"] == "80"
    assert "set-cookie" not in done["provider_headers"]
    assert (
        next(b for b in done["message"]["blocks"] if b["type"] == "metadata")["model"]
        == "gpt-6.2-sol"
    )


@pytest.mark.parametrize(
    ("status", "err_type", "extra_hdrs"),
    [
        (401, "authentication_error", {"www-authenticate": "Bearer", "set-cookie": "s=1"}),
        (
            429,
            "rate_limit_error",
            {"retry-after": "7", "anthropic-ratelimit-requests-remaining": "0"},
        ),
        (503, "overloaded_error", {"x-request-id": "req_503"}),
    ],
)
def test_native_errors_never_retry(native_host, status, err_type, extra_hdrs):
    _, client, install = native_host
    calls = []
    body = {"type": "error", "error": {"type": err_type, "message": f"err {status}"}}

    def handler(request):
        calls.append(request)
        return httpx.Response(status, json=body, headers=extra_hdrs)

    install(handler)
    for stream in (False, True):
        calls.clear()
        with pytest.raises(HostDispatchError) as caught:
            req = _sample_agency_request()
            if stream:
                list(client.dispatch_stream("loc", req, native_auth_headers=_AUTH))
            else:
                client.dispatch("loc", req, native_auth_headers=_AUTH)
        assert len(calls) == 1
        error = caught.value
        assert error.status_code == status
        assert error.transient == (status != 401)
        assert error.provider_error == body
        assert "set-cookie" not in error.provider_headers
        for key, value in extra_hdrs.items():
            if key != "set-cookie":
                assert error.provider_headers[key] == value


def test_native_partial_stream_disconnect_surfaces_without_duplicate_call(native_host):
    _, client, install = native_host
    calls = 0

    class _DroppingStream(httpx.SyncByteStream):
        def __iter__(self):
            yield (
                b'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":5}}}\n\n'
                b'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
                b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"partial"}}\n\n'
            )
            raise httpx.RemoteProtocolError("peer closed connection mid-stream")

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_DroppingStream(),
        )

    install(handler)
    with pytest.raises(HostDispatchError) as caught:
        list(client.dispatch_stream("loc", _sample_agency_request(), native_auth_headers=_AUTH))
    assert caught.value.status_code == 503
    assert calls == 1


@pytest.mark.parametrize("native_host", ["claude_code", "codex"], indirect=True)
@pytest.mark.anyio
async def test_auxiliary_routes_are_unrecorded(native_host):
    server, client, install = native_host
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"ok": True}, headers={"set-cookie": "drop"})

    install(handler)
    codex = server._agconfig.agent.harness == "codex"
    method, path = ("GET", "/v1/models") if codex else ("POST", "/v1/messages/count_tokens")
    content = b"" if codex else b'{"messages":[]}'
    status, headers, body = await client.native_http(
        "loc",
        method,
        path,
        query="client_version=1",
        headers={"Content-Type": "application/json"},
        content=content,
        native_auth_headers={
            **_AUTH,
            "ChatGPT-Account-Id": "acct",
            AGENCY_NATIVE_TOKEN_HEADER: "loc",
        },
    )
    assert status == 200 and json.loads(body) == {"ok": True}
    assert "set-cookie" not in headers
    req = seen[0]
    assert req.method == method and req.content == content
    assert req.headers["authorization"] == "Bearer tok"
    assert ATTEMPT_TOKEN_HEADER not in req.headers and AGENCY_NATIVE_TOKEN_HEADER not in req.headers
    if codex:
        assert str(req.url) == "https://chatgpt.com/backend-api/codex/models?client_version=1"
        assert req.headers["chatgpt-account-id"] == "acct"
    else:
        assert req.url.path == path
        assert req.headers["content-type"] == "application/json"
    for verb, route in [
        ("GET" if not codex else "POST", path),
        ("POST", "/v1/messages"),
        ("POST", "/v1/responses"),
        ("POST", "/v1/responses/compact"),
        ("GET", "/api/oauth/profile"),
        ("GET", "/v1/../secret"),
        ("GET", "/v1/admin"),
    ]:
        assert (await client.native_http("loc", verb, route))[0] == 404
    assert len(seen) == 1
    assert server.get_all_transcripts() == []
    assert len(server.message_store) == 0
    assert not server.message_store.message_block_lookup


@pytest.mark.parametrize("native_host", ["claude_code", "codex"], indirect=True)
@pytest.mark.anyio
async def test_aux_disconnect_cancels_upstream(native_host):
    server, client, install = native_host
    started = threading.Event()
    closed = threading.Event()

    async def handler(request):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            closed.set()

    install(handler)
    app = FastAPI()
    codex = server._agconfig.agent.harness == "codex"
    adapter = CodexAdapter if codex else ClaudeCodeAdapter
    adapter(server._agconfig).register(app, client)
    method, path = ("GET", "/v1/models") if codex else ("POST", "/v1/messages/count_tokens")
    scope = {
        "type": "http",
        "method": method,
        "path": path,
        "query_string": b"",
        "scheme": "http",
        "server": ("127.0.0.1", 80),
        "headers": [
            (AGENCY_NATIVE_TOKEN_HEADER.encode(), b"loc"),
            (b"authorization", b"Bearer tok"),
        ],
    }
    body_sent = False
    statuses = []

    async def receive():
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {"type": "http.request", "body": b"{}"}
        assert await asyncio.to_thread(started.wait, 3)
        return {"type": "http.disconnect"}

    async def send(event):
        if event["type"] == "http.response.start":
            statuses.append(event["status"])

    await asyncio.wait_for(app(scope, receive, send), 5)
    assert statuses == [499]
    assert await asyncio.to_thread(closed.wait, 3)


@pytest.mark.parametrize("native_host", ["claude_code", "codex"], indirect=True)
def test_cli_requires_bearer_and_preserves_plain_provider_errors(native_host):
    server, client, install = native_host
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(
            429, content=body, headers={"retry-after": "8", "set-cookie": "secret"}
        )

    install(handler)
    app = FastAPI()
    codex = server._agconfig.agent.harness == "codex"
    adapter = CodexAdapter if codex else ClaudeCodeAdapter
    adapter(server._agconfig).register(app, client)
    path = "/v1/responses" if codex else "/v1/messages"
    payload = (
        {"model": "gpt-5.4", "input": "hi"}
        if codex
        else {
            "model": "claude-sonnet-4-6",
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "hi"}],
        }
    )
    local = {AGENCY_NATIVE_TOKEN_HEADER: "loc"}
    with TestClient(app) as cli:
        for invalid in (
            {"cookie": "id=test"},
            {"chatgpt-account-id": "acct"},
            {"x-api-key": "key"},
            {"authorization": "Basic token"},
        ):
            assert cli.post(path, headers={**local, **invalid}, json=payload).status_code == 401
        assert not calls
        for body in (b"slow down", b""):
            for stream in (True, False):
                response = cli.post(
                    path,
                    headers={**local, **_AUTH, "cookie": "id=test", "x-api-key": "drop"},
                    json={**payload, "stream": stream},
                )
                assert response.status_code == 429
                assert response.content == body
                assert response.headers["retry-after"] == "8"
                assert "set-cookie" not in response.headers
                assert "cookie" not in calls[-1].headers and "x-api-key" not in calls[-1].headers
        assert len(calls) == 4


@pytest.mark.parametrize(
    "ending", [b"", b'data: broken\n\nevent: message_stop\ndata: {"type":"message_stop"}\n\n']
)
def test_invalid_claude_stream_is_not_retried_or_marked_complete(native_host, ending):
    server, client, install = native_host
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=b'event: message_start\ndata: {"type":"message_start","message":{"usage":{"input_tokens":5}}}\n\n'
            b'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":"partial"}}\n\n'
            + ending,
        )

    install(handler)
    with pytest.raises(HostDispatchError) as caught:
        list(client.dispatch_stream("loc", _sample_agency_request(), native_auth_headers=_AUTH))
    assert caught.value.status_code == 502
    assert len(calls) == 1
    if not ending:
        server._backend.agconfig.llm.strict_stream_termination = False
        events = list(
            client.dispatch_stream("loc", _sample_agency_request(), native_auth_headers=_AUTH)
        )
        assert events[-1]["type"] == "done"
        assert events[-1]["usage"]["prompt_tokens"] == 5

from __future__ import annotations

import asyncio
import json
import threading

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agency.harness._syscall_event import agsyscallevent
from agency.harness.clients.host_services_client import HostServicesClient
from agency.harness.interaction_router import build_router as build_interaction_router
from agency.harness.mcp_proxy import build_router as build_mcp_router
from agency.harness.protocol import ATTEMPT_TOKEN_HEADER


def test_check_syscall_sends_the_idempotency_key_only_when_given():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"allowed": True})

    syscall = agsyscallevent(
        syscall="execve",
        pid=12,
        tid=12,
        argv=["/bin/true"],
        envp=None,
        path="/bin/true",
        timestamp=1.0,
    )
    bridge = _bridge(handler)
    try:
        bridge.check_syscall_policy("token", syscall)
        bridge.check_syscall_policy("token", syscall, "key-1")
    finally:
        bridge.close()

    assert "idempotency_key" not in bodies[0]
    assert bodies[1]["idempotency_key"] == "key-1"


def test_pooled_host_connections_expire_before_the_servers_keep_alive(monkeypatch):
    created = []
    real_transport = httpx.HTTPTransport
    monkeypatch.setattr(
        httpx, "HTTPTransport", lambda **kwargs: created.append(kwargs) or real_transport(**kwargs)
    )

    first = HostServicesClient("/unused/host.sock")
    second = HostServicesClient("/unused/host.sock")
    try:
        first.close()
        second.close()
    finally:
        pass

    assert len(created) == 2
    assert [kwargs["limits"].keepalive_expiry for kwargs in created] == [0.5, 0.5]
    assert all(kwargs["uds"] == "/unused/host.sock" for kwargs in created)


@pytest.mark.parametrize("streamed", [False, True])
def test_async_dispatch_preserves_permanent_error(monkeypatch, streamed):
    from agency.harness.clients.host_services_client import HostDispatchError

    provider_error = {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "native error"},
    }

    def handler(request):
        if streamed:
            return httpx.Response(
                200,
                text=json.dumps(
                    {
                        "type": "error",
                        "message": "synthetic",
                        "status_code": 400,
                        "transient": False,
                        "provider_error": provider_error,
                        "provider_headers": {"retry-after": "2"},
                    }
                )
                + "\n",
            )
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": "synthetic",
                    "transient": False,
                    "provider_error": provider_error,
                    "provider_headers": {"retry-after": "2"},
                }
            },
        )

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(httpx, "AsyncHTTPTransport", lambda **kwargs: transport)
    bridge = _bridge(handler)

    async def consume():
        with pytest.raises(HostDispatchError) as caught:
            async for _ in bridge.dispatch_stream_async("token", {}):
                pass
        assert caught.value.status_code == 400
        assert caught.value.transient is False
        assert caught.value.provider_error == provider_error
        assert caught.value.provider_headers == {"retry-after": "2"}

    try:
        asyncio.run(consume())
    finally:
        bridge.client.close()


def _bridge(handler, token: str = "token"):
    bridge = HostServicesClient.__new__(HostServicesClient)
    bridge.client = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="http://agency-host"
    )
    bridge._uds_path = "/unused/test-host.sock"
    bridge._timeout_s = 300
    bridge._new_mcp_async_client = lambda: httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://agency-host",
    )
    bridge._attempt_token_lock = threading.Lock()
    bridge._active_attempt_token = None
    bridge.register_attempt_token(token)
    return bridge


def test_bridge_uses_stable_host_service_routes_and_request_shapes():
    requests = []

    def handler(request):
        requests.append(request)
        assert request.headers[ATTEMPT_TOKEN_HEADER] == "token"
        responses = {
            ("GET", "/llm/resolve_model"): {"model": "gpt-test"},
            ("GET", "/llm/context_limit"): {"context_limit": 128_000},
            ("POST", "/interaction/record_event"): {"ok": True},
            ("POST", "/interaction/check_tool"): {"allowed": False, "reason": "blocked"},
            ("POST", "/interaction/check_syscall"): {"allowed": True, "reason": None},
            ("POST", "/interaction/record_span"): {"ok": True},
            ("POST", "/interaction/record_samples"): {"ok": True, "rejected": 0},
            ("POST", "/interaction/profile_settings"): {"enabled": True, "automatic": None},
        }
        return httpx.Response(200, json=responses[(request.method, request.url.path)])

    bridge = _bridge(handler)
    try:
        assert bridge.resolve_model("token") == "gpt-test"
        assert bridge.context_limit("token") == 128_000
        bridge.log_warning("token", "bad shape")
        assert bridge.check_tool_policy("token", "bash", {"cmd": "x"}) == {
            "decision": "deny",
            "reason": "blocked",
            "call_id": None,
        }
        syscall = agsyscallevent(
            syscall="execve",
            pid=12,
            tid=12,
            argv=["/bin/true"],
            envp=None,
            path="/bin/true",
            timestamp=1.0,
        )
        assert bridge.check_syscall_policy("token", syscall) == (
            True,
            None,
            None,
            None,
            None,
            None,
        )
        assert bridge.record_profiler_span(
            "token", {"name": "turn0", "span_id": "s1", "attributes": {}}
        ) == {"ok": True}
        assert bridge.record_profiler_samples("token", [{"name": "f"}]) == {
            "ok": True,
            "rejected": 0,
        }
        assert bridge.profiler_settings("token") == {"enabled": True, "automatic": None}
    finally:
        bridge.close()

    bodies = [json.loads(request.content) if request.content else None for request in requests]
    assert bodies == [
        None,
        None,
        {"type": "warning", "payload": {"message": "bad shape"}},
        {"tool_name": "bash", "tool_input": {"cmd": "x"}},
        {
            "syscall": "execve",
            "pid": 12,
            "tid": 12,
            "argv": ["/bin/true"],
            "envp": None,
            "path": "/bin/true",
            "timestamp": 1.0,
            "tool_name": None,
            "tool_args": None,
            "program": None,
            "address": None,
            "port": None,
        },
        {"name": "turn0", "span_id": "s1", "attributes": {}},
        {"samples": [{"name": "f"}]},
        {},
    ]


def test_bridge_complete_tool_and_syscall_policy_post_expected_routes():
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"ok": True})

    bridge = _bridge(handler)
    try:
        bridge.complete_tool_policy("token", "call-1", result={"stdout": "ok"})
        bridge.complete_syscall_policy("token", "call-2", return_value=3)
    finally:
        bridge.close()

    assert seen == [
        (
            "POST",
            "/interaction/complete_tool",
            {"call_id": "call-1", "result": {"stdout": "ok"}, "error": None},
        ),
        (
            "POST",
            "/interaction/complete_syscall",
            {"call_id": "call-2", "return_value": 3, "error": None},
        ),
    ]


def test_bridge_dispatch_uses_llm_route_and_preserves_agency_response():
    seen = []
    agency_response = {
        "message": {"role": "assistant", "blocks": [{"type": "text", "index": 0, "text": "hello"}]},
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        "stop_reason": "stop",
    }

    def handler(request):
        assert request.headers[ATTEMPT_TOKEN_HEADER] == "token"
        seen.append((request.method, request.url.path, json.loads(request.content)))
        return httpx.Response(200, json=agency_response)

    bridge = _bridge(handler)
    try:
        result = bridge.dispatch("token", {"model": "gpt-test", "messages": []})
    finally:
        bridge.close()

    assert result == agency_response
    assert seen == [("POST", "/llm/dispatch", {"model": "gpt-test", "messages": []})]


def test_bridge_stream_dispatch_yields_wire_items_and_stops_at_done():
    def handler(request):
        assert request.url.path == "/llm/dispatch"
        assert request.headers[ATTEMPT_TOKEN_HEADER] == "token"
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(
            200,
            content=(
                b'{"type":"delta","content":"hel"}\n'
                b'{"type":"delta","content":"lo"}\n'
                b'{"type":"done","message":{"role":"assistant","blocks":'
                b'[{"type":"text","index":0,"text":"hello"}]},'
                b'"usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3},'
                b'"stop_reason":"stop"}\n'
            ),
            headers={"content-type": "application/x-ndjson"},
        )

    bridge = _bridge(handler)
    try:
        items = list(bridge.dispatch_stream("token", {"model": "gpt-test", "messages": []}))
    finally:
        bridge.close()

    assert items[0] == {"type": "delta", "content": "hel"}
    assert items[1] == {"type": "delta", "content": "lo"}
    assert items[2]["type"] == "done"
    assert items[2]["stop_reason"] == "stop"
    assert items[2]["message"]["blocks"] == [{"type": "text", "index": 0, "text": "hello"}]


def test_bridge_rejects_stale_token_before_host_request():
    requests = []
    bridge = _bridge(lambda request: requests.append(request) or httpx.Response(200, json={}))
    try:
        assert bridge.validate_token("non-ascii-é") is False
        assert bridge.validate_token("malformed-\ud800") is False
        assert bridge.clear_attempt_token("token") is True
        bridge.register_attempt_token("successor")
        assert bridge.clear_attempt_token("token") is False
        assert bridge.validate_token("successor") is True
        try:
            bridge.dispatch("token", {"messages": []})
        except RuntimeError as exc:
            assert str(exc) == "unknown or missing bearer token"
        else:
            raise AssertionError("stale token was accepted")
    finally:
        bridge.close()

    assert requests == []


def test_profiler_and_context_routes_reject_unknown_tokens():
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path))
        return httpx.Response(200, json={"enabled": False, "automatic": None})

    bridge = _bridge(handler)
    app = FastAPI()
    app.include_router(build_interaction_router(bridge))
    try:
        with TestClient(app) as client:
            assert (
                client.post(
                    "/agprof/span",
                    headers={"Authorization": "Bearer stale"},
                    json={"name": "span"},
                ).status_code
                == 401
            )
            assert (
                client.post(
                    "/agprof/samples",
                    headers={"Authorization": "Bearer stale"},
                    json={"samples": []},
                ).status_code
                == 401
            )
            assert (
                client.get(
                    "/agprof/status",
                    headers={"Authorization": "Bearer stale"},
                ).status_code
                == 401
            )
            status = client.get(
                "/agprof/status",
                headers={"Authorization": "Bearer token"},
            )
            assert status.status_code == 200
            assert status.json() == {"enabled": False, "automatic": None}
            assert seen == [("POST", "/interaction/profile_settings")]
            assert (
                client.post(
                    "/internal/context_limit",
                    json={"token": "stale"},
                ).status_code
                == 401
            )
    finally:
        bridge.close()


def test_mcp_proxy_requires_active_token_replaces_spoofed_header_and_preserves_response_headers():
    seen = []

    class JsonResponseStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"jsonrpc":"2.0","result":{}}'

    def handler(request):
        seen.append(request)
        assert request.headers[ATTEMPT_TOKEN_HEADER] == "token"
        return httpx.Response(
            200,
            stream=JsonResponseStream(),
            headers={
                "content-type": "application/json",
                "mcp-session-id": "session-1",
            },
        )

    bridge = _bridge(handler)
    app = FastAPI()
    app.include_router(build_mcp_router(bridge))
    try:
        with TestClient(app) as client:
            assert client.post("/mcp", json={}).status_code == 401
            response = client.post(
                "/mcp?mode=test",
                headers={
                    "Authorization": "Bearer token",
                    ATTEMPT_TOKEN_HEADER: "spoofed",
                },
                content=b'{"jsonrpc":"2.0"}',
            )
    finally:
        bridge.close()

    assert response.status_code == 200
    assert response.headers["mcp-session-id"] == "session-1"
    assert response.json() == {"jsonrpc": "2.0", "result": {}}
    assert len(seen) == 1
    assert dict(seen[0].url.params) == {"mode": "test"}


def test_mcp_proxy_streams_and_closes_long_lived_upstream_on_client_disconnect():
    class LongLivedStream(httpx.AsyncByteStream):
        def __init__(self):
            self.closed = asyncio.Event()
            self.keep_open = asyncio.Event()

        async def __aiter__(self):
            yield b"event: endpoint\ndata: /messages\n\n"
            await self.keep_open.wait()

        async def aclose(self):
            self.closed.set()

    async def scenario():
        stream = LongLivedStream()
        seen = []

        async def handler(request):
            seen.append(request)
            return httpx.Response(
                200,
                stream=stream,
                headers={"content-type": "text/event-stream"},
            )

        bridge = _bridge(handler)
        app = FastAPI()
        app.include_router(build_mcp_router(bridge))
        first_chunk_sent = asyncio.Event()
        request_delivered = False
        sent = []

        async def receive():
            nonlocal request_delivered
            if not request_delivered:
                request_delivered = True
                return {"type": "http.request", "body": b"", "more_body": False}
            await first_chunk_sent.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)
            if message["type"] == "http.response.body" and message.get("body"):
                first_chunk_sent.set()

        await app(
            {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.3"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": "/mcp",
                "raw_path": b"/mcp",
                "query_string": b"",
                "root_path": "",
                "headers": [(b"authorization", b"Bearer token")],
                "client": ("test", 1),
                "server": ("test", 80),
            },
            receive,
            send,
        )
        bridge.close()
        stream.keep_open.set()

        assert len(seen) == 1
        assert seen[0].headers[ATTEMPT_TOKEN_HEADER] == "token"
        assert sent[0]["type"] == "http.response.start"
        assert sent[0]["status"] == 200
        assert any(
            message["type"] == "http.response.body"
            and message.get("body") == b"event: endpoint\ndata: /messages\n\n"
            for message in sent
        )
        assert stream.closed.is_set()

    asyncio.run(scenario())


def test_profiler_bridge_calls_use_a_safe_timeout_not_2s():
    """record_profiler_span/record_profiler_samples/profiler_settings used to
    hardcode timeout=2.0 -- tighter than the 10s the container-side bridge in
    pty/driver.py now waits, so this inner leg would become the new binding
    constraint and could still silently drop harness:* phase spans under load
    even after that outer timeout was fixed. Guard the actual per-request
    httpx timeout directly rather than just the outer value."""
    seen_timeouts = []

    def handler(request):
        seen_timeouts.append(request.extensions.get("timeout"))
        return httpx.Response(
            200, json={"ok": True, "enabled": True, "automatic": None, "rejected": 0}
        )

    bridge = _bridge(handler)
    try:
        bridge.record_profiler_span("token", {"name": "s", "span_id": "1", "attributes": {}})
        bridge.record_profiler_samples("token", [{"name": "f"}])
        bridge.profiler_settings("token")
    finally:
        bridge.close()

    assert len(seen_timeouts) == 3
    for timeout in seen_timeouts:
        assert timeout["connect"] >= 5.0
        assert timeout["read"] >= 5.0


def test_permission_hook_identity_survives_router_rpc_and_host_completion():
    from tests.engine.host_servers_tests.test_host_interaction_server import (
        _make_server,
        _FakeDataLogger,
    )

    logger = _FakeDataLogger()
    host = _make_server(data_logger=logger)
    with TestClient(host.build_app()) as host_client:

        def handler(request):
            response = host_client.post(
                request.url.path.removeprefix("/interaction"), json=json.loads(request.content)
            )
            return httpx.Response(response.status_code, json=response.json())

        bridge = _bridge(handler)
        app = FastAPI()
        app.include_router(build_interaction_router(bridge))
        try:
            with TestClient(app) as client:
                admission = client.post(
                    "/agpolicy/check_tool",
                    headers={"Authorization": "Bearer token"},
                    json={
                        "tool_name": "Bash",
                        "tool_input": {"command": "local fixture"},
                        "model_tool_call_id": "model-use-id",
                    },
                )
                assert admission.status_code == 200 and admission.json()["decision"] == "allow"
                assert (
                    client.post(
                        "/agpolicy/complete_tool",
                        headers={"Authorization": "Bearer token"},
                        json={"call_id": admission.json()["call_id"], "result": "ok"},
                    ).status_code
                    == 200
                )
            calls = [
                payload
                for kind, payload, *_ in logger.events
                if kind in {"tool_call", "tool_result"}
            ]
            assert len(calls) == 2
            assert all(payload["model_tool_call_id"] == "model-use-id" for payload in calls)
        finally:
            bridge.client.close()


def _recorded_failures(requests):
    return [
        json.loads(request.content)["payload"]
        for request in requests
        if request.url.path == "/interaction/record_event"
        and json.loads(request.content)["type"] == "hook_admission_failure"
    ]


def _policy_check_app(handler):
    bridge = _bridge(handler)
    app = FastAPI()
    app.include_router(build_interaction_router(bridge))
    return bridge, app


def test_a_rejected_hook_token_is_recorded_as_an_admission_failure():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"ok": True})

    bridge, app = _policy_check_app(handler)
    try:
        with TestClient(app) as client:
            response = client.post(
                "/agpolicy/check_tool",
                headers={"Authorization": "Bearer stale"},
                json={"tool_name": "Bash", "tool_input": {}},
            )
    finally:
        bridge.close()

    assert response.status_code == 401
    assert response.json()["decision"] == "deny"
    assert _recorded_failures(requests) == [
        {
            "stage": "token_rejected",
            "reason": "unknown or missing bearer token",
            "tool_name": None,
        }
    ]
    assert requests[0].headers[ATTEMPT_TOKEN_HEADER] == "token"


def test_a_host_error_during_admission_denies_with_the_cause_and_is_recorded():
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.path == "/interaction/check_tool":
            return httpx.Response(500, json={"error": "host exploded"})
        return httpx.Response(200, json={"ok": True})

    bridge, app = _policy_check_app(handler)
    try:
        with TestClient(app) as client:
            response = client.post(
                "/agpolicy/check_tool",
                headers={"Authorization": "Bearer token"},
                json={"tool_name": "Bash", "tool_input": {"command": "ls"}},
            )
    finally:
        bridge.close()

    assert response.status_code == 200
    body = response.json()
    assert body["decision"] == "deny"
    assert body["reason"].startswith("admission failed in the harness manager: HTTPStatusError")
    [failure] = _recorded_failures(requests)
    assert failure["stage"] == "host_call_failed"
    assert failure["tool_name"] == "Bash"
    assert failure["reason"] == body["reason"]
    assert failure["seconds_waited"] >= 0


def test_a_failure_to_record_a_failure_still_returns_the_explained_deny():
    def handler(request):
        return httpx.Response(500, json={"error": "host exploded"})

    bridge, app = _policy_check_app(handler)
    try:
        with TestClient(app) as client:
            response = client.post(
                "/agpolicy/check_tool",
                headers={"Authorization": "Bearer token"},
                json={"tool_name": "Bash", "tool_input": {}},
            )
    finally:
        bridge.close()

    assert response.status_code == 200
    assert response.json()["decision"] == "deny"


def _post_check_tool_through_asgi(app, *, hook_stays_connected: bool):
    """Deliver one admission request, then either keep the connection open or drop it."""
    sent = []
    body_delivered = False

    async def receive():
        nonlocal body_delivered
        if not body_delivered:
            body_delivered = True
            return {
                "type": "http.request",
                "body": json.dumps({"tool_name": "Bash", "tool_input": {}}).encode(),
                "more_body": False,
            }
        if hook_stays_connected:
            await asyncio.Event().wait()
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    asyncio.run(
        app(
            {
                "type": "http",
                "asgi": {"version": "3.0", "spec_version": "2.3"},
                "http_version": "1.1",
                "method": "POST",
                "scheme": "http",
                "path": "/agpolicy/check_tool",
                "raw_path": b"/agpolicy/check_tool",
                "query_string": b"",
                "root_path": "",
                "headers": [
                    (b"authorization", b"Bearer token"),
                    (b"content-type", b"application/json"),
                ],
                "client": ("test", 1),
                "server": ("test", 80),
            },
            receive,
            send,
        )
    )
    return sent


def test_a_hook_that_gave_up_before_the_answer_is_recorded_with_the_hosts_decision():
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.path == "/interaction/check_tool":
            return httpx.Response(200, json={"allowed": True, "reason": None, "call_id": "c1"})
        return httpx.Response(200, json={"ok": True})

    bridge, app = _policy_check_app(handler)
    try:
        _post_check_tool_through_asgi(app, hook_stays_connected=False)
    finally:
        bridge.close()

    [failure] = _recorded_failures(requests)
    assert failure["stage"] == "hook_gone_before_answer"
    assert failure["tool_name"] == "Bash"
    assert failure["host_decision"] == "allow"
    assert failure["call_id"] == "c1"


def test_a_hook_that_waits_for_the_answer_records_no_failure():
    requests = []

    def handler(request):
        requests.append(request)
        if request.url.path == "/interaction/check_tool":
            return httpx.Response(200, json={"allowed": True, "reason": None, "call_id": "c1"})
        return httpx.Response(200, json={"ok": True})

    bridge, app = _policy_check_app(handler)
    try:
        sent = _post_check_tool_through_asgi(app, hook_stays_connected=True)
    finally:
        bridge.close()

    assert _recorded_failures(requests) == []
    assert sent[0]["status"] == 200


def test_bridge_sends_a_caller_chosen_call_id_with_the_syscall_admission_only_when_given():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"allowed": True})

    syscall = agsyscallevent(
        syscall="connect", pid=12, tid=12, argv=None, envp=None, path=None, timestamp=1.0
    )
    bridge = _bridge(handler)
    try:
        bridge.check_syscall_policy("token", syscall)
        bridge.check_syscall_policy("token", syscall, call_id="a" * 32)
    finally:
        bridge.close()

    assert "call_id" not in bodies[0]
    assert bodies[1]["call_id"] == "a" * 32


def test_recording_a_hook_failure_needs_an_active_attempt():
    bridge = _bridge(lambda request: httpx.Response(200, json={"ok": True}))
    try:
        bridge.clear_attempt_token("token")
        with pytest.raises(RuntimeError, match="no active upstream attempt token"):
            bridge.record_hook_admission_failure({"stage": "token_rejected"})
    finally:
        bridge.close()


@pytest.mark.parametrize(
    "method, event_type",
    [
        ("record_mcp_request", "mcp_request"),
        ("record_harness_cli_log", "harness_cli_log"),
        ("record_connection_outcome", "connection_outcome"),
        ("record_time_control_degraded", "time_control_degraded"),
    ],
)
def test_a_recorded_event_is_posted_with_its_type_payload_and_attempt_token(method, event_type):
    seen = []

    def handler(request):
        seen.append((request.url.path, json.loads(request.content), dict(request.headers)))
        return httpx.Response(200, json={"ok": True})

    bridge = _bridge(handler)
    try:
        getattr(bridge, method)("token", {"detail": 1})
    finally:
        bridge.close()
    ((path, body, headers),) = seen
    assert path == "/interaction/record_event"
    assert body == {"type": event_type, "payload": {"detail": 1}}
    assert ATTEMPT_TOKEN_HEADER.lower() in headers


def test_a_recorded_event_the_host_refuses_raises_to_the_caller():
    bridge = _bridge(lambda request: httpx.Response(500, json={"error": "down"}))
    try:
        with pytest.raises(httpx.HTTPStatusError):
            bridge.record_mcp_request("token", {})
    finally:
        bridge.close()


def _execve_event():
    return agsyscallevent(
        syscall="execve",
        pid=12,
        tid=12,
        argv=["/bin/true"],
        envp=None,
        path="/bin/true",
        timestamp=1.0,
    )


def test_check_syscall_policy_returns_the_device_nodes_the_exec_must_not_see():
    handler = lambda request: httpx.Response(  # noqa: E731
        200,
        json={
            "allowed": True,
            "reason": None,
            "call_id": "call-1",
            "env_overrides": None,
            "gpu_state": "granted",
            "hidden_devices": ["/dev/nvidia0", "/dev/nvidia2"],
        },
    )
    bridge = _bridge(handler)
    try:
        assert bridge.check_syscall_policy("token", _execve_event()) == (
            True,
            None,
            "call-1",
            None,
            "granted",
            ["/dev/nvidia0", "/dev/nvidia2"],
        )
    finally:
        bridge.client.close()


def test_wait_for_gpus_returns_the_device_nodes_the_exec_must_not_see():
    requests = []

    def handler(request):
        requests.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"hidden_devices": ["/dev/nvidia1"]})

    bridge = _bridge(handler)
    try:
        assert bridge.wait_for_gpus("token", 77) == ["/dev/nvidia1"]
        assert requests == [("/interaction/gpu_wait", {"pid": 77})]
    finally:
        bridge.client.close()


def test_wait_for_gpus_returns_none_when_the_wait_was_cancelled():
    bridge = _bridge(lambda request: httpx.Response(200, json={"hidden_devices": None}))
    try:
        assert bridge.wait_for_gpus("token", 77) is None
    finally:
        bridge.client.close()

"""The daemon notes which MCP servers answered a CLI's tool listing; antigravity waits for them."""

from __future__ import annotations

import json
import threading

import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from starlette.testclient import TestClient

from agency.harness.adapters.antigravity import AntigravityDriver
from agency.harness.mcp_tool_listing import McpRequestObserver, McpToolListings

TOOL_LISTING = {"jsonrpc": "2.0", "id": 3, "method": "tools/list"}
LISTING_RESULT = {"jsonrpc": "2.0", "id": 3, "result": {"tools": [{"name": "submit_output"}]}}


def _client(listings, response):
    async def serve(request: Request):
        await request.body()
        return response(request)

    app = Starlette(
        routes=[
            Route("/mcp", serve, methods=["GET", "POST"]),
            Route("/sandbox/mcp", serve, methods=["POST"]),
        ]
    )
    return TestClient(McpRequestObserver(app, listings))


def _post(client, body, *, token="attempt-token", path="/mcp"):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return client.post(path, content=json.dumps(body), headers=headers)


def test_a_successful_tool_listing_is_recorded_for_its_token_and_server_path():
    listings = McpToolListings()
    client = _client(listings, lambda request: JSONResponse(LISTING_RESULT))
    _post(client, TOOL_LISTING)
    assert listings.answered("attempt-token", "/mcp")
    assert not listings.answered("attempt-token", "/sandbox/mcp")
    assert not listings.answered("another-token", "/mcp")


def test_the_listing_of_the_sandbox_server_is_recorded_under_its_own_path():
    listings = McpToolListings()
    client = _client(listings, lambda request: JSONResponse(LISTING_RESULT))
    _post(client, TOOL_LISTING, path="/sandbox/mcp")
    assert listings.answered("attempt-token", "/sandbox/mcp")
    assert not listings.answered("attempt-token", "/mcp")


def test_a_listing_inside_a_batch_is_recorded():
    listings = McpToolListings()
    client = _client(listings, lambda request: JSONResponse([LISTING_RESULT]))
    _post(client, [{"jsonrpc": "2.0", "method": "notifications/initialized"}, TOOL_LISTING])
    assert listings.answered("attempt-token", "/mcp")


@pytest.mark.parametrize(
    "request_body, response",
    [
        pytest.param(
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call"},
            lambda request: JSONResponse(LISTING_RESULT),
            id="another-method",
        ),
        pytest.param(
            TOOL_LISTING,
            lambda request: JSONResponse({"jsonrpc": "2.0", "id": 3, "error": {"code": -32601}}),
            id="error-answer",
        ),
        pytest.param(
            TOOL_LISTING,
            lambda request: JSONResponse(LISTING_RESULT, status_code=500),
            id="server-error",
        ),
        pytest.param(TOOL_LISTING, lambda request: Response(status_code=202), id="no-answer-body"),
    ],
)
def test_an_exchange_that_did_not_list_tools_is_not_recorded(request_body, response):
    listings = McpToolListings()
    _post(_client(listings, response), request_body)
    assert not listings.answered("attempt-token", "/mcp")


def test_a_listing_without_a_bearer_token_is_not_recorded():
    listings = McpToolListings()
    client = _client(listings, lambda request: JSONResponse(LISTING_RESULT))
    _post(client, TOOL_LISTING, token=None)
    assert listings._answered_paths_by_token == {}


def test_a_get_request_is_not_recorded():
    listings = McpToolListings()
    client = _client(listings, lambda request: JSONResponse(LISTING_RESULT))
    client.get("/mcp", headers={"Authorization": "Bearer attempt-token"})
    assert listings._answered_paths_by_token == {}


class _Screen:
    def __init__(self, shown: bool) -> None:
        self.shown = shown

    def terminal_screen(self):
        if self.shown:
            return ["? for shortcuts", ">"], 0, 1, 1
        return ["starting", ""], 0, 1, 1


def _driver(servers, answered_paths):
    driver = object.__new__(AntigravityDriver)
    driver._installed_mcp_servers = servers
    driver._mcp_tool_listing_answered = lambda path: path in answered_paths
    return driver


SERVERS = {
    "agency": {"url": "http://127.0.0.1:8766/mcp"},
    "agency-sandbox": {"url": "http://127.0.0.1:8766/sandbox/mcp"},
}


def test_antigravity_is_not_ready_until_every_installed_server_listed_its_tools():
    shown = _Screen(True)
    assert not _driver(SERVERS, set()).ready(shown)
    assert not _driver(SERVERS, {"/mcp"}).ready(shown)
    assert _driver(SERVERS, {"/mcp", "/sandbox/mcp"}).ready(shown)


def test_antigravity_is_not_ready_without_its_prompt_even_when_tools_are_listed():
    assert not _driver(SERVERS, {"/mcp", "/sandbox/mcp"}).ready(_Screen(False))


def test_a_launch_stuck_on_a_tool_listing_says_which_servers_never_listed():
    driver = _driver(SERVERS, {"/mcp"})
    assert driver.startup_wait_description(_Screen(True)).endswith("agency-sandbox")


def test_a_launch_without_its_prompt_reports_waiting_for_startup_input():
    assert _driver(SERVERS, set()).startup_wait_description(_Screen(False)) == "startup input"


class _Recorder:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail
        self._changed = threading.Condition()

    def __call__(self, token, payload):
        with self._changed:
            self.calls.append((token, payload))
            self._changed.notify_all()
        if self.fail:
            raise RuntimeError("host unreachable")

    def wait_for(self, count, timeout=5):
        with self._changed:
            return self._changed.wait_for(lambda: len(self.calls) >= count, timeout)


def _recording_client(recorder, response):
    async def serve(request: Request):
        await request.body()
        return response(request)

    app = Starlette(
        routes=[
            Route("/mcp", serve, methods=["GET", "POST"]),
            Route("/sandbox/mcp", serve, methods=["POST"]),
        ]
    )
    return TestClient(McpRequestObserver(app, McpToolListings(), recorder))


def test_a_tool_listing_is_recorded_with_its_server_method_status_answer_and_tool_names():
    recorder = _Recorder()
    client = _recording_client(recorder, lambda request: JSONResponse(LISTING_RESULT))
    _post(client, TOOL_LISTING)
    assert recorder.wait_for(1)
    ((token, payload),) = recorder.calls
    assert token == "attempt-token"
    assert payload["server"] == "agency" and payload["path"] == "/mcp"
    assert payload["http_method"] == "POST" and payload["methods"] == ["tools/list"]
    assert payload["http_status"] == 200 and payload["outcome"] == "result"
    assert payload["answer_complete"] is True and payload["seconds_to_respond"] >= 0
    assert payload["listed_tool_names"] == ["submit_output"]
    assert payload["listing_answer_truncated"] is False
    assert payload["protocol_version"] is None and payload["has_session_id"] is False


def test_the_protocol_version_and_session_of_a_request_are_recorded():
    recorder = _Recorder()
    client = _recording_client(recorder, lambda request: Response(status_code=202))
    client.post(
        "/mcp",
        content=json.dumps({"jsonrpc": "2.0", "method": "notifications/roots/list_changed"}),
        headers={
            "Authorization": "Bearer attempt-token",
            "MCP-Protocol-Version": "2026-07-28",
            "Mcp-Session-Id": "session",
        },
    )
    assert recorder.wait_for(1)
    payload = recorder.calls[0][1]
    assert payload["protocol_version"] == "2026-07-28" and payload["has_session_id"] is True


def test_the_sandbox_server_is_named_and_an_error_answer_is_told_apart():
    recorder = _Recorder()
    error = {"jsonrpc": "2.0", "id": 1, "error": {"code": -32601, "message": "not found"}}
    client = _recording_client(recorder, lambda request: JSONResponse(error))
    _post(client, {"jsonrpc": "2.0", "id": 1, "method": "server/discover"}, path="/sandbox/mcp")
    assert recorder.wait_for(1)
    payload = recorder.calls[0][1]
    assert payload["server"] == "agency-sandbox" and payload["methods"] == ["server/discover"]
    assert payload["outcome"] == "error"
    assert "listed_tool_names" not in payload


def test_the_tool_names_of_a_listing_framed_as_an_event_stream_are_recorded():
    recorder = _Recorder()
    framed = b"event: message\ndata: " + json.dumps(LISTING_RESULT).encode() + b"\n\n"
    client = _recording_client(
        recorder, lambda request: Response(framed, media_type="text/event-stream")
    )
    _post(client, TOOL_LISTING)
    assert recorder.wait_for(1)
    payload = recorder.calls[0][1]
    assert payload["outcome"] == "result"
    assert payload["listed_tool_names"] == ["submit_output"]


def test_the_tool_names_of_every_listing_in_a_batch_answer_are_recorded():
    recorder = _Recorder()
    second = {"jsonrpc": "2.0", "id": 4, "result": {"tools": [{"name": "read_file"}]}}
    client = _recording_client(recorder, lambda request: JSONResponse([LISTING_RESULT, second]))
    _post(client, [TOOL_LISTING, {"jsonrpc": "2.0", "id": 4, "method": "tools/list"}])
    assert recorder.wait_for(1)
    assert recorder.calls[0][1]["listed_tool_names"] == ["submit_output", "read_file"]


def test_a_listing_answer_longer_than_the_kept_size_is_marked_truncated(monkeypatch):
    monkeypatch.setattr("agency.harness.mcp_tool_listing._TOOL_LISTING_RESPONSE_BYTES", 40)
    recorder = _Recorder()
    client = _recording_client(recorder, lambda request: JSONResponse(LISTING_RESULT))
    _post(client, TOOL_LISTING)
    assert recorder.wait_for(1)
    assert recorder.calls[0][1]["listing_answer_truncated"] is True


def test_a_subscription_stream_is_recorded_when_it_opens():
    recorder = _Recorder()
    client = _recording_client(
        recorder,
        lambda request: Response(b"event: ping\n\n", media_type="text/event-stream"),
    )
    _post(client, {"jsonrpc": "2.0", "id": 2, "method": "subscriptions/listen"})
    assert recorder.wait_for(1)
    assert recorder.calls[0][1]["outcome"] == "stream_opened"


def test_every_request_is_recorded_once_notifications_and_tool_calls_included():
    recorder = _Recorder()
    client = _recording_client(recorder, lambda request: JSONResponse(LISTING_RESULT))
    _post(client, {"jsonrpc": "2.0", "id": 4, "method": "tools/call"})
    _post(client, [TOOL_LISTING, {"jsonrpc": "2.0", "id": 5, "method": "initialize"}])
    assert recorder.wait_for(2)
    assert sorted(call[1]["methods"] for call in recorder.calls) == [
        ["tools/call"],
        ["tools/list", "initialize"],
    ]


def test_a_notification_answered_without_a_body_is_recorded():
    recorder = _Recorder()
    client = _recording_client(recorder, lambda request: Response(status_code=202))
    _post(client, {"jsonrpc": "2.0", "method": "notifications/roots/list_changed"})
    assert recorder.wait_for(1)
    payload = recorder.calls[0][1]
    assert payload["methods"] == ["notifications/roots/list_changed"]
    assert payload["http_status"] == 202 and payload["outcome"] == "no_body"


def test_a_client_answer_to_a_server_request_is_recorded_with_the_id_it_answers():
    recorder = _Recorder()
    client = _recording_client(recorder, lambda request: Response(status_code=202))
    _post(client, {"jsonrpc": "2.0", "id": 7, "result": {"roots": []}})
    assert recorder.wait_for(1)
    payload = recorder.calls[0][1]
    assert payload["methods"] == [] and payload["answers_to_server_request_ids"] == [7]


def test_a_get_request_is_recorded_with_its_http_method():
    recorder = _Recorder()
    client = _recording_client(recorder, lambda request: Response(status_code=405))
    client.get("/mcp", headers={"Authorization": "Bearer attempt-token"})
    assert recorder.wait_for(1)
    payload = recorder.calls[0][1]
    assert payload["http_method"] == "GET" and payload["http_status"] == 405


def test_a_request_without_a_token_is_not_recorded():
    recorder = _Recorder()
    client = _recording_client(recorder, lambda request: JSONResponse(LISTING_RESULT))
    _post(client, TOOL_LISTING, token=None)
    _post(client, TOOL_LISTING)
    assert recorder.wait_for(1)
    assert [call[0] for call in recorder.calls] == ["attempt-token"]


def test_a_recorder_that_fails_does_not_disturb_the_exchange_or_the_listing_note():
    recorder = _Recorder(fail=True)
    listings = McpToolListings()

    async def serve(request: Request):
        await request.body()
        return JSONResponse(LISTING_RESULT)

    client = TestClient(
        McpRequestObserver(
            Starlette(routes=[Route("/mcp", serve, methods=["POST"])]), listings, recorder
        )
    )
    assert _post(client, TOOL_LISTING).status_code == 200
    assert recorder.wait_for(1)
    assert listings.answered("attempt-token", "/mcp")

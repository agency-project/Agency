"""The daemon notes which MCP servers answered a CLI's tool listing; antigravity waits for them."""

from __future__ import annotations

import json

import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from starlette.testclient import TestClient

from agency.harness.adapters.antigravity import AntigravityDriver
from agency.harness.mcp_tool_listing import McpToolListingObserver, McpToolListings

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
    return TestClient(McpToolListingObserver(app, listings))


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

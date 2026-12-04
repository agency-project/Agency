"""Retained CLIs must not pin attempt leases with optional MCP event streams."""

import asyncio
import base64
from types import SimpleNamespace

import cloudpickle
import httpx
import pytest

from agency.agdata import agdata
from agency.agtool import agtool
from agency.engine.host_servers.host_mcp_server import HostMcpServer
from agency.harness.sandbox_mcp import build_app


def make_app(surface, live):
    if surface == "host":
        return HostMcpServer(
            None, SimpleNamespace(host_mcp_tools=[]), None, None, live_session=live
        ).build_app()
    tool = agtool("probe", "probe", lambda data: agdata(reply="ok"))
    return build_app(
        base64.b64encode(cloudpickle.dumps([tool])).decode(), lambda: True, live_session=live
    )


@pytest.mark.parametrize("surface", ["host", "sandbox"])
@pytest.mark.parametrize("live", [False, True])
def test_mcp_live_sessions_decline_event_streams_but_accept_requests(surface, live):
    async def check():
        app = make_app(surface, live)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                if live:
                    response = await asyncio.wait_for(
                        client.get("/mcp", headers={"accept": "text/event-stream"}), 2
                    )
                    assert response.status_code == 405
                    assert response.headers["allow"] == "POST"
                response = await client.post(
                    "/mcp",
                    headers={"accept": "application/json, text/event-stream"},
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": {},
                            "clientInfo": {"name": "checkpoint-test", "version": "1"},
                        },
                    },
                )
                assert response.status_code == 200
                assert bool(response.headers.get("mcp-session-id")) is (not live)
                if live:
                    response = await client.post(
                        "/mcp",
                        headers={"accept": "application/json, text/event-stream"},
                        json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                    )
                    assert response.status_code == 200
                    assert "tools" in response.json()["result"]

    asyncio.run(check())


@pytest.mark.parametrize("surface", ["host", "sandbox"])
def test_mcp_live_sessions_decline_the_modern_listen_stream(surface):
    meta = {
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientInfo": {"name": "checkpoint-test", "version": "1"},
        "io.modelcontextprotocol/clientCapabilities": {},
    }

    async def post(client, request_id, method, params=None):
        return await client.post(
            "/mcp",
            headers={
                "accept": "application/json, text/event-stream",
                "mcp-protocol-version": "2026-07-28",
                "mcp-method": method,
            },
            json={
                "jsonrpc": "2.0",
                "id": request_id,
                "method": method,
                "params": {"_meta": meta, **(params or {})},
            },
        )

    async def check():
        app = make_app(surface, True)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                response = await asyncio.wait_for(
                    post(
                        client,
                        "listen:0",
                        "subscriptions/listen",
                        {"notifications": {"toolsListChanged": True}},
                    ),
                    5,
                )
                assert response.status_code == 404, response.text
                assert response.json()["error"]["code"] == -32601
                response = await asyncio.wait_for(post(client, 1, "tools/list"), 5)
                assert response.status_code == 200
                assert "tools" in response.json()["result"]

    asyncio.run(check())


ROOTS_CHANGED = {"jsonrpc": "2.0", "method": "notifications/roots/list_changed"}


async def _post_to(app, body, headers):
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await asyncio.wait_for(
                client.post(
                    "/mcp",
                    headers={"accept": "application/json, text/event-stream", **headers},
                    json=body,
                ),
                5,
            )


@pytest.mark.parametrize("surface", ["host", "sandbox"])
@pytest.mark.parametrize("live", [False, True])
@pytest.mark.parametrize(
    "headers",
    [
        pytest.param({}, id="no-version"),
        pytest.param({"mcp-protocol-version": "2025-11-25"}, id="handshake-version"),
        pytest.param({"mcp-protocol-version": "2026-07-28"}, id="modern-version"),
    ],
)
def test_a_notification_without_a_session_is_accepted_not_refused(surface, live, headers):
    """A CLI takes a 400 for a notification as its MCP server connection failing."""
    response = asyncio.run(_post_to(make_app(surface, live), ROOTS_CHANGED, headers))
    assert response.status_code == 202, response.text


@pytest.mark.parametrize("surface", ["host", "sandbox"])
def test_a_batch_of_notifications_without_a_session_is_accepted(surface):
    body = [ROOTS_CHANGED, {"jsonrpc": "2.0", "method": "notifications/cancelled"}]
    response = asyncio.run(_post_to(make_app(surface, False), body, {}))
    assert response.status_code == 202, response.text


@pytest.mark.parametrize("surface", ["host", "sandbox"])
@pytest.mark.parametrize(
    "body, sdk_refusal",
    [
        pytest.param(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, "Missing session ID", id="request"
        ),
        pytest.param(
            [ROOTS_CHANGED, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}],
            "Validation error",
            id="mixed-batch",
        ),
    ],
)
def test_a_request_without_a_session_still_reaches_the_sdk(surface, body, sdk_refusal):
    """Only notifications are accepted here; anything carrying a request gets the SDK's answer."""
    response = asyncio.run(_post_to(make_app(surface, False), body, {}))
    assert response.status_code == 400
    assert sdk_refusal in response.text

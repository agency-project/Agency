"""Watches a harness CLI's MCP discovery requests on the daemon's harness-facing API.

Every discovery request is passed to a recorder, so the per-agent data log shows what each
CLI asked each MCP server and how the server answered. The observer also notes which
servers have answered a tool listing.

An external CLI fixes the tools and instructions it gives its model when its first
request is built, and it loads each MCP server in the background after its prompt is
ready. A prompt submitted before a server has answered the CLI's ``tools/list`` request
therefore runs a whole conversation without that server's tools. The observer here
sees every tool-listing exchange on the daemon's harness-facing API, so an adapter can
hold its first prompt until the servers it installed have answered.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from typing import Callable

_TOOL_LISTING_METHOD = "tools/list"
# The requests a CLI makes to learn what an MCP server is and offers. Tool calls are not
# among them: the policy hook already records each of those.
_DISCOVERY_METHODS = frozenset(
    {
        "initialize",
        "server/discover",
        "tools/list",
        "resources/list",
        "resources/templates/list",
        "prompts/list",
        "subscriptions/listen",
    }
)
# The MCP servers Agency installs (see mcp_config_for), by the path each is served at.
_SERVER_NAMES_BY_PATH = {"/mcp": "agency", "/sandbox/mcp": "agency-sandbox"}
# A successful listing names its tools at the start of the result.
_RESPONSE_PREFIX_BYTES = 4096


class McpToolListings:
    """The server paths whose tool listing was answered, per attempt token."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._answered_paths_by_token: "dict[str, set[str]]" = {}

    def record(self, token: str, server_path: str) -> None:
        with self._lock:
            self._answered_paths_by_token.setdefault(token, set()).add(server_path)

    def answered(self, token: str, server_path: str) -> bool:
        with self._lock:
            return server_path in self._answered_paths_by_token.get(token, ())


# The daemon serves one harness-facing API; its observer and its attempts share this.
tool_listings = McpToolListings()


def _request_methods(body: bytes) -> "list[str]":
    try:
        message = json.loads(body)
    except ValueError:
        return []
    messages = message if isinstance(message, list) else [message]
    return [
        item["method"]
        for item in messages
        if isinstance(item, dict) and isinstance(item.get("method"), str)
    ]


def _answer_kind(response_prefix: bytes) -> str:
    """Whether the start of a response body is a JSON-RPC result or error."""
    result, error = response_prefix.find(b'"result"'), response_prefix.find(b'"error"')
    if result != -1 and (error == -1 or result < error):
        return "result"
    return "error" if error != -1 else "unrecognized"


def _bearer_token(scope) -> "str | None":
    for name, value in scope.get("headers", ()):
        if name == b"authorization":
            scheme, _, token = value.decode("latin-1").partition(" ")
            if scheme.lower() == "bearer" and token:
                return token
    return None


class McpDiscoveryObserver:
    """ASGI middleware that reports each MCP discovery request and notes completed tool listings.

    *recorder(token, payload)* is called off the event loop for each discovery request, once
    its answer has started; a recorder that raises never disturbs the exchange."""

    def __init__(
        self,
        app,
        listings: McpToolListings = tool_listings,
        recorder: "Callable[[str, dict], None] | None" = None,
    ) -> None:
        self.app = app
        self._listings = listings
        self._recorder = recorder

    def _report(self, token: str, payload: dict) -> None:
        def record() -> None:
            try:
                self._recorder(token, payload)
            except Exception:  # noqa: BLE001 - recording must never disturb the exchange
                logging.getLogger(__name__).warning(
                    "recording an MCP discovery request failed", exc_info=True
                )

        asyncio.get_running_loop().run_in_executor(None, record)

    async def __call__(self, scope, receive, send) -> None:
        path = scope.get("path", "")
        if scope["type"] != "http" or scope["method"] != "POST" or not path.endswith("/mcp"):
            await self.app(scope, receive, send)
            return
        token = _bearer_token(scope)
        received_at = time.monotonic()
        request_body = bytearray()
        response_prefix = bytearray()
        state = {"status": None, "complete": False, "reported": False}

        def report_once(outcome: str) -> None:
            methods = [m for m in _request_methods(bytes(request_body)) if m in _DISCOVERY_METHODS]
            if state["reported"] or not methods or not token or self._recorder is None:
                return
            state["reported"] = True
            self._report(
                token,
                {
                    "server": _SERVER_NAMES_BY_PATH.get(path, path),
                    "path": path,
                    "methods": methods,
                    "http_status": state["status"],
                    "outcome": outcome,
                    "seconds_to_respond": round(time.monotonic() - received_at, 3),
                },
            )

        async def observing_receive():
            message = await receive()
            if message["type"] == "http.request":
                request_body.extend(message.get("body", b""))
            return message

        async def observing_send(message):
            if message["type"] == "http.response.start":
                state["status"] = message["status"]
                content_type = dict(message.get("headers", ())).get(b"content-type", b"")
                if content_type.startswith(b"text/event-stream") and "subscriptions/listen" in (
                    _request_methods(bytes(request_body))
                ):
                    # A subscription stream stays open for the life of the CLI.
                    report_once("stream_opened")
            elif message["type"] == "http.response.body":
                if len(response_prefix) < _RESPONSE_PREFIX_BYTES:
                    response_prefix.extend(message.get("body", b""))
                report_once(_answer_kind(bytes(response_prefix)))
                if not message.get("more_body", False):
                    state["complete"] = True
            await send(message)

        await self.app(scope, observing_receive, observing_send)
        report_once("no_body")
        if (
            token
            and state["complete"]
            and state["status"] == 200
            and b'"tools"' in response_prefix
            and _TOOL_LISTING_METHOD in _request_methods(bytes(request_body))
        ):
            self._listings.record(token, path)

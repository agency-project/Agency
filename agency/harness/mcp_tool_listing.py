"""Notes which MCP servers have answered a harness CLI's tool listing.

An external CLI fixes the tools and instructions it gives its model when its first
request is built, and it loads each MCP server in the background after its prompt is
ready. A prompt submitted before a server has answered the CLI's ``tools/list`` request
therefore runs a whole conversation without that server's tools. The observer here
sees every tool-listing exchange on the daemon's harness-facing API, so an adapter can
hold its first prompt until the servers it installed have answered.
"""

from __future__ import annotations

import json
import threading

_TOOL_LISTING_METHOD = "tools/list"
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


def _bearer_token(scope) -> "str | None":
    for name, value in scope.get("headers", ()):
        if name == b"authorization":
            scheme, _, token = value.decode("latin-1").partition(" ")
            if scheme.lower() == "bearer" and token:
                return token
    return None


class McpToolListingObserver:
    """ASGI middleware that notes each MCP server path whose tool listing was answered."""

    def __init__(self, app, listings: McpToolListings = tool_listings) -> None:
        self.app = app
        self._listings = listings

    async def __call__(self, scope, receive, send) -> None:
        path = scope.get("path", "")
        if scope["type"] != "http" or scope["method"] != "POST" or not path.endswith("/mcp"):
            await self.app(scope, receive, send)
            return
        token = _bearer_token(scope)
        request_body = bytearray()
        response_prefix = bytearray()
        state = {"status": None, "complete": False}

        async def observing_receive():
            message = await receive()
            if message["type"] == "http.request":
                request_body.extend(message.get("body", b""))
            return message

        async def observing_send(message):
            if message["type"] == "http.response.start":
                state["status"] = message["status"]
            elif message["type"] == "http.response.body":
                if len(response_prefix) < _RESPONSE_PREFIX_BYTES:
                    response_prefix.extend(message.get("body", b""))
                if not message.get("more_body", False):
                    state["complete"] = True
            await send(message)

        await self.app(scope, observing_receive, observing_send)
        if (
            token
            and state["complete"]
            and state["status"] == 200
            and b'"tools"' in response_prefix
            and _TOOL_LISTING_METHOD in _request_methods(bytes(request_body))
        ):
            self._listings.record(token, path)

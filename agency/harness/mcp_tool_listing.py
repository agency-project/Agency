"""Watches a harness CLI's MCP requests on the daemon's harness-facing API.

Every MCP request, notifications included, is passed to a recorder, so the per-agent data
log shows what each CLI sent each MCP server, how the server answered, and which tools
each tool listing named. The observer also notes which servers have answered a tool
listing.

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
# The MCP servers Agency installs (see mcp_config_for), by the path each is served at.
_SERVER_NAMES_BY_PATH = {"/mcp": "agency", "/sandbox/mcp": "agency-sandbox"}
# A successful listing names its tools at the start of the result.
_RESPONSE_PREFIX_BYTES = 4096
# A tool listing's whole answer is kept to read the tool names from, up to this size.
_TOOL_LISTING_RESPONSE_BYTES = 8 * 1024 * 1024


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


def _messages(body: bytes) -> "list[dict]":
    try:
        message = json.loads(body)
    except ValueError:
        return []
    messages = message if isinstance(message, list) else [message]
    return [item for item in messages if isinstance(item, dict)]


def _request_methods(body: bytes) -> "list[str]":
    return [item["method"] for item in _messages(body) if isinstance(item.get("method"), str)]


def _client_answer_ids(body: bytes) -> list:
    """The ids of the server requests a client message answers."""
    return [
        item.get("id")
        for item in _messages(body)
        if "method" not in item and ("result" in item or "error" in item)
    ]


def _answer_messages(response_body: bytes) -> "list[dict]":
    """The JSON-RPC messages in a response body, sent as plain JSON or as an event stream."""
    if response_body.lstrip().startswith((b"{", b"[")):
        return _messages(response_body)
    messages, data_lines = [], []
    for line in response_body.splitlines() + [b""]:
        if line.startswith(b"data:"):
            data_lines.append(line[5:].lstrip())
        elif not line.strip() and data_lines:
            messages.extend(_messages(b"\n".join(data_lines)))
            data_lines = []
    return messages


def _listed_tool_names(response_body: bytes) -> "list[str]":
    names = []
    for message in _answer_messages(response_body):
        result = message.get("result")
        tools = result.get("tools") if isinstance(result, dict) else None
        for tool in tools if isinstance(tools, list) else ():
            if isinstance(tool, dict) and isinstance(tool.get("name"), str):
                names.append(tool["name"])
    return names


def _answer_kind(response_prefix: bytes) -> str:
    """Whether the start of a response body is a JSON-RPC result or error."""
    result, error = response_prefix.find(b'"result"'), response_prefix.find(b'"error"')
    if result != -1 and (error == -1 or result < error):
        return "result"
    return "error" if error != -1 else "unrecognized"


def _header(scope, name: bytes) -> "str | None":
    for header, value in scope.get("headers", ()):
        if header == name:
            return value.decode("latin-1")
    return None


def _bearer_token(scope) -> "str | None":
    for name, value in scope.get("headers", ()):
        if name == b"authorization":
            scheme, _, token = value.decode("latin-1").partition(" ")
            if scheme.lower() == "bearer" and token:
                return token
    return None


class McpRequestObserver:
    """ASGI middleware that reports each MCP request and notes completed tool listings.

    *recorder(token, payload)* is called off the event loop for each request once its answer
    has ended, or once a subscription stream has opened; a recorder that raises never
    disturbs the exchange."""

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
                    "recording an MCP request failed", exc_info=True
                )

        asyncio.get_running_loop().run_in_executor(None, record)

    async def __call__(self, scope, receive, send) -> None:
        path = scope.get("path", "")
        if scope["type"] != "http" or not path.endswith("/mcp"):
            await self.app(scope, receive, send)
            return
        token = _bearer_token(scope)
        received_at = time.monotonic()
        request_body = bytearray()
        response_body = bytearray()
        state = {
            "status": None,
            "complete": False,
            "reported": False,
            "seconds_to_respond": None,
            "response_body_truncated": False,
            "methods": None,
        }

        def methods() -> "list[str]":
            # Read once the answer starts, when the whole request has arrived.
            if state["methods"] is None:
                state["methods"] = _request_methods(bytes(request_body))
            return state["methods"]

        def keeps_whole_answer() -> bool:
            return _TOOL_LISTING_METHOD in methods()

        def answer_outcome() -> str:
            if not response_body:
                return "no_body"
            return _answer_kind(bytes(response_body[:_RESPONSE_PREFIX_BYTES]))

        def report_once(outcome: str) -> None:
            if state["reported"] or not token or self._recorder is None:
                return
            state["reported"] = True
            payload = {
                "server": _SERVER_NAMES_BY_PATH.get(path, path),
                "path": path,
                "http_method": scope["method"],
                "protocol_version": _header(scope, b"mcp-protocol-version"),
                "has_session_id": _header(scope, b"mcp-session-id") is not None,
                "methods": methods(),
                "http_status": state["status"],
                "outcome": outcome,
                "answer_complete": state["complete"],
                "seconds_to_respond": state["seconds_to_respond"],
            }
            answer_ids = _client_answer_ids(bytes(request_body))
            if answer_ids:
                payload["answers_to_server_request_ids"] = answer_ids
            if keeps_whole_answer() and outcome == "result":
                payload["listed_tool_names"] = _listed_tool_names(bytes(response_body))
                payload["listing_answer_truncated"] = state["response_body_truncated"]
            self._report(token, payload)

        async def observing_receive():
            message = await receive()
            if message["type"] == "http.request":
                request_body.extend(message.get("body", b""))
            return message

        async def observing_send(message):
            if message["type"] == "http.response.start":
                state["status"] = message["status"]
                content_type = dict(message.get("headers", ())).get(b"content-type", b"")
                if content_type.startswith(b"text/event-stream") and (
                    "subscriptions/listen" in methods()
                ):
                    # A subscription stream stays open for the life of the CLI.
                    state["seconds_to_respond"] = round(time.monotonic() - received_at, 3)
                    report_once("stream_opened")
            elif message["type"] == "http.response.body":
                if state["seconds_to_respond"] is None:
                    state["seconds_to_respond"] = round(time.monotonic() - received_at, 3)
                chunk = message.get("body", b"")
                limit = (
                    _TOOL_LISTING_RESPONSE_BYTES if keeps_whole_answer() else _RESPONSE_PREFIX_BYTES
                )
                if len(response_body) + len(chunk) > limit:
                    state["response_body_truncated"] = True
                response_body.extend(chunk[: max(0, limit - len(response_body))])
                if not message.get("more_body", False):
                    state["complete"] = True
                    report_once(answer_outcome())
            await send(message)

        try:
            await self.app(scope, observing_receive, observing_send)
        finally:
            # An answer cut off before it ended is still reported, by what had arrived.
            report_once(answer_outcome())
        if (
            token
            and scope["method"] == "POST"
            and state["complete"]
            and state["status"] == 200
            and b'"tools"' in response_body[:_RESPONSE_PREFIX_BYTES]
            and keeps_whole_answer()
        ):
            self._listings.record(token, path)

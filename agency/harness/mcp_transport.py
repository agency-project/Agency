"""MCP transport settings shared by host and sandbox tool servers."""

import json

from mcp.server.transport_security import TransportSecuritySettings
from mcp_types.version import MODERN_PROTOCOL_VERSIONS
from starlette.responses import Response

_SESSION_ID_HEADER = b"mcp-session-id"
_PROTOCOL_VERSION_HEADER = b"mcp-protocol-version"


class _RequestOnlyMcp:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        # Stateless/json-response settings still permit a standalone GET SSE
        # stream in the SDK. A retained CLI would pin its host attempt lease
        # forever. MCP permits 405 when the optional event stream is not offered.
        if scope["type"] == "http" and scope["method"] == "GET":
            await Response(status_code=405, headers={"Allow": "POST"})(scope, receive, send)
            return
        await self.app(scope, receive, send)


def _only_notifications(body: bytes) -> bool:
    try:
        message = json.loads(body)
    except ValueError:
        return False
    messages = message if isinstance(message, list) else [message]
    return bool(messages) and all(
        isinstance(item, dict) and isinstance(item.get("method"), str) and "id" not in item
        for item in messages
    )


class _AcceptSessionlessNotifications:
    """Answer 202 to notifications that carry no session and no modern protocol version.

    The SDK can route such a POST to no session and answers it 400, which a CLI can take
    as its server connection failing; a notification needs no answer, so it is accepted."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers", ()))
        version = headers.get(_PROTOCOL_VERSION_HEADER, b"").decode("latin-1")
        if _SESSION_ID_HEADER in headers or version in MODERN_PROTOCOL_VERSIONS:
            await self.app(scope, receive, send)
            return
        messages = []
        body = bytearray()
        while True:
            message = await receive()
            messages.append(message)
            if message["type"] != "http.request":
                break
            body.extend(message.get("body", b""))
            if not message.get("more_body", False):
                break
        if _only_notifications(bytes(body)):
            await Response(status_code=202)(scope, receive, send)
            return

        async def replay():
            return messages.pop(0) if messages else await receive()

        await self.app(scope, replay, send)


def build_http_app(server, *, live_session=False):
    app = server.streamable_http_app(
        **({"stateless_http": True, "json_response": True} if live_session else {}),
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )
    if live_session:
        # The 2026-07-28 protocol carries the same optional event stream as a
        # POST whose response never ends; decline it the same way.
        server._lowlevel_server._request_handlers.pop("subscriptions/listen", None)
        app.add_middleware(_RequestOnlyMcp)
    app.add_middleware(_AcceptSessionlessNotifications)
    return app

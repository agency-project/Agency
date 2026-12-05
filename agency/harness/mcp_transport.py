"""MCP transport settings shared by host and sandbox tool servers."""

from mcp.server.transport_security import TransportSecuritySettings


def build_http_app(server):
    return server.streamable_http_app(
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

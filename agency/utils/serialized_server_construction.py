"""Serialize the construction of MCP servers and uvicorn configs within a process.

``MCPServer`` builds a bare ``logging.StreamHandler`` when ``rich`` is not
installed, and ``uvicorn.Config`` calls ``logging.config.dictConfig``, which
flushes every registered handler. A handler another thread has registered but
not finished constructing has no ``stream`` yet, so that flush raises. One lock
around both constructions keeps them from interleaving.
"""

from __future__ import annotations

import threading
from typing import Any

import uvicorn
from mcp.server.mcpserver import MCPServer

SERVER_CONSTRUCTION_LOCK = threading.RLock()


def build_mcp_server(name: str) -> MCPServer:
    with SERVER_CONSTRUCTION_LOCK:
        return MCPServer(name=name)


def build_uvicorn_config(app: Any, **options: Any) -> uvicorn.Config:
    with SERVER_CONSTRUCTION_LOCK:
        return uvicorn.Config(app, **options)

"""Serve the LLM routes on a real Unix socket with Agency's attempt fence."""

import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

import httpx
import uvicorn
from fastapi import FastAPI

from agency.engine.host_servers.host_server_manager import _AttemptFenceMiddleware
from agency.engine.host_servers.llm_handler_server import LlmHandlerServer
from agency.harness.adapters.claude_code import ClaudeCodeAdapter
from agency.harness.adapters.codex import CodexAdapter
from agency.harness.clients.host_services_client import HostServicesClient
from agency.llm.usage_tracker import LlmUsageTracker
from agency.observability.agdatalogger import agDataLogger
from tests.engine.host_servers_tests.test_host_server_manager import _make_manager


def start_uds_host(uds_path, server, *, attempt_token, captured_uds_requests=None):
    root = FastAPI()
    manager, _, _ = _make_manager(uds_path.parent)
    manager.bind_attempt_token(attempt_token)
    root.add_middleware(_AttemptFenceMiddleware, manager=manager)

    if captured_uds_requests is not None:

        @root.middleware("http")
        async def capture(request, call_next):
            captured_uds_requests.append(
                {
                    "path": request.url.path,
                    "headers": dict(request.headers),
                    "body": (await request.body()).decode("utf-8", errors="replace"),
                }
            )
            return await call_next(request)

    root.mount("/llm", server.build_app())
    uv = uvicorn.Server(uvicorn.Config(root, uds=str(uds_path), log_level="error"))
    thread = threading.Thread(target=uv.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not uv.started:
        if not thread.is_alive() or time.monotonic() > deadline:
            stop_uds_host(uv, thread)
            raise RuntimeError(f"UDS host did not start at {uds_path}")
        time.sleep(0.01)
    return uv, thread


def stop_uds_host(uv, thread):
    uv.should_exit = True
    thread.join(timeout=5)
    assert not thread.is_alive()


@contextmanager
def native_stack(cfg, sock_dir, *, attempt_token="att", local_token="loc", upstream=None):
    """A real ``LlmHandlerServer`` for *cfg* behind the UDS host, its
    ``HostServicesClient``, and the harness adapter's CLI-facing routes.

    *upstream*, an httpx handler, replaces the native backend's HTTP transport;
    ``stack.install(handler)`` swaps it later."""
    logger = agDataLogger(cfg, default_name=f"native-{cfg.agent.harness}")
    logger.start()
    server = LlmHandlerServer(cfg, logger, LlmUsageTracker())

    def install(handler):
        transport = httpx.MockTransport(handler)
        server._backend._client = lambda url: httpx.Client(transport=transport)
        server._backend._aux_client = lambda url: httpx.AsyncClient(transport=transport)

    if upstream is not None:
        install(upstream)
    uv, thread = start_uds_host(sock_dir / "host.sock", server, attempt_token=attempt_token)
    router = HostServicesClient(str(sock_dir / "host.sock"))
    router.register_attempt_token(attempt_token, local_token=local_token)
    app = FastAPI()
    adapter = CodexAdapter if cfg.agent.harness == "codex" else ClaudeCodeAdapter
    adapter(cfg).register(app, router)
    try:
        yield SimpleNamespace(server=server, router=router, app=app, logger=logger, install=install)
    finally:
        router.close()
        server.stop()
        stop_uds_host(uv, thread)
        logger.stop()

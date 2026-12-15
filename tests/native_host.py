"""Serve the LLM routes on a real Unix socket with Agency's attempt fence."""

import threading
import time

import uvicorn
from fastapi import FastAPI

from agency.engine.host_servers.host_server_manager import _AttemptFenceMiddleware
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

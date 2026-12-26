"""Host tools that run for minutes during a harness session.

- The native harness's MCP client must not time a tool call out on its own: httpx's 5 s default turned every longer
  call into an ExceptionGroup on the harness side while the tool kept running on the host.
- agSandbox.update_limits is called from host tool threads (reserve_resource / release_resource) while the engine
  thread holds the sandbox lock for the whole session, so it must not take that lock.
"""

from __future__ import annotations

import asyncio
import sys
import threading
import types

import pytest

from agency.native_harness import mcp_client
from agency.sandbox.agsandbox import agSandbox


class _Stop(Exception):
    pass


@pytest.fixture
def captured_client(monkeypatch):
    seen = {}

    def fake_client(*args, **kwargs):
        seen.update(kwargs)
        raise _Stop

    monkeypatch.setitem(sys.modules, "httpx2", types.SimpleNamespace(AsyncClient=fake_client))
    return seen


def test_tool_calls_have_no_client_timeout(captured_client):
    with pytest.raises(_Stop):
        asyncio.run(mcp_client._call_tool_async("http://127.0.0.1:1/mcp", {}, "t", {}, {}))
    assert "timeout" in captured_client and captured_client["timeout"] is None


def test_tool_listing_keeps_a_bounded_timeout(captured_client):
    with pytest.raises(_Stop):
        asyncio.run(mcp_client._list_tools_async("http://127.0.0.1:1/mcp", {}))
    assert captured_client.get("timeout") == 60.0


def test_update_limits_does_not_wait_for_the_session_lock():
    sb = object.__new__(agSandbox)
    sb._lock = threading.RLock()
    sb._agname, sb._destroyed = (
        "test-sandbox",
        True,
    )  # a bare facade: nothing to tear down in __del__
    calls = []
    sb._backend = types.SimpleNamespace(
        _limits_lock=threading.RLock(), update_limits=lambda *a, **k: calls.append(k)
    )

    held, release = threading.Event(), threading.Event()

    def session():  # the engine thread: holds the sandbox lock for the whole harness session
        with sb._lock:
            held.set()
            release.wait(5)

    t = threading.Thread(target=session)
    t.start()
    held.wait(5)
    done = threading.Event()
    threading.Thread(
        target=lambda: (sb.update_limits(cpus=2.0), done.set())
    ).start()  # a host tool thread
    try:
        assert done.wait(2), "update_limits blocked on the lock held by the session"
        assert calls == [{"cpus": 2.0}]
    finally:
        release.set()
        t.join()

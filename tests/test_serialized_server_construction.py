"""MCP server and uvicorn config construction must not interleave across threads.

Both construct or reconfigure process-wide logging state: ``MCPServer`` may build
a bare ``logging.StreamHandler`` and ``uvicorn.Config`` calls
``logging.config.dictConfig``, which flushes every registered handler. Running
them concurrently can flush a handler that another thread has not finished
constructing.
"""

from __future__ import annotations

import ast
import logging
import logging.config
import threading
from pathlib import Path

import pytest
from fastapi import FastAPI

from agency.utils import serialized_server_construction as construction

_REPO_ROOT = Path(__file__).resolve().parents[1]
_AGENCY_ROOT = _REPO_ROOT / "agency"
_HELPER_RELATIVE_PATH = "agency/utils/serialized_server_construction.py"
_UVICORN_LOGGER_NAMES = ("uvicorn.error", "uvicorn.access", "uvicorn.asgi")


@pytest.fixture(autouse=True)
def restore_uvicorn_logger_levels():
    original_levels = {name: logging.getLogger(name).level for name in _UVICORN_LOGGER_NAMES}
    yield
    for name, level in original_levels.items():
        logging.getLogger(name).setLevel(level)


def _construction_lock_is_held_by_the_current_thread() -> bool:
    """Probe from another thread, so only the lock's real holder is reported."""
    probe_found_lock_free: list[bool] = []

    def probe() -> None:
        # Acquire and release on the same thread: a lock owned by an exited thread never frees.
        lock_free = construction.SERVER_CONSTRUCTION_LOCK.acquire(blocking=False)
        if lock_free:
            construction.SERVER_CONSTRUCTION_LOCK.release()
        probe_found_lock_free.append(lock_free)

    prober = threading.Thread(target=probe)
    prober.start()
    prober.join()
    return not probe_found_lock_free[0]


def test_mcp_server_logging_setup_runs_under_the_construction_lock(monkeypatch):
    held_during_logging_setup: list[bool] = []
    monkeypatch.setattr(
        "mcp.server.mcpserver.server.configure_logging",
        lambda level: held_during_logging_setup.append(
            _construction_lock_is_held_by_the_current_thread()
        ),
    )

    construction.build_mcp_server("lock-probe")

    assert held_during_logging_setup == [True]
    assert not _construction_lock_is_held_by_the_current_thread()


def test_uvicorn_logging_setup_runs_under_the_construction_lock(monkeypatch, tmp_path):
    held_during_logging_setup: list[bool] = []
    monkeypatch.setattr(
        logging.config,
        "dictConfig",
        lambda config: held_during_logging_setup.append(
            _construction_lock_is_held_by_the_current_thread()
        ),
    )

    construction.build_uvicorn_config(
        FastAPI(), uds=str(tmp_path / "unused.sock"), log_level="warning"
    )

    assert held_during_logging_setup == [True]
    assert not _construction_lock_is_held_by_the_current_thread()


def test_concurrent_server_constructions_never_fail(tmp_path):
    """Many engines starting together each build an MCP server and then a uvicorn config."""
    thread_count, rounds = 32, 100
    socket_path = str(tmp_path / "unused.sock")
    round_barrier = threading.Barrier(thread_count, timeout=60)
    failures: list[str] = []

    def start_engine() -> None:
        for _ in range(rounds):
            round_barrier.wait()
            try:
                construction.build_mcp_server("agency-host-mcp-server")
                construction.build_uvicorn_config(FastAPI(), uds=socket_path, log_level="warning")
            except BaseException as exc:
                failures.append(repr(exc))

    threads = [threading.Thread(target=start_engine) for _ in range(thread_count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert failures == []


def _direct_construction_lines(tree: ast.AST) -> list[int]:
    """Line numbers of ``uvicorn.Config(...)`` and ``MCPServer(...)`` calls, import aliases included."""
    uvicorn_modules: set[str] = set()
    config_names: set[str] = set()
    server_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for imported in node.names:
                if imported.name == "uvicorn":
                    uvicorn_modules.add(imported.asname or "uvicorn")
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            for imported in node.names:
                if node.module == "uvicorn" and imported.name == "Config":
                    config_names.add(imported.asname or "Config")
                elif (
                    node.module == "mcp" or node.module.startswith("mcp.")
                ) and imported.name == "MCPServer":
                    server_names.add(imported.asname or "MCPServer")

    lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        if isinstance(function, ast.Attribute):
            owner = function.value
            is_uvicorn_config = (
                function.attr == "Config"
                and isinstance(owner, ast.Name)
                and owner.id in uvicorn_modules
            )
            if is_uvicorn_config or function.attr == "MCPServer":
                lines.append(node.lineno)
        elif isinstance(function, ast.Name) and function.id in config_names | server_names:
            lines.append(node.lineno)
    return sorted(lines)


def test_construction_detector_recognizes_import_aliases():
    tree = ast.parse(
        """
import uvicorn as server_runtime
from uvicorn import Config as ServerConfig
from mcp.server.mcpserver import MCPServer as ProtocolServer

def build(app):
    server_runtime.Config(app)
    ServerConfig(app)
    ProtocolServer(name="x")
    server_runtime.run(app)
"""
    )

    assert _direct_construction_lines(tree) == [7, 8, 9]


def test_every_server_construction_goes_through_the_serializing_helpers():
    """A new construction site must use build_mcp_server or build_uvicorn_config."""
    unserialized_sites: list[str] = []
    for path in sorted(_AGENCY_ROOT.rglob("*.py")):
        if path.name.startswith("._"):
            continue
        relative_path = path.relative_to(_REPO_ROOT).as_posix()
        if (
            relative_path == _HELPER_RELATIVE_PATH
            or "tests" in path.relative_to(_AGENCY_ROOT).parts
        ):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        unserialized_sites.extend(
            f"{relative_path}:{line}" for line in _direct_construction_lines(tree)
        )

    assert unserialized_sites == []

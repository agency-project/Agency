"""Cross-run correlation of resumed CLI sessions via harness_session_bound."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from agency.agskill import agskill
from agency.configs.agconfig import agconfig, dataloggerconfig
from agency.engine.host_servers.host_interaction_server import HostInteractionServer
from agency.observability.agdatalogger import (
    agDataLogger,
    harness_session_runs,
    read_harness_sessions,
)


@contextmanager
def _logger(db_path):
    cfg = agconfig(dataloggerconfig(db_path=str(db_path)))
    logger = agDataLogger(cfg, default_name="claude", default_object="agent")
    logger.start()
    try:
        yield logger
    finally:
        logger.stop()


def test_binding_cache_tracks_live_writes_and_ignores_global_db(tmp_path, monkeypatch):
    from agency.observability import agdatalogger

    path = tmp_path / "run" / "logs" / "claude_data.sqlite3"
    with _logger(path.with_name("global_data.sqlite3")) as logger:
        logger.record_event("harness_session_bound", {"session_id": "global"})
    with _logger(path) as logger:
        assert harness_session_runs(tmp_path) == {}
        logger.record_event("harness_session_bound", {"session_id": "first"}, flush=True)
        assert list(harness_session_runs(tmp_path)) == ["first"]
        logger.record_event("harness_session_bound", {"session_id": "second"}, flush=True)
        assert set(harness_session_runs(tmp_path)) == {"first", "second"}
        # Reopening the catalog with unchanged files should require no SQL.
        monkeypatch.setattr(
            agdatalogger,
            "read_harness_sessions",
            Mock(side_effect=AssertionError("unexpected database read")),
        )
        assert set(harness_session_runs(tmp_path)) == {"first", "second"}


def test_agwebui_session_catalog_and_stitched_trajectory(tmp_path, monkeypatch):
    from agency.llm.message_store import MessageStore
    from agency.observability.agwebui import server

    runs_root = tmp_path / "runs"
    for run_name, ts, prompt_text in (
        ("a-later", 200.0, "follow-up"),
        ("z-earlier", 100.0, "hello"),
    ):
        monkeypatch.setattr(
            "agency.observability.agdatalogger.time", SimpleNamespace(time=lambda: ts)
        )
        log_dir = runs_root / run_name / "logs"
        agent_db = log_dir / "agent_claude_0000_data.sqlite3"
        with _logger(log_dir / "global_data.sqlite3") as global_log, _logger(agent_db) as a_log:
            global_log.record_event("workload_started", {})
            global_log.record_event("agent_registered", {"db_path": str(agent_db)})
            a_log.record_event("harness_session_bound", {"session_id": "sess-ui-1234"})
            store = MessageStore()
            p_hashes = store.add_messages(
                [{"role": "user", "blocks": [{"type": "text", "text": prompt_text}]}]
            )
            r_hashes = store.add_messages(
                [{"role": "assistant", "blocks": [{"type": "text", "text": "ok"}]}]
            )
            a_log.record_llm_exchange(
                "call-1",  # Labels can restart in a new CLI process.
                exchange_type="llm_block",
                message_store=store,
                harness_message_hashes=p_hashes,
                patched_message_hashes=p_hashes,
                response_message_hashes=r_hashes,
                name="agent_claude_0000",
            )

            a_log.record_event("agent_state", {"state": "running"})
            if run_name == "z-earlier":
                monkeypatch.setattr(
                    "agency.observability.agdatalogger.time", SimpleNamespace(time=lambda: ts + 5)
                )
                global_log.record_event("workload_completed", {})
                global_log.record_event("done", {"status": "completed"})

    monkeypatch.setattr(server, "_run_dir", log_dir)
    with TestClient(server.app) as client:
        runs = client.get("/api/investigator/runs").json()["runs"]
        (entry,) = [run for run in runs if run["id"] == "session:sess-ui-1234"]
        assert "z-earlier → a-later" in entry["subtitle"]
        assert client.get("/api/investigator/runs/session:unknown").status_code == 404
        review = client.get("/api/investigator/runs/session:sess-ui-1234").json()
        assert [a["start"] for a in review["actions"]] == [0, 100]
        assert review["measurement"]["state"] == "running"
        assert review["execution_wall_time"] == 100
        with client.websocket_connect(
            "/ws/trajectory?mode=replay&run=session:sess-ui-1234&clock=100"
        ) as ws:
            replay = ws.receive_json()["run"]
            assert [a["start"] for a in replay["actions"]] == [0, 100]
            assert replay["measurement"]["state"] == "running"


def test_session_binding_through_gateway_and_tool_admission(tmp_path):
    from agency.harness.clients import HostServicesClient
    from agency.harness.interaction_router import build_router

    db = tmp_path / "claude_data.sqlite3"
    with _logger(db) as logger:
        host = FastAPI()
        server = HostInteractionServer(agskill(name="interactive", prompt=""), logger, "claude")
        host.mount("/interaction", server.build_app())
        bridge = HostServicesClient(str(tmp_path / "host.sock"))
        bridge.register_attempt_token("token")
        gateway = FastAPI()
        gateway.include_router(build_router(bridge))
        with TestClient(host) as upstream, TestClient(gateway) as client:
            bridge.client.close()
            bridge.client = upstream
            bind = "/agpolicy/bind_session"
            assert client.post(bind, json={"session_id": "unknown"}).status_code == 401
            client.headers["Authorization"] = "Bearer token"
            assert client.post(bind, json={"session_id": " "}).status_code == 400
            for _ in range(2):
                assert client.post(bind, json={"session_id": "first"}).status_code == 200
            decision = client.post(
                "/agpolicy/check_tool",
                json={"session_id": "second", "tool_name": "Read", "tool_input": {}},
            )
            assert decision.json()["decision"] == "allow"
    assert [entry["session_id"] for entry in read_harness_sessions(db)] == ["first", "second"]

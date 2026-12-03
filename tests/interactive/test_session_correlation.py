"""Cross-run correlation of resumed CLI sessions via harness_session_bound."""

from __future__ import annotations

from agency.agskill import agskill
from agency.configs.agconfig import agconfig, dataloggerconfig
from agency.engine.host_servers.host_interaction_server import HostInteractionServer
from agency.observability.agdatalogger import (
    agDataLogger,
    find_runs_for_session,
    read_harness_sessions,
)


def _new_logger(db_path):
    cfg = agconfig(dataloggerconfig(db_path=str(db_path)))
    logger = agDataLogger(cfg, default_name="claude", default_object="agent")
    logger.start()
    return logger


def test_record_harness_session_deduplicates_and_tracks_mid_run_switch(tmp_path):
    db_path = tmp_path / "run1" / "logs" / "claude_data.sqlite3"
    logger = _new_logger(db_path)
    try:
        server = HostInteractionServer(agskill(name="interactive", prompt=""), logger, "claude")
        server.record_harness_session("sess-1", source="SessionStart")
        server.record_harness_session("sess-1", source="PreToolUse")
        server.record_harness_session("sess-2", source="SessionStart")
        server.record_harness_session("", source="SessionStart")
        server.record_harness_session(None, source="SessionStart")
        logger.flush()
    finally:
        logger.stop()

    sessions = read_harness_sessions(db_path)
    assert [(s["session_id"], s["source"]) for s in sessions] == [
        ("sess-1", "SessionStart"),
        ("sess-2", "SessionStart"),
    ]


def test_find_runs_for_session_orders_resumed_runs_chronologically(tmp_path):
    runs_root = tmp_path / "runs"
    run_a = runs_root / "2026-12-02_10-00-00_r1" / "logs" / "claude_data.sqlite3"
    run_b = runs_root / "2026-12-02_14-00-00_r2" / "logs" / "claude_data.sqlite3"
    run_other = runs_root / "2026-12-02_12-00-00_r3" / "logs" / "claude_data.sqlite3"
    global_db = runs_root / "2026-12-02_10-00-00_r1" / "logs" / "global_data.sqlite3"

    for path, sid, ts in (
        (run_b, "sess-shared", 200.0),
        (run_a, "sess-shared", 100.0),
        (run_other, "sess-other", 150.0),
        (global_db, "sess-shared", 50.0),
    ):
        logger = _new_logger(path)
        try:
            logger.record_event(
                "harness_session_bound",
                {"session_id": sid, "source": "SessionStart"},
                timestamp=ts,
                update_latest_snapshot=True,
                flush=True,
            )
        finally:
            logger.stop()

    assert find_runs_for_session("sess-shared", runs_root=runs_root) == [run_a, run_b]
    assert find_runs_for_session("sess-other", runs_root=runs_root) == [run_other]
    assert find_runs_for_session("sess-missing", runs_root=runs_root) == []

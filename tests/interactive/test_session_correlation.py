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


def test_agwebui_session_catalog_and_stitched_trajectory(tmp_path):
    from agency.llm.message_store import MessageStore
    from agency.observability.agwebui.trajectory import session_catalog, session_trajectory

    runs_root = tmp_path / "runs"
    for run_name, ts, call_label, prompt_text in (
        ("2026-12-03_00-10-00_r1", 100.0, "call-1", "hello"),
        ("2026-12-03_00-20-00_r2", 200.0, "call-2", "follow-up"),
    ):
        log_dir = runs_root / run_name / "logs"
        agent_db = log_dir / "agent_claude_0000_data.sqlite3"
        global_db = log_dir / "global_data.sqlite3"
        g_log = _new_logger(global_db)
        a_log = _new_logger(agent_db)
        try:
            g_log.record_event(
                "agent_registered",
                {"db_path": str(agent_db), "team": None},
                name="agent_claude_0000",
                timestamp=ts,
                update_latest_snapshot=True,
                flush=True,
            )
            a_log.record_event(
                "harness_session_bound",
                {"session_id": "sess-ui-1234", "source": "SessionStart"},
                timestamp=ts,
                update_latest_snapshot=True,
                flush=True,
            )
            store = MessageStore()
            p_hashes = store.add_messages(
                [{"role": "user", "blocks": [{"type": "text", "text": prompt_text}]}]
            )
            r_hashes = store.add_messages(
                [{"role": "assistant", "blocks": [{"type": "text", "text": "ok"}]}]
            )
            a_log.record_llm_exchange(
                call_label,
                exchange_type="llm_block",
                message_store=store,
                harness_message_hashes=p_hashes,
                patched_message_hashes=p_hashes,
                response_message_hashes=r_hashes,
                name="agent_claude_0000",
                timestamp=ts + 1.0,
            )
        finally:
            g_log.stop()
            a_log.stop()

    entries = session_catalog(runs_root)
    assert len(entries) == 1
    assert entries[0]["id"] == "session:sess-ui-1234"
    assert "(2 runs)" in entries[0]["title"]

    snapshot, events = session_trajectory("sess-ui-1234", runs_root)
    assert snapshot["id"] == "session:sess-ui-1234"
    llm_actions = [a for a in snapshot["actions"] if a["kind"] == "model"]
    assert len(llm_actions) == 2
    assert len(events) >= 2

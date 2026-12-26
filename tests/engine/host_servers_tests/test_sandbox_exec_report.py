# Tests for the route the harness daemon reports each sandbox command to.

from __future__ import annotations

import json
import sqlite3
import uuid
from types import SimpleNamespace

import httpx2
import pytest

from agency.agpolicy import agpolicy
from agency.agskill import agskill
from agency.configs.agconfig import agconfig, dataloggerconfig, hostserverconfig, llmconfig
from agency.engine.host_servers.host_server_manager import HostServerManager
from agency.harness.daemon_exec import (
    EXEC_TOKEN_HEADER,
    SANDBOX_EXEC_EVENT_TYPE,
    build_exec_record,
)
from agency.harness.protocol import ATTEMPT_TOKEN_HEADER
from agency.llm.usage_tracker import LlmUsageTracker
from agency.observability.agdatalogger import agDataLogger

EXEC_TOKEN = "e" * 64
REPORT_PATH = "/interaction/record_sandbox_exec"


@pytest.fixture
def running(tmp_path):
    suffix = uuid.uuid4().hex[:8]
    uds_path = f"/tmp/ser_{suffix}.sock"
    cfg = agconfig(
        llmconfig(model="test-model", base_url="http://x/v1"),
        hostserverconfig(uds_path=uds_path),
        dataloggerconfig(db_path=str(tmp_path / "agent.db")),
    )
    logger = agDataLogger(cfg)
    logger.start()
    agent = SimpleNamespace(
        agname="agent-1", agconfig=cfg, data_logger=logger, llm_usage_tracker=LlmUsageTracker()
    )
    sandbox = SimpleNamespace(
        ensure_real_gpu_acquired=lambda _agname, *, is_cancelled, holder=None: None,
        current_real_gpu_ids=lambda: None,
    )
    manager = HostServerManager(
        agent, sandbox, agskill(name="s", prompt="p", policy=agpolicy()), SimpleNamespace()
    )
    manager.start()
    client = httpx2.Client(
        transport=httpx2.HTTPTransport(uds=uds_path), base_url="http://localhost"
    )
    try:
        yield SimpleNamespace(
            manager=manager, client=client, logger=logger, db_path=tmp_path / "agent.db"
        )
    finally:
        client.close()
        manager.stop()
        logger.stop()


def a_report(**overrides) -> dict:
    record = build_exec_record(
        exec_id=uuid.uuid4().hex,
        command="echo hi",
        workdir="/work",
        shell="bash",
        returncode=0,
        started_at=1.5,
        duration_s=0.25,
        transport="harness_daemon",
        output=b"hi\n",
        maximum_output_bytes=1000,
        stdin_bytes=0,
        timeout_s=30,
    )
    return {**record, **overrides}


def send(running, report, token=EXEC_TOKEN, extra_headers=None):
    headers = dict(extra_headers or {})
    if token is not None:
        headers[EXEC_TOKEN_HEADER] = token
    return running.client.post(REPORT_PATH, json=report, headers=headers)


def recorded_rows(running):
    running.logger.flush()
    connection = sqlite3.connect(running.db_path)
    try:
        return [
            json.loads(payload)
            for (payload,) in connection.execute(
                "SELECT payload FROM events WHERE type = ? ORDER BY id", (SANDBOX_EXEC_EVENT_TYPE,)
            )
        ]
    finally:
        connection.close()


def test_a_report_with_the_registered_token_and_no_attempt_token_is_recorded(running):
    running.manager.interaction_server.register_exec_token(EXEC_TOKEN)
    report = a_report()
    response = send(running, report)
    assert response.status_code == 200 and response.json() == {"ok": True, "recorded": True}
    (row,) = recorded_rows(running)
    assert row["command"] == "echo hi" and row["returncode"] == 0 and row["output"] == "hi\n"
    assert row["transport"] == "harness_daemon" and row["exec_id"] == report["exec_id"]
    assert row["duration_s"] == 0.25 and row["workdir"] == "/work"


def test_a_report_without_a_token_or_with_an_unregistered_one_is_refused_and_not_recorded(running):
    running.manager.interaction_server.register_exec_token(EXEC_TOKEN)
    assert send(running, a_report(), token=None).status_code == 401
    assert send(running, a_report(), token="x" * 64).status_code == 401
    assert send(running, a_report(), token="").status_code == 401
    assert recorded_rows(running) == []


def test_an_attempt_token_is_not_accepted_in_place_of_the_exec_token(running):
    running.manager.interaction_server.register_exec_token(EXEC_TOKEN)
    running.manager.bind_attempt_token("attempt")
    response = send(
        running, a_report(), token=None, extra_headers={ATTEMPT_TOKEN_HEADER: "attempt"}
    )
    assert response.status_code == 401
    assert recorded_rows(running) == []


def test_every_registered_token_is_accepted_so_a_second_daemon_can_report(running):
    server = running.manager.interaction_server
    server.register_exec_token(EXEC_TOKEN)
    server.register_exec_token("f" * 64)
    assert send(running, a_report(), token="f" * 64).status_code == 200
    assert send(running, a_report()).status_code == 200
    assert len(recorded_rows(running)) == 2


@pytest.mark.parametrize(
    "field, value",
    [
        ("exec_id", 5),
        ("command", None),
        ("returncode", "0"),
        ("returncode", True),
        ("duration_s", "fast"),
        ("output", 7),
        ("output_total_bytes", 1.5),
        ("transport", None),
    ],
)
def test_a_report_with_a_wrong_field_is_a_400_and_not_recorded(running, field, value):
    running.manager.interaction_server.register_exec_token(EXEC_TOKEN)
    assert send(running, a_report(**{field: value})).status_code == 400
    assert recorded_rows(running) == []


def test_a_report_missing_a_field_is_a_400(running):
    running.manager.interaction_server.register_exec_token(EXEC_TOKEN)
    report = a_report()
    del report["output"]
    assert send(running, report).status_code == 400


def test_a_report_sent_twice_is_recorded_once(running):
    running.manager.interaction_server.register_exec_token(EXEC_TOKEN)
    report = a_report()
    assert send(running, report).json()["recorded"] is True
    assert send(running, report).json() == {"ok": True, "recorded": False}
    assert len(recorded_rows(running)) == 1


def test_only_the_named_fields_reach_the_data_log(running):
    running.manager.interaction_server.register_exec_token(EXEC_TOKEN)
    assert send(running, a_report(unexpected_field="kept out")).status_code == 200
    (row,) = recorded_rows(running)
    assert "unexpected_field" not in row


def test_a_recorded_command_is_not_printed_to_the_terminal(running, capsys):
    running.manager.interaction_server.register_exec_token(EXEC_TOKEN)
    send(running, a_report(command="a distinctive command text"))
    captured = capsys.readouterr()
    assert "a distinctive command text" not in captured.out + captured.err


def test_the_report_route_does_not_open_the_rest_of_the_interaction_server(running):
    running.manager.interaction_server.register_exec_token(EXEC_TOKEN)
    response = running.client.post(
        "/interaction/record_event",
        json={"type": "tool_call", "payload": {}},
        headers={EXEC_TOKEN_HEADER: EXEC_TOKEN},
    )
    assert response.status_code == 401

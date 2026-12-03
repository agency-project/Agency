"""Tests for run provenance (agency/utils/provenance.py)."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from agency.utils.provenance import (
    agency_commit,
    agency_version,
    harness_binary_version,
    provenance,
    python_version,
)


def test_provenance_record_is_json_safe_and_complete():
    record = provenance("native")
    # Every value must survive a JSON round-trip: the record is embedded in
    # event payloads, which are json.dumps'd by the data logger.
    assert json.loads(json.dumps(record)) == record
    assert record["harness"] == "native"
    assert record["harness_binary_version"] is None
    assert record["python_version"] == sys.version.split()[0]
    assert record["agency_version"] == agency_version()
    assert record["agency_commit"] == agency_commit()


def test_provenance_reports_the_harness_binary_version():
    from tests.harness_installs import require_harness

    try:
        binary = require_harness("codex")
    except Exception as exc:  # pragma: no cover - installed everywhere CI runs
        pytest.skip(f"codex not installed: {exc}")
    version = harness_binary_version("codex", str(binary))
    assert version is not None
    assert "0." in version  # codex-cli prints "codex-cli 0.x.y"

    record = provenance("codex", str(binary))
    assert record["harness_binary_version"] == version


def test_provenance_missing_harness_is_none():
    assert harness_binary_version("no_such_harness") is None
    assert provenance("no_such_harness")["harness_binary_version"] is None


def test_provenance_unresolvable_binary_path_is_none(tmp_path):
    assert harness_binary_version("codex", str(tmp_path / "absent")) is None


def test_agency_commit_matches_git_when_available():
    """In a source checkout the stamped commit is HEAD; degrade to None only
    when git itself cannot answer."""
    result = subprocess.run(
        ["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if result.returncode == 0:
        assert agency_commit() == result.stdout.strip()
    else:  # pragma: no cover - not a checkout
        assert agency_commit() is None


def test_agent_created_carries_provenance(tmp_path):
    from agency import Agent, agconfig
    from agency.configs.agconfig import agentconfig, llmconfig

    config = agconfig(
        agentconfig(harness="native", log_dir=str(tmp_path)),
        llmconfig(model="probe-model", base_url="http://127.0.0.1:9/v1"),
    )
    ag = Agent(agconfig=config)
    try:
        db = next(Path(tmp_path).glob("agent_*_data.sqlite3"))
        conn = sqlite3.connect(db)
        try:
            row = conn.execute(
                "SELECT payload FROM events WHERE type='agent_created' LIMIT 1"
            ).fetchone()
        finally:
            conn.close()
        payload = json.loads(row[0])
        assert payload["provenance"]["harness"] == "native"
        assert payload["provenance"]["python_version"] == python_version()
    finally:
        ag.data_logger.stop()

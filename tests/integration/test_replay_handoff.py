"""Replay handoff through the full agent lifecycle: a real native-harness recording is
replayed for its first turns, then a second recording answers the rest of the run.

The native bug_localization recording (tests/fixtures/bug_localization/native) has four
turns: a bash call, submit_output for relevant_files, submit_output for reasoning, and the
final message. The run replays the first two, then hands off to a recording of the last two
whose reasoning differs. The skill's output carries both: relevant_files from the replayed
turns, reasoning from the handoff. The agent's own database says which turns were which.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agency import Agent, agconfig, agdata
from agency.configs.agconfig import agentconfig, dataloggerconfig, llmconfig, sandboxconfig
from agency.observability.agdatalogger import agDataLogger, read_llm_exchanges
from tests.exchange_helpers import record_exchange
from tests.integration.test_replay_real_recording import FIXTURES_DIR, _bug_localizer_skill

RECORDING = FIXTURES_DIR / "native" / "recording.sqlite3"
REPLAY_TURNS = 2
HANDOFF_REASONING = "Written by the handoff model, not the recorded one."


def _recorded_blocks(exchange: dict) -> "list[dict]":
    """An exchange's response blocks as `record_exchange` takes them."""
    return [
        {k: v for k, v in block.items() if k != "role" and v is not None}
        for block in exchange["response"]
    ]


def _handoff_recording(path: Path) -> Path:
    """The recording's turns after REPLAY_TURNS, with the reasoning rewritten."""
    logger = agDataLogger(agconfig(dataloggerconfig(db_path=str(path))))
    logger.start()
    for position, exchange in enumerate(read_llm_exchanges(str(RECORDING), "llm_block")):
        if position < REPLAY_TURNS:
            continue
        blocks = _recorded_blocks(exchange)
        for block in blocks:
            if block["type"] == "tool_use" and block["name"] == "submit_output":
                arguments = json.loads(block["arguments"])
                if arguments["field"] == "reasoning":
                    arguments["value"] = HANDOFF_REASONING
                    block["arguments"] = json.dumps(arguments)
        record_exchange(
            logger,
            f"handoff{position}",
            response=[{"role": "assistant", "blocks": blocks}],
        )
    logger.stop()
    return path


def _replay_tags(db_path: Path) -> "list[dict]":
    tags = []
    for exchange in read_llm_exchanges(str(db_path), "llm_block"):
        blocks = [b.get("agency_nested_block", b) for b in exchange["response"]]
        metadata = next(b for b in blocks if b["type"] == "metadata")
        tags.extend(
            f["replay"] for f in metadata.get("data") or [] if isinstance(f, dict) and "replay" in f
        )
    return tags


@pytest.mark.timeout(180)
def test_a_run_replays_its_first_turns_then_hands_off(product_sandbox, golden_image, tmp_path):
    expected = json.loads((FIXTURES_DIR / "native" / "result.json").read_text())
    handoff_db = _handoff_recording(tmp_path / "handoff.sqlite3")
    ag = Agent(
        agconfig=agconfig(
            agentconfig(harness="native", log_dir=str(tmp_path / "logs")),
            sandboxconfig(backend=product_sandbox, base_image=golden_image),
            llmconfig(
                provider="mock",
                model="claude-sonnet-5",
                context_limit=196_000,
                replay_db_path=str(RECORDING),
                timing_mode="instant",
                replay_turns=REPLAY_TURNS,
                replay_handoff=llmconfig(
                    provider="mock",
                    model="handoff-model",
                    replay_db_path=str(handoff_db),
                    timing_mode="instant",
                ),
            ),
        )
    )

    result = ag.run(
        _bug_localizer_skill(),
        agdata(problem_statement="(replayed -- ignored)"),
        max_turns=60,
    ).wait()

    data = result.to_dict()
    assert "error" not in data, data.get("error")
    assert data["relevant_files"] == expected["reported_files"]
    assert data["reasoning"] == HANDOFF_REASONING
    own_log = next((tmp_path / "logs").glob("agent_*_data.sqlite3"))
    assert _replay_tags(own_log) == [
        {"source": "recording", "turn": 0},
        {"source": "recording", "turn": 1},
        {"source": "handoff", "model": "handoff-model"},
        {"source": "handoff", "model": "handoff-model"},
    ]

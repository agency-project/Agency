"""Claude Code adapter specifics against a live provider, live.

live_full_loop.py and live_continuity.py cover the shared product surface.
What only a claude_code cell can check is the adapter's own translation
behavior end to end: raw text results, structured output schemas, and that
tool calls and their results stay as real transcript turns instead of being
flattened into text. These spend real tokens and use the real Claude Code
CLI in a real sandbox.

Credentials: ANTHROPIC_API_KEY by default; set AGENCY_TEST_LLM_PROVIDER /
AGENCY_TEST_LLM_MODEL (see below) to point at another provider.

Usage:
    AGENCY_TMP_ROOT=/tmp/agency-1000 python -m pytest tests/live/live_claude_adapter.py
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pytest

from agency import Agent, agconfig, agdata, agskill
from agency.configs.agconfig import (
    agentconfig,
    dataloggerconfig,
    llmconfig,
    ptraceconfig,
    resourcesconfig,
    sandboxconfig,
)

pytestmark = [pytest.mark.timeout(600)]

IMAGE = os.environ.get("AGENCY_TEST_HARNESS_IMAGE", "docker.io/library/python:3.12-slim")


def _llm_kwargs() -> "dict | None":
    provider = os.environ.get("AGENCY_TEST_LLM_PROVIDER", "anthropic")
    kwargs: dict[str, object] = {
        "provider": provider,
        "model": os.environ.get(
            "AGENCY_TEST_LLM_MODEL",
            "GLM-5.3" if provider == "litellm" else "claude-sonnet-5",
        ),
    }
    if provider == "anthropic":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            return None
        kwargs["api_key"] = os.environ["ANTHROPIC_API_KEY"]
    elif provider == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            return None
        kwargs.update(api_key=os.environ["OPENAI_API_KEY"], reasoning_effort="none")
    elif provider == "litellm":
        key = os.environ.get("LITELLM_API_KEY")
        if not key:
            return None
        kwargs.update(
            api_key=key,
            base_url=os.environ.get("LITELLM_API_BASE", "https://router.js-park.info/v1"),
        )
    else:
        return None
    return kwargs


@pytest.fixture
def live_claude_agent(tmp_path: Path):
    """A real Claude Code agent against a real provider in a real sandbox."""
    kwargs = _llm_kwargs()
    if kwargs is None:
        pytest.skip("no live LLM credentials for the claude adapter suite")
    config = agconfig(
        agentconfig(harness="claude_code", log_dir=str(tmp_path / "logs")),
        sandboxconfig(backend="docker", base_image=IMAGE),
        resourcesconfig(idle_cpus=None, idle_memory="2g"),
        llmconfig(**kwargs),
        dataloggerconfig(db_path=str(tmp_path / "agent.db")),
        # Claude Code is a Bun runtime: time_control's futex interception
        # breaks it under the tracer (same note as live_full_loop).
        ptraceconfig(time_control=False),
    )
    owner = Agent(agconfig=config)
    try:
        yield owner
    finally:
        if owner.sandbox is not None:
            owner.sandbox.destroy()


def _run_live(owner, skill, value):
    result = owner.run(skill, value)
    try:
        return result.wait(timeout=120).to_dict()
    finally:
        if result.is_pending():
            owner.cancel(result)
            result.wait(timeout=30)


def _assert_host_llm_exchange(owner):
    # Successful, request-tagged usage in the host logger proves the CLI used
    # Agency's model gateway instead of answering through its own credentials.
    owner.data_logger.flush()
    with sqlite3.connect(owner.data_logger.db_path) as connection:
        blocks = [
            __import__("json").loads(row[0])
            for row in connection.execute(
                "SELECT b.payload FROM exchanges e "
                "JOIN exchange_chain ec ON ec.call_label = e.call_label "
                "JOIN message_block_lookup b ON b.hash = ec.hash "
                "WHERE e.type = 'llm_block' AND e.name = ?",
                (str(owner.agname),),
            )
        ]
    assert any(
        block.get("type") == "metadata"
        and block.get("request_id")
        and (block.get("usage") or {}).get("prompt_tokens", 0) > 0
        for block in blocks
    ), "no successful credentialed exchange recorded by the host gateway"


def test_live_claude_raw_text_end_to_end(live_claude_agent):
    skill = agskill(
        name="two_word_greeting_test",
        prompt="Respond with exactly the two words requested, nothing else.",
    )
    raw = _run_live(live_claude_agent, skill, agdata(instruction="Say hi in exactly two words."))
    assert "error" not in raw, raw
    assert isinstance(raw.get("result"), str) and raw["result"]
    _assert_host_llm_exchange(live_claude_agent)


def test_live_claude_tool_call_history_is_not_flattened(live_claude_agent):
    """The resolved transcript retains actual tool calls and their results."""
    skill = agskill(
        name="claude_tool_history_test",
        prompt=(
            "You have a bash tool. Use it to run the exact command the user "
            "gives you, then report its output back in one short sentence."
        ),
    )
    raw = _run_live(
        live_claude_agent,
        skill,
        agdata(instruction="Run: echo agency-history-marker"),
    )
    assert "error" not in raw, raw
    assert "agency-history-marker" in raw.get("result", ""), raw
    messages = live_claude_agent.context.get_resolved_transcript()
    assert any(m.get("role") == "tool" for m in messages), messages
    assert len(messages) > 2, "transcript should include tool execution"
    _assert_host_llm_exchange(live_claude_agent)


def test_live_claude_structured_output_end_to_end(live_claude_agent):
    skill = agskill(
        name="structured_greeting_test",
        prompt="You produce a structured greeting.",
        output_schema=agdata(greeting=str, word_count=int),
    )
    raw = _run_live(
        live_claude_agent,
        skill,
        agdata(instruction="Greet the user with exactly 3 words, then report the count."),
    )
    assert "error" not in raw, raw
    assert isinstance(raw.get("greeting"), str)
    assert raw["word_count"] == len(raw["greeting"].split()) == 3
    _assert_host_llm_exchange(live_claude_agent)

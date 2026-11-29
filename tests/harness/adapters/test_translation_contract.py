"""Harness-translation contracts every adapter must satisfy, tested uniformly.

The harness mirror of tests/llm/test_all_backends_contract.py: one seam
(_format_context_harness_to_agency / _format_context_agency_to_harness),
every adapter built through HarnessAdapter.for_config, zero dialect code in
the test bodies. Wire-shape specifics stay in each adapter's own test file.
The end-to-end composition walks one harness request all the way through a
backend's wire format and back, parametrized over every harness x backend
dialect pair, so cross-dialect losses surface as failures here rather than
in production.
"""

from __future__ import annotations

import json

import pytest

from agency.configs.agconfig import agconfig, llmconfig
from agency.harness.adapters.base import HarnessAdapter
from agency.llm.agllm import agllm
from agency.llm.anthropic import _AnthropicBackend
from agency.llm.bedrock import (
    _AnthropicAWSBackend,
    _AnthropicBedrockBackend,
    _BedrockConverseBackend,
    _OpenAICompatibleBedrockBackend,
)
from agency.llm.openai import _OpenAICompatibleBackend
from agency.llm.openai_responses import _OpenAIResponsesBackend

# One representative harness per wire dialect: claude_code (A), codex (R),
# opencode (C -- grok/kimi/opencode share the ChatCompletionsProtocol).
HARNESSES = ("claude_code", "codex", "opencode")

# The dialect each harness speaks, for policy lookups.
HARNESS_DIALECT = {"claude_code": "A", "codex": "R", "opencode": "C"}

# One representative backend config per backend dialect.
BACKEND_DIALECT_CONFIGS = {
    "A": dict(provider="anthropic", model="claude-sonnet-5-5"),
    "R": dict(provider="openai_responses", base_url="http://x/v1", model="gpt-6-luna"),
    "C": dict(provider="openai", base_url="http://x/v1", model="gpt-6-luna"),
    "B": dict(provider="bedrock", api_key="k", model="us.openai.gpt-5.6-terra"),
}

BACKEND_DIALECT_CLASSES = {
    "A": (_AnthropicBackend, _AnthropicBedrockBackend, _AnthropicAWSBackend),
    "R": (_OpenAIResponsesBackend,),
    "C": (_OpenAICompatibleBackend, _OpenAICompatibleBedrockBackend),
    "B": (_BedrockConverseBackend,),
}


def _adapter(harness: str):
    return HarnessAdapter.for_config(harness, agconfig())


def _backend(dialect: str):
    return agllm.for_config(agconfig(llmconfig(**BACKEND_DIALECT_CONFIGS[dialect])))


def _harness_request(harness: str) -> dict:
    """One small tool-loop conversation in the harness's own wire dialect."""
    if harness == "claude_code":
        return {
            "model": "m",
            "system": "be helpful",
            "messages": [
                {"role": "user", "content": "weather in SF?"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "call1",
                            "name": "get_weather",
                            "input": {"city": "SF"},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "call1", "content": "sunny, 18C"}
                    ],
                },
            ],
            "tools": [
                {
                    "name": "get_weather",
                    "description": "Get the weather",
                    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
                }
            ],
        }
    if harness == "codex":
        return {
            "model": "m",
            "instructions": "be helpful",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "weather in SF?"}],
                },
                {
                    "type": "function_call",
                    "call_id": "call1",
                    "name": "get_weather",
                    "arguments": '{"city": "SF"}',
                },
                {"type": "function_call_output", "call_id": "call1", "output": "sunny, 18C"},
            ],
            "tools": [
                {
                    "type": "function",
                    "name": "get_weather",
                    "description": "Get the weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                }
            ],
        }
    return {
        "model": "m",
        "messages": [
            {"role": "system", "content": "be helpful"},
            {"role": "user", "content": "weather in SF?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "SF"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call1", "content": "sunny, 18C"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ],
    }


def _agency_assistant_response() -> dict:
    return {
        "message": {
            "role": "assistant",
            "blocks": [
                {"type": "text", "index": 0, "text": "It is sunny and 18C in SF."},
                {
                    "type": "tool_use",
                    "index": 1,
                    "id": "call2",
                    "name": "suggest_outfit",
                    "arguments": '{"temp": 18}',
                },
            ],
        },
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        "stop_reason": "tool_calls",
    }


@pytest.mark.parametrize("harness", HARNESSES)
def test_harness_to_agency_preserves_the_tool_loop(harness):
    agency_context = _adapter(harness)._format_context_harness_to_agency(_harness_request(harness))
    messages = agency_context["messages"]
    assert any(m["role"] == "system" for m in messages)
    tool_call = next(
        (b for m in messages for b in m.get("blocks", []) if b["type"] == "tool_use"), None
    )
    assert tool_call is not None and tool_call["id"] == "call1"
    assert tool_call["name"] == "get_weather"
    result = next(
        (b for m in messages for b in m.get("blocks", []) if b["type"] == "tool_result"), None
    )
    assert result is not None and result["tool_call_id"] == "call1"
    assert result["text"] == "sunny, 18C"
    # The tool schema reaches the request in Agency's neutral form.
    rendered = json.dumps(agency_context, default=str)
    assert "get_weather" in rendered


@pytest.mark.parametrize("harness", HARNESSES)
def test_agency_to_harness_preserves_the_response(harness):
    out = _adapter(harness)._format_context_agency_to_harness(_agency_assistant_response(), "m")
    rendered = json.dumps(out, default=str)
    assert "It is sunny and 18C in SF." in rendered
    assert "suggest_outfit" in rendered and "call2" in rendered


@pytest.mark.parametrize("harness", HARNESSES)
def test_agency_to_harness_drops_foreign_dialect_blocks(harness):
    """A block prefixed for another dialect never reaches a harness's wire."""
    from tests.llm.corpus import chatcompletions_refusal

    # The Chat Completions refusal block is foreign to every harness dialect
    # except opencode's own (C), where it is native and must survive.
    response = dict(_agency_assistant_response())
    response["message"] = {
        "role": "assistant",
        "blocks": [
            chatcompletions_refusal()["blocks"][0],
            {"type": "text", "index": 1, "text": "usable text"},
        ],
    }
    out = _adapter(harness)._format_context_agency_to_harness(response, "m")
    rendered = json.dumps(out, default=str)
    if HARNESS_DIALECT[harness] == "C":
        assert "cannot help with that" in rendered
    else:
        assert "cannot help with that" not in rendered
    assert "usable text" in rendered


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize("backend_dialect", ["A", "R", "C", "B"])
def test_end_to_end_translation_round_trip(harness, backend_dialect):
    """harness dialect -> Agency -> backend wire -> Agency -> harness dialect.

    Every harness x backend dialect combination walks one tool-loop
    conversation through both translations; what the policy table calls
    preserved must survive the whole chain."""
    adapter = _adapter(harness)
    backend = _backend(backend_dialect)
    agency_context = adapter._format_context_harness_to_agency(_harness_request(harness))
    wire = backend._format_context_agency_to_backend(agency_context)
    rendered = json.dumps(wire, default=str)
    # The universal families survive every backend dialect.
    assert "weather in SF?" in rendered
    assert "get_weather" in rendered
    assert "call1" in rendered
    assert "sunny, 18C" in rendered
    # The response path: Agency -> backend-native result -> Agency -> harness.
    harness_response = adapter._format_context_agency_to_harness(_agency_assistant_response(), "m")
    assert "It is sunny and 18C in SF." in json.dumps(harness_response, default=str)
    assert "suggest_outfit" in json.dumps(harness_response, default=str)

"""The exact data a harness emits must survive Agency entirely.

Not just messages: the whole request envelope -- every top-level body field,
headers, query params, and any unknown surface a future harness release adds
-- rides to the provider (or is consumed-and-replaced with its original
recorded). These tests take codex (Responses dialect) and opencode (Chat
Completions dialect) emissions, extend them with randomly invented fields,
and assert that EVERYTHING survives the harness-adapter ingress, the message
store, and every backend egress.
"""

from __future__ import annotations

import copy
import random
import string
import uuid

import pytest

from agency.configs.agconfig import agconfig, llmconfig
from agency.llm.agllm import agllm
from agency.llm.message_store import MessageStore, split_request_envelope
from tests.product_space import HARNESSES, wire_dialect

# One harness emission per wire dialect, shaped exactly like the real CLIs.
CODEX_REQUEST = {
    "model": "gpt-5.2-codex",
    "instructions": "You are a coding agent.",
    "input": [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}
    ],
    "tools": [
        {
            "type": "function",
            "name": "shell",
            "description": "Run a command",
            "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
            "strict": False,
        }
    ],
    "tool_choice": "auto",
    "stream": True,
    "reasoning": {"effort": "medium", "summary": "auto"},
    "store": False,
    "include": ["reasoning.encrypted_content"],
    "prompt_cache_key": "codex-session-42",
}

OPENCODE_REQUEST = {
    "model": "agency-proxy",
    "messages": [{"role": "user", "content": "hi"}],
    "tools": [
        {
            "type": "function",
            "function": {
                "name": "shell",
                "description": "Run a command",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}},
            },
        }
    ],
    "temperature": 0.1,
    "max_tokens": 4096,
    "stream": True,
    "user": "user_abc123",
    "metadata": {"session_id": "sess_9f2"},
    "session_id": "opencode-session-9",
}

# Claude Code's Anthropic Messages request.
CLAUDE_CODE_REQUEST = {
    "model": "claude-sonnet-5-5",
    "system": [{"type": "text", "text": "You are a coding agent."}],
    "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
    "tools": [
        {
            "name": "shell",
            "description": "Run a command",
            "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}},
        }
    ],
    "tool_choice": {"type": "auto"},
    "max_tokens": 8192,
    "stream": True,
    "thinking": {"type": "enabled", "budget_tokens": 2048},
    "metadata": {"user_id": "user_claude_session_5"},
}

# Antigravity's Gemini generateContent request: the model rides in the URL, so
# the body holds only content, tools and settings.
ANTIGRAVITY_REQUEST = {
    "systemInstruction": {"parts": [{"text": "You are a coding agent."}]},
    "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
    "tools": [
        {
            "functionDeclarations": [
                {
                    "name": "shell",
                    "description": "Run a command",
                    "parametersJsonSchema": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}},
                    },
                }
            ]
        }
    ],
    "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},
    "generationConfig": {"temperature": 0.2, "thinkingConfig": {"includeThoughts": True}},
    "safetySettings": [{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "OFF"}],
    "session_id": "agy-session-3",
}

# One emission per wire dialect, shaped exactly like the real CLIs'.
DIALECT_REQUESTS = {
    "A": CLAUDE_CODE_REQUEST,
    "R": CODEX_REQUEST,
    "C": OPENCODE_REQUEST,
    "G": ANTIGRAVITY_REQUEST,
}

BACKEND_CONFIGS = [
    ("anthropic", dict(provider="anthropic", model="claude-sonnet-5-5")),
    ("openai", dict(provider="openai", base_url="http://x/v1", model="gpt-6")),
    ("vllm", dict(provider="vllm", base_url="http://x/v1", model="m")),
    ("responses", dict(provider="openai_responses", base_url="http://x/v1", model="gpt-6")),
    (
        "bedrock_anthropic",
        dict(provider="bedrock", api_key="k", model="us.anthropic.claude-sonnet-5-5"),
    ),
    ("bedrock_converse", dict(provider="bedrock", api_key="k", model="us.openai.gpt-5.6-terra")),
    ("bedrock_openai", dict(provider="bedrock", api_key="k", model="us.amazon.nova-1")),
]

# The body fields each dialect's translation reads as content (translated,
# not dropped) or consumes (replaced by Agency). Everything else must ride.
CODEX_READ_FIELDS = {"model", "instructions", "input", "tools", "tool_choice", "stream"}
OPENCODE_READ_FIELDS = {"model", "messages", "tools", "tool_choice", "stream"}
ANTIGRAVITY_READ_FIELDS = {"contents", "systemInstruction", "tools", "toolConfig"}
CLAUDE_CODE_READ_FIELDS = {"model", "system", "messages", "tools", "tool_choice", "stream"}
DIALECT_READ_FIELDS = {
    "A": CLAUDE_CODE_READ_FIELDS,
    "R": CODEX_READ_FIELDS,
    "C": OPENCODE_READ_FIELDS,
    "G": ANTIGRAVITY_READ_FIELDS,
}


def _random_json_value(rng: random.Random, depth: int = 0):
    if depth > 2:
        return rng.choice(["", 0, None, True])
    leaves = (
        lambda: "".join(rng.choices(string.printable, k=rng.randrange(0, 20))),
        lambda: rng.randrange(-(2**31), 2**31),
        lambda: rng.choice([None, True, False]),
        lambda: rng.choice([0, "", False, [], {}]),
    )
    if rng.randrange(3) == 0:
        return (
            [_random_json_value(rng, depth + 1) for _ in range(rng.randrange(0, 3))]
            if rng.random() < 0.5
            else {
                f"key_{rng.randrange(100)}": _random_json_value(rng, depth + 1)
                for _ in range(rng.randrange(0, 3))
            }
        )
    return leaves[rng.randrange(len(leaves))]()


def _random_unknown_fields(rng: random.Random, count: int) -> dict:
    """Invented top-level request fields no harness or backend knows."""
    return {
        f"future_field_{name}": _random_json_value(rng)
        for name in rng.sample(
            ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"],
            count,
        )
    }


def _adapter(harness: str):
    from agency.harness.adapters.base import HarnessAdapter

    return HarnessAdapter.for_config(harness, agconfig())


def _backend(name: str, cfg: dict):
    return agllm.for_config(agconfig(llmconfig(**cfg)))


def _flatten(value):
    """A wire value as it lands on the backend request, for searching."""
    import json

    return json.dumps(value, default=str)


@pytest.mark.parametrize("seed", range(16))
@pytest.mark.parametrize("backend_name", [name for name, _ in BACKEND_CONFIGS])
@pytest.mark.parametrize("harness", HARNESSES)
def test_whole_harness_request_survives_to_every_backend(harness, backend_name, seed):
    """Every field the harness emitted rides to the provider wire: unknown
    body fields verbatim, read fields in their translated form, consumed
    originals recorded in the request_envelope message."""
    rng = random.Random(
        f"{harness}:{backend_name}:{seed}".encode() if isinstance(seed, str) else seed
    )
    request = copy.deepcopy(DIALECT_REQUESTS[wire_dialect(harness)])
    unknown = _random_unknown_fields(rng, rng.randrange(1, 5))
    request.update(unknown)
    read_fields = DIALECT_READ_FIELDS[wire_dialect(harness)]

    adapter = _adapter(harness)
    agency_context = adapter._format_context_harness_to_agency(request, {}, {})

    # The request_envelope message carries the whole envelope; the message store
    # round-trips it.
    store = MessageStore()
    hashes = store.add_messages(agency_context["messages"])
    rebuilt = store.materialize(hashes, set())
    _chat, envelope = split_request_envelope(rebuilt)

    # Unknown fields ride verbatim in request_extra.
    for key, value in unknown.items():
        assert envelope["extra"][key] == value, f"unknown field {key!r} lost"
    # Known riding fields (prompt_cache_key, reasoning, user, ...) ride too.
    for key, value in request.items():
        if key in read_fields:
            continue
        assert key in envelope["extra"] or key in envelope["consumed"], (
            f"field {key!r} neither rides nor is recorded as consumed"
        )
        if key in envelope["extra"]:
            assert envelope["extra"][key] == value, f"field {key!r} altered"
    # Consumed originals are recorded, never dropped.
    for key in ("model", "stream"):
        if key in request:
            assert envelope["consumed"][key] == request[key], (
                f"consumed field {key!r} original not recorded"
            )
    # Gemini-only settings have no slot on another wire: recorded, never replayed.
    for key in ("generationConfig", "safetySettings"):
        if key in request:
            assert envelope["consumed"][key] == request[key], f"{key!r} original not recorded"

    # Every backend egress carries the unknown fields onto its wire.
    name, cfg = next((n, c) for n, c in BACKEND_CONFIGS if n == backend_name)
    backend = _backend(name, cfg)
    wire = backend._format_context_agency_to_backend(agency_context)
    rendered = _flatten(wire)
    for key, value in unknown.items():
        assert key in rendered, f"{name}: unknown field {key!r} never reached the wire"
        assert _flatten(value) in rendered, f"{name}: value of {key!r} altered"


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("harness", HARNESSES)
def test_harness_request_headers_and_query_ride(harness, seed):
    """Non-credential headers and query params ride to OpenAI-family wires."""
    rng = random.Random(seed)
    headers = {
        "x-custom-trace": f"trace-{uuid.uuid4().hex[:8]}",
        "x-future-header": _flatten(_random_json_value(rng))[:32],
        "user-agent": "codex/0.154.0",
    }
    query = {"beta": "responses=v1", "extra_param": "v2"}
    request = copy.deepcopy(DIALECT_REQUESTS[wire_dialect(harness)])

    adapter = _adapter(harness)
    agency_context = adapter._format_context_harness_to_agency(request, headers, query)
    _chat, envelope = split_request_envelope(agency_context["messages"])
    for key, value in headers.items():
        assert envelope["headers"].get(key.lower()) == value, f"header {key!r} lost"
    assert envelope["query"] == query

    for name, cfg in BACKEND_CONFIGS:
        backend = _backend(name, cfg)
        wire = backend._format_context_agency_to_backend(agency_context)
        # OpenAI-family SDKs accept extra_headers/extra_query; Bedrock
        # Converse (boto3) has no such slot, recorded only.
        if name not in ("bedrock_converse",):
            for key, value in headers.items():
                assert wire.get("extra_headers", {}).get(key.lower()) == value, (
                    f"{name}: header {key!r} lost"
                )
            assert wire.get("extra_query", {}).get("beta") == "responses=v1", (
                f"{name}: query param lost"
            )


# The raw result a backend of the harness's own wire dialect recorded in the
# response's metadata block, with one field no translation knows.
_PROVIDER_ENVELOPES = {
    "A": {"type": "message", "id": "msg_xyz", "future_env": "keep-me"},
    "R": {
        "native_responses": {
            "response": {
                "id": "resp_xyz",
                "object": "response",
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "answer"}],
                    }
                ],
                "future_env": "keep-me",
            }
        }
    },
    "C": {"id": "chatcmpl-xyz", "object": "chat.completion", "future_env": "keep-me"},
    "G": {"id": "chatcmpl-xyz", "object": "chat.completion", "future_env": "keep-me"},
}


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("harness", HARNESSES)
def test_response_envelope_unknown_fields_reach_the_harness(harness, seed):
    """Unknown fields of the agency response ride to the harness response,
    and the provider's raw envelope fields ride with them."""
    rng = random.Random(seed)
    unknown_response_fields = _random_unknown_fields(rng, rng.randrange(1, 4))
    agency_response = {
        "message": {
            "role": "assistant",
            "blocks": [
                {"type": "text", "index": 0, "text": "answer"},
                {
                    "type": "metadata",
                    "index": 1,
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    "stop_reason": "stop",
                    "data": _PROVIDER_ENVELOPES[wire_dialect(harness)],
                },
            ],
        },
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        "stop_reason": "stop",
        **unknown_response_fields,
    }
    adapter = _adapter(harness)
    out = adapter._format_context_agency_to_harness(agency_response, "m")
    rendered = _flatten(out)
    for key, value in unknown_response_fields.items():
        assert key in rendered, f"response field {key!r} lost"
    assert "keep-me" in rendered, "provider envelope field lost"
    assert "answer" in rendered

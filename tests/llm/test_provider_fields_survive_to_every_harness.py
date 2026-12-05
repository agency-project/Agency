"""Every field a provider puts on a response must reach the harness, and every
field a harness echoes back in history must reach the provider.

Random fields are injected into provider responses (a tool call, its function
object, the message, the choice, the whole response) in each provider's own
wire shape, once as a whole response and once as a stream. Each leg of the
pipeline then has to carry them, for every harness the product registers:

1. provider response -> Agency message (backend ingress, streamed through the
   host server's real accumulator);
2. Agency message -> harness wire, as a whole response and as a stream;
3. the harness echoing its tool call back in history -> Agency message;
4. Agency message -> every provider's request.

A field is found by its unique token, searched in the object that is meant to
carry it: the tool call itself for tool-call fields, anywhere in the output for
the rest. Nothing here lists a harness or a field: harnesses come from the
adapter registry, and the fields are random.
"""

from __future__ import annotations

import copy
import json
import random
import uuid
from types import SimpleNamespace

import pytest
from anthropic.types import Message as AnthropicMessage
from anthropic.types import RawMessageStreamEvent
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from pydantic import TypeAdapter

from agency.configs.agconfig import agconfig, llmconfig
from agency.engine.host_servers.llm_handler_server import (
    _blocks_to_agency_message,
    accumulate_stream_item_to_agency,
)
from agency.harness.adapters.base import HarnessAdapter
from agency.llm.agllm import agllm
from agency.llm.bedrock import _BedrockConverseBackend
from agency.llm.message_store import with_tool_schema
from tests.llm.test_arbitrary_content_survival import BACKEND_CONFIGS
from tests.product_space import HARNESSES, wire_dialect

_STREAM_EVENT = TypeAdapter(RawMessageStreamEvent)

# Where a provider response can carry a field: on the tool call, inside the
# function object of a tool call, on the message, on the choice, on the whole
# response. The first two are carried by the tool call itself on every wire.
_TOOL_CALL_SITES = ("call", "function")
_ENVELOPE_SITES = ("message", "choice", "response")


def _fields(rng: random.Random, site: str, tokens: "dict[str, list[str]]") -> dict:
    """Random fields for one site, in three shapes, each holding a unique token."""

    def token() -> str:
        value = f"tok_{site}_{uuid.UUID(int=rng.getrandbits(128)).hex[:12]}"
        tokens.setdefault(site, []).append(value)
        return value

    return {
        f"x_{site}_plain": token(),
        f"x_{site}_nested": {"google": {"thought_signature": token()}},
        f"x_{site}_list": [token()],
    }


def _json(value) -> str:
    return json.dumps(value, default=str)


def _carries(value, tokens: "list[str]") -> "list[str]":
    """The tokens missing from *value*."""
    text = _json(value)
    return [token for token in tokens if token not in text]


# ---------------------------------------------------------------------------
# Provider responses, whole and streamed, in each provider's own wire shape.
# ---------------------------------------------------------------------------


def _openai_chat_whole(rng, tokens):
    call_fields = _fields(rng, "call", tokens)
    function_fields = _fields(rng, "function", tokens)
    return ChatCompletion.model_validate(
        {
            "id": "c1",
            "object": "chat.completion",
            "created": 1,
            "model": "m",
            **_fields(rng, "response", tokens),
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    **_fields(rng, "choice", tokens),
                    "message": {
                        "role": "assistant",
                        "content": "hello",
                        **_fields(rng, "message", tokens),
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                **call_fields,
                                "function": {
                                    "name": "write_file",
                                    "arguments": '{"path": "/a"}',
                                    **function_fields,
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }
    )


def _openai_chat_stream(rng, tokens):
    call_fields = _fields(rng, "call", tokens)
    function_fields = _fields(rng, "function", tokens)
    message_fields = _fields(rng, "message", tokens)
    choice_fields = _fields(rng, "choice", tokens)
    response_fields = _fields(rng, "response", tokens)

    def chunk(delta, finish_reason=None, **top):
        return ChatCompletionChunk.model_validate(
            {
                "id": "c1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "m",
                **top,
                "choices": [
                    {"index": 0, "delta": delta, "finish_reason": finish_reason, **choice_fields}
                ],
            }
        )

    return [
        chunk({"role": "assistant", "content": "hello", **message_fields}, **response_fields),
        chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        **call_fields,
                        "function": {
                            "name": "write_file",
                            "arguments": '{"path": "/a"}',
                            **function_fields,
                        },
                    }
                ]
            }
        ),
        chunk({}, "tool_calls"),
        ChatCompletionChunk.model_validate(
            {
                "id": "c1",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": "m",
                "choices": [],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            }
        ),
    ]


def _anthropic_whole(rng, tokens):
    return AnthropicMessage.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "m",
            "stop_reason": "tool_use",
            "stop_sequence": None,
            **_fields(rng, "response", tokens),
            "content": [
                {"type": "text", "text": "hello", **_fields(rng, "message", tokens)},
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "write_file",
                    "input": {"path": "/a"},
                    **_fields(rng, "call", tokens),
                },
            ],
            "usage": {"input_tokens": 3, "output_tokens": 2},
        }
    )


def _anthropic_stream(rng, tokens):
    events = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "m",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                **_fields(rng, "response", tokens),
                "usage": {"input_tokens": 3, "output_tokens": 0},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": "", **_fields(rng, "message", tokens)},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "hello"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "write_file",
                "input": {},
                **_fields(rng, "call", tokens),
            },
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '{"path": "/a"}'},
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
            "usage": {"output_tokens": 2},
        },
        {"type": "message_stop"},
    ]
    return [_STREAM_EVENT.validate_python(event) for event in events]


def _responses_item(rng, tokens):
    return {
        "type": "function_call",
        "call_id": "call_1",
        "name": "write_file",
        "arguments": '{"path": "/a"}',
        "status": "completed",
        **_fields(rng, "call", tokens),
    }


def _responses_whole(rng, tokens):
    return SimpleNamespace(
        status="completed",
        id="resp_1",
        usage=None,
        **_fields(rng, "response", tokens),
        output=[
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "hello"}],
                **_fields(rng, "message", tokens),
            },
            _responses_item(rng, tokens),
        ],
    )


def _responses_stream(rng, tokens):
    message = {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "hello"}],
        **_fields(rng, "message", tokens),
    }
    response = SimpleNamespace(
        status="completed", id="resp_1", usage=None, **_fields(rng, "response", tokens)
    )
    return [
        SimpleNamespace(type="response.output_text.delta", output_index=0, delta="hello"),
        SimpleNamespace(type="response.output_item.done", output_index=0, item=message),
        SimpleNamespace(
            type="response.output_item.done", output_index=1, item=_responses_item(rng, tokens)
        ),
        SimpleNamespace(type="response.completed", response=response),
    ]


def _converse_whole(rng, tokens):
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {"text": "hello"},
                    {
                        "toolUse": {
                            "toolUseId": "tool_1",
                            "name": "write_file",
                            "input": {"path": "/a"},
                            **_fields(rng, "call", tokens),
                        }
                    },
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": {"inputTokens": 3, "outputTokens": 2, "totalTokens": 5},
        **_fields(rng, "response", tokens),
    }


def _converse_stream(rng, tokens):
    return [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "hello"}}},
        {"contentBlockStop": {"contentBlockIndex": 0}},
        {
            "contentBlockStart": {
                "contentBlockIndex": 1,
                "start": {
                    "toolUse": {
                        "toolUseId": "tool_1",
                        "name": "write_file",
                        **_fields(rng, "call", tokens),
                    }
                },
            }
        },
        {
            "contentBlockDelta": {
                "contentBlockIndex": 1,
                "delta": {"toolUse": {"input": '{"path": "/a"}'}},
            }
        },
        {"contentBlockStop": {"contentBlockIndex": 1}},
        {"messageStop": {"stopReason": "tool_use", **_fields(rng, "response", tokens)}},
        {"metadata": {"usage": {"inputTokens": 3, "outputTokens": 2, "totalTokens": 5}}},
    ]


# Each provider family: its backend, and builders of a whole response and a
# stream carrying random fields at the sites the family has.
_PROVIDERS = {
    "openai_chat": (
        dict(provider="openai", base_url="http://x/v1", model="m"),
        _openai_chat_whole,
        _openai_chat_stream,
    ),
    "anthropic_messages": (
        dict(provider="anthropic", model="claude-sonnet-5-5"),
        _anthropic_whole,
        _anthropic_stream,
    ),
    "openai_responses": (
        dict(provider="openai_responses", base_url="http://x/v1", model="m"),
        _responses_whole,
        _responses_stream,
    ),
    "bedrock_converse": (
        dict(provider="bedrock", api_key="k", model="us.openai.gpt-5.6-terra"),
        _converse_whole,
        _converse_stream,
    ),
}

_MODES = ("whole", "streamed")


# A source that is no provider: an Agency message built by hand, so a harness
# leg is checked on its own, whatever the provider legs do.
_AGENCY_MESSAGE = "agency_message"


def _hand_built_agency_response(rng, tokens):
    envelope = {
        **_fields(rng, "message", tokens),
        **_fields(rng, "choice", tokens),
        **_fields(rng, "response", tokens),
    }
    return {
        "message": {
            "role": "assistant",
            "blocks": [
                {"type": "text", "index": 0, "text": "hello"},
                {
                    "type": "tool_use",
                    "index": 1,
                    "id": "call_1",
                    "name": "write_file",
                    "arguments": '{"path": "/a"}',
                    **_fields(rng, "call", tokens),
                    "function_extra": _fields(rng, "function", tokens),
                },
                {
                    "type": "metadata",
                    "index": 2,
                    "usage": None,
                    "stop_reason": "tool_calls",
                    "data": envelope,
                },
            ],
        },
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        "stop_reason": "tool_calls",
    }


def _agency_response(provider: str, mode: str, seed: int):
    """The Agency response a provider's response becomes, and the tokens injected
    into it by site."""
    tokens: "dict[str, list[str]]" = {}
    rng = random.Random(f"{provider}-{mode}-{seed}")
    if provider == _AGENCY_MESSAGE:
        return _hand_built_agency_response(rng, tokens), tokens
    fields, whole, streamed = _PROVIDERS[provider]
    config = agconfig(llmconfig(**fields))
    # Converse is built directly: the factory no longer routes to it.
    backend = (
        _BedrockConverseBackend(config)
        if provider == "bedrock_converse"
        else agllm.for_config(config)
    )
    if mode == "whole":
        return backend._format_context_backend_to_agency(whole(rng, tokens)), tokens
    blocks: "dict[int, dict]" = {}
    usage = stop_reason = None
    for item in backend._format_stream_to_agency(iter(streamed(rng, tokens))):
        if item["type"] == "usage":
            usage, stop_reason = item.get("usage"), item.get("stop_reason")
        else:
            accumulate_stream_item_to_agency(item, blocks, 0.0)
    return {
        "message": _blocks_to_agency_message(blocks),
        "usage": usage,
        "stop_reason": stop_reason,
    }, tokens


def _tool_use_block(message: dict) -> dict:
    return next(block for block in message["blocks"] if block["type"] == "tool_use")


@pytest.fixture(params=[*sorted(_PROVIDERS), _AGENCY_MESSAGE])
def provider(request) -> str:
    return request.param


@pytest.fixture(params=_MODES)
def mode(request) -> str:
    return request.param


@pytest.fixture(params=HARNESSES)
def harness(request) -> str:
    return request.param


def _tool_call_tokens(tokens: "dict[str, list[str]]") -> "list[str]":
    return [token for site in _TOOL_CALL_SITES for token in tokens.get(site, [])]


def _envelope_tokens(tokens: "dict[str, list[str]]") -> "list[str]":
    return [token for site in _ENVELOPE_SITES for token in tokens.get(site, [])]


# ---------------------------------------------------------------------------
# 1. Provider response -> Agency message
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("provider", sorted(_PROVIDERS))
def test_provider_ingress_keeps_every_field(provider, mode):
    response, tokens = _agency_response(provider, mode, seed=1)
    missing = _carries(_tool_use_block(response["message"]), _tool_call_tokens(tokens))
    assert not missing, f"{provider} {mode}: the tool_use block lost {missing}"
    missing = _carries(response["message"], _envelope_tokens(tokens))
    assert not missing, f"{provider} {mode}: the message lost {missing}"


# ---------------------------------------------------------------------------
# 2. Agency message -> harness wire
# ---------------------------------------------------------------------------


def _adapter(harness: str):
    return HarnessAdapter.for_config(harness, agconfig())


def _frames(stream) -> "list[dict]":
    """The JSON payloads of an SSE stream, in order."""
    payloads = []
    for frame in stream:
        for line in str(frame).splitlines():
            if line.startswith("data: {"):
                payloads.append(json.loads(line[len("data: ") :]))
    return payloads


def _harness_output(harness: str, response: dict, streamed: bool):
    adapter = _adapter(harness)
    if streamed:
        item = {"type": "done", **copy.deepcopy(response)}
        return _frames(adapter._format_agency_stream_to_harness(iter([item]), "m"))
    return adapter._format_context_agency_to_harness(copy.deepcopy(response), "m")


def _tool_call_on_wire(harness: str, output, streamed: bool) -> dict:
    """The wire object that stands for the tool call in a harness's output."""
    dialect = wire_dialect(harness)
    payloads = output if streamed else [output]
    for payload in payloads:
        if dialect == "C":
            for choice in payload.get("choices") or []:
                container = choice.get("delta") or choice.get("message") or {}
                for call in container.get("tool_calls") or []:
                    return call
        elif dialect == "A":
            blocks = payload.get("content") or []
            blocks = blocks + [payload.get("content_block") or {}]
            for block in blocks:
                if block.get("type") == "tool_use":
                    return block
        elif dialect == "R":
            items = payload.get("output") or []
            items = items + [payload.get("item") or {}]
            for item in items:
                if item.get("type") == "function_call":
                    return item
        elif dialect == "G":
            for candidate in payload.get("candidates") or []:
                for part in (candidate.get("content") or {}).get("parts") or []:
                    if "functionCall" in part:
                        return part
    raise AssertionError(f"{harness}: no tool call in the harness output: {_json(output)[:400]}")


@pytest.mark.parametrize("streamed", (False, True), ids=("whole_out", "streamed_out"))
def test_harness_egress_keeps_every_field(provider, mode, harness, streamed):
    response, tokens = _agency_response(provider, mode, seed=2)
    output = _harness_output(harness, response, streamed)
    call = _tool_call_on_wire(harness, output, streamed)
    label = f"{provider} {mode} -> {harness} {'streamed' if streamed else 'whole'}"
    missing = _carries(call, _tool_call_tokens(tokens))
    assert not missing, f"{label}: the harness tool call lost {missing}"
    missing = _carries(output, _envelope_tokens(tokens))
    assert not missing, f"{label}: the harness output lost {missing}"


# ---------------------------------------------------------------------------
# 3. The harness echoing its tool call back in history -> Agency message
# ---------------------------------------------------------------------------


def _history_with(harness: str, call: dict) -> dict:
    """A harness request whose history holds the assistant's tool call as the
    harness received it."""
    dialect = wire_dialect(harness)
    if dialect == "C":
        return {
            "model": "m",
            "messages": [{"role": "assistant", "content": None, "tool_calls": [call]}],
        }
    if dialect == "A":
        return {"model": "m", "messages": [{"role": "assistant", "content": [call]}]}
    if dialect == "R":
        return {"model": "m", "input": [call]}
    return {"contents": [{"role": "model", "parts": [call]}]}


@pytest.mark.parametrize("streamed", (False, True), ids=("whole_out", "streamed_out"))
def test_harness_ingress_keeps_every_field_of_an_echoed_tool_call(
    provider, mode, harness, streamed
):
    response, tokens = _agency_response(provider, mode, seed=3)
    call = _tool_call_on_wire(harness, _harness_output(harness, response, streamed), streamed)
    context = _adapter(harness)._format_context_harness_to_agency(_history_with(harness, call))
    block = next(
        block
        for message in context["messages"]
        for block in message.get("blocks", [])
        if block["type"] == "tool_use"
    )
    label = f"{provider} {mode} -> {harness} {'streamed' if streamed else 'whole'} -> echoed"
    missing = _carries(block, _tool_call_tokens(tokens))
    assert not missing, f"{label}: the Agency tool_use block lost {missing}"


# ---------------------------------------------------------------------------
# 4. Agency message -> every provider's request
# ---------------------------------------------------------------------------


def _tool_call_backend(backend_name, fields, _cls):
    if backend_name == "bedrock_converse":
        # Unrouted by default (gpt-5+ rides the gateway's Responses API, see
        # bedrock.py's routing predicates): built directly so it still owes
        # the uniform contract, the same special case test_all_backends_
        # contract.py's own backend fixture makes.
        return _cls(agconfig(llmconfig(**fields)))
    return agllm.for_config(agconfig(llmconfig(**fields)))


def _assert_tool_call_tokens_follow_policy(backend, tokens, wire, who):
    """A field no dialect models is only ever carried onto a tool_use/
    function_call wire position if that dialect's own policy says so (see
    "tool call block (field no dialect models)" in preservation_policy.py):
    Anthropic Messages, OpenAI Responses and Bedrock Converse 400 on one, so
    it must stay recorded and never sent; Chat Completions and Gemini
    accept it."""
    from tests.preservation_policy import DROPPED, dialect_of, policy

    dialect = dialect_of(type(backend))
    expected = policy("tool call block (field no dialect models)", "egress", dialect)
    call_tokens = _tool_call_tokens(tokens)
    if expected == DROPPED:
        leaked = [token for token in call_tokens if token in _json(wire)]
        assert not leaked, f"{who}: a field no dialect models leaked onto the wire: {leaked}"
    else:
        missing = _carries(wire, call_tokens)
        assert not missing, f"{who}: the provider request lost {missing}"


@pytest.mark.parametrize(
    "backend_name,fields,_cls", BACKEND_CONFIGS, ids=[b[0] for b in BACKEND_CONFIGS]
)
def test_provider_egress_keeps_every_field_of_a_tool_call(backend_name, fields, _cls, harness):
    response, tokens = _agency_response(_AGENCY_MESSAGE, "whole", seed=4)
    call = _tool_call_on_wire(harness, _harness_output(harness, response, False), False)
    context = _adapter(harness)._format_context_harness_to_agency(_history_with(harness, call))
    block = next(
        block
        for message in context["messages"]
        for block in message.get("blocks", [])
        if block["type"] == "tool_use"
    )
    messages = [
        {"role": "assistant", "blocks": [block]},
        {
            "role": "tool",
            "blocks": [
                {"type": "tool_result", "index": 0, "tool_call_id": block["id"], "text": "ok"}
            ],
        },
    ]
    backend = _tool_call_backend(backend_name, fields, _cls)
    wire = backend._format_context_agency_to_backend(
        {"messages": with_tool_schema(messages, None, None)}
    )
    _assert_tool_call_tokens_follow_policy(backend, tokens, wire, f"{harness} -> {backend_name}")


@pytest.mark.parametrize(
    "backend_name,fields,_cls", BACKEND_CONFIGS, ids=[b[0] for b in BACKEND_CONFIGS]
)
def test_provider_egress_keeps_every_field_of_an_agency_tool_call(backend_name, fields, _cls):
    """The provider leg on its own, from a hand-built Agency tool_use block."""
    response, tokens = _agency_response(_AGENCY_MESSAGE, "whole", seed=5)
    block = _tool_use_block(response["message"])
    messages = [
        {"role": "assistant", "blocks": [block]},
        {
            "role": "tool",
            "blocks": [
                {"type": "tool_result", "index": 0, "tool_call_id": block["id"], "text": "ok"}
            ],
        },
    ]
    backend = _tool_call_backend(backend_name, fields, _cls)
    wire = backend._format_context_agency_to_backend(
        {"messages": with_tool_schema(messages, None, None)}
    )
    _assert_tool_call_tokens_follow_policy(backend, tokens, wire, backend_name)

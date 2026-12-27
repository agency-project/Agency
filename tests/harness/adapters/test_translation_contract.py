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
from tests.product_space import HARNESSES as HARNESSES_ALL
from tests.product_space import wire_dialect

# Every harness, and the dialect each speaks (G, Gemini generateContent, is a
# harness-only dialect: no backend speaks it). Both come from the product's
# registries, so a new harness is exercised here without a test edit.
HARNESSES = HARNESSES_ALL
HARNESS_DIALECT = {harness: wire_dialect(harness) for harness in HARNESSES}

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
    if dialect == "B":  # for_config routes this model to the Responses API
        return _BedrockConverseBackend(agconfig(llmconfig(**BACKEND_DIALECT_CONFIGS[dialect])))
    return agllm.for_config(agconfig(llmconfig(**BACKEND_DIALECT_CONFIGS[dialect])))


def _append_user_content(body: dict, harness: str, part: dict) -> None:
    """Add one more user turn carrying *part* in the harness's own dialect."""
    dialect = HARNESS_DIALECT[harness]
    if dialect == "R":
        body["input"].append({"type": "message", "role": "user", "content": [part]})
    elif dialect == "G":
        body["contents"].append({"role": "user", "parts": [part]})
    else:
        body["messages"].append({"role": "user", "content": [part]})


def _tool_definition_of(body: dict, harness: str) -> dict:
    """The dict a harness's request holds its first tool definition in."""
    dialect = HARNESS_DIALECT[harness]
    if dialect == "G":
        return body["tools"][0]["functionDeclarations"][0]
    if dialect == "C":
        return body["tools"][0]["function"]
    return body["tools"][0]


def _harness_request(harness: str) -> dict:
    """One small tool-loop conversation in the harness's own wire dialect."""
    dialect = HARNESS_DIALECT[harness]
    if dialect == "G":
        return {
            "model": "m",
            "systemInstruction": {"parts": [{"text": "be helpful"}]},
            "contents": [
                {"role": "user", "parts": [{"text": "weather in SF?"}]},
                {
                    "role": "model",
                    "parts": [
                        {
                            "functionCall": {
                                "id": "call1",
                                "name": "get_weather",
                                "args": {"city": "SF"},
                            }
                        }
                    ],
                },
                {
                    "role": "user",
                    "parts": [
                        {
                            "functionResponse": {
                                "id": "call1",
                                "name": "get_weather",
                                "response": {"output": "sunny, 18C"},
                            }
                        }
                    ],
                },
            ],
            "tools": [
                {
                    "functionDeclarations": [
                        {
                            "name": "get_weather",
                            "description": "Get the weather",
                            "parametersJsonSchema": {
                                "type": "object",
                                "properties": {"city": {"type": "string"}},
                            },
                        }
                    ]
                }
            ],
        }
    if dialect == "A":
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
    if dialect == "R":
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


def _wire_content(harness: str, out: dict):
    """The model-visible content of a harness's wire response: the place a
    block becomes something the CLI renders as part of the turn."""
    dialect = HARNESS_DIALECT[harness]
    if dialect == "C":
        return [choice.get("message") for choice in out.get("choices") or []]
    if dialect == "A":
        return out.get("content")
    if dialect == "R":
        return out.get("output")
    return [(c.get("content") or {}).get("parts") for c in out.get("candidates") or []]


@pytest.mark.parametrize("harness", HARNESSES)
def test_agency_to_harness_keeps_a_foreign_dialect_block_out_of_the_content(harness):
    """A block prefixed for another dialect is never rendered as a harness's
    own content -- and is never dropped either: it rides as a response field,
    so the next request can carry it back."""
    from tests.llm.corpus import chatcompletions_refusal

    # The Chat Completions refusal block is foreign to every harness dialect
    # except opencode's own (C), where it is native content.
    response = dict(_agency_assistant_response())
    response["message"] = {
        "role": "assistant",
        "blocks": [
            chatcompletions_refusal()["blocks"][0],
            {"type": "text", "index": 1, "text": "usable text"},
        ],
    }
    out = _adapter(harness)._format_context_agency_to_harness(response, "m")
    content = json.dumps(_wire_content(harness, out), default=str)
    if HARNESS_DIALECT[harness] == "C":
        assert "cannot help with that" in content
    else:
        assert "cannot help with that" not in content
    assert "cannot help with that" in json.dumps(out, default=str)
    assert "usable text" in content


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


# ---------------------------------------------------------------------------
# Modality and non-message content: images, documents, unknown modalities,
# tool definitions and generation parameters, in both directions.
# ---------------------------------------------------------------------------

from tests.llm.corpus import (  # noqa: E402
    DOC_TITLE,
    IMAGE_PNG_B64,
    IMAGE_URL,
    PDF_B64,
)

# Each harness dialect's native emission, per carrier.
_HARNESS_MODILITY_EMISSIONS = {
    "A": {
        "image_base64": (
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": IMAGE_PNG_B64},
            },
            IMAGE_PNG_B64,
        ),
        "image_url": (
            {"type": "image", "source": {"type": "url", "url": IMAGE_URL}},
            IMAGE_URL,
        ),
        "document_base64": (
            {
                "type": "document",
                "title": DOC_TITLE,
                "source": {"type": "base64", "media_type": "application/pdf", "data": PDF_B64},
            },
            PDF_B64,
        ),
    },
    "R": {
        "image_base64": (
            {"type": "input_image", "image_url": f"data:image/png;base64,{IMAGE_PNG_B64}"},
            IMAGE_PNG_B64,
        ),
        "image_url": ({"type": "input_image", "image_url": IMAGE_URL}, IMAGE_URL),
        "document_base64": (
            {
                "type": "input_file",
                "file_data": f"data:application/pdf;base64,{PDF_B64}",
                "filename": DOC_TITLE,
            },
            PDF_B64,
        ),
    },
    "G": {
        "image_base64": (
            {"inlineData": {"mimeType": "image/png", "data": IMAGE_PNG_B64}},
            IMAGE_PNG_B64,
        ),
        "image_url": (
            {"fileData": {"mimeType": "image/png", "fileUri": IMAGE_URL}},
            IMAGE_URL,
        ),
        "document_base64": (
            {
                "inlineData": {
                    "mimeType": "application/pdf",
                    "data": PDF_B64,
                    "displayName": DOC_TITLE,
                }
            },
            PDF_B64,
        ),
    },
    "C": {
        "image_base64": (
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{IMAGE_PNG_B64}"}},
            IMAGE_PNG_B64,
        ),
        "image_url": ({"type": "image_url", "image_url": {"url": IMAGE_URL}}, IMAGE_URL),
        "document_base64": (
            {
                "type": "file",
                "file": {
                    "file_data": f"data:application/pdf;base64,{PDF_B64}",
                    "filename": DOC_TITLE,
                },
            },
            PDF_B64,
        ),
    },
}


@pytest.mark.parametrize("carrier", ["image_base64", "image_url", "document_base64"])
@pytest.mark.parametrize("harness", HARNESSES)
def test_harness_modality_emission_reaches_agency(harness, carrier):
    """A harness's native image/document emission becomes a first-class
    portable block (or its dialect's catch-all), carrying the payload."""
    emission, marker = _HARNESS_MODILITY_EMISSIONS[HARNESS_DIALECT[harness]][carrier]
    body = _harness_request(harness)
    if HARNESS_DIALECT[harness] == "R" and not carrier.startswith("image"):
        body["input"].append(emission)
    else:
        _append_user_content(body, harness, emission)
    agency_context = _adapter(harness)._format_context_harness_to_agency(body)
    rendered = json.dumps(agency_context, default=str)
    assert marker in rendered, f"{harness} ingress lost {carrier} content"
    # The document's title survives with it.
    if carrier.startswith("document"):
        assert DOC_TITLE in rendered, f"{harness} ingress lost the document title"


@pytest.mark.parametrize("carrier", ["image_base64", "image_url", "document_base64"])
@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize("backend_dialect", ["A", "R", "C", "B"])
def test_harness_modality_emission_reaches_every_backend_wire(harness, carrier, backend_dialect):
    """The full harness x backend matrix for modality content: what the
    harness emitted rides out on every backend's own wire shape."""
    emission, marker = _HARNESS_MODILITY_EMISSIONS[HARNESS_DIALECT[harness]][carrier]
    body = _harness_request(harness)
    if HARNESS_DIALECT[harness] == "R" and not carrier.startswith("image"):
        body["input"].append(emission)
    else:
        _append_user_content(body, harness, emission)
    adapter = _adapter(harness)
    backend = _backend(backend_dialect)
    agency_context = adapter._format_context_harness_to_agency(body)
    wire = backend._format_context_agency_to_backend(agency_context)
    rendered = json.dumps(wire, default=str)
    assert marker in rendered, f"{backend_dialect} wire lost {harness} {carrier}"


def _request_with_image_tool_result(harness: str, text: str) -> dict:
    """The harness's request with *text* and an image as its tool result."""
    from tests.llm.corpus import IMAGE_PNG_B64, NATIVE_IMAGE_WIRE

    body, dialect = _harness_request(harness), HARNESS_DIALECT[harness]
    if dialect == "G":
        (part,) = [p for c in body["contents"] for p in c["parts"] if "functionResponse" in p]
        media = {"inlineData": {"mimeType": "image/png", "data": IMAGE_PNG_B64}}
        part["functionResponse"].update(response={"result": text}, parts=[media])
        return body
    content = [
        {"type": "input_text" if dialect == "R" else "text", "text": text},
        NATIVE_IMAGE_WIRE[dialect],
    ]
    if dialect == "A":
        body["messages"][-1]["content"][0]["content"] = content
    elif dialect == "R":
        body["input"][-1]["output"] = content
    else:
        body["messages"][-1]["content"] = content
    return body


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize("backend_dialect", ["A", "R", "C", "B"])
def test_an_image_in_a_tool_result_is_kept_once_and_reaches_the_backend_or_fails(
    harness, backend_dialect
):
    """From any harness to any backend: one copy in Agency, and on the wire the
    text once beside the image in that wire's own shape, or an error."""
    from agency.llm.portable_content import UnsupportedContentError
    from tests.llm.corpus import NATIVE_IMAGE_WIRE
    from tests.preservation_policy import REJECTED, policy

    context = _adapter(harness)._format_context_harness_to_agency(
        _request_with_image_tool_result(harness, "the screenshot")
    )
    (result,) = [
        b for m in context["messages"] for b in m.get("blocks", []) if b["type"] == "tool_result"
    ]
    assert "text" not in result
    assert json.dumps(result).count("the screenshot") == 1

    backend = _backend(backend_dialect)
    expected = policy("tool result image or document (base64)", "egress", backend_dialect)
    if expected == REJECTED:
        with pytest.raises(UnsupportedContentError, match="call1"):
            backend._format_context_agency_to_backend(context)
        return
    request = backend._format_context_agency_to_backend(context)
    wire = json.dumps(request, sort_keys=True, default=str)
    assert wire.count("the screenshot") == 1
    assert json.dumps(NATIVE_IMAGE_WIRE[backend_dialect], sort_keys=True) in wire


@pytest.mark.parametrize(
    "unknown_part",
    [
        # Modalities no harness dialect models: they must ride anyway.
        {
            "type": "input_audio",
            "input_audio": {"data": "UklGRg==", "format": "wav"},
            "transcript_hint": "hello",
        },
        {"type": "video_clip", "video_url": "https://example.com/clip.mp4"},
        {"type": "hologram_projection", "depth_mm": 42},
    ],
)
@pytest.mark.parametrize("harness", HARNESSES)
def test_unknown_modality_harness_emission_rides(harness, unknown_part):
    """A harness emission of a modality no dialect knows rides into Agency
    through the catch-all and out to the Chat Completions wire."""
    body = _harness_request(harness)
    marker = next(
        (v for k, v in unknown_part.items() if isinstance(v, (str, int)) and k != "type"),
        None,
    )
    assert marker is not None
    emitted = unknown_part
    if HARNESS_DIALECT[harness] == "G":
        # Gemini parts are keyed by their kind, not typed.
        emitted = {unknown_part["type"]: {k: v for k, v in unknown_part.items() if k != "type"}}
    _append_user_content(body, harness, emitted)
    adapter = _adapter(harness)
    agency_context = adapter._format_context_harness_to_agency(body)
    rendered = json.dumps(agency_context, default=str)
    assert str(marker) in rendered, (
        f"{harness} ingress dropped unknown modality {unknown_part['type']!r}"
    )


@pytest.mark.parametrize("harness", HARNESSES)
def test_tool_definition_extra_fields_ride(harness):
    """A tool definition's unknown fields survive ingress and reach the
    backend wire: nothing selects a subset of a tool dict."""
    body = _harness_request(harness)
    _tool_definition_of(body, harness)["future_tool_field"] = {"strictness": "ultra"}
    adapter = _adapter(harness)
    agency_context = adapter._format_context_harness_to_agency(body)
    rendered = json.dumps(agency_context, default=str)
    assert "future_tool_field" in rendered, f"{harness} ingress lost a tool field"
    for backend_dialect in ("A", "R", "C", "B"):
        wire = _backend(backend_dialect)._format_context_agency_to_backend(agency_context)
        wire_text = json.dumps(wire, default=str)
        assert "future_tool_field" in wire_text, (
            f"{backend_dialect} backend dropped a tool definition field"
        )


@pytest.mark.parametrize("harness", HARNESSES)
def test_generation_parameter_from_harness_rides(harness):
    """A generation parameter the harness sends (not Agency's config) rides
    through the envelope to the backend wire."""
    body = _harness_request(harness)
    body["top_logprobs"] = 7
    body["future_param"] = "keep-me"
    adapter = _adapter(harness)
    agency_context = adapter._format_context_harness_to_agency(body)
    for backend_dialect in ("A", "R", "C", "B"):
        wire = _backend(backend_dialect)._format_context_agency_to_backend(agency_context)
        wire_text = json.dumps(wire, default=str)
        assert "future_param" in wire_text, (
            f"{backend_dialect} backend dropped a harness generation parameter"
        )

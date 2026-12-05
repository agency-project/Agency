"""A harness's request fields reach the provider, not only its content.

Two request-side slots used to drop what Agency's neutral form has no room
for: a ``tool_choice`` setting only one dialect spells, and a message-level
field no translation reads. Both now ride, each under its own dialect's name,
so a backend speaking that dialect sends it back and no other backend mistakes
it for its own.

The harnesses come from the adapter registry, so one added to the product is
covered here with no edit.
"""

from __future__ import annotations

import json

import pytest

from agency.configs.agconfig import agconfig, llmconfig
from agency.harness.adapters.base import HarnessAdapter
from agency.llm.agllm import agllm
from agency.llm.message_store import split_request_envelope
from tests.product_space import HARNESSES, wire_dialect

_MARKER = "marker-only-this-dialect-spells"

# One request per dialect whose tool_choice carries a setting the neutral form
# has no slot for, and whose first message carries a field no seam reads.
_REQUESTS = {
    "A": {
        "model": "m",
        "messages": [{"role": "user", "content": "hi", "dialect_only_field": _MARKER}],
        "tools": [{"name": "f", "input_schema": {"type": "object"}}],
        "tool_choice": {"type": "auto", "disable_parallel_tool_use": _MARKER},
    },
    "C": {
        "model": "m",
        "messages": [{"role": "user", "content": "hi", "dialect_only_field": _MARKER}],
        "tools": [{"type": "function", "function": {"name": "f"}}],
        "tool_choice": {"type": "function", "function": {"name": "f"}, "strictness": _MARKER},
    },
    "R": {
        "model": "m",
        "input": [{"type": "message", "role": "user", "content": "hi"}],
        "tools": [{"type": "function", "name": "f"}],
        "tool_choice": {"type": "function", "name": "f", "strictness": _MARKER},
    },
    "G": {
        "contents": [{"role": "user", "parts": [{"text": "hi"}], "dialect_only_field": _MARKER}],
        "tools": [{"functionDeclarations": [{"name": "f"}]}],
        "toolConfig": {
            "functionCallingConfig": {"mode": "AUTO", "fallbackBehaviour": _MARKER},
        },
    },
}

# The dialect each backend speaks, for the one case where a harness's own
# fields go back out: the provider that speaks the harness's own wire.
_SAME_DIALECT_BACKEND = {
    "A": dict(provider="anthropic", model="claude-sonnet-5-5"),
    "R": dict(provider="openai_responses", base_url="http://x/v1", model="m"),
    "C": dict(provider="openai", base_url="http://x/v1", model="m"),
}


def _adapter(harness: str) -> HarnessAdapter:
    return HarnessAdapter.for_config(harness, agconfig())


@pytest.fixture(params=HARNESSES)
def harness(request) -> str:
    return request.param


def test_a_tool_choice_setting_only_one_dialect_spells_is_not_dropped(harness):
    """Agency's neutral tool_choice cannot hold it, so it rides in the request
    envelope rather than vanishing between the CLI and the provider."""
    dialect = wire_dialect(harness)
    context = _adapter(harness)._format_context_harness_to_agency(_REQUESTS[dialect])
    _, envelope = split_request_envelope(context["messages"])
    carried = json.dumps(envelope["tool_choice_fields"] or envelope["tool_choice"], default=str)
    assert _MARKER in carried, f"{harness}: the request envelope lost the tool_choice setting"


def test_the_harnesses_own_tool_choice_setting_goes_back_out_on_its_own_wire(harness):
    """A provider speaking the harness's own dialect understands the setting,
    so it is sent, under its original name."""
    dialect = wire_dialect(harness)
    fields = _SAME_DIALECT_BACKEND.get(dialect)
    if fields is None:
        pytest.skip(f"no backend speaks dialect {dialect!r}")
    context = _adapter(harness)._format_context_harness_to_agency(_REQUESTS[dialect])
    backend = agllm.for_config(agconfig(llmconfig(**fields)))
    wire = backend._format_context_agency_to_backend(context)
    assert _MARKER in json.dumps(wire.get("tool_choice"), default=str), (
        f"{harness}: the provider request lost the tool_choice setting"
    )


def test_a_message_level_field_no_translation_reads_is_not_dropped(harness):
    """A field beside a message's role and content is information about that
    message, and reaches the Agency context whole."""
    dialect = wire_dialect(harness)
    if dialect == "R":
        pytest.skip("the Responses wire has no message-level slot beside role and content")
    context = _adapter(harness)._format_context_harness_to_agency(_REQUESTS[dialect])
    assert _MARKER in json.dumps(context["messages"], default=str), (
        f"{harness}: the message-level field was dropped"
    )


def test_claude_codes_message_level_field_reaches_the_anthropic_request():
    """The native Anthropic path rebuilds the CLI's own request, so a field it
    put on a message goes back on the wire."""
    config = agconfig(llmconfig(provider="anthropic", model="claude-sonnet-5-5"))
    adapter = HarnessAdapter.for_config("claude_code", config)
    context = adapter._format_context_harness_to_agency(_REQUESTS["A"])
    wire = agllm.for_config(config)._format_context_agency_to_backend(context)
    assert _MARKER in json.dumps(wire["messages"], default=str)

"""LLM-backend contracts every supported backend must satisfy, tested uniformly.

Mirrors the harness-side test_harness_contract.py design: every test builds
its backend through the same public factory (agllm.for_config) and asserts
behavior the base agllm class promises to every caller, with zero
backend-specific code. Dialect details (wire formats, provider quirks) stay
in each backend's own test file. _MockBackend is deliberately absent: it
does not subclass agllm, so the contract does not apply to it.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agency.configs.agconfig import agconfig, llmconfig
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

# (id, llmconfig fields, the backend class for_config must select). The class
# column feeds only the selection test; everything else ignores it.
BACKENDS = [
    ("anthropic", dict(provider="anthropic", model="claude-sonnet-5-5"), _AnthropicBackend),
    (
        "anthropic_aws",
        dict(provider="anthropicAWS", model="claude-sonnet-5-5"),
        _AnthropicAWSBackend,
    ),
    (
        "openai",
        dict(provider="openai", base_url="http://x/v1", model="gpt-6-luna"),
        _OpenAICompatibleBackend,
    ),
    (
        "vllm",
        dict(provider="vllm", base_url="http://x/v1", model="served-model"),
        _OpenAICompatibleBackend,
    ),
    (
        "responses",
        dict(provider="openai_responses", base_url="http://x/v1", model="gpt-6-luna"),
        _OpenAIResponsesBackend,
    ),
    (
        "bedrock_anthropic",
        dict(provider="bedrock", api_key="k", model="us.anthropic.claude-sonnet-5-5"),
        _AnthropicBedrockBackend,
    ),
    (
        "bedrock_converse",
        dict(provider="bedrock", api_key="k", model="us.openai.gpt-5.6-terra"),
        _BedrockConverseBackend,
    ),
    (
        "bedrock_openai",
        dict(provider="bedrock", api_key="k", model="some-other-model"),
        _OpenAICompatibleBedrockBackend,
    ),
]


@pytest.fixture(params=BACKENDS, ids=[b[0] for b in BACKENDS])
def backend(request):
    return agllm.for_config(agconfig(llmconfig(**request.param[1])))


@pytest.mark.parametrize("name,fields,expected_class", BACKENDS, ids=[b[0] for b in BACKENDS])
def test_for_config_selects_the_expected_backend(name, fields, expected_class):
    built = agllm.for_config(agconfig(llmconfig(**fields)))
    assert type(built) is expected_class


def test_backend_reports_its_configured_model(backend):
    assert backend.model == backend.agconfig.llm.model


def test_dispatch_composes_the_three_seams(backend):
    """dispatch() is exactly format -> call -> format, nothing else."""
    request = {
        "messages": [{"role": "user", "blocks": [{"type": "text", "index": 0, "text": "hi"}]}]
    }
    with (
        patch.object(type(backend), "_format_context_agency_to_backend") as to_backend,
        patch.object(type(backend), "_call_backend") as call,
        patch.object(type(backend), "_format_context_backend_to_agency") as to_agency,
    ):
        to_backend.return_value = "backend-request"
        call.return_value = "raw-result"
        to_agency.return_value = "agency-response"
        assert backend.dispatch(request) == "agency-response"
    to_backend.assert_called_once_with(request)
    call.assert_called_once_with("backend-request")
    to_agency.assert_called_once_with("raw-result")


def test_dispatch_stream_emits_response_ids_before_the_first_item(backend):
    items = [
        {"type": "block_start", "index": 0, "block_type": "text", "data": {}},
        {"type": "block_delta", "index": 0, "block_type": "text", "data": {"text": "hi"}},
        {"type": "message", "message": {"role": "assistant", "blocks": []}},
    ]
    raw_stream = iter(items)
    client = SimpleNamespace(closed=0)

    def close():
        client.closed += 1

    client.close = close
    with (
        patch.object(
            type(backend), "_format_context_agency_to_backend", return_value="backend-request"
        ),
        patch.object(
            type(backend),
            "_call_backend_stream",
            return_value=(raw_stream, client),
        ),
        patch.object(type(backend), "_response_ids", return_value={"x-request-id": "abc"}),
        patch.object(type(backend), "_format_stream_to_agency", return_value=iter(items)),
    ):
        stream = backend.dispatch_stream({"messages": []})
        emitted = list(stream)
    ids_fragments = [
        item
        for item in emitted
        if item.get("block_type") == "metadata" and "response_ids" in item.get("data", {})
    ]
    assert ids_fragments == [
        {
            "type": "block_delta",
            "index": 2**31 - 1,
            "block_type": "metadata",
            "data": {"response_ids": {"x-request-id": "abc"}},
        }
    ]
    assert emitted.index(ids_fragments[0]) == 0


def test_dispatch_stream_attaches_response_ids_to_stream_errors(backend):
    def explode():
        yield {"type": "block_start", "index": 0, "block_type": "text", "data": {}}
        raise RuntimeError("stream broke")

    client = SimpleNamespace(close=lambda: None)
    with (
        patch.object(
            type(backend), "_format_context_agency_to_backend", return_value="backend-request"
        ),
        patch.object(
            type(backend),
            "_call_backend_stream",
            return_value=(explode(), client),
        ),
        patch.object(type(backend), "_response_ids", return_value={"x-request-id": "abc"}),
        patch.object(type(backend), "_format_stream_to_agency", return_value=explode()),
    ):
        with pytest.raises(RuntimeError, match="stream broke") as caught:
            list(backend.dispatch_stream({"messages": []}))
    # The ids were attached after the failure, so the error stays traceable.
    assert caught.value.response_ids == {"x-request-id": "abc"}


def test_dispatch_stream_closes_the_client_on_success_and_error(backend):
    items = [{"type": "message", "message": {"role": "assistant", "blocks": []}}]
    client = SimpleNamespace(closed=0)

    def close():
        client.closed += 1

    client.close = close
    with (
        patch.object(
            type(backend), "_format_context_agency_to_backend", return_value="backend-request"
        ),
        patch.object(
            type(backend),
            "_call_backend_stream",
            return_value=(iter(items), client),
        ),
        patch.object(type(backend), "_response_ids", return_value={}),
        patch.object(type(backend), "_format_stream_to_agency", return_value=iter(items)),
    ):
        assert len(list(backend.dispatch_stream({"messages": []}))) == 1
    assert client.closed == 1

    client.closed = 0

    def broken():
        yield {"type": "message", "message": {"role": "assistant", "blocks": []}}
        raise RuntimeError("no stream")

    with (
        patch.object(
            type(backend), "_format_context_agency_to_backend", return_value="backend-request"
        ),
        patch.object(
            type(backend),
            "_call_backend_stream",
            return_value=(broken(), client),
        ),
        patch.object(type(backend), "_response_ids", return_value={}),
        patch.object(type(backend), "_format_stream_to_agency", return_value=broken()),
    ):
        with pytest.raises(RuntimeError, match="no stream"):
            list(backend.dispatch_stream({"messages": []}))
    assert client.closed == 1


def _model_info(model_id, **extra):
    info = SimpleNamespace(id=model_id, model_extra=dict(extra))
    return info


@pytest.mark.parametrize(
    "override,listed,known,expected",
    [
        (7_000, None, None, 7_000),  # 1. explicit override wins outright
        (None, 50_000, 60_000, 50_000),  # 2. listing alone
        (None, 50_000, 40_000, 40_000),  # 2+5. a known input cap never gets raised by a listing
        (None, None, 40_000, 40_000),  # 5. known table alone
        (None, None, None, 200_000),  # 6. default fallback
    ],
)
def test_fetch_context_limit_follows_the_priority_chain(backend, override, listed, known, expected):
    listing = [_model_info(backend.model, max_model_len=listed)] if listed is not None else []
    with (
        patch.object(type(backend), "list_models", return_value=listing),
        patch.object(type(backend), "retrieve_model", return_value=None),
        patch.object(type(backend), "known_context_limit", return_value=known),
    ):
        backend.agconfig.llm.context_limit = override
        assert backend.fetch_context_limit() == expected


def test_fetch_context_limit_resolves_aliases_through_retrieve_model(backend):
    """The exact-ID listing misses an alias the provider resolves server-side."""
    listing = [_model_info("a-different-model", max_model_len=1_000)]
    resolved = SimpleNamespace(id=backend.model, max_input_tokens=30_000, model_extra={})
    with (
        patch.object(type(backend), "list_models", return_value=listing),
        patch.object(type(backend), "retrieve_model", return_value=resolved),
        patch.object(type(backend), "known_context_limit", return_value=None),
    ):
        backend.agconfig.llm.context_limit = None
        assert backend.fetch_context_limit() == 30_000


def test_fetch_context_limit_uses_a_single_model_listing(backend):
    """A one-model listing lends its window even under a different served name."""
    listing = [_model_info("served-name", max_model_len=25_000)]
    with (
        patch.object(type(backend), "list_models", return_value=listing),
        patch.object(type(backend), "retrieve_model", return_value=None),
        patch.object(type(backend), "known_context_limit", return_value=None),
    ):
        backend.agconfig.llm.context_limit = None
        assert backend.fetch_context_limit() == 25_000


@pytest.mark.parametrize(
    "completion,tokens,default,expected",
    [
        (5_000, 6_000, 7_000, 5_000),  # max_completion_tokens first
        (None, 6_000, 7_000, 6_000),  # then max_tokens
        (None, None, 7_000, 7_000),  # then the default
    ],
)
def test_output_token_cap_prefers_completion_tokens_then_max_tokens_then_default(
    backend, completion, tokens, default, expected
):
    backend.agconfig.llm.max_completion_tokens = completion
    backend.agconfig.llm.max_tokens = tokens
    backend.agconfig.llm.default_max_tokens = default
    assert backend.output_token_cap() == expected


def test_with_output_token_cap_leaves_the_original_untouched(backend):
    backend.agconfig.llm.max_tokens = 6_000
    capped = backend.with_output_token_cap(1_234)
    assert capped is not backend
    assert capped.output_token_cap() == 1_234
    assert backend.output_token_cap() == 6_000
    assert capped.agconfig.llm.max_tokens is None


def test_change_config_and_get_config_copy_are_clones(backend):
    original = backend.get_config_copy()
    original.llm.temperature = 0.123
    assert backend.agconfig.llm.temperature != 0.123

    caller_owned = backend.get_config_copy()
    backend.change_config(caller_owned)
    caller_owned.llm.max_tokens = 99_999
    assert backend.agconfig.llm.max_tokens != 99_999

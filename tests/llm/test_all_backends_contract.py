"""LLM-backend contracts every supported backend must satisfy, tested uniformly.

Mirrors the harness-side test_harness_contract.py design: every test builds
its backend through the same public factory (agllm.for_config) and asserts
behavior the base agllm class promises to every caller, with zero
backend-specific code. Dialect details (wire formats, provider quirks) stay
in each backend's own test file. _MockBackend is deliberately absent: it
does not subclass agllm, so the contract does not apply to it.

The translation tests at the bottom are driven by tests/preservation_policy.py
(the per-family, per-dialect policy table) and tests/llm/corpus.py (the
canonical fixtures), so every backend is checked against the same statements
of what may be lost.
"""

from __future__ import annotations

import base64
import json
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
    _BedrockResponsesBackend,
    _OpenAICompatibleBedrockBackend,
)
from agency.llm.gemini import _GeminiBackend
from agency.llm.openai import _OpenAICompatibleBackend
from agency.llm.openai_responses import _OpenAIResponsesBackend
from agency.llm.portable_content import UnsupportedContentError
from agency.llm.zai import _ZaiBackend
from tests.preservation_policy import (
    DROPPED,
    PRESERVED,
    REJECTED,
    TRANSLATED,
    dialect_of,
    policy,
)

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
        # gpt-5+ now routes to the gateway's Responses API (live-verified:
        # tools + effort + encrypted thinking, full round trip).
        "bedrock_responses",
        dict(provider="bedrock", api_key="k", model="us.openai.gpt-5.6-terra"),
        _BedrockResponsesBackend,
    ),
    (
        "bedrock_openai",
        dict(provider="bedrock", api_key="k", model="some-other-model"),
        _OpenAICompatibleBedrockBackend,
    ),
    (
        # No model routes here by default (gpt-5+ moved to the gateway's
        # Responses API), but the class is buildable for explicit routing,
        # so it still owes the uniform contract.
        "bedrock_converse",
        dict(provider="bedrock", api_key="k", model="us.openai.gpt-5.6-terra"),
        _BedrockConverseBackend,
    ),
    (
        "gemini",
        dict(provider="gemini", api_key="k", model="gemini-3.1-flash-lite"),
        _GeminiBackend,
    ),
    (
        "zai",
        dict(
            provider="zai",
            api_key="k",
            base_url="https://api.z.ai/api/coding/paas/v4",
            model="glm-5.3-flash",
        ),
        _ZaiBackend,
    ),
]


@pytest.fixture(params=BACKENDS, ids=[b[0] for b in BACKENDS])
def backend(request):
    name, fields, expected_class = request.param
    if name == "bedrock_converse":
        # Unrouted by default (gpt-5+ rides the gateway's Responses API);
        # built directly so it still owes the uniform contract.
        return expected_class(agconfig(llmconfig(**fields)))
    return agllm.for_config(agconfig(llmconfig(**fields)))


@pytest.mark.parametrize("name,fields,expected_class", BACKENDS, ids=[b[0] for b in BACKENDS])
def test_for_config_selects_the_expected_backend(name, fields, expected_class):
    if name == "bedrock_converse":
        # No default route lands here; the routing table's
        # test_converse_backend_is_buildable_but_unrouted pins that.
        return
    built = agllm.for_config(agconfig(llmconfig(**fields)))
    assert type(built) is expected_class


def test_every_backend_class_is_in_the_contract_fixture():
    """The contract matrix runs only over this file's BACKENDS fixture; a
    backend class that for_config can build but the fixture omits silently
    escapes every uniform test here (the modality/preservation matrix -- the
    gemini/zai backends shipped that way and image/document handling was
    never checked on them). Enumerate the backend classes the factory can
    produce and require each to have a fixture row."""
    import importlib
    import inspect
    import pkgutil

    backend_classes = set()
    import agency.llm

    for module_info in pkgutil.iter_modules(agency.llm.__path__):
        module_name = module_info.name
        module = importlib.import_module(f"agency.llm.{module_name}")
        for attr_name, attr in inspect.getmembers(module, inspect.isclass):
            from agency.llm.agllm import agllm as _agllm_base

            if (
                issubclass(attr, _agllm_base)
                and attr is not _agllm_base
                and attr.__module__ == f"agency.llm.{module_name}"
                and not attr.__name__.startswith("Mock")
            ):
                backend_classes.add(attr.__name__)
    # harness_default backends only forward provider-native requests (never
    # generic cross-provider portable IR) and have their own contract suite in
    # tests/llm/test_harness_default.py.
    native_passthrough = {
        "_NativeAnthropicPassthroughBackend",
        "_NativeResponsesPassthroughBackend",
    }
    fixture_classes = {cls.__name__ for _name, _fields, cls in BACKENDS}
    missing = sorted(backend_classes - fixture_classes - native_passthrough)
    assert not missing, (
        f"backend class(es) {missing} can be built by agllm.for_config but have "
        f"no row in this file's BACKENDS fixture, so they escape the whole "
        f"uniform contract matrix (images, documents, markers, preservation). "
        f"Add a row per class."
    )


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


# ---------------------------------------------------------------------------
# Translation contracts, driven by the preservation policy table
# ---------------------------------------------------------------------------


def _wire_text(backend_request: dict) -> str:
    """Every string a backend request carries, for presence/absence scans.
    Raw bytes (Converse) read as the base64 they were decoded from."""
    return json.dumps(
        backend_request,
        default=lambda v: base64.b64encode(v).decode() if isinstance(v, bytes) else str(v),
    )


def _egress_request(backend, messages) -> dict:
    from tests.llm.corpus import TOOL_SCHEMA

    request = {"messages": messages}
    if messages and messages[0].get("role") == "assistant":
        request = {
            "messages": [
                {"role": "user", "blocks": [{"type": "text", "index": 0, "text": "hi"}]},
                *messages,
            ]
        }
    # A tool schema keeps tool-shaped requests valid for every dialect.
    request["messages"] = request["messages"]
    from agency.llm.message_store import with_tool_schema

    return backend._format_context_agency_to_backend(
        {"messages": with_tool_schema(request["messages"], [TOOL_SCHEMA], None)}
    )


OWN_UNKNOWN_BLOCKS = {
    # A message whose one block is the dialect's own prefixed unknown block.
    "A": (
        "search_result",
        [
            {
                "role": "user",
                "blocks": [
                    {
                        "type": "anthropic_search_result",
                        "index": 0,
                        "data": {
                            "type": "search_result",
                            "source": {"type": "text"},
                            "title": "doc",
                            "citations": [],
                        },
                    }
                ],
            }
        ],
    ),
    "R": (
        "local_shell_call",
        [
            {
                "role": "assistant",
                "blocks": [
                    {
                        "type": "openai_responses_local_shell_call",
                        "index": 0,
                        "data": {"type": "local_shell_call", "call_id": "c1"},
                    }
                ],
            }
        ],
    ),
    "C": (
        "annotations",
        [
            {
                "role": "assistant",
                "blocks": [
                    {
                        "type": "openai_chatcompletions_annotations",
                        "index": 0,
                        "data": [{"type": "url_citation", "url": "https://x"}],
                    }
                ],
            }
        ],
    ),
    "B": (
        "guardContent",
        [
            {
                "role": "user",
                "blocks": [
                    {
                        "type": "bedrock_converse_guardContent",
                        "index": 0,
                        "data": {"guardContent": {"text": {"text": "guarded"}}},
                    }
                ],
            }
        ],
    ),
}

FOREIGN_MARKERS = ("search_result", "local_shell_call", "annotations")


@pytest.mark.parametrize(
    "family",
    [
        "plain text",
        "tool call identity",
        "text citations",
        "own-dialect unknown block",
        "foreign-dialect block",
        "refusal",
        "image (base64)",
        "image (url)",
        "document (base64)",
        "document (url)",
    ],
)
def test_request_families_follow_the_preservation_policy(backend, family):
    from tests.llm.corpus import (
        DOC_TITLE,
        IMAGE_PNG_B64,
        IMAGE_URL,
        PDF_B64,
        PDF_URL,
        EGRESS_RESPONSE_BLOCKS,
    )

    dialect = dialect_of(type(backend))
    expected = policy(family, "egress", dialect)
    if family == "own-dialect unknown block":
        marker, messages = OWN_UNKNOWN_BLOCKS[dialect]
        rendered = _wire_text(_egress_request(backend, messages))
        if expected == DROPPED:
            assert marker not in rendered, f"{dialect} now round-trips unknown blocks"
        else:
            assert marker in rendered
        return
    if family == "foreign-dialect block":
        # Zero dropped information: every dialect's foreign markers ride
        # the wire through the catch-all; the provider decides.
        for other_dialect, (marker, messages) in OWN_UNKNOWN_BLOCKS.items():
            if other_dialect == dialect:
                continue
            rendered = _wire_text(_egress_request(backend, messages))
            assert marker in rendered, f"{dialect} egress dropped {other_dialect} content"
        return
    messages = EGRESS_RESPONSE_BLOCKS[family]
    rendered = _wire_text(_egress_request(backend, messages))
    if family == "plain text":
        assert "hello world" in rendered
    elif family == "tool call identity":
        assert "call1" in rendered and "get_weather" in rendered
    elif family == "text citations":
        if expected == PRESERVED:
            assert "citations" in rendered
        else:
            assert "citations" not in rendered
    elif family == "refusal":
        if expected in (TRANSLATED, PRESERVED):
            assert "cannot help with that" in rendered
        else:
            assert "cannot help with that" not in rendered
    elif family.startswith("image") or family.startswith("document"):
        # TRANSLATED: the payload rides in the dialect's own wire shape --
        # the content (marker bytes / URL) survives, the encoding changes.
        marker = {
            "image (base64)": IMAGE_PNG_B64,
            "image (url)": IMAGE_URL,
            "document (base64)": PDF_B64,
            "document (url)": PDF_URL,
        }[family]
        assert marker in rendered, f"{dialect} egress lost {family} content"
        if family.startswith("document") and expected in (PRESERVED, TRANSLATED):
            assert DOC_TITLE in rendered, f"{dialect} egress lost the document title"
    else:
        raise AssertionError(f"unhandled family {family}")


def test_signed_thinking_follows_the_dialect_policy(backend):
    from tests.llm.corpus import assistant_responses_reasoning, assistant_thinking

    dialect = dialect_of(type(backend))
    rendered = _wire_text(_egress_request(backend, [assistant_thinking()]))
    carries_signature = "sig123" in rendered
    if dialect == "A":
        assert carries_signature
    elif dialect == "R":
        # An Anthropic signature cannot be replayed as Responses encrypted
        # reasoning; the block is dropped with a warning.
        assert not carries_signature
    else:
        # C replays signed thinking through thinking_blocks; B through
        # reasoningContent.signature.
        assert carries_signature

    rendered = _wire_text(_egress_request(backend, [assistant_responses_reasoning()]))
    carries_encrypted = "enc42" in rendered
    if dialect == "R":
        assert carries_encrypted
    else:
        assert not carries_encrypted


def test_unsigned_thinking_follows_the_dialect_policy(backend):
    from tests.llm.corpus import assistant_unsigned_thinking

    dialect = dialect_of(type(backend))
    expected = policy("unsigned thinking", "egress", dialect)
    rendered = _wire_text(_egress_request(backend, [assistant_unsigned_thinking()]))
    carries = "freeform trace" in rendered
    assert carries == (expected in (PRESERVED, TRANSLATED))


@pytest.mark.parametrize("source_dialect", ["A", "R", "C"])
@pytest.mark.parametrize("carrier", ["base64", "url"])
@pytest.mark.parametrize("modality", ["image", "document"])
def test_a_tool_results_image_or_document_is_sent_once_in_the_wires_own_shape(
    backend, source_dialect, modality, carrier
):
    """Whichever harness wrote the part, a wire gets its own shape of it beside
    the text, once, or the request fails and says why."""
    from tests.llm import corpus

    suffix = "_URL_WIRE" if carrier == "url" else "_WIRE"
    shapes = getattr(corpus, f"NATIVE_{modality.upper()}{suffix}")
    text_type = "input_text" if source_dialect == "R" else "text"
    raw_content = [{"type": text_type, "text": "sunny, 18C"}, shapes[source_dialect]]
    messages = [corpus.assistant_tool_call(), corpus.tool_result_message(raw_content=raw_content)]

    dialect = dialect_of(type(backend))
    if policy(f"tool result image or document ({carrier})", "egress", dialect) == REJECTED:
        with pytest.raises(UnsupportedContentError, match=f"'call1'.*'{modality}'.*patch_history"):
            _egress_request(backend, messages)
        return
    request = _egress_request(backend, messages)
    if dialect == "A":
        (result,) = request["messages"][-1]["content"]
        content, text = result["content"], {"type": "text", "text": "sunny, 18C"}
    elif dialect == "R":
        content, text = request["input"][-1]["output"], {"type": "input_text", "text": "sunny, 18C"}
    else:
        result = next(b for b in request["messages"][-1]["content"] if "toolResult" in b)
        content, text = result["toolResult"]["content"], {"text": "sunny, 18C"}
    assert content == [text, shapes[dialect]]
    assert _wire_text(request).count("sunny, 18C") == 1


def _litellm_chat_backend():
    fields = dict(provider="litellm", base_url="http://x/v1", api_key="k", model="m")
    return agllm.for_config(agconfig(llmconfig(**fields)))


@pytest.mark.parametrize("source_dialect", ["A", "R", "C"])
@pytest.mark.parametrize("suffix", ["_WIRE", "_URL_WIRE"])
def test_litellm_takes_a_tool_results_image_over_chat_completions(source_dialect, suffix):
    """LiteLLM is the exception to the Chat Completions row of the policy: it
    converts the image for the model behind it."""
    from tests.llm import corpus

    shapes = getattr(corpus, f"NATIVE_IMAGE{suffix}")
    text_type = "input_text" if source_dialect == "R" else "text"
    raw_content = [{"type": text_type, "text": "sunny, 18C"}, shapes[source_dialect]]
    messages = [corpus.assistant_tool_call(), corpus.tool_result_message(raw_content=raw_content)]
    (tool_message,) = [
        m
        for m in _egress_request(_litellm_chat_backend(), messages)["messages"]
        if m["role"] == "tool"
    ]
    assert tool_message == {
        "role": "tool",
        "tool_call_id": "call1",
        "content": [{"type": "text", "text": "sunny, 18C"}, shapes["C"]],
    }


def test_litellm_still_refuses_what_was_not_an_image_and_sends_text_as_a_string():
    from tests.llm import corpus

    def sent(*parts):
        result = corpus.tool_result_message(raw_content=list(parts))
        request = _egress_request(_litellm_chat_backend(), [corpus.assistant_tool_call(), result])
        return request["messages"][-1]["content"]

    for part in (corpus.NATIVE_DOCUMENT_WIRE["A"], {"type": "hologram"}):
        with pytest.raises(UnsupportedContentError, match="'call1'"):
            sent(part)
    assert sent({"type": "text", "text": "a", "extra": 1}, {"type": "text", "text": "b"}) == "ab"


@pytest.mark.parametrize(
    "part", [{"type": "hologram", "depth_mm": 42}, {"fileData": {"fileUri": "x"}}, "a bare string"]
)
def test_a_tool_result_part_of_unknown_type_is_never_silently_dropped(backend, part):
    from tests.llm.corpus import assistant_tool_call, tool_result_message

    messages = [assistant_tool_call(), tool_result_message(raw_content=[part])]
    dialect = dialect_of(type(backend))
    if policy("tool result part (unknown type)", "egress", dialect) == REJECTED:
        with pytest.raises(UnsupportedContentError):
            _egress_request(backend, messages)
        return
    request = _egress_request(backend, messages)
    sent = (
        request["messages"][-1]["content"][0]["content"]
        if dialect == "A"
        else request["input"][-1]["output"]
    )
    assert sent == [part]


def test_text_parts_with_extra_fields_are_sent_as_their_text(backend):
    from tests.llm.corpus import assistant_tool_call, tool_result_message

    raw_content = [
        {"type": "text", "text": "sunny", "xyz_extra": 1},
        {"type": "text", "text": "18C"},
    ]
    messages = [assistant_tool_call(), tool_result_message(raw_content=raw_content)]
    rendered = _wire_text(_egress_request(backend, messages))
    assert rendered.count("sunny") == rendered.count("18C") == 1
    assert "xyz_extra" not in rendered and "raw_content" not in rendered


def test_the_tool_result_error_flag_follows_the_preservation_policy(backend):
    from tests.llm.corpus import assistant_tool_call, tool_result_message

    dialect = dialect_of(type(backend))
    expected = policy("tool result error flag", "egress", dialect)
    messages = [assistant_tool_call(), tool_result_message(is_error=True)]
    rendered = _wire_text(_egress_request(backend, messages))
    if expected == DROPPED:
        # Live-verified (test_the_error_flag_or_an_unmodeled_field_is_never_
        # sent_as_a_bare_key_the_real_wire_rejects): a literal "is_error" key
        # on R's function_call_output is a real 400, not a carried field --
        # it must not reach the wire at all, only stay recorded.
        assert "is_error" not in rendered, f"{dialect} sends is_error as a bare key"
    else:
        # The error flag rides on every other wire: as is_error (A), as
        # status (B), as a message/item field (C). Zero dropped information.
        assert "is_error" in rendered or "error" in rendered


def test_a_tool_call_field_no_dialect_models_follows_the_preservation_policy(backend):
    """A field the no-drop carry puts on a tool_use block that collides with
    none of its own slots: a real field name on one dialect's own tool_use/
    function_call item (e.g. Responses' own "status") would pass through by
    coincidence, telling us nothing about whether an unmodeled field is
    actually carried -- this uses a name no dialect could already have."""
    from tests.llm.corpus import assistant_tool_call

    dialect = dialect_of(type(backend))
    expected = policy("tool call block (field no dialect models)", "egress", dialect)
    call = assistant_tool_call()
    call["blocks"][0]["xyz_no_dialect_models_this"] = "NO_DIALECT_MODELS_THIS_FIELD"
    rendered = _wire_text(_egress_request(backend, [call]))
    if expected == DROPPED:
        assert "NO_DIALECT_MODELS_THIS_FIELD" not in rendered, (
            f"{dialect} carries an unmodeled tool_use field onto the wire"
        )
    else:
        assert "NO_DIALECT_MODELS_THIS_FIELD" in rendered


def test_system_messages_follow_the_preservation_policy(backend):
    from tests.llm.corpus import mid_conversation_system, system_message

    dialect = dialect_of(type(backend))
    messages = [
        system_message("be helpful"),
        {"role": "user", "blocks": [{"type": "text", "index": 0, "text": "hi"}]},
        mid_conversation_system("switch to plan mode"),
        {"role": "user", "blocks": [{"type": "text", "index": 0, "text": "again"}]},
    ]
    rendered = _wire_text(_egress_request(backend, messages))
    assert "be helpful" in rendered
    assert "switch to plan mode" in rendered
    if dialect == "R":
        # Responses keeps system/developer in place at any position.
        assert rendered.count('"developer"') + rendered.count('"system"') >= 2


@pytest.mark.parametrize("source_dialect", ["A", "R", "C", "B"])
@pytest.mark.parametrize(
    "carrier", ["image_base64", "image_url", "document_base64", "document_url"]
)
def test_every_native_modality_shape_reaches_every_backend_wire(backend, source_dialect, carrier):
    """A harness emission in any dialect's native image/document shape rides
    into a first-class portable block and out to every backend's own wire
    shape. The full source-dialect x backend-dialect x carrier matrix."""
    from tests.llm.corpus import (
        IMAGE_PNG_B64,
        IMAGE_URL,
        PDF_B64,
        PDF_URL,
        NATIVE_DOCUMENT_URL_WIRE,
        NATIVE_DOCUMENT_WIRE,
        NATIVE_IMAGE_URL_WIRE,
        NATIVE_IMAGE_WIRE,
    )

    wire_shapes = {
        "image_base64": NATIVE_IMAGE_WIRE,
        "image_url": NATIVE_IMAGE_URL_WIRE,
        "document_base64": NATIVE_DOCUMENT_WIRE,
        "document_url": NATIVE_DOCUMENT_URL_WIRE,
    }
    markers = {
        "image_base64": IMAGE_PNG_B64,
        "image_url": IMAGE_URL,
        "document_base64": PDF_B64,
        "document_url": PDF_URL,
    }
    native = wire_shapes[carrier][source_dialect]
    # The block type each dialect's prefixed ingress keys on: A/R/C carry a
    # top-level "type"; B's converse blocks are typed envelopes whose key is
    # the modality name itself.
    if source_dialect == "B":
        (envelope_key, envelope_value), _ = (next(iter(native.items())), None)
        block_type = f"bedrock_converse_{envelope_key}"
        data = envelope_value
    else:
        block_type = f"{ {'A': 'anthropic_', 'R': 'openai_responses_', 'C': 'openai_chatcompletions_'}[source_dialect] }{native['type']}"
        data = native
    messages = [{"role": "user", "blocks": [{"type": block_type, "index": 0, "data": data}]}]
    rendered = _wire_text(_egress_request(backend, messages))
    marker = markers[carrier]
    assert marker in rendered, (
        f"{dialect_of(type(backend))} backend lost {carrier} from {source_dialect} emission"
    )


@pytest.mark.parametrize(
    "modality_block",
    [
        # Modalities no dialect models today: audio, video, and an invented one.
        {"type": "audio", "index": 0, "media_type": "audio/wav", "data": "UklGRg=="},
        {
            "type": "video",
            "index": 0,
            "media_type": "video/mp4",
            "url": "https://example.com/clip.mp4",
        },
        {"type": "hologram_projection", "index": 0, "depth_mm": 42},
    ],
)
def test_unknown_modality_blocks_ride_every_wire(backend, modality_block):
    """A modality block no dialect knows rides every wire through the
    catch-all, verbatim: the provider decides what it accepts."""
    messages = [{"role": "user", "blocks": [modality_block]}]
    rendered = _wire_text(_egress_request(backend, messages))
    markers = [
        value
        for key, value in modality_block.items()
        if key not in ("type", "index") and isinstance(value, (str, int, float))
    ]
    assert markers, "fixture must carry a searchable marker"
    for marker in markers:
        assert str(marker) in rendered, (
            f"{dialect_of(type(backend))} dropped {marker!r} of unknown modality "
            f"{modality_block['type']!r}"
        )
    assert modality_block["type"] in rendered, (
        f"{dialect_of(type(backend))} lost the type of unknown modality {modality_block['type']!r}"
    )


# ---------------------------------------------------------------------------
# Prompt-cache markers and session affinity, driven by the preservation policy
# ---------------------------------------------------------------------------

_CACHE_MARKER = {"type": "ephemeral", "ttl": "5m"}


@pytest.mark.parametrize(
    "family,marked_messages,marked_tools",
    [
        (
            "cache marker (text block)",
            [
                {
                    "role": "user",
                    "blocks": [
                        {
                            "type": "text",
                            "index": 0,
                            "text": "mark me",
                            "cache_control": _CACHE_MARKER,
                        }
                    ],
                }
            ],
            None,
        ),
        (
            "cache marker (tool definition)",
            [{"role": "user", "blocks": [{"type": "text", "index": 0, "text": "hi"}]}],
            [
                {
                    "type": "function",
                    "function": {"name": "f", "parameters": {}},
                    "cache_control": _CACHE_MARKER,
                }
            ],
        ),
        (
            "cache marker (tool result)",
            [
                {
                    "role": "assistant",
                    "blocks": [
                        {
                            "type": "tool_use",
                            "index": 0,
                            "id": "t1",
                            "name": "f",
                            "arguments": "{}",
                        }
                    ],
                },
                {
                    "role": "tool",
                    "blocks": [
                        {
                            "type": "tool_result",
                            "index": 0,
                            "tool_call_id": "t1",
                            "text": "result",
                            "cache_control": _CACHE_MARKER,
                        }
                    ],
                },
            ],
            None,
        ),
    ],
)
def test_cache_markers_follow_the_preservation_policy(
    backend, family, marked_messages, marked_tools
):
    """A harness-placed cache_control marker lowers to each wire's native
    form: cache_control on the Anthropic family, a positional cachePoint on
    Converse, nothing on the OpenAI family's implicit caching."""
    from tests.preservation_policy import DROPPED, PRESERVED, TRANSLATED, policy

    dialect = dialect_of(type(backend))
    expected = policy(family, "egress", dialect)
    # Harness markers win: agency's own auto placement must stay silent so
    # the harness's markers are the only ones on the wire.
    backend.agconfig.llm.cache_policy = "none"
    request = {"messages": marked_messages}
    if marked_tools is not None:
        from agency.llm.message_store import with_tool_schema

        request = {"messages": with_tool_schema(marked_messages, marked_tools)}
    rendered = _wire_text(_egress_request(backend, request["messages"]))
    if expected == DROPPED:
        assert "cache_control" not in rendered and "cachePoint" not in rendered, (
            f"{dialect} has no inline-marker slot; the marker must stay recorded only"
        )
    elif expected == PRESERVED:
        assert '"cache_control"' in rendered, f"{dialect} lost a harness cache marker"
    elif expected == TRANSLATED:
        assert "cachePoint" in rendered, f"{dialect} lost the marker's cachePoint form"


def test_session_affinity_key_body_field_rides_every_wire(backend):
    """A harness-emitted prompt_cache_key is translated, never replayed raw
    (strict providers 400 on unknown body fields): it rides under its own
    name on OpenAI-family wires and the Anthropic native path's extra_body,
    is lowered to metadata.user_id on the Anthropic Messages wire, and is
    recorded only on Converse (whose client takes no extra fields)."""
    from agency.llm.message_store import with_tool_schema

    dialect = dialect_of(type(backend))
    backend.agconfig.llm.cache_policy = "none"
    backend.agconfig.llm.session_affinity = None
    messages = with_tool_schema(
        [{"role": "user", "blocks": [{"type": "text", "index": 0, "text": "hi"}]}],
        extra={"prompt_cache_key": "harness-session-1"},
    )
    rendered = _wire_text(_egress_request(backend, messages))
    if dialect == "B":
        # Converse has no slot: translated to nothing on the wire, original
        # recorded in the envelope.
        assert "harness-session-1" not in rendered
    else:
        assert "harness-session-1" in rendered


def test_agency_auto_placement_is_silent_when_the_harness_marked_everything(backend):
    """Auto placement fills only unmarked slots: with harness markers on
    system, tools and tail, the wire carries exactly those three -- the
    harness's markers, never agency's additions on top."""
    from agency.llm.message_store import with_tool_schema

    dialect = dialect_of(type(backend))
    messages = with_tool_schema(
        [
            {
                "role": "system",
                "blocks": [
                    {
                        "type": "text",
                        "index": 0,
                        "text": "s",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "user",
                "blocks": [
                    {
                        "type": "text",
                        "index": 0,
                        "text": "hi",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
        ],
        [
            {
                "type": "function",
                "function": {"name": "f", "parameters": {}},
                "cache_control": {"type": "ephemeral"},
            }
        ],
    )
    wire = backend._format_context_agency_to_backend({"messages": messages})
    rendered = _wire_text(wire)
    marker_count = rendered.count('"ephemeral"') + rendered.count("cachePoint")
    if dialect in ("R", "C"):
        # The OpenAI family has no inline-marker slot: the harness's markers
        # stay recorded in the store, and auto placement adds nothing.
        assert marker_count == 0
    elif dialect == "B":
        # Converse lowers each marker to a cachePoint; three markers, three
        # cachePoints, no fourth from auto placement.
        assert marker_count == 3
    else:
        assert rendered.count('"ephemeral"') == 3

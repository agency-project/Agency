"""Session affinity and cache-marker placement (llm/prompt_cache.py).

The harness-first rule under test: a harness's own identity and markers
ride untouched and win; agency's own additions appear only when the harness
emitted none. Markers lower to each backend wire's native form -- cache_control
on the Anthropic Messages family, positional cachePoint on Bedrock Converse,
nothing on the OpenAI family's implicit caching.
"""

from __future__ import annotations

import json

import pytest

from agency.agcontext import agcontext
from agency.configs.agconfig import agconfig, llmconfig
from agency.engine.host_servers.llm_handler_server import LlmHandlerServer
from agency.harness.adapters.base import HarnessAdapter
from agency.llm import prompt_cache
from agency.llm.agllm import agllm
from agency.llm.anthropic import _agency_messages_to_anthropic
from agency.llm.bedrock import _agency_messages_to_converse
from agency.llm.message_store import with_tool_schema
from agency.llm.openai_responses import _agency_messages_to_responses_input
from agency.llm.usage_tracker import LlmUsageTracker
from tests.product_space import harnesses_speaking, wire_dialect


def _anthropic_backend(**fields):
    import agency.llm.agllm as agllm_mod

    return agllm_mod.for_config(
        agconfig(llmconfig(provider="anthropic", model="claude-x", **fields))
    )


def _openai_backend(**fields):
    import agency.llm.agllm as agllm_mod

    return agllm_mod.for_config(
        agconfig(llmconfig(provider="openai", base_url="http://x/v1", model="gpt-6", **fields))
    )


def _converse_backend(**fields):
    # Built directly, not via for_config: gpt-5+ routes to the gateway's
    # Responses API now, but the Converse wire's marker lowering is still
    # pinned here for the day a model routes to it again.
    from agency.llm.bedrock import _BedrockConverseBackend

    return _BedrockConverseBackend(
        agconfig(
            llmconfig(
                provider="bedrock",
                model="us.openai.gpt-5.6-terra",
                api_key="k",
                region="us-east-1",
                **fields,
            )
        )
    )


def _responses_backend(**fields):
    import agency.llm.agllm as agllm_mod

    return agllm_mod.for_config(
        agconfig(
            llmconfig(
                provider="openai_responses",
                base_url="http://x/v1",
                model="gpt-6",
                **fields,
            )
        )
    )


def _text_msg(role: str, text: str, **block_fields) -> dict:
    return {"role": role, "blocks": [{"type": "text", "index": 0, "text": text, **block_fields}]}


class _RecordingBackend:
    model = "test-model"

    def __init__(self):
        self.requests = []

    def dispatch(self, request):
        self.requests.append(request)
        return {
            "message": {"role": "assistant", "blocks": [{"type": "text", "text": "ok"}]},
            "usage": {},
            "stop_reason": "stop",
        }


class _NullLogger:
    def record_event(self, **kwargs):
        pass

    def record_llm_exchange(self, *args, **kwargs):
        pass


def _server(context=None, llm_fields=None):
    server = LlmHandlerServer(
        agconfig(llmconfig(model="test-model", base_url="http://x/v1", **(llm_fields or {}))),
        _NullLogger(),
        LlmUsageTracker(),
        context=context,
    )
    backend = _RecordingBackend()
    server._backend = backend
    return server, backend


# -- policy resolution ------------------------------------------------------


def test_policy_none_and_auto_and_dict():
    assert prompt_cache.resolve_policy(None) == {"tools": True, "system": True, "messages_tail": 1}
    assert prompt_cache.resolve_policy("auto") == {
        "tools": True,
        "system": True,
        "messages_tail": 1,
    }
    assert prompt_cache.resolve_policy("none") == {}
    assert prompt_cache.resolve_policy({"tools": True}) == {
        "tools": True,
        "system": False,
        "messages_tail": 0,
    }
    assert prompt_cache.resolve_policy({"messages_tail": 2, "ttl": "1h"}) == {
        "tools": False,
        "system": False,
        "messages_tail": 2,
        "ttl": "1h",
    }
    # opencode's rule: a bare ttl dict is the auto shape with that lifetime.
    assert prompt_cache.resolve_policy({"ttl": "1h"}) == {
        "tools": True,
        "system": True,
        "messages_tail": 1,
        "ttl": "1h",
    }


def test_policy_unknown_string_is_none_with_warning(capsys):
    assert prompt_cache.resolve_policy("sometimes") == {}
    assert "cache_policy" in capsys.readouterr().out


# -- anthropic-family markers ------------------------------------------------


def test_anthropic_auto_places_tools_system_and_tail():
    backend = _anthropic_backend()
    kwargs = backend._format_context_agency_to_backend(
        {
            "messages": with_tool_schema(
                [_text_msg("system", "Be terse."), _text_msg("user", "hi")],
                [{"type": "function", "function": {"name": "f", "parameters": {}}}],
            )
        }
    )
    assert kwargs["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert kwargs["system"][-1]["cache_control"] == {"type": "ephemeral"}
    assert kwargs["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}


def test_anthropic_policy_none_places_nothing():
    backend = _anthropic_backend(cache_policy="none")
    kwargs = backend._format_context_agency_to_backend(
        {
            "messages": with_tool_schema(
                [_text_msg("system", "Be terse."), _text_msg("user", "hi")],
                [{"type": "function", "function": {"name": "f", "parameters": {}}}],
            )
        }
    )
    assert "cache_control" not in kwargs["tools"][-1]
    assert "cache_control" not in kwargs["system"][-1]
    assert "cache_control" not in kwargs["messages"][-1]["content"][-1]


def test_anthropic_policy_ttl_rides_the_marker():
    backend = _anthropic_backend(cache_policy={"ttl": "1h"})
    kwargs = backend._format_context_agency_to_backend(
        {"messages": with_tool_schema([_text_msg("user", "hi")])}
    )
    assert kwargs["messages"][-1]["content"][-1]["cache_control"] == {
        "type": "ephemeral",
        "ttl": "1h",
    }


def test_anthropic_harness_markers_win_and_are_not_duplicated():
    """A harness's own markers ride and consume the budget; auto adds none."""
    backend = _anthropic_backend()
    kwargs = backend._format_context_agency_to_backend(
        {
            "messages": with_tool_schema(
                [
                    _text_msg("system", "Be terse.", cache_control={"type": "ephemeral"}),
                    _text_msg("user", "hi", cache_control={"type": "ephemeral", "ttl": "5m"}),
                ],
                [
                    {
                        "type": "function",
                        "function": {"name": "f", "parameters": {}},
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            )
        }
    )
    assert kwargs["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert kwargs["system"][-1]["cache_control"] == {"type": "ephemeral"}
    assert kwargs["messages"][-1]["content"][-1]["cache_control"] == {
        "type": "ephemeral",
        "ttl": "5m",
    }
    # Exactly the harness's three markers; auto added none on top.
    rendered = json.dumps(kwargs)
    assert rendered.count("ephemeral") == 3


def test_anthropic_breakpoint_cap_never_exceeded():
    backend = _anthropic_backend()
    messages = [
        _text_msg("system", "s", cache_control={"type": "ephemeral"}),
        _text_msg("user", "u1", cache_control={"type": "ephemeral"}),
        _text_msg("user", "u2", cache_control={"type": "ephemeral"}),
        _text_msg("user", "u3", cache_control={"type": "ephemeral"}),
    ]
    kwargs = backend._format_context_agency_to_backend({"messages": with_tool_schema(messages)})
    count = sum(
        1
        for m in kwargs["messages"]
        for b in (m["content"] if isinstance(m["content"], list) else [])
        if b.get("cache_control")
    )
    count += sum(1 for b in kwargs["system"] if b.get("cache_control"))
    assert count <= prompt_cache.ANTHROPIC_BREAKPOINT_CAP


def test_anthropic_marker_lands_on_last_tool_result_block():
    backend = _anthropic_backend()
    kwargs = backend._format_context_agency_to_backend(
        {
            "messages": [
                {
                    "role": "assistant",
                    "blocks": [
                        {"type": "tool_use", "index": 0, "id": "t1", "name": "f", "arguments": "{}"}
                    ],
                },
                {
                    "role": "tool",
                    "blocks": [
                        {"type": "tool_result", "index": 0, "tool_call_id": "t1", "text": "r1"},
                        {"type": "tool_result", "index": 1, "tool_call_id": "t2", "text": "r2"},
                    ],
                },
            ]
        }
    )
    content = kwargs["messages"][-1]["content"]
    assert content[-1]["cache_control"] == {"type": "ephemeral"}


# -- converse markers --------------------------------------------------------


def test_converse_auto_places_cache_points():
    backend = _converse_backend()
    kwargs = backend._format_context_agency_to_backend(
        {
            "messages": with_tool_schema(
                [_text_msg("system", "Be terse."), _text_msg("user", "hi")],
                [{"type": "function", "function": {"name": "f", "parameters": {}}}],
            )
        }
    )
    assert kwargs["system"][-1] == {"cachePoint": {"type": "default"}}
    assert kwargs["toolConfig"]["tools"][-1]["toolSpec"]["cachePoint"] == {"type": "default"}
    assert kwargs["messages"][-1]["content"][-1] == {"cachePoint": {"type": "default"}}


def test_converse_harness_markers_lower_with_ttl():
    backend = _converse_backend()
    kwargs = backend._format_context_agency_to_backend(
        {
            "messages": with_tool_schema(
                [_text_msg("user", "hi", cache_control={"type": "ephemeral", "ttl": "1h"})],
                [
                    {
                        "type": "function",
                        "function": {"name": "f", "parameters": {}},
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            )
        }
    )
    assert kwargs["messages"][-1]["content"][-1] == {"cachePoint": {"type": "default", "ttl": "1h"}}
    assert kwargs["toolConfig"]["tools"][-1]["toolSpec"]["cachePoint"] == {"type": "default"}


def test_converse_tool_result_marker_is_positional():
    backend = _converse_backend()
    kwargs = backend._format_context_agency_to_backend(
        {
            "messages": [
                {
                    "role": "assistant",
                    "blocks": [
                        {"type": "tool_use", "index": 0, "id": "t1", "name": "f", "arguments": "{}"}
                    ],
                },
                {
                    "role": "tool",
                    "blocks": [
                        {
                            "type": "tool_result",
                            "index": 0,
                            "tool_call_id": "t1",
                            "text": "ok",
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                },
            ]
        }
    )
    content = kwargs["messages"][-1]["content"]
    assert content[0]["toolResult"]["toolUseId"] == "t1"
    assert content[1] == {"cachePoint": {"type": "default"}}
    assert "cache_control" not in content[0]["toolResult"]


# -- openai-family: no inline markers, key rides the body ---------------------


def test_openai_places_no_inline_markers():
    backend = _openai_backend()
    kwargs = backend._format_context_agency_to_backend(
        {
            "messages": with_tool_schema(
                [
                    _text_msg("system", "Be terse."),
                    _text_msg("user", "hi", cache_control={"type": "ephemeral"}),
                ],
                [
                    {
                        "type": "function",
                        "function": {"name": "f", "parameters": {}},
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            )
        }
    )
    assert json.dumps(kwargs["messages"]).count("cache_control") == 0
    assert all("cache_control" not in t for t in kwargs.get("tools") or [])


def test_openai_harness_key_rides_untouched():
    backend = _openai_backend()
    kwargs = backend._format_context_agency_to_backend(
        {
            "messages": with_tool_schema(
                [_text_msg("user", "hi")], extra={"prompt_cache_key": "native-session-1"}
            )
        }
    )
    assert kwargs["extra_body"]["prompt_cache_key"] == "native-session-1"


def test_openai_fallback_key_from_config():
    backend = _openai_backend(session_affinity="operator-key")
    kwargs = backend._format_context_agency_to_backend(
        {"messages": with_tool_schema([_text_msg("user", "hi")])}
    )
    assert kwargs["extra_body"]["prompt_cache_key"] == "operator-key"


def test_openai_fallback_key_clamped_to_64_chars():
    backend = _openai_backend(session_affinity="k" * 100)
    kwargs = backend._format_context_agency_to_backend(
        {"messages": with_tool_schema([_text_msg("user", "hi")])}
    )
    assert len(kwargs["extra_body"]["prompt_cache_key"]) == 64


def test_openai_config_key_loses_to_harness_key():
    backend = _openai_backend(session_affinity="operator-key")
    kwargs = backend._format_context_agency_to_backend(
        {
            "messages": with_tool_schema(
                [_text_msg("user", "hi")], extra={"prompt_cache_key": "native-session-1"}
            )
        }
    )
    assert kwargs["extra_body"]["prompt_cache_key"] == "native-session-1"


def test_responses_harness_and_fallback_keys():
    backend = _responses_backend(session_affinity="operator-key")
    kwargs = backend._format_context_agency_to_backend(
        {"messages": with_tool_schema([_text_msg("user", "hi")])}
    )
    assert kwargs["extra_body"]["prompt_cache_key"] == "operator-key"


def test_anthropic_fallback_key_rides_metadata_user_id():
    backend = _anthropic_backend(session_affinity="operator-key")
    kwargs = backend._format_context_agency_to_backend(
        {"messages": with_tool_schema([_text_msg("user", "hi")])}
    )
    assert kwargs["extra_body"]["metadata"]["user_id"] == "operator-key"


def test_anthropic_harness_key_loses_to_none():
    """No harness key and no config key: nothing is attached by the backend."""
    backend = _anthropic_backend()
    kwargs = backend._format_context_agency_to_backend(
        {"messages": with_tool_schema([_text_msg("user", "hi")])}
    )
    assert "metadata" not in (kwargs.get("extra_body") or {})


# -- claude_code identity recognition (live matrix: every claude_code cell
# failed "no session identity reached the dispatched request" because these
# two shapes were not parsed) -----------------------------------------------


def test_claude_code_metadata_user_id_json_blob_is_a_harness_key():
    """Claude Code packs its session id inside metadata.user_id as a JSON
    blob (litellm's prompt_cache_key_from_user_id parses the same shape)."""
    from agency.llm.message_store import split_request_envelope

    messages = with_tool_schema(
        [_text_msg("user", "hi")],
        extra={"metadata": {"user_id": '{"session_id": "claude-session-7"}'}},
    )
    envelope = split_request_envelope(messages)[1]
    assert prompt_cache.harness_cache_key(envelope) == "claude-session-7"
    # The recognition flows through resolution: the harness's key wins over
    # an operator key.
    assert prompt_cache.resolved_affinity_key(envelope, "operator-key") == "claude-session-7"


def test_claude_code_plain_user_id_is_not_a_harness_key():
    """A plain-string user_id names a person, not a conversation; keying a
    provider cache on it would pin every parallel session of that person to
    one slot."""
    from agency.llm.message_store import split_request_envelope

    messages = with_tool_schema(
        [_text_msg("user", "hi")], extra={"metadata": {"user_id": "user_12345"}}
    )
    envelope = split_request_envelope(messages)[1]
    assert prompt_cache.harness_cache_key(envelope) is None


def test_claude_code_session_header_is_a_harness_key():
    """Claude Code's x-claude-code-session-id header carries the identity on
    non-Anthropic backends (where its body metadata rides as unknown extra)."""
    from agency.llm.message_store import split_request_envelope

    messages = with_tool_schema(
        [_text_msg("user", "hi")], headers={"x-claude-code-session-id": "ccs-123"}
    )
    envelope = split_request_envelope(messages)[1]
    assert prompt_cache.header_affinity_key(envelope) == "ccs-123"
    assert prompt_cache.resolved_affinity_key(envelope, None) == "ccs-123"


# -- dialect request fields (live matrix: harness CLI parameters replayed
# raw clashed with each backend's own) ---------------------------------------


def test_dialect_request_fields_stripped_from_every_backend():
    """The parameters every backend re-emits from llmconfig (output cap,
    reasoning config, stream/toolcall spellings) never replay raw: the
    live matrix caught each as a provider 400."""
    claude_extras = {
        "metadata": {"user_id": "{}"},
        "max_tokens": 4096,
        "thinking": {"type": "enabled"},
        "context_management": {},
        "output_config": {"effort": "low"},
    }
    chat_extras = {
        "max_tokens": 4096,
        "max_completion_tokens": 8192,
        "stream_options": {"include_usage": True},
        "parallel_tool_calls": False,
    }
    responses_extras = {
        "max_output_tokens": 8192,
        "reasoning": {"effort": "low"},
        "store": False,
        "include": ["reasoning.encrypted_content"],
        "client_metadata": {},
    }
    for extras in (claude_extras, chat_extras, responses_extras):
        stripped = prompt_cache.strip_dialect_request_fields(extras)
        assert stripped == {}, stripped
    # Unknown fields still ride: the strip is a denial of named dialect
    # fields, not a keep-list.
    unknown = prompt_cache.strip_dialect_request_fields({"vendor_specific": 1})
    assert unknown == {"vendor_specific": 1}


def test_harness_dialect_fields_stay_recorded():
    """The strip consumes-and-replaces; the originals ride the envelope's
    extra slot untouched (recorded by the data collector, replayed never)."""
    from agency.llm.message_store import split_request_envelope

    messages = with_tool_schema(
        [_text_msg("user", "hi")], extra={"max_tokens": 4096, "vendor_specific": 1}
    )
    envelope = split_request_envelope(messages)[1]
    # The envelope still holds the original for the record...
    assert envelope["extra"]["max_tokens"] == 4096
    # ...while the backend's wire kwargs carry only the non-dialect rest.
    backend = _openai_backend()
    kwargs = backend._format_context_agency_to_backend({"messages": messages})
    body = {**kwargs, **(kwargs.get("extra_body") or {})}
    assert "max_tokens" not in body
    assert body["vendor_specific"] == 1


def test_content_type_header_is_transport_not_content():
    """An inbound content-type must not ride to the provider: merged with the
    backend client's own it becomes "application/json, application/json" and
    the provider 400s (live matrix: every codex-backend cell)."""
    from agency.llm.message_store import forwardable_headers

    forwarded = forwardable_headers(
        {
            "Content-Type": "application/json",
            "content-encoding": "gzip",
            "Accept-Encoding": "br, zstd",
            "x-session-affinity": "key-1",
            "anthropic-beta": "b",
        }
    )
    assert "content-type" not in forwarded
    assert "content-encoding" not in forwarded
    # The backend client negotiates its own response encoding.
    assert "accept-encoding" not in forwarded
    assert forwarded["x-session-affinity"] == "key-1"
    assert forwarded["anthropic-beta"] == "b"


def test_gemini_rejects_dialect_query_params_others_ride():
    """Gemini 400s on unknown query params (Claude Code's ?beta= versioning:
    "Cannot bind query parameter", live-verified); every other backend rides
    them untouched (whole-request survival)."""
    from agency.llm.message_store import with_tool_schema

    query = {"beta": "responses=v1", "extra_param": "v2"}

    gemini = agllm.for_config(
        agconfig(
            llmconfig(
                provider="gemini",
                api_key="k",
                model="gemini-3.1-flash-lite",
            )
        )
    )
    kwargs = gemini._format_context_agency_to_backend(
        {"messages": with_tool_schema([_text_msg("user", "hi")], query=query)}
    )
    assert kwargs.get("extra_query") == {"extra_param": "v2"}

    openai_backend = _openai_backend()
    kwargs = openai_backend._format_context_agency_to_backend(
        {"messages": with_tool_schema([_text_msg("user", "hi")], query=query)}
    )
    assert kwargs["extra_query"] == query


def test_signature_only_thinking_block_streams_without_error():
    """A reasoning item can arrive with encrypted content but an empty
    summary: its thinking block carries a signature and no text key. The
    Chat Completions stream formatter must not KeyError on it (live matrix:
    kimi->codex failed eight consecutive retries with exactly that)."""
    from agency.harness.adapters.kimi import KimiAdapter

    adapter = object.__new__(KimiAdapter)
    stream = [
        {
            "type": "done",
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            "stop_reason": "stop",
            "message": {
                "role": "assistant",
                "blocks": [
                    {"type": "thinking", "index": 0, "signature": "openai_responses:ENC"},
                    {"type": "text", "index": 1, "text": "OK"},
                ],
            },
        }
    ]
    frames = list(adapter._format_agency_stream_to_harness(iter(stream), "gpt-6-luna"))
    assert any('"content": "OK"' in frame for frame in frames)


# -- server-side affinity injection ------------------------------------------


def test_server_injects_minted_key_when_harness_emitted_none():
    server, backend = _server(context=agcontext())
    # An envelope the way every real harness ingress builds one; agency's
    # injection never fabricates a request_envelope message a request lacked.
    server.dispatch({"messages": with_tool_schema([_text_msg("user", "hi")], extra={"top_p": 0.9})})
    headers_block = next(
        b
        for m in backend.requests[0]["messages"]
        if m.get("role") == "request_envelope"
        for b in m["blocks"]
        if b.get("type") == "request_headers"
    )
    key = headers_block["value"]["x-session-affinity"]
    assert key.startswith("agency_")


def test_raw_dispatch_without_envelope_gets_nothing_fabricated():
    server, backend = _server(context=agcontext())
    server.dispatch({"messages": [_text_msg("user", "hi")]})
    assert all(m.get("role") != "request_envelope" for m in backend.requests[0]["messages"])


def test_server_injected_key_is_stable_across_calls():
    context = agcontext()
    server, backend = _server(context=context)
    server.dispatch(
        {"messages": with_tool_schema([_text_msg("user", "one")], extra={"top_p": 0.9})}
    )
    server.dispatch(
        {"messages": with_tool_schema([_text_msg("user", "two")], extra={"top_p": 0.9})}
    )

    def key_of(request):
        return next(
            b
            for m in request["messages"]
            if m.get("role") == "request_envelope"
            for b in m["blocks"]
            if b.get("type") == "request_headers"
        )["value"]["x-session-affinity"]

    assert key_of(backend.requests[0]) == key_of(backend.requests[1])


def test_server_does_not_override_a_harness_key():
    server, backend = _server(context=agcontext())
    server.dispatch(
        {
            "messages": with_tool_schema(
                [_text_msg("user", "hi")], extra={"prompt_cache_key": "native-session-1"}
            )
        }
    )
    envelope_message = next(
        m for m in backend.requests[0]["messages"] if m.get("role") == "request_envelope"
    )
    header_blocks = [b for b in envelope_message["blocks"] if b.get("type") == "request_headers"]
    # The harness's body field rides; no injected agency headers appear.
    assert not header_blocks


def test_server_config_key_wins_over_minted():
    context = agcontext()
    server, backend = _server(context=context, llm_fields={"session_affinity": "operator-key"})
    server.dispatch({"messages": with_tool_schema([_text_msg("user", "hi")], extra={"top_p": 0.9})})
    headers_block = next(
        b
        for m in backend.requests[0]["messages"]
        if m.get("role") == "request_envelope"
        for b in m["blocks"]
        if b.get("type") == "request_headers"
    )
    assert headers_block["value"]["x-session-affinity"] == "operator-key"


def test_agcontext_fork_inherits_parent_key():
    parent = agcontext()
    parent.resolved_session_affinity_key()
    child = parent.copy()
    assert child.resolved_session_affinity_key() == parent.session_affinity_key


# -- native harness emission ---------------------------------------------------


def test_native_llm_client_sends_session_identity():
    from agency.native_harness.llm_client import LLMClient

    client = LLMClient("http://x", "key", session_id="native-session-1")
    assert client._client.headers["x-session-affinity"] == "native-session-1"
    assert client._client.headers["X-Session-Id"] == "native-session-1"
    client.close()


def test_native_react_loop_marks_tail_and_last_tool_on_copies():
    from agency.native_harness.react_loop import _with_cache_markers

    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "two"},
    ]
    tools = [{"type": "function", "function": {"name": "f"}}]
    marked_messages, marked_tools = _with_cache_markers(messages, tools)
    # The history itself is untouched: markers are per-request.
    assert messages[2]["content"] == "two"
    assert "cache_control" not in tools[0]
    # The marked copies carry the markers.
    assert marked_messages[2]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert marked_tools[-1]["cache_control"] == {"type": "ephemeral"}
    # Re-marking the same history next turn yields fresh copies with the
    # same single tail marker, never accumulating.
    again_messages, _ = _with_cache_markers(marked_messages, tools)
    assert json.dumps(again_messages).count('"cache_control"') == json.dumps(marked_messages).count(
        '"cache_control"'
    )


# -- a harness's marker inside a tool result's content -----------------------

_MARKER = {"type": "ephemeral"}
# Chat Completions and Anthropic: a tool result's content parts can carry a marker.
_MARKING_HARNESSES = harnesses_speaking("C") + harnesses_speaking("A")


def _tool_result_from_harness(harness: str, parts: "list[dict]") -> "list[dict]":
    """The agency messages of one tool result a harness sent with *parts*."""
    if wire_dialect(harness) == "A":
        block = {"type": "tool_result", "tool_use_id": "t1", "content": parts}
        message = {"role": "user", "content": [block]}
    else:
        message = {"role": "tool", "tool_call_id": "t1", "content": parts}
    adapter = HarnessAdapter.for_config(harness, agconfig())
    request = adapter._format_context_harness_to_agency({"model": "m", "messages": [message]})
    return [m for m in request["messages"] if m["role"] == "tool"]


@pytest.mark.parametrize("harness", _MARKING_HARNESSES)
def test_a_marked_text_tool_result_is_sent_once_as_text(harness):
    """The native harness marks its newest tool result on the text part. The
    marker moves to the tool_result, so each wire gets the text once, the marker
    where it accepts one, and no agency_text field, which it would reject."""
    parts = [{"type": "text", "text": "500 rows", "cache_control": _MARKER}]
    messages = _tool_result_from_harness(harness, parts)
    assert parts[0]["cache_control"] == _MARKER  # the harness's own request is not changed

    _, anthropic = _agency_messages_to_anthropic(messages)
    assert anthropic[0]["content"] == [
        {
            "type": "tool_result",
            "tool_use_id": "t1",
            "content": "500 rows",
            "cache_control": _MARKER,
        }
    ]
    assert _agency_messages_to_responses_input(messages) == [
        {"type": "function_call_output", "call_id": "t1", "output": "500 rows"}
    ]
    _, converse = _agency_messages_to_converse(messages)
    assert converse[0]["content"] == [
        {
            "toolResult": {
                "toolUseId": "t1",
                "content": [{"text": "500 rows"}],
                "status": "success",
            }
        },
        {"cachePoint": {"type": "default"}},
    ]


@pytest.mark.parametrize("harness", _MARKING_HARNESSES)
def test_a_marked_image_in_a_tool_result_keeps_the_image(harness):
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA"}}
    messages = _tool_result_from_harness(harness, [{**image, "cache_control": _MARKER}])

    _, out = _agency_messages_to_anthropic(messages)
    (result,) = out[0]["content"]
    assert image in result["content"]
    assert all("cache_control" not in part for part in result["content"])
    assert result["cache_control"] == _MARKER

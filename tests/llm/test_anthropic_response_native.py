"""Provider control metadata survives the actual SDK, host and Claude adapter."""

import json

import anthropic
from anthropic import _base_client
import pytest

from agency.configs.agconfig import agconfig, llmconfig
from agency.engine.host_servers.llm_handler_server import LlmHandlerServer
from agency.harness.adapters.claude_code import ClaudeCodeAdapter
from agency.llm.usage_tracker import LlmUsageTracker
from tests.engine.host_servers_tests.test_llm_handler_server import _FakeDataLogger, _drain


@pytest.mark.parametrize("streamed", [False, True])
def test_native_response_control_fields_survive_sdk_and_host(streamed):
    details = {"type": "refusal", "category": "cyber", "explanation": "fixture"}
    context = {"applied_edits": [{"type": "clear_thinking_20251015"}]}
    usage = {
        "input_tokens": 2,
        "output_tokens": 0,
        "cache_read_input_tokens": 10,
        "cache_creation_input_tokens": 20,
    }
    message = {
        "id": "msg_provider_fixture",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": usage,
        "container": {"id": "container_fixture"},
        "context_management": None,
        "stop_details": None,
        "future_message_field": {"fixture": True},
    }
    delta = {
        "type": "message_delta",
        "delta": {
            "stop_reason": "refusal",
            "stop_sequence": "fixture-stop",
            "stop_details": details,
            "container": None,
            "future_delta_field": {"fixture": True},
        },
        "usage": usage,
        "context_management": context,
        "future_event_field": ["fixture"],
    }
    start = {"type": "message_start", "message": message, "future_start_field": "fixture"}
    full = {
        **message,
        "stop_reason": "refusal",
        "stop_sequence": "fixture-stop",
        "stop_details": details,
        "context_management": context,
    }
    events = [start, delta, {"type": "message_stop"}]
    transport_http = getattr(_base_client, "httpx", None) or _base_client.httpx2

    def handle(request):
        if streamed:
            text = "".join(
                f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
            )
            return transport_http.Response(
                200, headers={"content-type": "text/event-stream"}, text=text
            )
        return transport_http.Response(200, json=full)

    cfg = agconfig(
        llmconfig(provider="anthropic", model="claude-sonnet-5-5", context_limit=200_000)
    )
    adapter = ClaudeCodeAdapter(cfg)
    request = adapter._format_context_harness_to_agency(
        {
            "model": "claude-sonnet-5-5",
            "max_tokens": 1024,
            "stream": streamed,
            "messages": [{"role": "user", "content": "fixture"}],
        }
    )
    with anthropic.Anthropic(
        api_key="fixture",
        base_url="http://fixture",
        http_client=transport_http.Client(transport=transport_http.MockTransport(handle)),
    ) as client:
        server = LlmHandlerServer(cfg, _FakeDataLogger(), usage_tracker=LlmUsageTracker())
        server._backend.make_client = lambda timeout: client
        if streamed:
            stream = server.start_stream(request)
            items = _drain(stream)
            assert items[-1]["type"] == "done", items
            encoded = "".join(
                adapter._format_agency_stream_to_harness(iter(items), "logical-model")
            )
            decoded = [
                json.loads(line[6:]) for line in encoded.splitlines() if line.startswith("data: ")
            ]
            actual_start = next(event for event in decoded if event["type"] == "message_start")
            actual_delta = next(event for event in decoded if event["type"] == "message_delta")
            assert actual_start["future_start_field"] == "fixture"
            assert actual_start["message"]["future_message_field"] == {"fixture": True}
            assert actual_start["message"]["id"] == message["id"]
            assert actual_start["message"]["model"] == message["model"]
            assert actual_start["message"]["container"] == message["container"]
            for key, value in delta.items():
                if key == "delta":
                    for field, contents in value.items():
                        assert actual_delta["delta"][field] == contents
                else:
                    assert actual_delta[key] == value
            stream._thread.join(timeout=2)
        else:
            response = adapter._format_context_agency_to_harness(
                server.dispatch(request), "logical-model"
            )
            for key in (
                "id",
                "model",
                "stop_reason",
                "stop_sequence",
                "stop_details",
                "context_management",
                "container",
                "future_message_field",
            ):
                assert response[key] == full[key]


def _sdk_obj(value):
    import copy
    from types import SimpleNamespace

    """Wrap dicts as duck-typed SDK objects with model_dump(), matching anthropic SDK."""
    if isinstance(value, dict):
        ns = SimpleNamespace(
            **{
                k: (copy.deepcopy(v) if k in ("input", "cache_control") else _sdk_obj(v))
                for k, v in value.items()
            }
        )
        ns.model_dump = lambda **_kw: copy.deepcopy(value)
        return ns
    if isinstance(value, list):
        return [_sdk_obj(v) for v in value]
    return value


def _visible_blocks(message: dict) -> list[dict]:
    return [
        {k: v for k, v in b.items() if k not in ("index", "ts_start", "ts_end")}
        for b in message.get("blocks", [])
        if b.get("type") != "metadata"
    ]


def test_anthropic_sdk_and_raw_result_stream_and_edited_request_parity(monkeypatch):
    """Compare AnthropicLLM (SDK) and _NativeAnthropicPassthroughBackend (raw) on identical fixtures."""
    from agency.configs.agconfig import agconfig, agentconfig, llmconfig
    from agency.llm.agllm import agllm
    from agency.llm.anthropic_translator import (
        native_result_to_agency,
        native_stream_to_agency,
        request_to_agency,
    )
    from agency.llm.message_store import MessageBlock, MessageStore
    from agency.llm.harness_default import _NativeAnthropicPassthroughBackend

    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    sdk_backend = agllm.for_config(
        agconfig(llmconfig(provider="anthropic", model="claude-opus-5-5", api_key="sk-test"))
    )
    raw_backend = _NativeAnthropicPassthroughBackend(
        agconfig(llmconfig(provider="harness_default"), agentconfig(harness="claude_code"))
    )

    # 1. Non-streaming JSON: extra provider field, citations, signed thinking, tool_use, unknown block.
    raw_response = {
        "id": "msg_cmp_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [
            {
                "type": "text",
                "text": "answer",
                "citations": [{"type": "char_location", "cited_text": "ref"}],
                "x_provider_tag": "keep-me",
            },
            {"type": "thinking", "thinking": "step 1", "signature": "sig_abc"},
            {
                "type": "tool_use",
                "id": "toolu_cmp_1",
                "name": "Bash",
                "input": {"command": "echo ok"},
                "cache_control": {"type": "ephemeral"},
            },
            {"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {"q": "a"}},
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 12, "output_tokens": 5},
    }
    sdk_res = sdk_backend._format_context_backend_to_agency(_sdk_obj(raw_response))
    raw_res = native_result_to_agency(raw_response)

    assert _visible_blocks(raw_res["message"]) == _visible_blocks(sdk_res["message"])
    assert raw_res["usage"]["prompt_tokens"] == sdk_res["usage"]["prompt_tokens"] == 12
    assert raw_res["usage"]["completion_tokens"] == sdk_res["usage"]["completion_tokens"] == 5
    assert raw_res["stop_reason"] == sdk_res["stop_reason"] == "tool_use"

    # 2. Streaming SSE: extra provider field + input_tokens=12 followed by 0 update + signed thinking + tool.
    raw_events = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_cmp_stream",
                    "model": "claude-opus-5-5",
                    "usage": {"input_tokens": 12, "output_tokens": 1},
                },
            },
        ),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": "", "x_provider_tag": "stream-tag"},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "hi"},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "thinking", "thinking": "", "signature": ""},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "thinking_delta", "thinking": "hmm"},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "signature_delta", "signature": "sig_stream"},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 1}),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 2,
                "content_block": {
                    "type": "tool_use",
                    "id": "toolu_s1",
                    "name": "Read",
                    "input": {},
                },
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 2,
                "delta": {"type": "input_json_delta", "partial_json": '{"path":"a.py"}'},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 2}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use"},
                "usage": {"input_tokens": 0, "output_tokens": 5},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    sdk_deltas = list(sdk_backend._format_stream_to_agency([_sdk_obj(ev) for _, ev in raw_events]))
    raw_deltas = list(native_stream_to_agency(raw_events, metadata_block_index=999))

    sdk_usage = next(d for d in sdk_deltas if d.get("type") == "usage")
    raw_usage = next(d for d in raw_deltas if d.get("type") == "usage")
    assert raw_usage["usage"]["prompt_tokens"] == sdk_usage["usage"]["prompt_tokens"] == 12
    assert raw_usage["usage"]["completion_tokens"] == sdk_usage["usage"]["completion_tokens"] == 5
    assert raw_usage["stop_reason"] == sdk_usage["stop_reason"] == "tool_use"

    # Both paths emit equivalent text, thinking, signature, and tool_use deltas.
    def _non_meta_deltas(deltas):
        return [
            d
            for d in deltas
            if d.get("type") == "block_delta" and d.get("block_type") != "metadata"
        ]

    assert any(d.get("x_provider_tag") == "stream-tag" for d in _non_meta_deltas(raw_deltas))
    assert any(d.get("x_provider_tag") == "stream-tag" for d in _non_meta_deltas(sdk_deltas))
    assert any(d.get("signature") == "sig_stream" for d in _non_meta_deltas(raw_deltas))
    assert any(d.get("signature") == "sig_stream" for d in _non_meta_deltas(sdk_deltas))
    assert any(
        d.get("block_type") == "tool_use" and d.get("arguments") == '{"path":"a.py"}'
        for d in _non_meta_deltas(raw_deltas)
    )
    assert any(
        d.get("block_type") == "tool_use" and d.get("arguments") == '{"path":"a.py"}'
        for d in _non_meta_deltas(sdk_deltas)
    )

    # 3. Reconstructed request after MessageStore edit matches on SDK and raw paths
    # (SDK packs model/messages/max_tokens at top-level kwargs; raw packs them into body).
    req_body = {
        "model": "claude-opus-5-5",
        "max_tokens": 128,
        "messages": [{"role": "user", "content": [{"type": "text", "text": "before edit"}]}],
    }
    agency_req = request_to_agency(req_body, {"anthropic-beta": "oauth-2025-04-20"})
    store = MessageStore()
    hashes = store.add_messages(agency_req["messages"])
    for mh in hashes:
        for bh, payload in store.payloads(mh):
            if payload.get("text") == "before edit":
                rep = store.add_block(MessageBlock("user", {"type": "text", "text": "after edit"}))
                store.add_patch(bh, [rep])
    patched = {"messages": store.materialize(hashes)}

    sdk_req = sdk_backend._format_context_agency_to_backend(patched)
    raw_req = raw_backend._format_context_agency_to_backend(patched)
    assert sdk_req["messages"] == raw_req["body"]["messages"]
    assert sdk_req["model"] == raw_req["body"]["model"] == "claude-opus-5-5"
    assert sdk_req["max_tokens"] == raw_req["body"]["max_tokens"] == 128
    assert sdk_req["extra_headers"] == raw_req["headers"] == {"anthropic-beta": "oauth-2025-04-20"}

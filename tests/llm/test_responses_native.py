"""Native Codex uses the actual SDK transport without reconstructing wire state."""

import copy
import json
import httpx
import openai
import pytest
from agency.configs.agconfig import agconfig, llmconfig
from agency.llm.agllm import agllm
from agency.llm.responses_translator import request_to_agency
from agency.harness.adapters.codex import CodexAdapter


def setup_backend(monkeypatch, handler):
    config = agconfig(
        llmconfig(
            provider="openai_responses",
            model="gpt-6.1-sol",
            base_url="https://mock/v1",
            api_key="fake",
        )
    )
    backend = agllm.for_config(config)
    client = openai.OpenAI(
        base_url="https://mock/v1",
        api_key="fake",
        max_retries=4,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    monkeypatch.setattr(backend, "make_client", lambda *_: client)
    return backend, CodexAdapter(config)


@pytest.mark.parametrize(
    "input_value",
    [
        "",
        "hello",
        [],
        [
            {
                "type": "reasoning",
                "id": "rs-original",
                "summary": [],
                "encrypted_content": "opaque",
            },
            {
                "type": "message",
                "id": "m-original",
                "role": "assistant",
                "phase": "commentary",
                "content": [
                    {"type": "output_text", "text": "hi", "annotations": [{"future": True}]}
                ],
            },
            {
                "type": "custom_tool_call",
                "id": "ct-original",
                "call_id": "call",
                "name": "apply_patch",
                "input": "*** patch",
            },
            {
                "type": "custom_tool_call_output",
                "call_id": "call",
                "output": [{"type": "input_image", "image_url": "data:image/png;base64,AA"}],
            },
            {"type": "future_item", "future": {"x": 1}},
        ],
    ],
)
def test_native_request_exact_sdk_json_and_patchable_history(monkeypatch, input_value):
    body = {
        "model": "native-fallback",
        "input": input_value,
        "instructions": None,
        "stream": False,
        "tools": [
            {
                "type": "custom",
                "name": "apply_patch",
                "format": {"type": "grammar", "syntax": "lark", "definition": 'start: "x"'},
            }
        ],
        "reasoning": {"effort": "medium", "summary": "auto"},
        "store": False,
        "include": ["reasoning.encrypted_content"],
        "tool_choice": {
            "type": "allowed_tools",
            "mode": "auto",
            "tools": [{"type": "custom", "name": "apply_patch"}],
        },
        "parallel_tool_calls": True,
        "prompt_cache_key": "key",
        "future_option": {"x": [1]},
        "truncation": "disabled",
    }
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        assert req.headers["openai-beta"] == "test-beta"
        assert req.url.params["native"] == "yes"
        return httpx.Response(
            200,
            json={
                "id": "resp-real",
                "object": "response",
                "status": "completed",
                "output": [],
                "created_at": 123,
                "text": {
                    "format": {"type": "json_schema", "name": "x", "schema": {"type": "object"}}
                },
            },
        )

    backend, adapter = setup_backend(monkeypatch, handler)
    context = adapter._format_context_harness_to_agency(
        body, {"openai-beta": "test-beta", "authorization": "secret"}, {"native": "yes"}
    )
    raw = backend._call_backend(backend._format_context_agency_to_backend(context))
    assert seen == [{k: v for k, v in body.items() if k != "stream"}]
    response = backend._format_context_backend_to_agency(raw)
    assert adapter._format_context_agency_to_harness(response, "wrong-model") == {
        "id": "resp-real",
        "object": "response",
        "status": "completed",
        "output": [],
        "created_at": 123,
        "text": {"format": {"type": "json_schema", "name": "x", "schema": {"type": "object"}}},
    }
    # Patches alter the materialized block rather than an unpatchable saved body.
    copied = copy.deepcopy(context)
    if isinstance(input_value, str):
        copied["messages"][-1]["blocks"][0]["text"] = "patched"
        kwargs = backend._format_context_agency_to_backend(copied)
        assert kwargs["extra_body"]["input"] == "patched"
    assert "secret" not in json.dumps(context)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("status", [400, 429, 503])
def test_native_sdk_no_hidden_retries(monkeypatch, stream, status):
    seen = []

    def handler(req):
        seen.append(req)
        return httpx.Response(
            status,
            json={"error": {"message": "synthetic", "type": "rate_limit_error"}},
            headers={"retry-after": "3"},
        )

    backend, _ = setup_backend(monkeypatch, handler)
    kwargs = backend._format_context_agency_to_backend(
        request_to_agency({"model": "gpt-6.1-sol", "input": "hi"})
    )
    with pytest.raises(openai.APIStatusError) as error:
        (backend._call_backend_stream if stream else backend._call_backend)(kwargs)
    assert error.value.status_code == status and len(seen) == 1
    assert error.value.response.headers["retry-after"] == "3"


@pytest.mark.parametrize(
    "terminal", ["response.completed", "response.incomplete", "response.failed", "error"]
)
def test_native_all_stream_events_exact(monkeypatch, terminal):
    result = {
        "id": "resp-real",
        "object": "response",
        "model": "native-model",
        "status": terminal.split(".")[-1],
        "created_at": 123,
        "text": {"format": {"type": "json_schema", "name": "x", "schema": {"type": "object"}}},
        "output": [
            {"type": "reasoning", "id": "rs-real", "summary": [], "encrypted_content": "opaque"},
            {
                "type": "custom_tool_call",
                "id": "ct-real",
                "call_id": "c",
                "name": "apply_patch",
                "input": "patch",
            },
        ],
        "future_control": {"x": True},
        "error": {"code": "refusal", "message": "no"} if terminal == "response.failed" else None,
        "usage": {
            "input_tokens": 3,
            "output_tokens": 4,
            "total_tokens": 7,
            "input_tokens_details": {"cached_tokens": 1},
        },
    }
    events = [
        {
            "type": "response.created",
            "sequence_number": 0,
            "response": {
                "id": "resp-real",
                "object": "response",
                "status": "in_progress",
                "future_field": 7,
            },
        },
        {
            "type": "response.output_item.done",
            "sequence_number": 1,
            "output_index": 0,
            "item": result["output"][0],
        },
        {"type": terminal, "sequence_number": 2, "response": result}
        if terminal != "error"
        else {
            "type": "error",
            "sequence_number": 2,
            "code": "synthetic",
            "message": "failed",
            "param": None,
            "future": True,
        },
    ]
    payload = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)

    def handler(req):
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=payload)

    backend, adapter = setup_backend(monkeypatch, handler)
    kwargs = backend._format_context_agency_to_backend(
        request_to_agency({"model": "gpt-6.1-sol", "input": "hi"})
    )
    stream, client = backend._call_backend_stream(kwargs)
    try:
        deltas = list(backend._format_stream_to_agency(stream))
    finally:
        client.close()
    metadata = next(d for d in deltas if d.get("block_type") == "metadata")
    message = {"blocks": [{"type": "metadata", "index": 0, "data": [metadata["data"]]}]}
    wire = "".join(
        adapter._format_agency_stream_to_harness([{"type": "done", "message": message}], "wrong")
    )
    actual = [json.loads(line[6:]) for line in wire.splitlines() if line.startswith("data: ")]
    assert actual == events


@pytest.mark.parametrize("shape", ["partial", "untyped_error", "empty"])
def test_native_nonterminal_stream_is_replayed_without_host_error_or_retry(monkeypatch, shape):
    events = (
        []
        if shape == "empty"
        else [{"type": "response.created", "response": {"id": "r", "status": "in_progress"}}]
    )
    if shape == "untyped_error":
        events.append(
            {
                "error": {
                    "type": "server_error",
                    "code": "internal_server_error",
                    "message": "upstream failed",
                },
                "model": "gpt-6.1-sol",
            }
        )
    calls = []

    def handler(request):
        calls.append(request)
        payload = "".join("data: " + json.dumps(event) + "\n\n" for event in events)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text=payload + "data: [DONE]\n\n"
        )

    backend, adapter = setup_backend(monkeypatch, handler)
    kwargs = backend._format_context_agency_to_backend(
        request_to_agency({"model": "gpt-6.1-sol", "input": "hi"})
    )
    stream, client = backend._call_backend_stream(kwargs)
    try:
        deltas = list(backend._format_stream_to_agency(stream))
    finally:
        stream.close()
        client.close()
    block = next(value for value in deltas if value.get("block_type") == "metadata")
    message = {"blocks": [{"type": "metadata", "index": 0, "data": [block["data"]]}]}
    wire = "".join(
        adapter._format_agency_stream_to_harness([{"type": "done", "message": message}], "wrong")
    )
    assert [
        json.loads(line[6:]) for line in wire.splitlines() if line.startswith("data: ")
    ] == events
    assert len(calls) == 1
    assert deltas[-1]["stop_reason"] is None  # No fabricated successful completion.


def test_responses_translator_pairs_tools_round_trips_losslessly_and_honors_patches():
    from agency.configs.agconfig import llmconfig
    from agency.llm.message_store import MessageBlock, MessageStore, split_request_envelope
    from agency.llm.responses_translator import request_from_agency, request_to_agency

    raw_body = {
        "model": "gpt-6.2-sol",
        "instructions": "be concise",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "run tools"}],
            },
            {
                "id": "fc_1",
                "type": "function_call",
                "call_id": "call_fn_1",
                "name": "exec_command",
                "arguments": '{"cmd":"ls"}',
                "status": "completed",
                "x_vendor": "keep-fn",
            },
            {
                "id": "fco_1",
                "type": "function_call_output",
                "call_id": "call_fn_1",
                "output": "file_a.py\nfile_b.py",
                "x_out_meta": 42,
            },
            {
                "id": "ctc_1",
                "type": "custom_tool_call",
                "call_id": "call_custom_1",
                "name": "apply_patch",
                "input": "*** Begin Patch\n*** End Patch",
                "status": "completed",
            },
            {
                "id": "ctco_1",
                "type": "custom_tool_call_output",
                "call_id": "call_custom_1",
                "output": [{"type": "input_text", "text": "applied ok"}],
            },
        ],
    }
    agency_req = request_to_agency(raw_body)
    messages, envelope = split_request_envelope(agency_req["messages"])
    native = envelope["extra"]["openai_responses_native_request"]

    # Tool calls and outputs are exposed as patchable tool_use / tool_result blocks paired by ID.
    blocks = [m["blocks"][0] for m in messages if m.get("responses_location") == "input"]
    assert blocks[1]["type"] == "tool_use"
    assert blocks[1]["id"] == "call_fn_1"
    assert blocks[1]["name"] == "exec_command"
    assert blocks[2]["type"] == "tool_result"
    assert blocks[2]["tool_call_id"] == "call_fn_1"
    assert blocks[2]["tool_name"] == "exec_command"
    assert blocks[2]["text"] == "file_a.py\nfile_b.py"
    assert blocks[3]["type"] == "tool_use"
    assert blocks[3]["responses_item_type"] == "custom_tool_call"
    assert blocks[4]["type"] == "tool_result"
    assert blocks[4]["tool_name"] == "apply_patch"
    assert blocks[4]["raw_content"] == [{"type": "input_text", "text": "applied ok"}]

    # Unchanged round trip reproduces the exact input items, IDs, unknown fields, and ordering.
    rebuilt_unchanged = request_from_agency(
        messages, envelope["tools"], envelope["tool_choice"], native, llmconfig()
    )
    assert rebuilt_unchanged["extra_body"]["input"] == raw_body["input"]

    # Edits, deletions, and replacements via MessageStore reach the outgoing request.
    store = MessageStore()
    hashes = store.add_messages(agency_req["messages"])
    for msg_hash in hashes:
        for block_hash, payload in store.payloads(msg_hash):
            if payload.get("type") == "tool_result" and payload.get("tool_call_id") == "call_fn_1":
                rep = store.add_block(
                    MessageBlock(
                        "tool",
                        {
                            **payload,
                            "text": "pointer://trimmed-output",
                        },
                    )
                )
                store.add_patch(block_hash, [rep])
            elif payload.get("type") == "tool_use" and payload.get("id") == "call_custom_1":
                store.add_patch(block_hash, [])
            elif (
                payload.get("type") == "tool_result"
                and payload.get("tool_call_id") == "call_custom_1"
            ):
                rep = store.add_block(
                    MessageBlock(
                        "tool",
                        {
                            "type": "tool_result",
                            "tool_call_id": "call_custom_1",
                            "responses_item_type": "custom_tool_call_output",
                            "text": "compacted-structured-result",
                        },
                    )
                )
                store.add_patch(block_hash, [rep])

    patched_messages, patched_env = split_request_envelope(store.materialize(hashes))
    rebuilt_patched = request_from_agency(
        patched_messages,
        patched_env["tools"],
        patched_env["tool_choice"],
        patched_env["extra"]["openai_responses_native_request"],
        llmconfig(),
    )
    out_input = rebuilt_patched["extra_body"]["input"]
    assert len(out_input) == 4  # custom_tool_call deleted
    assert out_input[2]["type"] == "function_call_output"
    assert out_input[2]["output"] == "pointer://trimmed-output"
    assert out_input[2]["x_out_meta"] == 42
    assert out_input[3]["type"] == "custom_tool_call_output"
    assert out_input[3]["output"] == "compacted-structured-result"


@pytest.mark.parametrize("provider", ["openai_responses", "harness_default"])
def test_codex_replays_cached_response_only_when_visible_blocks_unchanged(provider):
    from agency.configs.agconfig import agconfig, agentconfig, llmconfig
    from agency.harness.adapters.codex import CodexAdapter
    from agency.llm.responses_translator import native_result_to_agency

    adapter = CodexAdapter(
        agconfig(
            llmconfig(provider=provider, model="gpt-6" if provider == "openai_responses" else None),
            agentconfig(harness="codex"),
        )
    )
    orig_body = {
        "id": "resp_orig_42",
        "object": "response",
        "model": "gpt-6.2-sol",
        "status": "completed",
        "output": [
            {
                "id": "msg_orig_1",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "original text", "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14},
        "x_provider_flag": "preserved",
    }
    orig_events = [
        {"type": "response.created", "response": {"id": "resp_orig_42", "status": "in_progress"}},
        {
            "type": "response.output_text.delta",
            "delta": "original text",
            "x_event_marker": "exact-replay",
        },
        {"type": "response.completed", "response": orig_body},
    ]

    # 1. JSON unchanged -> replays cached response verbatim (including x_provider_flag).
    unchanged_json = native_result_to_agency(orig_body)
    out_json = adapter._format_context_agency_to_harness(unchanged_json, "gpt-6.2-sol")
    assert out_json["id"] == "resp_orig_42"
    assert out_json["x_provider_flag"] == "preserved"
    assert out_json["output"][0]["content"][0]["text"] == "original text"

    # 2. JSON mutated -> rebuilds output from final blocks while preserving id, usage, status.
    mutated_json = native_result_to_agency(orig_body)
    mutated_json["message"]["blocks"][0]["text"] = "edited reply"
    out_json_mut = adapter._format_context_agency_to_harness(mutated_json, "gpt-6.2-sol")
    assert out_json_mut["id"] == "resp_orig_42"
    assert out_json_mut["status"] == "completed"
    assert out_json_mut["usage"] == orig_body["usage"]
    assert out_json_mut["output"][0]["content"][0]["text"] == "edited reply"

    # 3. SSE unchanged -> replays cached events verbatim (including x_event_marker).
    unchanged_sse = {"type": "done", **native_result_to_agency(orig_body, orig_events)}
    frames_unchanged = "".join(
        adapter._format_agency_stream_to_harness(iter([unchanged_sse]), "gpt-6.2-sol")
    )
    assert "exact-replay" in frames_unchanged
    assert "original text" in frames_unchanged

    # 4. SSE mutated -> rebuilds SSE from edited blocks while preserving resp_orig_42 and usage.
    mutated_sse = {"type": "done", **native_result_to_agency(orig_body, orig_events)}
    mutated_sse["message"]["blocks"][0]["text"] = "edited stream reply"
    frames_mutated = "".join(
        adapter._format_agency_stream_to_harness(iter([mutated_sse]), "gpt-6.2-sol")
    )
    assert "exact-replay" not in frames_mutated
    assert "edited stream reply" in frames_mutated
    assert "resp_orig_42" in frames_mutated


def test_responses_sdk_and_raw_result_stream_and_edited_request_parity(monkeypatch, tmp_path):
    """Compare OpenAIResponsesLLM (SDK) and _NativeResponsesPassthroughBackend (raw) on identical fixtures."""
    from agency.configs.agconfig import agconfig, agentconfig, llmconfig
    from agency.llm.message_store import MessageBlock, MessageStore
    from agency.llm.native_backend import _NativeResponsesPassthroughBackend
    from agency.llm.agllm import agllm
    from agency.llm.responses_translator import NativeResult, NativeStream, request_to_agency

    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    sdk_backend = agllm.for_config(
        agconfig(
            llmconfig(
                provider="openai_responses",
                model="gpt-6.2-sol",
                api_key="sk-test",
                base_url="https://api.openai.com/v1",
            )
        )
    )
    raw_backend = _NativeResponsesPassthroughBackend(
        agconfig(llmconfig(provider="harness_default"), agentconfig(harness="codex"))
    )

    def _vis(msg: dict) -> list[dict]:
        return [
            {k: v for k, v in b.items() if k not in ("index", "ts_start", "ts_end")}
            for b in msg.get("blocks", [])
            if b.get("type") != "metadata"
        ]

    # 1. Non-streaming JSON parity (completed with tool call + text).
    raw_body = {
        "id": "resp_cmp_1",
        "object": "response",
        "model": "gpt-6.2-sol",
        "status": "completed",
        "output": [
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "running", "annotations": []}],
            },
            {
                "id": "fc_1",
                "type": "function_call",
                "call_id": "call_1",
                "name": "exec_command",
                "arguments": '{"cmd":"ls"}',
                "status": "completed",
            },
        ],
        "usage": {
            "input_tokens": 20,
            "output_tokens": 9,
            "total_tokens": 29,
            "input_tokens_details": {"cached_tokens": 4},
        },
    }
    sdk_res = sdk_backend._format_context_backend_to_agency(NativeResult(raw_body))
    raw_res = raw_backend._format_context_backend_to_agency((raw_body, {}))
    assert _vis(raw_res["message"]) == _vis(sdk_res["message"])
    assert raw_res["usage"] == sdk_res["usage"]
    assert raw_res["stop_reason"] == sdk_res["stop_reason"] == "tool_calls"

    # 2. Streaming SSE parity (completed + failed).
    for status, term_type in (("completed", "response.completed"), ("failed", "response.failed")):
        term_body = {**raw_body, "status": status}
        events = [
            {"type": "response.created", "response": {"id": "resp_cmp_1", "status": "in_progress"}},
            {"type": term_type, "response": term_body},
        ]

        class _FakeNativeStream(NativeStream):
            def __init__(self, evs):
                self._evs = evs
                self.response = None

            def __iter__(self):
                return iter(self._evs)

        sdk_stream = list(sdk_backend._format_stream_to_agency(_FakeNativeStream(events)))
        raw_stream = list(raw_backend._format_stream_to_agency(_FakeNativeStream(events)))
        # Both paths emit identical block deltas and usage/stop_reason (only raw may attach provider_headers).
        assert [i for i in raw_stream if i["type"] == "block_delta"] == [
            i for i in sdk_stream if i["type"] == "block_delta"
        ]
        sdk_u = next(i for i in sdk_stream if i["type"] == "usage")
        raw_u = next(i for i in raw_stream if i["type"] == "usage")
        assert raw_u["usage"] == sdk_u["usage"]
        assert raw_u["stop_reason"] == sdk_u["stop_reason"]

    # 3. Reconstructed request parity after structured tool edit.
    req = {
        "model": "gpt-6.2-sol",
        "input": [
            {
                "id": "fc_1",
                "type": "function_call",
                "call_id": "call_1",
                "name": "exec_command",
                "arguments": '{"cmd":"ls"}',
            },
            {
                "id": "fco_1",
                "type": "function_call_output",
                "call_id": "call_1",
                "output": [{"type": "input_text", "text": "raw structured"}],
            },
        ],
    }
    agency_req = request_to_agency(req, {"originator": "codex_cli_rs"})
    store = MessageStore()
    hashes = store.add_messages(agency_req["messages"])
    for mh in hashes:
        for bh, payload in store.payloads(mh):
            if payload.get("type") == "tool_result":
                rep = store.add_block(
                    MessageBlock(
                        "tool",
                        {
                            "type": "tool_result",
                            "tool_call_id": "call_1",
                            "responses_item_type": "function_call_output",
                            "text": "edited output",
                        },
                    )
                )
                store.add_patch(bh, [rep])
    patched = {"messages": store.materialize(hashes)}

    sdk_out = sdk_backend._format_context_agency_to_backend(patched)
    raw_out = raw_backend._format_context_agency_to_backend(patched)
    # Intentional transport difference: SDK returns NativeRequest(model=..., extra_body=..., extra_headers=...),
    # raw returns {"body": {"model": ..., ...}, "headers": ..., "query": ...}.
    assert sdk_out["extra_body"]["input"] == raw_out["body"]["input"]
    assert sdk_out["model"] == raw_out["body"]["model"] == "gpt-6.2-sol"
    assert sdk_out["extra_headers"] == raw_out["headers"] == {"originator": "codex_cli_rs"}

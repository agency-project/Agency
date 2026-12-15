"""Lossless native Responses requests stored as patchable Agency blocks.

Only the Responses backend uses this representation. Cross-provider adapters
continue to use the normalized format. Every input item, tool and request option
participates in the normal message store and its patch overlay.
"""

from __future__ import annotations

import copy
import json
from .message_store import forwardable_headers, with_tool_schema
from .portable_content import remainder

NATIVE_REQUEST = "openai_responses_native_request"


class NativeRequest(dict):
    """One native CLI request; the CLI owns its retry policy."""


class NativeResult:
    def __init__(self, value):
        self.value = value


class NativeStream:
    """Raw SDK HTTP stream; JSON types and aliased keys remain untouched."""

    def __init__(self, response, owner):
        self.response = response
        self.owner = owner

    def __iter__(self):
        data = []
        for line in self.response.iter_lines():
            if not line:
                if data:
                    value = "\n".join(data)
                    if value != "[DONE]":
                        yield json.loads(value)
                    data = []
            elif line.startswith("data:"):
                data.append(line[5:].removeprefix(" "))
        if data and "\n".join(data) != "[DONE]":
            yield json.loads("\n".join(data))

    def close(self):
        self.owner.__exit__(None, None, None)


def native_result_to_agency(body, events=None):
    from .openai_responses import _output_items_to_agency_blocks

    raw_usage = body.get("usage") or {}
    counted = ("input_tokens", "output_tokens", "total_tokens")
    usage = {k: v for k, v in raw_usage.items() if k not in counted}
    usage["prompt_tokens"] = raw_usage.get("input_tokens", 0)
    usage["completion_tokens"] = raw_usage.get("output_tokens", 0)
    usage["total_tokens"] = raw_usage.get("total_tokens", 0)
    for field, details, key in (
        ("cached_tokens", "input_tokens_details", "cached_tokens"),
        ("cache_write_tokens", "input_tokens_details", "cache_write_tokens"),
        ("reasoning_tokens", "output_tokens_details", "reasoning_tokens"),
    ):
        value = (raw_usage.get(details) or {}).get(key)
        if value is not None:
            usage[field] = value
    reason = body.get("status")
    if reason == "completed":
        reason = (
            "tool_calls"
            if any(
                i.get("type") in {"function_call", "custom_tool_call"}
                for i in body.get("output", [])
            )
            else "stop"
        )
    elif reason == "incomplete":
        reason = (body.get("incomplete_details") or {}).get("reason", "length")
    blocks = _output_items_to_agency_blocks(body.get("output"))
    blocks.append(
        {
            "type": "metadata",
            "index": len(blocks),
            "data": {
                "native_responses": (
                    {"events": events, "response": body}
                    if events is not None
                    else {"response": body}
                )
            },
            "usage": usage,
            "stop_reason": reason,
        }
    )
    return {
        "message": {"role": "assistant", "blocks": blocks},
        "usage": usage,
        "stop_reason": reason,
    }


_TERMINAL_EVENT_TYPES = frozenset(
    {
        "response.completed",
        "response.incomplete",
        "response.failed",
        "response.cancelled",
        "error",
    }
)


def native_stream_to_agency(raw_stream):
    """Translate raw Responses SSE event dicts into Agency block_delta and usage items."""
    events = []
    body = {}
    for data in raw_stream:
        events.append(data)
        if isinstance(data, dict) and data.get("type") in _TERMINAL_EVENT_TYPES:
            response = data.get("response")
            if isinstance(response, dict):
                body = response
    # EOF is native protocol state too. Some routers end an HTTP 200 SSE
    # stream with an untyped error object and no completion event. Replay
    # those events unchanged and let the CLI apply its stream retry policy;
    # converting EOF to an HTTP error selects a different retry path.
    result = native_result_to_agency(body, events)
    for block in result["message"]["blocks"]:
        yield {
            "type": "block_delta",
            "block_type": block["type"],
            **remainder(block, "type"),
        }
    yield {"type": "usage", **remainder(result, "message")}


def request_to_agency(body, headers=None, query_params=None):
    messages = []
    for location in ("instructions", "input"):
        if location not in body:
            continue
        value = body[location]
        if isinstance(value, str):
            messages.append(
                {
                    "role": "system" if location == "instructions" else "user",
                    "responses_location": location,
                    "responses_string": True,
                    "blocks": [{"type": "text", "index": 0, "text": value}],
                }
            )
        elif isinstance(value, list):
            call_names: "dict[str, str]" = {}
            for item in value:
                itype = item.get("type") if isinstance(item, dict) else None
                if itype in ("function_call", "custom_tool_call"):
                    is_custom = itype == "custom_tool_call"
                    arg_key = "input" if is_custom else "arguments"
                    call_id = item.get("call_id") or item.get("id") or ""
                    name = item.get("name") or ""
                    if call_id:
                        call_names[call_id] = name
                    extra = copy.deepcopy(
                        {
                            k: v
                            for k, v in item.items()
                            if k not in ("type", "call_id", "name", arg_key)
                        }
                    )
                    block = {
                        "type": "tool_use",
                        "index": 0,
                        "id": call_id,
                        "name": name,
                        "arguments": item.get(arg_key, ""),
                        "responses_item_type": itype,
                    }
                    if extra:
                        block["responses_extra"] = extra
                    messages.append(
                        {
                            "role": "assistant",
                            "responses_location": location,
                            "blocks": [block],
                        }
                    )
                elif itype in ("function_call_output", "custom_tool_call_output"):
                    call_id = item.get("call_id") or ""
                    output = item.get("output")
                    extra = copy.deepcopy(
                        {k: v for k, v in item.items() if k not in ("type", "call_id", "output")}
                    )
                    block = {
                        "type": "tool_result",
                        "index": 0,
                        "tool_call_id": call_id,
                        "responses_item_type": itype,
                    }
                    if call_id in call_names:
                        block["tool_name"] = call_names[call_id]
                    if isinstance(output, str):
                        block["text"] = output
                    elif output is not None:
                        block["raw_content"] = copy.deepcopy(output)
                    if extra:
                        block["responses_extra"] = extra
                    messages.append(
                        {
                            "role": "tool",
                            "responses_location": location,
                            "blocks": [block],
                        }
                    )
                else:
                    # Native item boundaries and IDs are protocol state. Keeping the
                    # full item in a block also preserves future/unknown item types.
                    messages.append(
                        {
                            "role": item.get("role", "assistant")
                            if isinstance(item, dict)
                            else "user",
                            "responses_location": location,
                            "blocks": [
                                {
                                    "type": "openai_responses_item",
                                    "index": 0,
                                    "data": copy.deepcopy(item),
                                }
                            ],
                        }
                    )
    consumed_locations = tuple(
        k for k in ("instructions", "input") if isinstance(body.get(k), (str, list))
    )
    native = {
        "options": copy.deepcopy(
            remainder(body, "tools", "tool_choice", "stream", *consumed_locations)
        ),
        "present": [
            k
            for k in ("instructions", "input", "tools", "tool_choice")
            if k in body and (k not in ("instructions", "input") or k in consumed_locations)
        ],
        "strings": [k for k in ("instructions", "input") if isinstance(body.get(k), str)],
        # Everything except credentials and transport-internal hop headers;
        # no session identifiers or SDK telemetry beyond what the CLI sent.
        "headers": forwardable_headers(headers),
        "query": dict(query_params or {}),
    }
    return {
        "messages": with_tool_schema(
            messages,
            copy.deepcopy(body.get("tools")),
            copy.deepcopy(body.get("tool_choice")),
            {NATIVE_REQUEST: native},
        )
    }


def request_from_agency(messages, tools, tool_choice, native, config):
    from .openai_responses import tool_use_block_to_function_call_item

    body = copy.deepcopy(native["options"])
    body.setdefault("model", config.model or "")
    locations = {key: [] for key in ("instructions", "input") if key in native["present"]}
    strings = set(native.get("strings", []))
    for message in messages:
        location = message.get("responses_location", "input")
        values = locations.setdefault(location, [])
        if message.get("responses_string"):
            strings.add(location)
        for block in message.get("blocks", []):
            if block["type"] == "openai_responses_item":
                values.append(copy.deepcopy(block["data"]))
            elif block["type"] == "tool_use" and location not in strings:
                if "responses_item_type" in block:
                    item_type = block["responses_item_type"]
                    item = copy.deepcopy(block.get("responses_extra") or {})
                    item["type"] = item_type
                    item["call_id"] = block["id"]
                    item["name"] = block["name"]
                    arg_key = "input" if item_type == "custom_tool_call" else "arguments"
                    item[arg_key] = block.get("arguments", "")
                    values.append(item)
                else:
                    values.append(tool_use_block_to_function_call_item(block))
            elif block["type"] == "tool_result" and location not in strings:
                item_type = block.get("responses_item_type") or "function_call_output"
                item = copy.deepcopy(block.get("responses_extra") or {})
                item["type"] = item_type
                item["call_id"] = block.get("tool_call_id", "")
                if "raw_content" in block:
                    item["output"] = copy.deepcopy(block["raw_content"])
                elif "text" in block:
                    item["output"] = block["text"]
                values.append(item)
            elif block["type"] == "text":
                values.append(
                    block["text"]
                    if location in strings
                    else {"role": message["role"], "content": block["text"]}
                )
    for location, values in locations.items():
        body[location] = "".join(values) if location in strings else values
    if tools is not None or "tools" in native["present"]:
        body["tools"] = copy.deepcopy(tools or [])
    if tool_choice is not None or "tool_choice" in native["present"]:
        body["tool_choice"] = copy.deepcopy(tool_choice)
    # Explicit configuration remains an intentional override. Unset defaults
    # never change the CLI's own context, storage or generation settings.
    for field in ("temperature", "top_p"):
        value = getattr(config, field)
        if value is not None:
            body[field] = value
    cap = (
        config.max_completion_tokens
        if config.max_completion_tokens is not None
        else config.max_tokens
    )
    if cap is not None:
        body["max_output_tokens"] = cap
    for field, option in (("reasoning_effort", "effort"), ("reasoning_summary", "summary")):
        value = getattr(config, field)
        if value is not None:
            body.setdefault("reasoning", {})[option] = value
    body.update(copy.deepcopy(config.extra_body or {}))
    kwargs = NativeRequest(model=body.pop("model"), extra_body=body)
    if native.get("headers"):
        kwargs["extra_headers"] = copy.deepcopy(native["headers"])
    if native.get("query"):
        kwargs["extra_query"] = copy.deepcopy(native["query"])
    return kwargs


def response_fields(message):
    for block in message.get("blocks", []):
        if block.get("type") != "metadata":
            continue
        data = block.get("data")
        for fragment in data if isinstance(data, list) else [data]:
            if isinstance(fragment, dict) and "native_responses" in fragment:
                return fragment["native_responses"]
    return None


_BLOCK_TRANSIENT_KEYS = ("index", "ts_start", "ts_end")


def visible_blocks_unchanged(message: dict) -> bool:
    """Whether *message*'s non-metadata blocks still match the cached native response."""
    from .openai_responses import _output_items_to_agency_blocks

    native = response_fields(message)
    if not isinstance(native, dict):
        return False
    orig_body = native.get("response")
    if not isinstance(orig_body, dict):
        for event in reversed(native.get("events") or []):
            if isinstance(event, dict) and isinstance(event.get("response"), dict):
                orig_body = event["response"]
                break
    if not isinstance(orig_body, dict):
        return False
    blocks = message.get("blocks", [])
    current = [remainder(b, *_BLOCK_TRANSIENT_KEYS) for b in blocks if b.get("type") != "metadata"]
    expected = [
        remainder(b, *_BLOCK_TRANSIENT_KEYS)
        for b in _output_items_to_agency_blocks(orig_body.get("output"))
    ]
    if not current and expected and len(blocks) == 1 and blocks[0].get("index") == 0:
        return True
    return current == expected

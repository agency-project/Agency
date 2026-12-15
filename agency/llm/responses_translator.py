"""Lossless native Responses requests stored as patchable Agency blocks.

Only the Responses backend uses this representation. Cross-provider adapters
continue to use the normalized format. Every input item, tool and request option
participates in the normal message store and its patch overlay.
"""

from __future__ import annotations

import copy
from .message_store import forwardable_headers, with_tool_schema
from .portable_content import remainder

NATIVE_REQUEST = "openai_responses_native_request"


class NativeRequest(dict):
    """One native CLI request; the CLI owns its retry policy."""


def native_result_to_agency(body, events=None):
    from .agllm import _METADATA_BLOCK_INDEX
    from .openai_responses import (
        _output_items_to_agency_blocks,
        _serialize_responses_usage,
        _stop_reason,
    )

    usage = _serialize_responses_usage(body.get("usage") or {})
    reason = _stop_reason(body)
    blocks = _output_items_to_agency_blocks(body.get("output"))
    blocks.append(
        {
            "type": "metadata",
            "index": _METADATA_BLOCK_INDEX if events is not None else len(blocks),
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
    """Translate raw Responses SSE ``(event_name, data)`` frames into Agency
    block_delta and usage items."""
    events = []
    body = {}
    for _event_name, data in raw_stream:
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


_CALL_TYPES = ("function_call", "custom_tool_call")
_OUTPUT_TYPES = ("function_call_output", "custom_tool_call_output")


def _arguments_key(item_type: str) -> str:
    return "input" if item_type == "custom_tool_call" else "arguments"


def _item_to_message(item, call_names: "dict[str, str]") -> dict:
    """One native input item as one Agency message holding one block."""
    itype = item.get("type") if isinstance(item, dict) else None
    if itype in _CALL_TYPES:
        arg_key = _arguments_key(itype)
        role, consumed = "assistant", ("type", "call_id", "name", arg_key)
        block = {
            "type": "tool_use",
            "id": item.get("call_id") or item.get("id") or "",
            "name": item.get("name") or "",
            "arguments": item.get(arg_key, ""),
        }
        if block["id"]:
            call_names[block["id"]] = block["name"]
    elif itype in _OUTPUT_TYPES:
        role, consumed = "tool", ("type", "call_id", "output")
        block = {"type": "tool_result", "tool_call_id": item.get("call_id") or ""}
        if block["tool_call_id"] in call_names:
            block["tool_name"] = call_names[block["tool_call_id"]]
        output = item.get("output")
        if isinstance(output, str):
            block["text"] = output
        elif output is not None:
            block["raw_content"] = copy.deepcopy(output)
    else:
        # Native item boundaries and IDs are protocol state. Keeping the
        # full item in a block also preserves future/unknown item types.
        role = item.get("role", "assistant") if isinstance(item, dict) else "user"
        return {
            "role": role,
            "blocks": [{"type": "openai_responses_item", "index": 0, "data": copy.deepcopy(item)}],
        }
    block.update(index=0, responses_item_type=itype)
    extra = remainder(item, *consumed)
    if extra:
        block["responses_extra"] = copy.deepcopy(extra)
    return {"role": role, "blocks": [block]}


def _block_to_item(block: dict, location_is_string: bool, role: str):
    """The native input item (or string piece) one Agency block becomes, if any."""
    kind = block["type"]
    if kind == "openai_responses_item":
        return copy.deepcopy(block["data"])
    if kind == "text":
        return block["text"] if location_is_string else {"role": role, "content": block["text"]}
    if location_is_string or kind not in ("tool_use", "tool_result"):
        return None
    if kind == "tool_use" and "responses_item_type" not in block:
        # A call Agency produced (e.g. a patch), not one the CLI sent.
        from .openai_responses import tool_use_block_to_function_call_item

        return tool_use_block_to_function_call_item(block)
    item = copy.deepcopy(block.get("responses_extra") or {})
    if kind == "tool_use":
        item_type = block["responses_item_type"]
        item.update(type=item_type, call_id=block["id"], name=block["name"])
        item[_arguments_key(item_type)] = block.get("arguments", "")
    else:
        item.update(
            type=block.get("responses_item_type") or "function_call_output",
            call_id=block.get("tool_call_id", ""),
        )
        if "raw_content" in block:
            item["output"] = copy.deepcopy(block["raw_content"])
        elif "text" in block:
            item["output"] = block["text"]
    return item


def request_to_agency(body, headers=None, query_params=None):
    messages = []
    consumed_locations = []
    for location in ("instructions", "input"):
        value = body.get(location)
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
                messages.append(
                    {**_item_to_message(item, call_names), "responses_location": location}
                )
        else:
            continue
        consumed_locations.append(location)
    native = {
        "options": copy.deepcopy(
            remainder(body, "tools", "tool_choice", "stream", *consumed_locations)
        ),
        "present": [*consumed_locations, *(k for k in ("tools", "tool_choice") if k in body)],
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


def request_body_from_agency(messages, tools, tool_choice, native, config):
    """The native wire request: ``(json_body, headers, query)``."""
    body = copy.deepcopy(native["options"])
    if config.model:
        body.setdefault("model", config.model)
    locations = {key: [] for key in ("instructions", "input") if key in native["present"]}
    strings = set(native.get("strings", []))
    for message in messages:
        location = message.get("responses_location", "input")
        values = locations.setdefault(location, [])
        if message.get("responses_string"):
            strings.add(location)
        for block in message.get("blocks", []):
            item = _block_to_item(block, location in strings, message["role"])
            if item is not None:
                values.append(item)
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
    return (
        body,
        copy.deepcopy(native.get("headers") or {}),
        copy.deepcopy(native.get("query") or {}),
    )


def request_from_agency(messages, tools, tool_choice, native, config):
    """The native wire request as OpenAI SDK keyword arguments."""
    body, headers, query = request_body_from_agency(messages, tools, tool_choice, native, config)
    kwargs = NativeRequest(model=body.pop("model", ""), extra_body=body)
    if headers:
        kwargs["extra_headers"] = headers
    if query:
        kwargs["extra_query"] = query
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
        return False
    current = []
    for block in message.get("blocks", []):
        if block.get("type") == "metadata":
            continue
        visible = remainder(block, *_BLOCK_TRANSIENT_KEYS)
        # The host accumulates a whole native item's data as one stream fragment.
        data = visible.get("data")
        if isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
            visible["data"] = data[0]
        current.append(visible)
    expected = [
        remainder(b, *_BLOCK_TRANSIENT_KEYS)
        for b in _output_items_to_agency_blocks(orig_body.get("output"))
    ]
    return current == expected

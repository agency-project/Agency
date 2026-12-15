"""Preserve Claude's native request while keeping its blocks patchable."""

from __future__ import annotations

import copy
import json

from .message_store import forwardable_headers, with_tool_schema
from .portable_content import BLOCK_BOOKKEEPING_FIELDS, block_remainder, remainder


NATIVE_REQUEST = "anthropic_native_request"
_MESSAGE = "anthropic_message"
_FIELDS = "anthropic_fields"


_DIALECT = "anthropic_"
_TOOL_USE_BLOCK_SLOTS = ("arguments",)


def block_fields_from_anthropic_wire(
    wire_block: dict, block_slots: "tuple[str, ...]", *consumed: str
) -> dict:
    """Every field of an Anthropic content block that the translation does not
    consume, ready to ride on an Agency block under its own name. A wire field
    named like a slot of the Agency block rides as ``anthropic_<name>``."""
    extra = copy.deepcopy(remainder(wire_block, *consumed))
    for slot in ("index", *BLOCK_BOOKKEEPING_FIELDS, *block_slots):
        if slot in extra:
            extra[_DIALECT + slot] = extra.pop(slot)
    return extra


def anthropic_wire_fields_from_agency_block(
    block: dict, block_slots: "tuple[str, ...]", *consumed: str
) -> dict:
    """The fields of an Agency block that ride on an Anthropic content block:
    everything the translation does not consume, a collision-renamed field
    restored to its wire name."""
    extra = copy.deepcopy(block_remainder(block, *consumed))
    for slot in ("index", *BLOCK_BOOKKEEPING_FIELDS, *block_slots):
        if _DIALECT + slot in extra:
            extra[slot] = extra.pop(_DIALECT + slot)
    return extra


def _block_to_agency(native: dict, index: int) -> dict:
    fields = copy.deepcopy(native)
    kind = fields.pop("type")
    block = {"type": kind, "index": index}
    if kind == "text":
        block["text"] = fields.pop("text")
    elif kind == "thinking":
        block["text"] = fields.pop("thinking")
        block["signature"] = fields.pop("signature")
    elif kind == "tool_use":
        block.update(
            block_fields_from_anthropic_wire(
                native, _TOOL_USE_BLOCK_SLOTS, "type", "id", "name", "input"
            )
        )
        block.update(id=fields.pop("id"), name=fields.pop("name"))
        block["arguments"] = json.dumps(fields.pop("input"))
        fields = {}
    elif kind == "tool_result":
        block["tool_call_id"] = fields.pop("tool_use_id")
        if "content" in fields:
            content = fields.pop("content")
            if isinstance(content, str):
                block["text"] = content
            else:
                # Keep structured results as structured data, rather than a
                # second text copy that could silently win over a history patch.
                block["raw_content"] = content
        if "is_error" in fields:
            block["is_error"] = fields.pop("is_error")
    else:
        return {"type": "anthropic_" + kind, "index": index, "data": copy.deepcopy(native)}
    if fields:
        block[_FIELDS] = fields
    return block


def _wire_block_from_agency(block: dict) -> dict:
    kind = block["type"]
    fields = copy.deepcopy(block.get(_FIELDS, {}))
    fields["type"] = kind
    if kind == "text":
        fields["text"] = block["text"]
        if "citations" in block:
            fields["citations"] = copy.deepcopy(block["citations"])
    elif kind == "thinking":
        fields.update(thinking=block["text"], signature=block["signature"])
    elif kind == "tool_use":
        fields.update(
            anthropic_wire_fields_from_agency_block(
                block, _TOOL_USE_BLOCK_SLOTS, "type", "id", "name", "arguments", _FIELDS
            )
        )
        fields.update(id=block["id"], name=block["name"], input=json.loads(block["arguments"]))
    elif kind == "tool_result":
        fields.update(tool_use_id=block["tool_call_id"])
        if "raw_content" in block or "text" in block:
            fields["content"] = copy.deepcopy(block.get("raw_content", block.get("text")))
        if "is_error" in block:
            fields["is_error"] = block["is_error"]
    elif kind.startswith("anthropic_"):
        fields = copy.deepcopy(block["data"])
        fields["type"] = kind[len("anthropic_") :]
    else:
        raise ValueError(f"Cannot serialize {kind!r} as an Anthropic content block")
    return fields


def request_to_agency(body: dict, headers=None, query_params=None) -> dict:
    messages = []

    def add_message(role, content, location, fields):
        marker = {"location": location, "string": isinstance(content, str), "fields": fields}
        if isinstance(content, str):
            blocks = [{"type": "text", "index": 0, "text": content}]
        else:
            blocks = [_block_to_agency(b, i) for i, b in enumerate(content)]
        # Keep tool results in the public tool-role representation. The source
        # location joins these pieces back into their original user message.
        pending = []
        for block in blocks:
            if role == "user" and block["type"] == "tool_result":
                if pending:
                    messages.append({"role": role, "blocks": pending, _MESSAGE: marker})
                    pending = []
                block["index"] = 0
                messages.append({"role": "tool", "blocks": [block], _MESSAGE: marker})
            else:
                block["index"] = len(pending)
                pending.append(block)
        if pending or not blocks:
            messages.append({"role": role, "blocks": pending, _MESSAGE: marker})

    if "system" in body:
        add_message("system", body["system"], "system", {})
    for index, message in enumerate(body.get("messages", [])):
        fields = copy.deepcopy(remainder(message, "role", "content"))
        add_message(message["role"], message["content"], index, fields)
    tools = None
    if "tools" in body:
        tools = []
        for tool in body["tools"]:
            # Native built-in tools need not have a function schema.
            if "input_schema" not in tool:
                tools.append({"anthropic_native_tool": copy.deepcopy(tool)})
                continue
            fn = {"name": tool["name"], "parameters": copy.deepcopy(tool["input_schema"])}
            if "description" in tool:
                fn["description"] = tool["description"]
            fields = copy.deepcopy(remainder(tool, "name", "description", "input_schema"))
            tools.append({"type": "function", "function": fn, _FIELDS: fields})
    options = copy.deepcopy(remainder(body, "messages", "system", "tools", "tool_choice", "stream"))
    safe_headers = forwardable_headers(headers)
    query = {"beta": query_params["beta"]} if query_params and "beta" in query_params else {}
    native = {
        "options": options,
        "headers": safe_headers,
        "query": query,
        "tools_present": "tools" in body,
    }
    return {
        "messages": with_tool_schema(
            messages, tools, body.get("tool_choice"), {NATIVE_REQUEST: native}
        )
    }


def request_from_agency(messages, tools, tool_choice, native, config) -> dict:
    body = copy.deepcopy(native["options"])
    body["messages"] = []
    previous_location = None
    for message in messages:
        marker = message.get(_MESSAGE, {})
        content = [_wire_block_from_agency(block) for block in message.get("blocks", [])]
        if marker.get("string") and len(content) == 1 and set(content[0]) == {"type", "text"}:
            content = content[0]["text"]
        location = marker.get("location")
        if location == "system":
            body["system"] = content
            previous_location = None
            continue
        # The harness's own message fields, from the marker this seam wrote,
        # plus any field another dialect's ingress left on the message: the
        # provider decides what it accepts, rather than this seam dropping it.
        fields = {
            **copy.deepcopy(marker.get("fields", {})),
            **copy.deepcopy(remainder(message, "role", "blocks", _MESSAGE)),
        }
        role = "user" if message["role"] == "tool" else message["role"]
        if marker and location == previous_location:
            joined = body["messages"][-1]
            joined["content"].extend(content)
            for name, value in fields.items():
                joined.setdefault(name, value)
        else:
            body["messages"].append({**fields, "role": role, "content": content})
        previous_location = location if marker else None
    if tools is not None or native.get("tools_present"):
        body["tools"] = []
        for tool in tools or []:
            if "anthropic_native_tool" in tool:
                body["tools"].append(copy.deepcopy(tool["anthropic_native_tool"]))
                continue
            fn = tool["function"]
            rendered = {
                **copy.deepcopy(tool.get(_FIELDS, {})),
                "name": fn["name"],
                "input_schema": copy.deepcopy(fn["parameters"]),
            }
            if "description" in fn:
                rendered["description"] = fn["description"]
            body["tools"].append(rendered)
    if tool_choice is not None:
        body["tool_choice"] = copy.deepcopy(tool_choice)
    if config.model:
        # The configured model selects the CLI's initial model. The CLI may
        # then make a documented per-request fallback decision; remapping it
        # here would resend a refused request to the original model.
        body.setdefault("model", config.model)
    cap = (
        config.max_completion_tokens
        if config.max_completion_tokens is not None
        else config.max_tokens
    )
    if cap is not None:
        body["max_tokens"] = cap
    body.setdefault("max_tokens", config.default_max_tokens)
    sampling = {"temperature": config.temperature, "top_p": config.top_p, "top_k": config.top_k}
    body.update({name: value for name, value in sampling.items() if value is not None})
    if config.stop is not None:
        body["stop_sequences"] = [config.stop] if isinstance(config.stop, str) else config.stop
    if config.reasoning_effort is not None:
        body.setdefault("output_config", {})["effort"] = config.reasoning_effort
    body.update(copy.deepcopy(config.extra_body or {}))
    # SDK versions differ in which beta fields they accept as named arguments.
    # extra_body preserves those wire fields without depending on SDK typing.
    kwargs = {key: body.pop(key) for key in ("model", "messages", "max_tokens")}
    if body:
        kwargs["extra_body"] = body
    if native.get("headers"):
        kwargs["extra_headers"] = copy.deepcopy(native["headers"])
    if native.get("query"):
        kwargs["extra_query"] = copy.deepcopy(native["query"])
    return kwargs


def _anthropic_usage_from_raw(raw_usage: "dict | None") -> dict:
    usage_acc = dict(raw_usage or {})
    input_tokens = usage_acc.get("input_tokens") or 0
    output_tokens = usage_acc.get("output_tokens") or 0
    usage = dict(usage_acc)
    usage["prompt_tokens"] = input_tokens
    usage["completion_tokens"] = output_tokens
    usage["total_tokens"] = input_tokens + output_tokens
    usage["cache_read_tokens"] = usage_acc.get("cache_read_input_tokens") or 0
    usage["cache_write_tokens"] = usage_acc.get("cache_creation_input_tokens") or 0
    return usage


def _merge_anthropic_usage(target: dict, update: dict) -> None:
    """Merge streaming usage updates without letting a later zero clobber an earlier real count."""
    for key, value in update.items():
        if value is not None and (value or key not in target):
            target[key] = value


class AnthropicRawSseStream:
    """Raw Anthropic SSE stream over httpx without SDK retries or auth mutation."""

    def __init__(self, response, owner, client) -> None:
        self.response = response
        self._owner = owner
        self._client = client
        self._closed = False

    def __iter__(self):
        event_name: "str | None" = None
        data_lines: "list[str]" = []
        for line in self.response.iter_lines():
            if not line:
                if data_lines:
                    payload = "\n".join(data_lines)
                    data_lines = []
                    name = event_name
                    event_name = None
                    if payload != "[DONE]":
                        try:
                            parsed = json.loads(payload)
                        except ValueError:
                            continue
                        if isinstance(parsed, dict):
                            yield name or parsed.get("type"), parsed
                else:
                    event_name = None
            elif line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].removeprefix(" "))
        if data_lines:
            payload = "\n".join(data_lines)
            if payload != "[DONE]":
                try:
                    parsed = json.loads(payload)
                except ValueError:
                    return
                if isinstance(parsed, dict):
                    yield event_name or parsed.get("type"), parsed

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self._owner.__exit__(None, None, None)
            finally:
                self._client.close()


def native_result_to_agency(raw_result: dict, *, metadata_data=None) -> dict:
    """Convert a raw Anthropic Messages JSON response into Agency blocks."""
    blocks: "list[dict]" = []
    for idx, block in enumerate(raw_result.get("content") or []):
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            entry = {
                **block_fields_from_anthropic_wire(block, (), "type", "text", "citations"),
                "type": "text",
                "index": idx,
                "text": block.get("text", ""),
            }
            if block.get("citations"):
                entry["citations"] = block["citations"]
            blocks.append(entry)
        elif btype == "thinking":
            blocks.append(
                {
                    **block_fields_from_anthropic_wire(block, (), "type", "thinking", "signature"),
                    "type": "thinking",
                    "index": idx,
                    "text": block.get("thinking", ""),
                    "signature": block.get("signature", ""),
                }
            )
        elif btype == "tool_use":
            blocks.append(
                {
                    **block_fields_from_anthropic_wire(
                        block, _TOOL_USE_BLOCK_SLOTS, "type", "id", "name", "input"
                    ),
                    "type": "tool_use",
                    "index": idx,
                    "id": block.get("id", ""),
                    "name": block.get("name", ""),
                    "arguments": json.dumps(block.get("input", {})),
                }
            )
        elif btype:
            blocks.append({"type": f"anthropic_{btype}", "index": idx, "data": dict(block)})
    usage = _anthropic_usage_from_raw(raw_result.get("usage"))
    stop_reason = raw_result.get("stop_reason")
    blocks.append(
        {
            "type": "metadata",
            "index": len(blocks),
            "usage": usage,
            "stop_reason": stop_reason,
            "data": dict(raw_result) if metadata_data is None else metadata_data,
        }
    )
    return {
        "message": {"role": "assistant", "blocks": blocks},
        "usage": usage,
        "stop_reason": stop_reason,
    }


def _buffered_unknown_delta(buffered: dict, index: int) -> dict:
    return {
        **buffered["extra_fields"],
        **remainder(buffered, "native_type", "start", "deltas", "extra_fields"),
        "type": "block_delta",
        "index": index,
        "block_type": f"anthropic_{buffered['native_type']}",
        "data": {"start": buffered["start"], "deltas": buffered["deltas"]},
    }


def native_stream_to_agency(raw_stream, *, metadata_block_index: int, on_error=None):
    """Translate raw Anthropic SSE (event_name, event_dict) pairs into Agency deltas."""
    usage_acc: dict = {}
    stop_reason = None
    tool_blocks: "dict[int, dict]" = {}
    unknown_blocks: "dict[int, dict]" = {}
    metadata_events: "list[dict]" = []

    for event_name, event in raw_stream:
        if not isinstance(event, dict):
            continue
        etype = event.get("type") or event_name
        event_extra = remainder(
            event, "type", "index", "content_block", "delta", "message", "usage"
        )
        if etype == "message_start":
            metadata_events.append({"event": "message_start", "data": event})
            message = event.get("message") or {}
            if isinstance(message, dict) and isinstance(message.get("usage"), dict):
                _merge_anthropic_usage(usage_acc, message["usage"])
        elif etype == "content_block_start":
            index = int(event.get("index", 0))
            block = event.get("content_block") or {}
            btype = block.get("type") if isinstance(block, dict) else None
            if btype == "text":
                extra = {
                    **event_extra,
                    **block_fields_from_anthropic_wire(block, (), "type", "text", "citations"),
                }
                if extra:
                    yield {
                        **extra,
                        "type": "block_delta",
                        "index": index,
                        "block_type": "text",
                        "text": block.get("text", ""),
                    }
            elif btype == "thinking":
                extra = {
                    **event_extra,
                    **block_fields_from_anthropic_wire(block, (), "type", "thinking", "signature"),
                }
                if extra:
                    yield {
                        **extra,
                        "type": "block_delta",
                        "index": index,
                        "block_type": "thinking",
                        "text": block.get("thinking", ""),
                        "signature": block.get("signature", ""),
                    }
            elif btype == "tool_use":
                tool_blocks[index] = {
                    "id": block.get("id", ""),
                    "name": block.get("name", ""),
                    "json_parts": [],
                    "extra_fields": {
                        **event_extra,
                        **block_fields_from_anthropic_wire(
                            block, _TOOL_USE_BLOCK_SLOTS, "type", "id", "name", "input"
                        ),
                    },
                }
            elif btype:
                unknown_blocks[index] = {
                    "native_type": btype,
                    "start": dict(block),
                    "deltas": [],
                    "extra_fields": dict(event_extra),
                }
        elif etype == "content_block_delta":
            index = int(event.get("index", 0))
            delta = event.get("delta") or {}
            kind = delta.get("type") if isinstance(delta, dict) else None
            if index in unknown_blocks:
                unknown_blocks[index]["deltas"].append(dict(delta))
                unknown_blocks[index]["extra_fields"].update(event_extra)
            elif kind == "text_delta":
                yield {
                    **event_extra,
                    **remainder(delta, "type", "text"),
                    "type": "block_delta",
                    "index": index,
                    "block_type": "text",
                    "text": delta.get("text", ""),
                }
            elif kind == "thinking_delta":
                yield {
                    **event_extra,
                    **remainder(delta, "type", "thinking"),
                    "type": "block_delta",
                    "index": index,
                    "block_type": "thinking",
                    "text": delta.get("thinking", ""),
                }
            elif kind == "signature_delta":
                yield {
                    **event_extra,
                    **remainder(delta, "type", "signature"),
                    "type": "block_delta",
                    "index": index,
                    "block_type": "thinking",
                    "signature": delta.get("signature", ""),
                }
            elif kind == "input_json_delta":
                block = tool_blocks.get(index)
                if block is not None:
                    block["json_parts"].append(delta.get("partial_json") or "")
                    block["extra_fields"].update(event_extra)
                    block["extra_fields"].update(remainder(delta, "type", "partial_json"))
                else:
                    metadata_events.append({"event": "content_block_delta", "data": event})
            elif kind == "citations_delta":
                yield {
                    **event_extra,
                    **remainder(delta, "type", "citation"),
                    "type": "block_delta",
                    "index": index,
                    "block_type": "text",
                    "citations": [delta.get("citation")],
                }
            else:
                metadata_events.append({"event": "content_block_delta", "data": event})
        elif etype == "content_block_stop":
            index = int(event.get("index", 0))
            block = tool_blocks.pop(index, None)
            if block is not None:
                yield {
                    **block["extra_fields"],
                    **event_extra,
                    "type": "block_delta",
                    "index": index,
                    "block_type": "tool_use",
                    "id": block["id"],
                    "name": block["name"],
                    "arguments": "".join(block["json_parts"]),
                }
            unknown = unknown_blocks.pop(index, None)
            if unknown is not None:
                unknown["extra_fields"].update(event_extra)
                yield _buffered_unknown_delta(unknown, index)
        elif etype == "message_delta":
            if isinstance(event.get("usage"), dict):
                _merge_anthropic_usage(usage_acc, event["usage"])
            delta = event.get("delta") or {}
            if isinstance(delta, dict) and delta.get("stop_reason") is not None:
                stop_reason = delta["stop_reason"]
            metadata_events.append({"event": "message_delta", "data": event})
        elif etype == "error":
            if on_error is not None:
                raise on_error(event)
            raise RuntimeError(f"Anthropic SSE stream error: {event}")

    for index in sorted(tool_blocks):
        block = tool_blocks[index]
        print(
            f"[agllm] WARNING: tool_use block {block['name']!r} "
            f"(id={block['id']}) truncated mid-stream (likely hit max_tokens) "
            f"— flushing partial arguments instead of dropping the call"
        )
        yield {
            **block["extra_fields"],
            "type": "block_delta",
            "index": index,
            "block_type": "tool_use",
            "id": block["id"],
            "name": block["name"],
            "arguments": "".join(block["json_parts"]),
        }
    for index in sorted(unknown_blocks):
        yield _buffered_unknown_delta(unknown_blocks[index], index)

    usage = _anthropic_usage_from_raw(usage_acc)
    yield {
        "type": "block_delta",
        "index": metadata_block_index,
        "block_type": "metadata",
        "data": {
            "usage": usage,
            "stop_reason": stop_reason,
            "raw_events": metadata_events,
        },
    }
    yield {"type": "usage", "usage": usage, "stop_reason": stop_reason}

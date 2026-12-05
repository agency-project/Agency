"""Preserve Claude's native request while keeping its blocks patchable."""

from __future__ import annotations

import copy
import json

from .message_store import with_tool_schema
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
    safe_headers = {
        k.lower(): v
        for k, v in (headers or {}).items()
        if k.lower()
        not in {
            "authorization",
            "proxy-authorization",
            "cookie",
            "set-cookie",
            "x-api-key",
            "anthropic-api-key",
            "openai-organization",
            "openai-project",
            "x-amz-security-token",
            "x-amz-date",
            "host",
            "content-length",
            "transfer-encoding",
            "connection",
            # Hop framing, not payload: the SDK sets its own (an inbound
            # copy merges into "application/json, application/json").
            "content-type",
            "content-encoding",
        }
    }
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

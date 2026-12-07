"""OpenAI Chat Completions seam shared by harnesses that speak that protocol.

The translation is protocol-level, not harness-level: any CLI pointed at
Agency's passthrough route with an OpenAI-compatible provider needs exactly
this `/v1/chat/completions` endpoint and the same block mapping.
"""

from __future__ import annotations

import anyio
import json
import time
import uuid

from fastapi import Request

from ...llm.message_store import request_envelope_parts, with_tool_schema
from ...llm.portable_content import BLOCK_BOOKKEEPING_FIELDS, block_remainder, remainder
from ..common import extract_bearer_token
from .streaming import start_streaming_response, stream_response, upstream_error
from ...native_harness.usage import prompt_tokens

CHAT_KEEPALIVE_FRAME = ": keepalive\n\n"


def chat_error_frame(exc: BaseException) -> str:
    message, _status, transient = upstream_error(exc)
    error = {"message": message, "type": "upstream_error", "transient": transient}
    return f"data: {json.dumps({'error': error})}\n\n"


_STOP_REASON_TO_OPENAI = {
    "end_turn": "stop",
    "tool_use": "tool_calls",
    "max_tokens": "length",
    "pause_turn": "stop",
}


def _stop_reason_to_openai(stop_reason: "str | None") -> "str | None":
    return _STOP_REASON_TO_OPENAI.get(stop_reason, stop_reason)


_CHATCOMPLETIONS_TYPE_PREFIX = "openai_chatcompletions_"


def _chatcompletions_native_block_type(native_type: str) -> str:
    return f"{_CHATCOMPLETIONS_TYPE_PREFIX}{native_type}"


def _flatten_unknown_data(data):
    fragments = data if isinstance(data, list) else [data]
    merged = None
    for fragment in fragments:
        if isinstance(fragment, dict) and ("start" in fragment or "deltas" in fragment):
            flat = dict(fragment.get("start") or {})
            for delta in fragment.get("deltas") or []:
                if not isinstance(delta, dict):
                    continue
                for k, v in delta.items():
                    if isinstance(v, str) and isinstance(flat.get(k), str):
                        flat[k] += v
                    else:
                        flat[k] = v
            fragment = flat
        if merged is None:
            merged = fragment
        elif isinstance(merged, str) and isinstance(fragment, str):
            merged += fragment
        else:
            merged = fragment
    return merged


def _drop_null_values(value):
    """Recursively drop null-valued fields. A null is the SDK's placeholder
    for "absent", not information: the OpenAI SDK's CompletionUsage carries
    accepted_prediction_tokens/audio_tokens/rejected_prediction_tokens as
    null, and strict clients (Grok's Rust serde types them u32) reject the
    whole frame on one null."""
    if isinstance(value, dict):
        return {k: _drop_null_values(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_drop_null_values(v) for v in value]
    return value


def _forward_usage(usage: "dict | None") -> dict:
    """Full copy of the usage dict, not a hand-picked subset, with the
    Chat Completions fields in OpenAI's convention: `prompt_tokens` is the
    whole prompt and `cached_tokens` a part of it. Grok compacts on
    `total_tokens`, OpenCode on prompt + completion, Kimi on prompt_tokens with
    top-level `cached_tokens` split out; an Anthropic-style `prompt_tokens`
    (cache reads left out) would hide most of a cached prompt from all three.
    Null-valued fields are dropped (see _drop_null_values)."""
    prompt = prompt_tokens(usage)
    usage = _drop_null_values(dict(usage or {}))
    completion = usage.get("completion_tokens", 0) or 0
    usage["prompt_tokens"] = prompt.total
    usage["completion_tokens"] = completion
    usage["total_tokens"] = prompt.total + completion
    if prompt.cache_read:
        usage["cached_tokens"] = prompt.cache_read
        usage["prompt_tokens_details"] = {"cached_tokens": prompt.cache_read}
    return usage


def merge_missing(target: dict, source: dict, *opaque: str) -> None:
    """Add to *target* what *source* holds and *target* lacks, in place, never
    replacing a value *target* has. Nested objects and lists of objects merge
    the same way, except the fields named in *opaque*, which are kept whole
    when *target* has them. Nulls are absent, not information."""
    for key, value in source.items():
        if value is None:
            continue
        if key not in target:
            target[key] = _drop_null_values(value)
        elif key in opaque:
            continue
        elif isinstance(target[key], dict) and isinstance(value, dict):
            merge_missing(target[key], value, *opaque)
        elif isinstance(target[key], list) and isinstance(value, list):
            for held, incoming in zip(target[key], value):
                if isinstance(held, dict) and isinstance(incoming, dict):
                    merge_missing(held, incoming, *opaque)


def provider_envelope_of(message: dict) -> dict:
    """Every field of the provider's whole raw response that is not a message
    block, as the metadata blocks carry it (a dict, or fragments of a stream)."""
    envelope: dict = {}
    for b in message.get("blocks", []):
        if b["type"] == "metadata":
            data = b.get("data")
            for fragment in data if isinstance(data, list) else [data]:
                if isinstance(fragment, dict):
                    merge_missing(envelope, fragment)
    return envelope


# Fields of a response or chunk choice that hold the message itself; the
# envelope never merges into them, the blocks already carry that content.
_CHOICE_CONTENT_FIELDS = ("message", "delta")


def carry_envelope(wire: dict, message: dict) -> None:
    """Add the provider-response envelope to a response or chunk payload
    without replacing any field the Chat Completions wire defines."""
    merge_missing(wire, provider_envelope_of(message), *_CHOICE_CONTENT_FIELDS)


# A wire field named like a slot of the Agency block it rides on is kept under
# the dialect-prefixed name, and restored under its own name on egress.
_BLOCK_SLOT_NAMES = ("type", "index", *BLOCK_BOOKKEEPING_FIELDS)
_TOOL_USE_SLOT_NAMES = (*_BLOCK_SLOT_NAMES, "id", "name", "arguments", "function_extra")


def _wire_fields_to_agency_block(fields: dict, *slots: str) -> dict:
    ridden = dict(fields)
    for slot in (*_BLOCK_SLOT_NAMES, *slots):
        if slot in ridden:
            ridden[_chatcompletions_native_block_type(slot)] = ridden.pop(slot)
    return ridden


def _restore_from_agency_block(fields: dict, *slots: str) -> dict:
    restored = dict(fields)
    for slot in slots:
        carried = _chatcompletions_native_block_type(slot)
        if carried in restored:
            restored[slot] = restored.pop(carried)
    return restored


def tool_use_block_to_agency(call: dict, index: int, *, legacy_function_call: bool = False) -> dict:
    """The Agency tool_use block of a Chat Completions tool_call object, or of
    the legacy function_call object (*call* is then the function itself).
    Every field of the call rides on the block; the fields of its function
    object other than name and arguments ride in ``function_extra``."""
    if legacy_function_call:
        function, extra, call_id = call, {}, ""
    else:
        function = call.get("function") or {}
        extra = remainder(call, "id", "index", "function")
        if extra.get("type") == "function":
            del extra["type"]
        call_id = call.get("id", "")
    block = {
        **_wire_fields_to_agency_block(extra, *_TOOL_USE_SLOT_NAMES),
        "type": "tool_use",
        "index": index,
        "id": call_id,
        "name": function.get("name", ""),
        "arguments": function.get("arguments", "{}"),
    }
    function_extra = remainder(function, "name", "arguments")
    if function_extra:
        block["function_extra"] = function_extra
    return block


def chat_tool_call_of(block: dict) -> dict:
    """The Chat Completions tool_call object of an Agency tool_use block: the
    block's remaining fields ride on it under their own names, and
    ``function_extra`` goes back inside ``function``. Nulls are absent."""
    extra = {
        key: value
        for key, value in block_remainder(
            block, "type", "id", "name", "arguments", "function_extra"
        ).items()
        if value is not None
    }
    call = {"type": "function", **_restore_from_agency_block(extra, *_TOOL_USE_SLOT_NAMES)}
    call["id"] = block["id"]
    call["function"] = {
        **(block.get("function_extra") or {}),
        "name": block["name"],
        "arguments": block.get("arguments", "{}"),
    }
    return call


def content_block_message_fields(block: dict) -> dict:
    """The fields of a text or thinking block beyond the ones translated into
    the message's content, reasoning and signature, to ride on the message (or
    streamed delta) under their own names. Nulls are absent."""
    consumed = ("type", "text", "signature") if block["type"] == "thinking" else ("type", "text")
    return {
        key: value for key, value in block_remainder(block, *consumed).items() if value is not None
    }


# Message fields translated into blocks of their own; every other field of a
# message rides as a prefixed catch-all block.
_CONSUMED_MESSAGE_FIELDS = (
    "role",
    "content",
    "tool_calls",
    "function_call",
    "reasoning_content",
    "reasoning_signature",
)


def chat_message_blocks_to_agency(message: dict) -> "list[dict]":
    """The Agency blocks of one non-tool Chat Completions message."""
    blocks: "list[dict]" = []
    reasoning = message.get("reasoning_content")
    signature = message.get("reasoning_signature")
    # Unsigned reasoning stays in history; llm/anthropic.py drops it for Claude.
    if reasoning or signature:
        thinking = {"type": "thinking", "index": 0, "text": reasoning or ""}
        if signature:
            thinking["signature"] = signature
        blocks.append(thinking)
    content = message.get("content")
    if isinstance(content, str):
        if content:
            blocks.append({"type": "text", "index": len(blocks), "text": content})
    elif isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            ptype = part.get("type")
            if ptype == "text":
                blocks.append(
                    {
                        **_wire_fields_to_agency_block(remainder(part, "type", "text"), "text"),
                        "type": "text",
                        "index": len(blocks),
                        "text": part.get("text", ""),
                    }
                )
            else:
                blocks.append(
                    {
                        "type": _chatcompletions_native_block_type(ptype),
                        "index": len(blocks),
                        "data": part,
                    }
                )
    for call in message.get("tool_calls") or []:
        blocks.append(tool_use_block_to_agency(call, len(blocks)))
    function_call = message.get("function_call")
    if function_call:
        blocks.append(
            tool_use_block_to_agency(function_call, len(blocks), legacy_function_call=True)
        )
    for field, value in remainder(message, *_CONSUMED_MESSAGE_FIELDS).items():
        if value is None:
            continue
        blocks.append(
            {
                "type": _chatcompletions_native_block_type(field),
                "index": len(blocks),
                "data": value,
            }
        )
    return blocks


class ChatCompletionsProtocol:
    """Mixin supplying the Chat Completions route and its block mapping."""

    def register(self, app, router) -> None:
        from fastapi.responses import JSONResponse

        @app.post("/v1/chat/completions")
        async def chat_completions(request: Request):
            token = extract_bearer_token(request)
            if not token or not router.validate_token(token):
                return JSONResponse(
                    {"error": {"message": "unknown or missing bearer token"}}, status_code=401
                )
            body = await request.json()
            model = router.resolve_model(token)
            agency_context = self._format_context_harness_to_agency(
                body, request.headers, request.query_params
            )
            if body.get("stream"):
                frames = stream_response(
                    router,
                    token,
                    agency_context,
                    model,
                    self._format_agency_stream_to_harness,
                    keepalive_frame=CHAT_KEEPALIVE_FRAME,
                    keepalive_s=self.agconfig.harness_adapter.stream_keepalive_s,
                    error_frame=chat_error_frame,
                )
                return await start_streaming_response(request, frames)
            agency_response = await anyio.to_thread.run_sync(router.dispatch, token, agency_context)
            return JSONResponse(self._format_context_agency_to_harness(agency_response, model))

    @staticmethod
    def _tool_result_block_to_agency(message: dict) -> dict:
        """One agency tool_result block from a Chat Completions tool message.

        Multipart tool output (image parts and other structured content) is
        kept as raw_content, rather than flattened to text alone."""
        content = message.get("content")
        tool_result_block = {
            **_wire_fields_to_agency_block(
                remainder(message, "role", "content", "tool_call_id"), "text", "raw_content"
            ),
            "type": "tool_result",
            "index": 0,
            "tool_call_id": message.get("tool_call_id", ""),
            "text": "",
        }
        if isinstance(content, str):
            tool_result_block["text"] = content
        elif isinstance(content, list):
            text_parts = []
            # A part the flattened text cannot stand for -- not text, or text
            # with fields beside it -- keeps the whole list as raw_content. A
            # cache marker is the exception: it rides on the block itself.
            content_rides_whole = False
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    text_parts.append(part.get("text", ""))
                    beside_text = remainder(part, "type", "text", "cache_control")
                    if "cache_control" in part:
                        tool_result_block["cache_control"] = part["cache_control"]
                    content_rides_whole = content_rides_whole or bool(beside_text)
                else:
                    content_rides_whole = True
            tool_result_block["text"] = "".join(text_parts)
            if content_rides_whole:
                tool_result_block.pop("cache_control", None)
                tool_result_block["raw_content"] = content
        return tool_result_block

    def _format_context_harness_to_agency(
        self, raw_request: dict, headers=None, query_params=None
    ) -> dict:

        messages: "list[dict]" = []
        for m in raw_request.get("messages", []):
            role = m.get("role")
            if role == "tool":
                messages.append({"role": "tool", "blocks": [self._tool_result_block_to_agency(m)]})
                continue
            blocks = chat_message_blocks_to_agency(m)
            messages.append({"role": role, "blocks": blocks})

        extra, consumed, fwd_headers, query = request_envelope_parts(
            {k: v for k, v in raw_request.items() if k != "messages"},
            headers,
            query_params,
        )
        # The message-list fields are translated above; everything else rides
        # the envelope (tools/tool_choice consumed by the translation, the
        # rest as request_extra / request_consumed).
        extra = {k: v for k, v in extra.items() if k not in ("tools", "tool_choice", "messages")}
        return {
            "messages": with_tool_schema(
                messages,
                raw_request.get("tools"),
                raw_request.get("tool_choice"),
                extra or None,
                consumed or None,
                fwd_headers or None,
                query or None,
            )
        }

    def _format_context_agency_to_harness(self, agency_response: dict, model: str) -> dict:
        message = agency_response["message"]
        text_parts = []
        tool_calls = []
        reasoning_parts = []
        signature_parts = []
        for b in message.get("blocks", []):
            if b["type"] == "text":
                text_parts.append(b["text"])
            elif b["type"] == "thinking":
                # .get: a thinking block can be signature-only (a reasoning
                # item whose encrypted content arrived but whose summary is
                # empty) -- no text key at all.
                reasoning_parts.append(b.get("text", ""))
                signature_parts.append(b.get("signature") or "")
            elif b["type"] == "tool_use":
                tool_calls.append(chat_tool_call_of(b))

        response_message = {"role": "assistant", "content": "".join(text_parts) or None}
        if tool_calls:
            response_message["tool_calls"] = tool_calls
        if reasoning_parts:
            response_message["reasoning_content"] = "".join(reasoning_parts)
        if "".join(signature_parts):
            response_message["reasoning_signature"] = "".join(signature_parts)
        for b in message.get("blocks", []):
            if b["type"] in ("text", "thinking"):
                merge_missing(response_message, content_block_message_fields(b))
        for b in message.get("blocks", []):
            if b["type"].startswith(_CHATCOMPLETIONS_TYPE_PREFIX):
                field = b["type"][len(_CHATCOMPLETIONS_TYPE_PREFIX) :]
                response_message[field] = _flatten_unknown_data(b.get("data"))

        response = {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": response_message,
                    "finish_reason": _stop_reason_to_openai(agency_response.get("stop_reason")),
                }
            ],
            "usage": _forward_usage(agency_response.get("usage")),
        }
        # Every provider envelope field this translation does not itself
        # replace rides under its own name, so unknown fields survive.
        carry_envelope(response, message)
        response.update(remainder(agency_response, "message", "usage", "stop_reason"))
        return response

    def _format_agency_stream_to_harness(self, agency_stream, model: str):
        chunk_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())

        def _chunk(
            delta: dict, finish_reason: "str | None" = None, final_item: "dict | None" = None
        ) -> str:
            payload = {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            }
            if final_item is not None:
                carry_envelope(payload, final_item["message"])
                merge_missing(
                    payload, remainder(final_item, "type", "message", "usage", "stop_reason")
                )
            return f"data: {json.dumps(payload)}\n\n"

        for item in agency_stream:
            if item["type"] == "delta":
                # A redirect can replace this draft. SSE cannot retract text;
                # publish the authoritative message after the host checkpoint.
                continue

            tool_call_index = 0
            for b in item["message"].get("blocks", []):
                if b["type"] == "text":
                    yield _chunk({**content_block_message_fields(b), "content": b.get("text", "")})
                elif b["type"] == "tool_use":
                    yield _chunk(
                        {"tool_calls": [{**chat_tool_call_of(b), "index": tool_call_index}]}
                    )
                    tool_call_index += 1
                elif b["type"] == "thinking":
                    # .get: a signature-only thinking block has no text key.
                    yield _chunk(
                        {**content_block_message_fields(b), "reasoning_content": b.get("text", "")}
                    )
                    if b.get("signature"):
                        yield _chunk({"reasoning_signature": b["signature"]})
                elif b["type"].startswith(_CHATCOMPLETIONS_TYPE_PREFIX):
                    field = b["type"][len(_CHATCOMPLETIONS_TYPE_PREFIX) :]
                    yield _chunk({field: _flatten_unknown_data(b.get("data"))})

            yield _chunk(
                {},
                finish_reason=_stop_reason_to_openai(item.get("stop_reason")),
                final_item=item,
            )

            usage_payload = {
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [],
                "usage": _forward_usage(item.get("usage")),
            }
            yield f"data: {json.dumps(usage_payload)}\n\n"
            yield "data: [DONE]\n\n"
            return

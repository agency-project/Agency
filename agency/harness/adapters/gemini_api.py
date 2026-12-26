"""Gemini API (``generateContent``) seam for harnesses that speak Google's protocol.

Like `openai_chat_completions`, the translation is protocol-level: a CLI whose
Gemini client is pointed at Agency's gateway (``GOOGLE_GEMINI_BASE_URL``) sends
``POST /v1beta/models/<model>:streamGenerateContent`` (or ``:generateContent``)
with its API key in ``x-goog-api-key``; that key is the attempt's bearer token.

Agency blocks map onto Gemini parts as follows:

* ``text`` <-> ``{"text"}``; ``thinking`` <-> ``{"text", "thought": true}``.
* ``tool_use`` <-> ``{"functionCall": {"id", "name", "args"}}``.
* ``tool_result`` <-> ``{"functionResponse": {"id", "name", "response"}}``, as
  one ``tool`` message per response.
* A block's opaque ``signature`` travels as the part's ``thoughtSignature``:
  a real Gemini signature is wire-form base64 that does not decode as UTF-8
  text, kept as-is in both directions; a human-readable one (test fixtures)
  is base64 of its UTF-8 text instead, so either comes back exactly as it
  left.
* Any other part kind is kept as a ``gemini_<kind>`` block and replayed verbatim.
"""

from __future__ import annotations

import anyio
import base64
import copy
import binascii
import json
import uuid
from functools import partial

from fastapi import Request

from ...llm.message_store import request_envelope_parts, with_tool_schema
from ...llm.portable_content import (
    BLOCK_BOOKKEEPING_FIELDS,
    block_remainder,
    foreign_block_fields_from_agency,
    provider_envelope,
    remainder,
)
from ..common import extract_bearer_token
from ...native_harness.usage import prompt_tokens
from .streaming import start_streaming_response, stream_response, upstream_error

# Google's Go SDK rejects SSE comment lines ("invalid stream chunk: : keepalive"),
# so an idle stream is kept open with an empty response chunk instead.
GEMINI_KEEPALIVE_FRAME = 'data: {"candidates": []}\r\n\r\n'
_NATIVE_PREFIX = "gemini_"
_KNOWN_PART_KEYS = {"text", "thought", "thoughtSignature", "functionCall", "functionResponse"}

# Slots of the Agency blocks this seam builds. A part field named like one of
# them rides under the dialect's prefix and is restored on the way back.
_BLOCK_SLOTS = ("type", "index", "signature", "function_extra", *BLOCK_BOOKKEEPING_FIELDS)
_TEXT_BLOCK_SLOTS = (*_BLOCK_SLOTS, "text")
_TOOL_USE_BLOCK_SLOTS = (*_BLOCK_SLOTS, "id", "name", "arguments")
_TOOL_RESULT_BLOCK_SLOTS = (*_BLOCK_SLOTS, "tool_call_id", "text", "raw_content")
# Agency block types a Gemini part can stand for; any other block rides as a
# response field instead of being dropped.
_PART_BLOCK_TYPES = ("text", "thinking", "tool_use", "metadata")


def _block_fields_from_part(part: dict, slots, *consumed: str) -> dict:
    """Every field of a Gemini part the translation does not consume, ready to
    ride on an Agency block under its own name."""
    fields = {}
    for name, value in remainder(part, *consumed).items():
        fields[_NATIVE_PREFIX + name if name in slots else name] = value
    return copy.deepcopy(fields)


def _part_fields_from_agency_block(block: dict, slots, *consumed: str) -> dict:
    """The reverse: the fields of an Agency block that ride on a Gemini part,
    a collision-renamed field restored to its wire name."""
    fields = {}
    for name, value in block_remainder(block, *consumed).items():
        bare = name[len(_NATIVE_PREFIX) :]
        fields[bare if name.startswith(_NATIVE_PREFIX) and bare in slots else name] = value
    return copy.deepcopy(fields)


def _function_object_extra(function: dict, *consumed: str) -> dict:
    """The fields of a part's functionCall or functionResponse beyond the ones
    the Agency block holds, in the slot every dialect carries them in."""
    extra = copy.deepcopy(remainder(function, *consumed))
    return {"function_extra": extra} if extra else {}


_FINISH_REASON = {"max_tokens": "MAX_TOKENS", "refusal": "SAFETY"}

_FUNCTION_CALLING_MODE = {"AUTO": "auto", "ANY": "required", "NONE": "none"}

# Request fields the translation reads as content; every other body field rides
# the envelope.
_TRANSLATED_REQUEST_FIELDS = {
    "contents",
    "systemInstruction",
    "system_instruction",
    "tools",
    "toolConfig",
    "tool_config",
}
# Gemini-only request settings with no equivalent on any other wire: recorded
# as consumed originals instead of riding to a backend that would reject them.
_GEMINI_ONLY_REQUEST_FIELDS = {
    "generationConfig",
    "safetySettings",
    "cachedContent",
    "labels",
    "serviceTier",
}
# Transport and credential query parameters of the route itself.
_ROUTE_QUERY_PARAMS = {"key", "alt"}


def gemini_error_frame(exc: BaseException) -> str:
    message, status, _transient = upstream_error(exc)
    error = {"code": status, "message": message, "status": "UNAVAILABLE"}
    return f"data: {json.dumps({'error': error})}\r\n\r\n"


# What a Gemini client sends back for a call that came with no signature.
_PLACEHOLDER_SIGNATURE = "skip_thought_signature_validator"


def _decode_signature(value) -> "str | None":
    if not isinstance(value, str) or value == _PLACEHOLDER_SIGNATURE:
        return None
    try:
        return base64.b64decode(value, validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError):
        # Not one of ours (e.g. a real Gemini signature): keep it as sent.
        return value


def _encode_signature(value) -> "str | None":
    if not isinstance(value, str) or not value:
        return None
    try:
        # Already the wire's own base64 (a real signature _decode_signature
        # could not meaningfully decode and kept as sent, above): used
        # as-is -- re-encoding it here would double-encode it, which Google
        # then rejects as "Corrupted thought signature" rather than missing.
        base64.b64decode(value, validate=True)
        return value
    except binascii.Error:
        return base64.b64encode(value.encode("utf-8")).decode("ascii")


def _lower_schema_types(schema):
    """Gemini's OpenAPI-style ``parameters`` spell types in upper case
    (``"STRING"``); JSON Schema, which every backend expects, does not."""
    if isinstance(schema, dict):
        out = {}
        for key, value in schema.items():
            if key == "type" and isinstance(value, str):
                out[key] = value.lower()
            else:
                out[key] = _lower_schema_types(value)
        return out
    if isinstance(schema, list):
        return [_lower_schema_types(item) for item in schema]
    return schema


def _gemini_tools_to_agency(tools) -> "tuple[list[dict] | None, dict]":
    """Agency's neutral tool list for the harness's tools, and the consumed
    originals: an entry with no function declarations (a built-in such as
    googleSearch) has no neutral form at all, so the original list stays on
    record rather than being dropped."""
    converted = []
    every_entry_translated = True
    for tool in tools or []:
        declarations = tool.get("functionDeclarations") if isinstance(tool, dict) else None
        if not declarations:
            every_entry_translated = False
            continue
        # What a tools entry says beside its declarations (a built-in tool such
        # as googleSearch, and anything added later) rides on its functions.
        entry_fields = remainder(tool, "functionDeclarations")
        for decl in declarations:
            if "parametersJsonSchema" in decl:
                parameters = decl["parametersJsonSchema"]
            else:
                parameters = _lower_schema_types(decl.get("parameters"))
            # Every declaration field the translation does not read rides along.
            function = {
                key: value
                for key, value in decl.items()
                if key not in ("parametersJsonSchema", "parameters")
            }
            function["name"] = decl.get("name", "")
            function["description"] = decl.get("description", "")
            function["parameters"] = parameters or {"type": "object", "properties": {}}
            converted_tool = {"type": "function", "function": function}
            if entry_fields:
                converted_tool["gemini_tool_fields"] = copy.deepcopy(entry_fields)
            converted.append(converted_tool)
    consumed_originals = {} if every_entry_translated else {"tools": copy.deepcopy(tools)}
    return converted or None, consumed_originals


def _gemini_tool_choice_to_agency(tool_config) -> "tuple[object, dict]":
    """Agency's neutral tool_choice for the harness's toolConfig, and what the
    neutral form cannot hold: the rest rides in the request envelope under this
    dialect's own name, so a backend speaking the dialect sends it back and
    nothing is lost."""
    config = (tool_config or {}).get("functionCallingConfig") or {}
    fields = {
        **copy.deepcopy(remainder(tool_config or {}, "functionCallingConfig")),
        **copy.deepcopy(remainder(config, "mode")),
    }
    mode = _FUNCTION_CALLING_MODE.get(str(config.get("mode", "")).upper())
    names = config.get("allowedFunctionNames") or []
    choice = mode
    if mode == "required" and len(names) == 1:
        # The one-name form is exactly Agency's named-function tool_choice.
        fields.pop("allowedFunctionNames", None)
        choice = {"type": "function", "function": {"name": names[0]}}
    envelope_fields = {f"{_NATIVE_PREFIX}tool_choice_fields": fields} if fields else {}
    return choice, envelope_fields


def _response_text(response) -> str:
    """A function's result as the text a tool result carries."""
    if isinstance(response, dict):
        for key in ("output", "result", "content"):
            if set(response) == {key} and isinstance(response[key], str):
                return response[key]
    if isinstance(response, str):
        return response
    return json.dumps(response)


def _response_content(response, parts) -> dict:
    """The content of a tool result: its text or, when the function also returned
    media (*parts*), the text and the media as raw_content."""
    text = _response_text(response)
    if not parts:
        return {"text": text}
    media = [_media_part_to_agency(p) for p in (parts if isinstance(parts, list) else [parts])]
    return {"raw_content": [{"type": "text", "text": text}, *media]}


def _media_part_to_agency(part) -> dict:
    """An image or PDF a function returned as Agency's own block; anything else
    whole, under its Gemini name."""
    inline = part.get("inlineData") if isinstance(part, dict) else None
    media_type = inline.get("mimeType") if isinstance(inline, dict) else None
    if isinstance(media_type, str) and isinstance(inline.get("data"), str):
        kind = "document" if media_type == "application/pdf" else media_type.partition("/")[0]
        if kind in ("image", "document"):
            block = {"type": kind, "media_type": media_type, "data": inline["data"]}
            native = copy.deepcopy(remainder(part, "inlineData"))
            nested = copy.deepcopy(remainder(inline, "mimeType", "data"))
            if nested:
                native["inlineData"] = nested
            if native:
                block.update(native_dialect="gemini", native_fields=native)
            return block
    kind = next((k for k in part), "part") if isinstance(part, dict) else "part"
    return {"type": f"{_NATIVE_PREFIX}{kind}", "data": copy.deepcopy(part)}


def _usage_to_gemini(usage: "dict | None", scale: float = 1.0) -> dict:
    """Gemini's ``usageMetadata``: ``promptTokenCount`` is the whole prompt (cache
    reads included, whatever convention the backend reported in) and
    ``cachedContentTokenCount`` a part of it, which is what the CLI budgets on.
    *scale* multiplies the prompt counts (see ``_usage_scale``)."""
    usage = usage or {}
    prompt = prompt_tokens(usage)
    output = usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
    total = round(prompt.total * scale)
    meta = {
        "promptTokenCount": total,
        "candidatesTokenCount": output,
        "totalTokenCount": total + output,
    }
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if reasoning:
        meta["thoughtsTokenCount"] = reasoning
    if prompt.cache_read:
        meta["cachedContentTokenCount"] = round(prompt.cache_read * scale)
    return meta


def _response_envelope(message: dict) -> dict:
    """The provider's response fields and the blocks no Gemini part can stand
    for, to ride on the response."""
    return {
        **provider_envelope(message),
        **foreign_block_fields_from_agency(message, *_PART_BLOCK_TYPES, own_prefix=_NATIVE_PREFIX),
    }


class GeminiApiProtocol:
    """Mixin supplying the Gemini ``generateContent`` routes and their block mapping."""

    def register(self, app, router) -> None:
        from fastapi.responses import JSONResponse

        self._context_limits = {}

        async def generate(request: Request, target: str):
            token = (
                request.headers.get("x-goog-api-key")
                or request.query_params.get("key")
                or extract_bearer_token(request)
            )
            if not token or not router.validate_token(token):
                return JSONResponse(
                    {"error": {"code": 401, "message": "unknown or missing API key"}},
                    status_code=401,
                )
            target_model, _, method = target.rpartition(":")
            body = await request.json()
            if method == "countTokens":
                # No backend counts Gemini tokens for us; the CLI only budgets
                # with this, so a size estimate is enough.
                return JSONResponse({"totalTokens": max(1, len(json.dumps(body)) // 4)})
            if method not in ("generateContent", "streamGenerateContent"):
                return JSONResponse(
                    {"error": {"code": 404, "message": f"unsupported method {method!r}"}},
                    status_code=404,
                )
            model = router.resolve_model(token)
            local = self._local_response(body, target_model, model)
            if local is not None:
                return _local_reply(local, model, stream=method == "streamGenerateContent")
            agency_context = self._format_context_harness_to_agency(
                body, request.headers, request.query_params
            )
            if token not in self._context_limits:
                self._context_limits[token] = await anyio.to_thread.run_sync(
                    router.context_limit, token
                )
            scale = self._usage_scale(self._context_limits[token])
            if method == "streamGenerateContent":
                frames = stream_response(
                    router,
                    token,
                    agency_context,
                    model,
                    partial(self._format_agency_stream_to_harness, usage_scale=scale),
                    keepalive_frame=GEMINI_KEEPALIVE_FRAME,
                    keepalive_s=self.agconfig.harness_adapter.stream_keepalive_s,
                    error_frame=gemini_error_frame,
                )
                return await start_streaming_response(request, frames)
            agency_response = await anyio.to_thread.run_sync(router.dispatch, token, agency_context)
            return JSONResponse(
                self._format_context_agency_to_harness(agency_response, model, usage_scale=scale)
            )

        for version in ("v1beta", "v1"):
            app.add_api_route(f"/{version}/models/{{target:path}}", generate, methods=["POST"])

    # Token budget per attempt token; the model's limit does not change.
    _context_limits: "dict[str, int | None]"

    def _usage_scale(self, context_limit: "int | None") -> float:
        """The factor applied to the prompt counts reported to the CLI. A CLI
        that compacts at a fixed count of its own gets counts scaled so that
        it compacts at the same share of the real limit as the others."""
        return 1.0

    def _local_response(
        self, raw_request: dict, target_model: str, agent_model: "str | None"
    ) -> "list[dict] | None":
        """Parts to answer a CLI's auxiliary request with, without a model call;
        None (the default) sends the request to the agent's backend.
        *target_model* is the model the CLI addressed, *agent_model* the Agency
        model the agent runs on."""
        return None

    def _format_context_harness_to_agency(
        self, raw_request: dict, headers=None, query_params=None
    ) -> dict:
        messages: "list[dict]" = []
        system_key = next(
            (key for key in ("systemInstruction", "system_instruction") if key in raw_request), None
        )
        system = raw_request.get(system_key) if system_key else None
        if isinstance(system, dict):
            blocks: "list[dict]" = []
            for part in system.get("parts") or []:
                blocks.append(self._part_block_to_agency(part, len(blocks)))
            if blocks:
                messages.append(
                    {
                        **copy.deepcopy(remainder(system, "parts", "role")),
                        "role": "system",
                        "blocks": blocks,
                    }
                )

        # Calls without an id are answered by name, in order.
        unanswered: "dict[str, list[str]]" = {}
        for content_index, content in enumerate(raw_request.get("contents") or []):
            role = "assistant" if content.get("role") == "model" else "user"
            message_fields = copy.deepcopy(remainder(content, "role", "parts"))
            blocks: "list[dict]" = []
            for position, part in enumerate(content.get("parts") or []):
                if not isinstance(part, dict):
                    continue
                if "functionCall" in part:
                    call = part["functionCall"] or {}
                    call_id = call.get("id") or f"call_{content_index}_{position}"
                    unanswered.setdefault(call.get("name", ""), []).append(call_id)
                    block = {
                        **_block_fields_from_part(
                            part, _TOOL_USE_BLOCK_SLOTS, "functionCall", "thoughtSignature"
                        ),
                        **_function_object_extra(call, "id", "name", "args"),
                        "type": "tool_use",
                        "index": len(blocks),
                        "id": call_id,
                        "name": call.get("name", ""),
                        "arguments": json.dumps(call.get("args") or {}),
                    }
                elif "functionResponse" in part:
                    response = part["functionResponse"] or {}
                    name = response.get("name", "")
                    call_id = response.get("id")
                    pending = unanswered.get(name) or []
                    if call_id in pending:
                        pending.remove(call_id)
                    elif not call_id:
                        call_id = pending.pop(0) if pending else f"call_{content_index}_{position}"
                    messages.append(
                        {
                            **message_fields,
                            "role": "tool",
                            "blocks": [
                                {
                                    **_block_fields_from_part(
                                        part,
                                        _TOOL_RESULT_BLOCK_SLOTS,
                                        "functionResponse",
                                        "thoughtSignature",
                                    ),
                                    **_function_object_extra(
                                        response, "id", "name", "response", "parts"
                                    ),
                                    "type": "tool_result",
                                    "index": 0,
                                    "tool_call_id": call_id,
                                    **_response_content(
                                        response.get("response"), response.get("parts")
                                    ),
                                }
                            ],
                        }
                    )
                    continue
                else:
                    block = self._part_block_to_agency(part, len(blocks))
                signature = _decode_signature(part.get("thoughtSignature"))
                # A part this seam does not model rides whole, signature and
                # all, so it needs no slot of its own.
                if signature and not block["type"].startswith(_NATIVE_PREFIX):
                    block["signature"] = signature
                blocks.append(block)
            if blocks:
                messages.append({**message_fields, "role": role, "blocks": blocks})

        translated = {"contents", "tools", "toolConfig", "tool_config"} | (
            {system_key} if system_key else set()
        )
        extra, consumed, fwd_headers, query = request_envelope_parts(
            remainder(raw_request, *translated),
            headers,
            remainder(dict(query_params or {}), *_ROUTE_QUERY_PARAMS),
        )
        for key in _GEMINI_ONLY_REQUEST_FIELDS & extra.keys():
            consumed[key] = extra.pop(key)
        tool_config = raw_request.get("toolConfig") or raw_request.get("tool_config")
        tool_choice, tool_choice_fields = _gemini_tool_choice_to_agency(tool_config)
        tools, consumed_tools = _gemini_tools_to_agency(raw_request.get("tools"))
        consumed.update(consumed_tools)
        return {
            "messages": with_tool_schema(
                messages,
                tools,
                tool_choice,
                extra or None,
                consumed or None,
                fwd_headers or None,
                query or None,
                tool_choice_fields or None,
            )
        }

    @staticmethod
    def _part_block_to_agency(part: dict, index: int) -> dict:
        """One Agency block for a Gemini part that is not a function call or
        response: text, the model's own thinking, or a part kind this seam does
        not model, which rides whole."""
        if not isinstance(part, dict):
            return {"type": f"{_NATIVE_PREFIX}part", "index": index, "data": part}
        if "text" in part:
            thought = part.get("thought")
            consumed = ("text", "thoughtSignature") + (("thought",) if thought else ())
            return {
                **_block_fields_from_part(part, _TEXT_BLOCK_SLOTS, *consumed),
                "type": "thinking" if thought else "text",
                "index": index,
                "text": part.get("text") or "",
            }
        kind = next((k for k in part if k not in _KNOWN_PART_KEYS), "part")
        return {
            "type": f"{_NATIVE_PREFIX}{kind}",
            "index": index,
            "data": copy.deepcopy(part),
        }

    def _parts_from_agency(self, message: dict) -> "list[dict]":
        parts = []
        for b in message.get("blocks", []):
            kind = b.get("type")
            if kind in ("text", "thinking"):
                part = {
                    **_part_fields_from_agency_block(
                        b, _TEXT_BLOCK_SLOTS, "type", "text", "signature"
                    ),
                    "text": b.get("text", ""),
                }
                if kind == "thinking":
                    part["thought"] = True
            elif kind == "tool_use":
                try:
                    args = json.loads(b.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                if not isinstance(args, dict):
                    args = {"value": args}
                part = {
                    **_part_fields_from_agency_block(
                        b,
                        _TOOL_USE_BLOCK_SLOTS,
                        "type",
                        "id",
                        "name",
                        "arguments",
                        "signature",
                        "function_extra",
                    ),
                    "functionCall": {
                        **copy.deepcopy(b.get("function_extra") or {}),
                        "id": b.get("id", ""),
                        "name": b.get("name", ""),
                        "args": args,
                    },
                }
            elif isinstance(kind, str) and kind.startswith(_NATIVE_PREFIX):
                data = b.get("data")
                if isinstance(data, dict):
                    parts.append(copy.deepcopy(data))
                continue
            else:
                # No Gemini part stands for this block; it rides as a response
                # field instead (see _response_envelope).
                continue
            signature = _encode_signature(b.get("signature"))
            if not signature:
                # No signature under this dialect's own slot: a Chat
                # Completions-speaking backend's own ingress (openai.py)
                # names Gemini's continuity marker extra_content instead,
                # already in the wire's own base64 form -- used as-is, no
                # decode/encode round trip needed.
                signature = ((b.get("extra_content") or {}).get("google") or {}).get(
                    "thought_signature"
                )
            if signature:
                part["thoughtSignature"] = signature
            parts.append(part)
        return parts

    def _format_context_agency_to_harness(
        self, agency_response: dict, model: str, usage_scale: float = 1.0
    ) -> dict:
        message = agency_response["message"]
        response = {
            "candidates": [
                {
                    "content": {"role": "model", "parts": self._parts_from_agency(message)},
                    "finishReason": _FINISH_REASON.get(agency_response.get("stop_reason"), "STOP"),
                    "index": 0,
                }
            ],
            "usageMetadata": _usage_to_gemini(agency_response.get("usage"), usage_scale),
            "modelVersion": model,
            "responseId": uuid.uuid4().hex,
        }
        # The provider's own response fields, and the blocks no part stands
        # for, fill in what this response does not define.
        for key, value in _response_envelope(message).items():
            response.setdefault(key, value)
        for key, value in remainder(agency_response, "message", "usage", "stop_reason").items():
            response[key] = value
        return response

    def _format_agency_stream_to_harness(self, agency_stream, model: str, usage_scale: float = 1.0):
        for item in agency_stream:
            if item["type"] == "delta":
                # As with Chat Completions: a redirect can replace the draft,
                # so only the authoritative message is published.
                continue
            payload = self._format_context_agency_to_harness(item, model, usage_scale)
            yield f"data: {json.dumps(payload)}\r\n\r\n"
            return


def _local_reply(parts: "list[dict]", model: str, *, stream: bool):
    """A response the gateway makes up without a model call."""
    from fastapi.responses import JSONResponse, Response

    payload = {
        "candidates": [
            {"content": {"role": "model", "parts": parts}, "finishReason": "STOP", "index": 0}
        ],
        "usageMetadata": _usage_to_gemini(None),
        "modelVersion": model,
    }
    if stream:
        return Response(f"data: {json.dumps(payload)}\r\n\r\n", media_type="text/event-stream")
    return JSONResponse(payload)


__all__ = ["GeminiApiProtocol", "gemini_error_frame"]

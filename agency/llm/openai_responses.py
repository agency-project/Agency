"""OpenAI Responses API backend (provider="openai_responses").

An opt-in alternative to `.openai`'s Chat Completions backend. It exists for
models whose tool calling only works on /v1/responses: on Chat Completions,
GPT-6 models accept function tools only with reasoning_effort="none", and
GPT-6 Astra and GPT-6.1 Sol reject "none" outright -- so they cannot run an
agent there at all. On /v1/responses every GPT-6 model (Astra, Sol, GPT-6.1
Sol, Luna) can reason and call tools together.

The request stays stateless, exactly like the Chat Completions path: every
call carries the whole conversation, and store=False tells OpenAI to keep
nothing afterwards. Reasoning therefore has to travel inside the transcript:
each reasoning output item's `encrypted_content` becomes the Agency thinking
block's `signature` (tagged -- see ENCRYPTED_REASONING_TAG), and is sent back
as a reasoning input item next turn.
"""

from __future__ import annotations

import copy

from . import portable_content
from .agllm import ProviderResponseError, StreamInterruptedError, _warn_once
from .openai import _CHATCOMPLETIONS_TYPE_PREFIX, _OpenAICompatibleBackend, _serialize_sdk_object
from .responses_translator import (
    NATIVE_REQUEST,
    NativeRequest,
    native_result_to_agency,
    native_stream_to_agency,
    request_from_agency,
)
from .sse import RawSseStream, open_sse_stream

_RESPONSES_TYPE_PREFIX = "openai_responses_"
_METADATA_BLOCK_INDEX = 2**31 - 1  # reserved index, sorts after any real content-block index

# llmconfig fields the Chat Completions backend forwards that /v1/responses
# has no parameter for. Rejected up front rather than silently dropped, so a
# config never looks like it's doing something it isn't.
_UNSUPPORTED_LLM_FIELDS = (
    "frequency_penalty",
    "presence_penalty",
    "n",
    "stop",
    "logprobs",
    "seed",
    "top_k",
    "repetition_penalty",
    "min_p",
    "min_tokens",
    "guided_json",
    "guided_regex",
)

_CHAT_TOOL_CHOICE_STRINGS = ("auto", "required", "none")

# Prefixed to every encrypted_content this backend stores as a thinking
# block's signature. Opaque reasoning state is only valid for the provider
# that produced it: an Anthropic signature sent as encrypted_content (or the
# reverse) is a 400. The tag lives inside the opaque string, not beside it,
# because the string is the only part every harness echoes back verbatim --
# the Codex and Claude Code adapters rebuild thinking blocks from their own
# wire format and would drop any extra block field. Anthropic signatures are
# base64, so they can never start with this.
ENCRYPTED_REASONING_TAG = "openai_responses:"


def _responses_native_block_type(native_type: str) -> str:
    # Same prefix harness/adapters/codex.py uses, so an item this backend
    # can't translate still round-trips to a Responses-speaking harness.
    return f"{_RESPONSES_TYPE_PREFIX}{native_type}"


def _text_of(blocks: "list[dict]") -> str:
    return portable_content.text_of(blocks)


# ---------------------------------------------------------------------------
# Agency -> Responses request
# ---------------------------------------------------------------------------


def _reasoning_items_from_agency(block: dict) -> "list[dict]":
    # No "id" (the block's responses_item_id stays unused too): with
    # store=False the API checks encrypted_content against the
    # id when one is given, and a mismatched one is a 400 ("Encrypted content
    # item_id did not match"). Harness adapters mint their own reasoning ids
    # (codex.py sends Codex "rs_<uuid>"), so the only safe choice is to omit
    # it -- which the API accepts.
    #
    # One thinking block can carry several reasoning items' state: harness
    # adapters that speak Chat Completions (native.py,
    # openai_chat_completions.py) fold every thinking block of a turn into one
    # message and join the signatures. Each piece still starts with
    # ENCRYPTED_REASONING_TAG, so split on it and replay one reasoning item per
    # piece. Sending the joined string as one encrypted_content is a 400
    # ("could not be decrypted or parsed").
    pieces = [p for p in block["signature"].split(ENCRYPTED_REASONING_TAG) if p]
    items = []
    for i, encrypted_content in enumerate(pieces):
        summary = (
            [{"type": "summary_text", "text": block["text"]}]
            if (i == 0 and block.get("text"))
            else []
        )
        items.append(
            {
                **((block.get("responses_item_fields") or {}) if i == 0 else {}),
                "type": "reasoning",
                "summary": summary,
                "encrypted_content": encrypted_content,
            }
        )
    return items


def _signature_from_encrypted_content(encrypted_content: "str | None") -> str:
    return f"{ENCRYPTED_REASONING_TAG}{encrypted_content}" if encrypted_content else ""


def tool_use_block_to_function_call_item(block: dict) -> dict:
    """A function_call input item: the fields the block slots consume, plus
    "status" -- the one other field this item type's real schema documents
    -- restored under its own name. A cache marker (this wire has no slot
    for one; implicit prefix caching), a sequence number (a record only) and
    any field no dialect models stay recorded in the store, never replayed:
    the real API 400s on an unmodeled field here ("Unknown parameter")."""
    item = {
        "type": "function_call",
        "call_id": block["id"],
        "name": block["name"],
        "arguments": block["arguments"] or "{}",
    }
    if "responses_item_id" in block:
        item["id"] = block["responses_item_id"]
    if "status" in block:
        item["status"] = block["status"]
    return item


# A Chat Completions harness (native.py, openai_chat_completions.py) gets a
# text or thinking block's Responses bookkeeping as fields of its assistant
# message (content_block_message_fields) and echoes them back, so they return
# as openai_chatcompletions_<field> blocks, merged across the turn's blocks and
# no longer tied to one item. Replayed through the catch-all they would become
# input items of an unknown type, a 400 ("Invalid value"). The ids, item
# fields and sequence numbers are dropped (a merged id is not a valid id);
# phase is restored on the turn's text.
_ECHOED_RESPONSES_FIELDS = tuple(
    f"{_CHATCOMPLETIONS_TYPE_PREFIX}{field}"
    for field in (
        "responses_item_id",
        "responses_item_fields",
        "responses_part_fields",
        "responses_sequence_numbers",
    )
)
_ECHOED_PHASE = f"{_CHATCOMPLETIONS_TYPE_PREFIX}phase"


def _without_echoed_responses_fields(blocks: "list[dict]") -> "list[dict]":
    phase = next(
        (
            b.get("data")
            for b in blocks
            if b["type"] == _ECHOED_PHASE and isinstance(b.get("data"), str)
        ),
        None,
    )
    kept = []
    for block in blocks:
        if block["type"] in _ECHOED_RESPONSES_FIELDS or block["type"] == _ECHOED_PHASE:
            continue
        if phase and block["type"] == "text" and not block.get("phase"):
            block = {**block, "phase": phase}
        kept.append(block)
    return kept


def _assistant_blocks_to_responses_items(blocks: "list[dict]") -> "list[dict]":
    items = []
    for block in _without_echoed_responses_fields(blocks):
        if block["type"] == "metadata":
            # Host bookkeeping (usage, response ids, raw envelopes), not
            # model-visible content: never replayed into the request.
            continue
        if block["type"] == "text" and block["text"]:
            item_fields = block.get("responses_item_fields")
            part_fields = block.get("responses_part_fields")
            if block.get("phase") or item_fields or part_fields:
                # The model labels its own messages ("commentary" before a
                # tool call, "final_answer" at the end) and reads the label
                # back to tell them apart; it only fits the item form, which
                # also restores every other field of the message item.
                item = {"type": "message", "role": "assistant", **(item_fields or {})}
                if block.get("phase"):
                    item["phase"] = block["phase"]
                items.append(
                    {
                        **item,
                        "type": "message",
                        "content": [
                            {**(part_fields or {}), "type": "output_text", "text": block["text"]}
                        ],
                    }
                )
            else:
                items.append({"type": "message", "role": "assistant", "content": block["text"]})
        elif block["type"] == "thinking":
            # Only this backend's own reasoning is replayed. Anything else --
            # another provider's signature, or a vLLM reasoning_content trace
            # with none -- can't be verified under store=False and is
            # dropped; the conversation's text and tool calls are kept.
            if (block.get("signature") or "").startswith(ENCRYPTED_REASONING_TAG):
                items.extend(_reasoning_items_from_agency(block))
            elif block.get("signature"):
                _warn_once(
                    ("responses_drops_foreign_reasoning",),
                    "dropping a reasoning block that carries another provider's opaque "
                    "state: it cannot be replayed on /v1/responses, so the model will not "
                    "see that turn's reasoning.",
                )
        elif block["type"] == "tool_use":
            items.append(tool_use_block_to_function_call_item(block))
        elif block["type"].startswith(_RESPONSES_TYPE_PREFIX):
            # This backend's own native item, round-tripped verbatim.
            items.append(copy.deepcopy(block["data"]))
        else:
            # Any other block rides as its native item via the catch-all;
            # the provider decides what it accepts. Nothing is dropped.

            items.append(portable_content.native_replay(block))
    return items


def _agency_messages_to_responses_input(messages: "list[dict]") -> "list[dict]":

    items: "list[dict]" = []
    for message in messages:
        role = message["role"]
        blocks = message.get("blocks") or []
        if role == "assistant":
            items.extend(_assistant_blocks_to_responses_items(blocks))
        elif role == "tool":
            result = next((b for b in blocks if b["type"] == "tool_result"), None)
            if result is None:
                # No tool_result block: the message's other blocks still ride.
                items.append(
                    {
                        "type": "message",
                        "role": "user",
                        "content": _user_content_parts(blocks, portable_content),
                    }
                )
                continue
            # Multipart results (image parts and other structured content)
            # ride as structured output parts; text-only stays a plain string.
            parts = portable_content.tool_result_parts_from_agency(
                result,
                "OpenAI Responses",
                text=lambda part: {"type": "input_text", "text": part["text"]},
                image=portable_content.image_to_responses,
                document=portable_content.document_to_responses,
                # The Responses API checks the type of every part itself.
                other=copy.deepcopy,
            )
            item = {
                "type": "function_call_output",
                "call_id": result.get("tool_call_id", ""),
                "output": result.get("text", "") if parts is None else parts,
            }
            # function_call_output's real schema is exactly type/call_id/
            # output: no other field has a slot
            # here, not even is_error -- the real API 400s on one
            # ("Unknown parameter"). A cache marker (this wire has no slot;
            # implicit prefix caching) and anything else on the result block
            # stay recorded in the store, never replayed.
            items.append(item)
        else:
            # system, developer and user. /v1/responses accepts system and
            # developer messages anywhere in `input`, so unlike the Chat
            # Completions path (agllm.build_kwargs) nothing is hoisted into
            # `instructions` or rewritten as a user message.
            content = _user_content_parts(blocks, portable_content)
            if len(content) == 1 and content[0].get("type") == "input_text":
                items.append({"type": "message", "role": role, "content": content[0]["text"]})
            else:
                items.append({"type": "message", "role": role, "content": content})
    return items


def _user_content_parts(blocks, portable_content) -> "list[dict]":
    """Responses content parts for one user/system message.

    Structural, not a type list: text, portable content and everything
    else (any future or foreign type) each get a part. Nothing is dropped
    for lack of a table entry."""
    parts: "list[dict]" = []
    for b in blocks:
        if b["type"] == "metadata":
            # Host bookkeeping, not model-visible content.
            continue
        if b["type"] == "text":
            part = {"type": "input_text", "text": b["text"]}
            # Every other field of the text block rides on the part, except
            # a cache marker: this wire has no slot (implicit prefix
            # caching), so it stays recorded in the store.
            for key, value in b.items():
                if key not in ("type", "index", "text", "cache_control"):
                    part[key] = value
            parts.append(part)
        elif b["type"] == "image":
            parts.append(portable_content.image_to_responses(b))
        elif b["type"] == "document":
            parts.append(portable_content.document_to_responses(b))
        else:
            legacy = portable_content.portable_from_prefixed(b)
            if legacy is not None:
                converter = (
                    portable_content.image_to_responses
                    if legacy["type"] == "image"
                    else portable_content.document_to_responses
                )
                parts.append(converter(legacy))
            else:
                parts.append(portable_content.native_replay(b))
    return parts


def _agency_tools_to_responses(tools: "list[dict] | None") -> "list[dict] | None":
    if not tools:
        return None
    converted = []
    for tool in tools:
        fn = tool.get("function", tool)
        responses_tool = {
            "type": "function",
            "name": fn.get("name", ""),
            "description": fn.get("description", ""),
            "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
        }
        # Only forwarded when the caller chose it: strict mode requires every
        # property be required and additionalProperties false, which
        # arbitrary MCP/native tool schemas don't satisfy.
        if "strict" in fn:
            responses_tool["strict"] = fn["strict"]
        # A harness's extra tool fields ride back out, each under its own
        # name; a future tool field survives the round trip.
        for fields_key in (
            "anthropic_tool_fields",
            "responses_tool_fields",
            "chatcompletions_tool_fields",
        ):
            for k, v in (tool.get(fields_key) or {}).items():
                responses_tool.setdefault(k, copy.deepcopy(v))
        # A Chat Completions harness's extras ride inside the function dict.
        for k, v in fn.items():
            if k not in ("name", "description", "parameters", "strict"):
                responses_tool.setdefault(k, copy.deepcopy(v))
        converted.append(responses_tool)
    return converted


# Where a harness speaking the Responses API parks the tool_choice fields
# Agency's neutral form cannot hold, in the request envelope.
RESPONSES_TOOL_CHOICE_FIELDS = "responses_tool_choice_fields"


def _agency_tool_choice_to_responses(tool_choice, native_fields: "dict | None" = None):
    """Agency's tool_choice is Chat Completions-shaped; Responses flattens the
    named-function form. Anything else (e.g. a Codex hosted-tool choice,
    carried as an openai_responses_* native block) is dropped, as the Chat
    Completions backend does."""
    if tool_choice in _CHAT_TOOL_CHOICE_STRINGS:
        return tool_choice
    if not isinstance(tool_choice, dict) or tool_choice.get("type") != "function":
        return None
    name = (tool_choice.get("function") or {}).get("name") or tool_choice.get("name")
    if not name:
        return None
    # A Responses-speaking harness's own fields go back on the wire they came
    # from; the slots this translation fills always win.
    return {**copy.deepcopy(native_fields or {}), "type": "function", "name": name}


# ---------------------------------------------------------------------------
# Responses output -> Agency blocks
# ---------------------------------------------------------------------------


def _tool_call_fields(item: dict) -> dict:
    """The fields of a function_call item a tool_use block does not consume,
    each under its own name; the item's own `id` is not the call id, so it
    rides as `responses_item_id`."""
    fields = portable_content.remainder(item, "type", "id", "call_id", "name", "arguments")
    if "id" in item:
        fields["responses_item_id"] = item["id"]
    return fields


def _item_fields_from_agency_block(item: dict, *consumed: str) -> dict:
    """The fields of a message or reasoning item its Agency block does not
    consume. The item's own `id` rides as `responses_item_id`; the rest ride
    in one field of their own, since a block's other fields belong to other
    dialects' wires, which must not receive these."""
    fields = portable_content.remainder(item, "type", "id", *consumed)
    carried = {"responses_item_fields": fields} if fields else {}
    if "id" in item:
        carried["responses_item_id"] = item["id"]
    return carried


def _reasoning_item_to_agency_thinking_block(item: dict, index: int) -> dict:
    summary = item.get("summary") or []
    # The summary parts join into the block's one text, so what each part
    # carries beyond that text rides in the parts' own slot, part by part.
    part_fields = [portable_content.remainder(part, "type", "text") for part in summary]
    block = {
        **_item_fields_from_agency_block(item, "summary", "encrypted_content"),
        "type": "thinking",
        "index": index,
        "text": "\n\n".join(part.get("text", "") for part in summary),
        "signature": _signature_from_encrypted_content(item.get("encrypted_content")),
    }
    if any(part_fields):
        block["responses_part_fields"] = part_fields
    return block


def _message_item_to_agency_blocks(item: dict, first_index: int) -> "list[dict]":
    if not item.get("content"):
        # No part to carry the item's own fields: the item rides whole, and
        # goes back out verbatim.
        return [
            {
                "type": _responses_native_block_type("message"),
                "index": first_index,
                "data": item,
            }
        ]
    blocks = []
    for part in item.get("content") or []:
        index = first_index + len(blocks)
        if part.get("type") == "output_text":
            block = {
                **_item_fields_from_agency_block(item, "content", "phase"),
                "type": "text",
                "index": index,
                "text": part.get("text", ""),
            }
            if item.get("phase"):
                block["phase"] = item["phase"]
            part_fields = portable_content.remainder(part, "type", "text")
            if part_fields:
                block["responses_part_fields"] = part_fields
            blocks.append(block)
        else:
            # e.g. a "refusal" part -- kept, like the Chat Completions
            # backend keeps its refusal field, rather than dropped.
            blocks.append(
                {
                    "type": _responses_native_block_type(part.get("type")),
                    "index": index,
                    "data": part,
                }
            )
    return blocks


def _output_items_to_agency_blocks(output) -> "list[dict]":
    blocks: "list[dict]" = []
    for raw_item in output or []:
        item = _serialize_sdk_object(raw_item, exclude_none=True)
        item_type = item.get("type")
        if item_type == "message":
            blocks.extend(_message_item_to_agency_blocks(item, len(blocks)))
        elif item_type == "reasoning":
            blocks.append(_reasoning_item_to_agency_thinking_block(item, len(blocks)))
        elif item_type == "function_call":
            blocks.append(
                {
                    **_tool_call_fields(item),
                    "type": "tool_use",
                    "index": len(blocks),
                    "id": item.get("call_id", ""),
                    "name": item.get("name", ""),
                    "arguments": item.get("arguments") or "",
                }
            )
        else:
            blocks.append(
                {
                    "type": _responses_native_block_type(item_type),
                    "index": len(blocks),
                    "data": item,
                }
            )
    return blocks


def _stop_reason(response: dict) -> "str | None":
    """Chat Completions finish_reason vocabulary ("stop", "tool_calls",
    "length", "content_filter"): every harness adapter already translates
    from it (claude_code._STOP_REASON_TO_ANTHROPIC, native, codex)."""
    status = response.get("status")
    if status == "incomplete":
        reason = (response.get("incomplete_details") or {}).get("reason")
        if reason == "max_output_tokens":
            return "length"
        return reason or "length"
    if status != "completed":
        return status
    for item in response.get("output") or []:
        if item.get("type") in ("function_call", "custom_tool_call"):
            return "tool_calls"
    return "stop"


def _serialize_responses_usage(usage) -> "dict | None":
    # Same keys as the Chat Completions backend's usage, so the usage
    # tracker and web UI read both paths identically. A full copy: every
    # remaining provider field rides along, nested details included.
    if usage is None:
        return None
    dump = _serialize_sdk_object(usage)
    if isinstance(dump, dict):
        fields = dict(dump)
    else:
        # SDK objects without model_dump (and test namespaces): read by name.
        fields = (
            {name: value for name, value in vars(dump).items() if not name.startswith("_")}
            if hasattr(dump, "__dict__")
            else {}
        )
    prompt_tokens = fields.pop("input_tokens", 0) or 0
    completion_tokens = fields.pop("output_tokens", 0) or 0
    total = fields.pop("total_tokens", None)
    serialized = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total if total is not None else prompt_tokens + completion_tokens,
    }
    # Full copy: every remaining provider field rides along, nested details
    # included, plus the flattened names consumers read.
    for key, value in fields.items():
        serialized[key] = _serialize_sdk_object(value)
    for details, names in (
        ("input_tokens_details", ("cached_tokens", "cache_write_tokens")),
        ("output_tokens_details", ("reasoning_tokens",)),
    ):
        detail = serialized.get(details)
        if isinstance(detail, dict):
            for name in names:
                if name in detail:
                    serialized[name] = detail[name]
    return serialized


def _response_failure(response: dict) -> ProviderResponseError:
    """A response the provider itself marked failed (status "failed", or an
    "error" stream event). The code and message are the provider's own; the
    response and its error ride whole in the details, since a failed turn
    becomes no message and is on record nowhere else."""
    error = response.get("error")
    detail = dict(error) if isinstance(error, dict) else {}
    message = detail.get("message") or str(error if error is not None else "no error detail")
    return ProviderResponseError(
        f"provider reported a failed response: {message}",
        code=detail.get("code"),
        details={"response_id": response.get("id"), "error": detail, "response": response},
    )


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


class _StreamBlockIndexes:
    """Assigns each streamed block a stable Agency index on first sight.

    One Responses output item can become several Agency blocks (a message
    item holds text plus possibly a refusal part), so output_index alone
    can't be the block index. Events for a block always arrive after its
    item starts, so first-sight order is also output order."""

    def __init__(self) -> None:
        self._indexes: "dict[tuple, int]" = {}

    def of(self, *key) -> int:
        return self._indexes.setdefault(key, len(self._indexes))


# What a stream event spends on addressing the block its delta belongs to:
# which item, which part of it, and where in the stream it arrived.
_ADDRESSING_STREAM_EVENT_FIELDS = (
    "type",
    "output_index",
    "content_index",
    "summary_index",
)

# Where each stream event's own position in the stream rides, one entry per
# event; a record only, never replayed onto a request.
RESPONSES_SEQUENCE_NUMBERS = "responses_sequence_numbers"


def _stream_event_fields_to_agency(event: dict, *consumed: str) -> dict:
    """What a stream event carries beyond the delta it becomes: the id of the
    item it belongs to in the block's own slot, every other field with that
    item's fields, where the item's own done event later supersedes them."""
    fields = portable_content.remainder(event, *_ADDRESSING_STREAM_EVENT_FIELDS, *consumed)
    carried = {}
    if "item_id" in fields:
        carried["responses_item_id"] = fields.pop("item_id")
    if "sequence_number" in fields:
        carried[RESPONSES_SEQUENCE_NUMBERS] = [fields.pop("sequence_number")]
    if fields:
        carried["responses_item_fields"] = fields
    return carried


def _finished_item_deltas_to_agency(item, output_index: int, indexes: _StreamBlockIndexes):
    """Deltas for the parts of an output item that only arrive complete, on
    response.output_item.done: the reasoning signature, a whole tool call
    (emitted once, like the Anthropic backend, instead of argument
    fragments), and any item or content part with no Agency equivalent."""
    data = _serialize_sdk_object(item, exclude_none=True)
    item_type = data.get("type")
    if item_type == "reasoning":
        if data.get("encrypted_content"):
            yield {
                **_item_fields_from_agency_block(data, "summary", "encrypted_content"),
                "type": "block_delta",
                "index": indexes.of(output_index, "thinking"),
                "block_type": "thinking",
                "signature": _signature_from_encrypted_content(data["encrypted_content"]),
            }
        return
    if item_type == "function_call":
        yield {
            **_tool_call_fields(data),
            "type": "block_delta",
            "index": indexes.of(output_index, "tool_use"),
            "block_type": "tool_use",
            "id": data.get("call_id", ""),
            "name": data.get("name", ""),
            "arguments": data.get("arguments") or "",
        }
        return
    if item_type == "message":
        if not data.get("content"):
            yield {
                "type": "block_delta",
                "index": indexes.of(output_index, "item"),
                "block_type": _responses_native_block_type("message"),
                "data": data,
            }
            return
        item_fields_sent = False
        for content_index, part in enumerate(data.get("content") or []):
            if part.get("type") == "output_text":
                # The text already streamed through response.output_text.delta;
                # only the item knows its own fields (phase included), which
                # ride once however many text parts it holds.
                fields = (
                    {}
                    if item_fields_sent
                    else _item_fields_from_agency_block(data, "content", "phase")
                )
                if data.get("phase") and not item_fields_sent:
                    fields["phase"] = data["phase"]
                item_fields_sent = True
                part_fields = portable_content.remainder(part, "type", "text")
                if part_fields:
                    fields["responses_part_fields"] = part_fields
                if fields:
                    yield {
                        **fields,
                        "type": "block_delta",
                        "index": indexes.of(output_index, "text"),
                        "block_type": "text",
                    }
                continue
            yield {
                "type": "block_delta",
                "index": indexes.of(output_index, "part", content_index),
                "block_type": _responses_native_block_type(part.get("type")),
                "data": part,
            }
        return
    yield {
        "type": "block_delta",
        "index": indexes.of(output_index, "item"),
        "block_type": _responses_native_block_type(item_type),
        "data": data,
    }


class _OpenAIResponsesBackend(_OpenAICompatibleBackend):
    """OpenAI models via /v1/responses. Shares client construction, the
    explicit-base_url requirement, and model listing with the Chat
    Completions backend it subclasses; only the wire format differs."""

    def _validate_config(self) -> None:
        super()._validate_config()
        unsupported = [
            f for f in _UNSUPPORTED_LLM_FIELDS if getattr(self.agconfig.llm, f) is not None
        ]
        if unsupported:
            raise ValueError(
                f"provider='openai_responses' has no Responses API parameter for "
                f"llmconfig field(s) {unsupported}; unset them or use provider='openai'."
            )

    def _format_context_agency_to_backend(self, request: dict) -> dict:
        from .message_store import split_request_envelope

        llm = self.agconfig.llm
        messages, envelope = split_request_envelope(request["messages"])
        tools, tool_choice = envelope["tools"], envelope["tool_choice"]
        if NATIVE_REQUEST in envelope["extra"]:
            return request_from_agency(
                messages, tools, tool_choice, envelope["extra"][NATIVE_REQUEST], llm
            )
        kwargs: dict = dict(
            model=llm.model or "",
            input=_agency_messages_to_responses_input(messages),
            max_output_tokens=llm.max_completion_tokens or llm.max_tokens or llm.default_max_tokens,
            store=False,
            # Without this, reasoning items come back with no
            # encrypted_content and can't be replayed under store=False.
            include=["reasoning.encrypted_content"],
        )
        # Agency's fallback session-affinity key, when the harness emitted
        # none of its own (prompt_cache.py): the Responses API routes its
        # prompt cache by this body field, capped at 64 characters.
        from . import prompt_cache

        affinity = prompt_cache.resolved_affinity_key(envelope, self._session_affinity_key())
        if affinity:
            kwargs.setdefault("extra_body", {})["prompt_cache_key"] = prompt_cache.clamp_cache_key(
                affinity
            )
        reasoning = {}
        if llm.reasoning_effort is not None:
            reasoning["effort"] = llm.reasoning_effort
        if llm.reasoning_summary is not None:
            reasoning["summary"] = llm.reasoning_summary
        if reasoning:
            kwargs["reasoning"] = reasoning
        if llm.temperature is not None:
            kwargs["temperature"] = llm.temperature
        if llm.top_p is not None:
            kwargs["top_p"] = llm.top_p
        if llm.extra_body:
            kwargs["extra_body"] = dict(llm.extra_body)
        responses_tools = _agency_tools_to_responses(tools)
        if responses_tools:
            kwargs["tools"] = responses_tools
            # OpenAI rejects tool_choice when no tools are present, so it's
            # only ever sent alongside them.
            tool_choice = _agency_tool_choice_to_responses(
                tool_choice, envelope["tool_choice_fields"].get(RESPONSES_TOOL_CHOICE_FIELDS)
            )
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice
        # The riding envelope: every harness request field Agency did not
        # consume reaches the provider under its own name, plus the harness's
        # non-credential headers and query params. Dialect request fields
        # (cache key, output cap, stream/toolcall/reasoning spellings) are
        # translated, not replayed -- this backend emits its own form of
        # each; the originals stay recorded in the store.
        extra = prompt_cache.strip_dialect_request_fields(envelope["extra"])
        if extra:
            kwargs.setdefault("extra_body", {}).update(copy.deepcopy(extra))
        headers = envelope["headers"]
        if headers:
            kwargs.setdefault("extra_headers", {}).update(copy.deepcopy(headers))
        query = envelope["query"]
        if query:
            kwargs.setdefault("extra_query", {}).update(copy.deepcopy(query))
        return kwargs

    def _call_backend(self, backend_request: dict):
        client = self.make_client(self._client_timeout())
        try:
            if isinstance(backend_request, NativeRequest):
                # The raw JSON body: the CLI owns retries and the exact wire.
                client.max_retries = 0
                return client.responses.with_raw_response.create(
                    **backend_request
                ).http_response.json()
            return client.responses.create(**backend_request)
        finally:
            client.close()

    def _format_context_backend_to_agency(self, raw_result) -> dict:
        if isinstance(raw_result, dict):
            return native_result_to_agency(raw_result)
        result = _serialize_sdk_object(raw_result, exclude_none=True)
        if result.get("status") == "failed":
            raise _response_failure(result)
        blocks = _output_items_to_agency_blocks(result.get("output"))
        usage = _serialize_responses_usage(result.get("usage"))
        stop_reason = _stop_reason(result)
        blocks.append(
            {
                "type": "metadata",
                "index": len(blocks),
                "usage": usage,
                "stop_reason": stop_reason,
                "data": result,
            }
        )
        return {
            "message": {"role": "assistant", "blocks": blocks},
            "usage": usage,
            "stop_reason": stop_reason,
        }

    def _call_backend_stream(self, backend_request: dict, on_client=None):
        client = self.make_client(self._client_timeout())
        if on_client is not None:
            on_client(client)
        try:
            if isinstance(backend_request, NativeRequest):
                client.max_retries = 0
                raw_stream = open_sse_stream(
                    client,
                    client.responses.with_streaming_response.create(**backend_request, stream=True),
                )
                return raw_stream, raw_stream
            else:
                raw_stream = client.responses.create(**backend_request, stream=True)
        except BaseException:
            client.close()
            raise
        return raw_stream, client

    def _format_stream_to_agency(self, raw_stream):
        if isinstance(raw_stream, RawSseStream):
            yield from native_stream_to_agency(raw_stream)
            return
        indexes = _StreamBlockIndexes()
        events = 0
        terminated = False
        for raw_event in raw_stream:
            events += 1
            event = _serialize_sdk_object(raw_event, exclude_none=True)
            event_type = event.get("type")
            if event_type == "response.output_text.delta":
                yield {
                    **_stream_event_fields_to_agency(event, "delta"),
                    "type": "block_delta",
                    "index": indexes.of(event.get("output_index"), "text"),
                    "block_type": "text",
                    "text": event.get("delta"),
                }
            elif event_type == "response.reasoning_summary_part.added":
                if event.get("summary_index"):
                    # Separates summary parts the same way the non-streaming
                    # path joins them.
                    yield {
                        **_stream_event_fields_to_agency(event, "part"),
                        "type": "block_delta",
                        "index": indexes.of(event.get("output_index"), "thinking"),
                        "block_type": "thinking",
                        "text": "\n\n",
                    }
            elif event_type == "response.reasoning_summary_text.delta":
                yield {
                    **_stream_event_fields_to_agency(event, "delta"),
                    "type": "block_delta",
                    "index": indexes.of(event.get("output_index"), "thinking"),
                    "block_type": "thinking",
                    "text": event.get("delta"),
                }
            elif event_type == "response.output_item.done":
                event_fields = _stream_event_fields_to_agency(event, "item")
                for delta in _finished_item_deltas_to_agency(
                    event.get("item"), event.get("output_index"), indexes
                ):
                    # The item's own fields win: the event's say no more than
                    # which item the delta belongs to.
                    yield {**event_fields, **delta}
            elif event_type in ("response.completed", "response.incomplete"):
                terminated = True
                yield from self._final_deltas(
                    event.get("response") or {}, portable_content.remainder(event, "response")
                )
            elif event_type == "response.failed":
                raise _response_failure(event.get("response") or {})
            elif event_type == "error":
                raise ProviderResponseError(
                    f"provider stream error: {event.get('message') or event}",
                    code=event.get("code"),
                )
        if not terminated and self.agconfig.llm.strict_stream_termination:
            # No response.completed / response.incomplete: the stream was cut.
            # Items already seen (a reasoning item, half a function call) are
            # a fragment of a response, never a finished turn.
            raise StreamInterruptedError(
                f"responses stream ended without a terminal event after {events} event(s)",
                details={"events": events},
            )

    @staticmethod
    def _final_deltas(response: dict, terminal_event_fields: dict):
        usage = _serialize_responses_usage(response.get("usage"))
        stop_reason = _stop_reason(response)
        # A plain block_delta, like every other backend's metadata block: it
        # flows through the host server's generic accumulator unchanged.
        yield {
            "type": "block_delta",
            "index": _METADATA_BLOCK_INDEX,
            "block_type": "metadata",
            "data": {
                "usage": usage,
                "stop_reason": stop_reason,
                "raw_response": response,
                "terminal_event_fields": terminal_event_fields,
            },
        }
        yield {"type": "usage", "usage": usage, "stop_reason": stop_reason}

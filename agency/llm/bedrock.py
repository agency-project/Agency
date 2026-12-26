"""Amazon Bedrock backend(s), plus the separate "Claude Platform on AWS"
backend (provider='anthropicAWS'/'anthropic_aws') -- grouped here as the two
AWS-hosted flavors of Anthropic access, distinct from Bedrock's actual other
models.

Claude models on Bedrock are only reachable through Bedrock's native
invoke_model API, in the Anthropic Messages API shape (the `anthropic` SDK's
`AnthropicBedrock` client), and only via an inference-profile ID (e.g.
`us.anthropic.claude-sonnet-5`) rather than the bare
`anthropic.claude-sonnet-5` foundation-model ID — the bare ID 400s with "on-
demand throughput isn't supported."

`for_config()` (`.agllm`) picks between `_AnthropicBedrockBackend` and
`_OpenAICompatibleBedrockBackend` based on the model ID
(`_is_anthropic_bedrock_model()`), and routes provider='anthropicAWS' to
`_AnthropicAWSBackend` directly (no model-based branching -- there's no
non-Anthropic equivalent on that product).
"""

from __future__ import annotations
import base64
import copy
import json
import os
import re
import httpx
import openai

from . import portable_content, prompt_cache
from .agllm import _warn_once, agllm
from .openai_responses import ENCRYPTED_REASONING_TAG, _OpenAIResponsesBackend
from .openai import _OpenAICompatibleBackend
from .anthropic import (
    _AnthropicBackend,
    _ANTHROPIC_BEDROCK_MODEL_RE,
    _SYSTEM_CLASS_ROLES,
    _anthropic_sdk_timeout,
    _known_anthropic_context_window,
)

try:
    import anthropic as _anthropic_sdk
except ImportError:
    _anthropic_sdk = None


def _is_anthropic_bedrock_model(model: str) -> bool:
    return bool(_ANTHROPIC_BEDROCK_MODEL_RE.match(model or ""))


# openai.gpt-5.x on Bedrock 400s on the OpenAI-compatible gateway ("isn't
# supported on this route" on bedrock-mantle) and, like Anthropic models,
# only works through the native Converse API with an inference-profile-
# prefixed ID (e.g. "us.openai.gpt-5.6-terra") -- confirmed directly against
# Bedrock for gpt-5.4/5.5/5.6-luna/5.6-sol/5.6-terra. Update if more Bedrock
# models are confirmed to need this route too.
_BEDROCK_CONVERSE_MODEL_RE = re.compile(r"^(?:(?:us|eu|apac|global)\.)?openai\.gpt-5(?:[.\-]|$)")

# gpt-5 and later on Bedrock ride the gateway's Responses API: chat-
# completions 400s for these models ("isn't supported on this route" for
# gpt-5; "function tools with reasoning_effort" for gpt-6 -- OpenAI's own
# rule, inherited by the gateway), while Responses serves function tools at
# any effort and returns reasoning items with encrypted_content -- thinking
# state that round-trips. Live-verified against Bedrock for
# us.openai.gpt-5.6-terra/luna/sol and us.openai.gpt-6-luna (including the
# full tool-call + replay round trip). Supersedes the Converse route below.
_BEDROCK_RESPONSES_MODEL_RE = re.compile(
    r"^(?:(?:us|eu|apac|global)\.)?openai\.gpt-(?:[5-9]|\d{2,})(?:[.\-]|$)"
)


def _needs_bedrock_responses(model: str) -> bool:
    return bool(_BEDROCK_RESPONSES_MODEL_RE.match(model or ""))


# Published input caps for models on the OpenAI-compatible gateway.
_BEDROCK_GATEWAY_MAX_INPUT_TOKENS: "dict[str, int]" = {
    "openai.gpt-6-luna": 922_000,
    "openai.gpt-6-sol": 922_000,
    "openai.gpt-6.1-sol": 922_000,
    "openai.gpt-6-astra": 922_000,
    "openai.gpt-5.6-luna": 922_000,
    "openai.gpt-5.6-sol": 922_000,
    "openai.gpt-5.6-terra": 922_000,
}


def _needs_bedrock_converse(model: str) -> bool:
    return bool(_BEDROCK_CONVERSE_MODEL_RE.match(model or ""))


def _require_bedrock_bearer_token(llm_config) -> str:
    """Amazon Bedrock's one supported auth mechanism: an explicit
    bearer-token api_key (what Bedrock itself calls a "Bedrock API key"),
    from either the llm config or AWS_BEARER_TOKEN_BEDROCK."""
    api_key = llm_config.api_key or os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
    if not api_key:
        raise RuntimeError(
            "Amazon Bedrock requires a bearer-token api_key: set it in the "
            "llm_config's api_key field, or export AWS_BEARER_TOKEN_BEDROCK. "
            "SigV4 key pairs and the AWS default credential chain are not "
            "supported for provider='bedrock'."
        )
    if ":" in api_key:
        raise ValueError(
            "Amazon Bedrock only accepts a bearer-token api_key now, not a "
            "SigV4 'ACCESS_KEY_ID:SECRET_ACCESS_KEY[:SESSION_TOKEN]' pair."
        )
    return api_key


class _OpenAICompatibleBedrockBackend(_OpenAICompatibleBackend):
    """Bedrock models reached through bedrock-runtime's own OpenAI-compatible
    endpoint (its /openai/v1 path) — every Bedrock model except Anthropic's
    own and openai.gpt-5.x (see module docstring above)."""

    # These models 400 on "Function tools with reasoning_effort" in
    # /v1/chat/completions ("... set reasoning_effort to 'none'"), confirmed
    # directly against Bedrock: function tools only ride this gateway with
    # the effort pinned to none.
    _FUNCTION_TOOLS_NEED_EFFORT_NONE = re.compile(
        r"^(?:(?:us|eu|apac|global)\.)?openai\.gpt-(?:5|6)(?:[.\-]|$)"
    )

    def _validate_config(self) -> None:
        agllm._validate_config(self)

    def _format_context_agency_to_backend(self, request: dict) -> dict:
        kwargs = super()._format_context_agency_to_backend(request)
        if (
            kwargs.get("tools")
            and self.agconfig.llm.reasoning_effort is None
            and self._FUNCTION_TOOLS_NEED_EFFORT_NONE.match(self.agconfig.llm.model or "")
        ):
            # The gateway's own documented workaround; only applied in the
            # absence of an explicit operator setting.
            kwargs["reasoning_effort"] = "none"
        return kwargs

    def make_client(self, timeout: httpx.Timeout) -> openai.OpenAI:
        region = self.agconfig.llm.region or "us-east-1"
        api_key = _require_bedrock_bearer_token(self.agconfig.llm)
        runtime_url = f"https://bedrock-runtime.{region}.amazonaws.com/openai/v1"
        return openai.OpenAI(api_key=api_key, base_url=runtime_url, timeout=timeout)

    def tokenize_url(self) -> "str | None":
        return None  # Bedrock has no vLLM-style /tokenize endpoint

    def known_context_limit(self, model: str) -> "int | None":
        # The gateway has no /v1/models; these are the providers' published
        # input caps for the models routed here.
        stripped = re.sub(r"^(?:us|eu|apac|global)\.", "", model or "")
        for known_id, limit in _BEDROCK_GATEWAY_MAX_INPUT_TOKENS.items():
            if stripped.startswith(known_id) and re.fullmatch(
                r"(?:-\d{4}-\d{2}-\d{2})?(?:-v\d+)?(?::\d+(?:\.\d+)?)?",
                stripped[len(known_id) :],
            ):
                return limit
        return None


class _BedrockResponsesBackend(_OpenAIResponsesBackend):
    """gpt-6 models on Bedrock, via bedrock-runtime's OpenAI-compatible
    endpoint's Responses API (/openai/v1/responses) -- live-verified against
    Bedrock: the gateway serves it for us.openai.gpt-6-luna, function tools
    work at any reasoning effort (chat-completions 400s on that combination,
    OpenAI's own rule, inherited by the gateway), and reasoning items come
    back with encrypted_content at higher efforts so thinking state
    round-trips -- the same property that makes provider='openai_responses'
    the better wire for OpenAI models generally."""

    def _validate_config(self) -> None:
        agllm._validate_config(self)

    def make_client(self, timeout: httpx.Timeout) -> openai.OpenAI:
        region = self.agconfig.llm.region or "us-east-1"
        api_key = _require_bedrock_bearer_token(self.agconfig.llm)
        runtime_url = f"https://bedrock-runtime.{region}.amazonaws.com/openai/v1"
        return openai.OpenAI(api_key=api_key, base_url=runtime_url, timeout=timeout)

    def tokenize_url(self) -> "str | None":
        return None  # Bedrock has no vLLM-style /tokenize endpoint

    def known_context_limit(self, model: str) -> "int | None":
        return _OpenAICompatibleBedrockBackend.known_context_limit(self, model)


class _AnthropicBedrockBackend(_AnthropicBackend):
    """Claude models on Amazon Bedrock — native invoke_model API via the
    anthropic SDK's AnthropicBedrock client (Messages API shape)."""

    def make_client(self, timeout: httpx.Timeout):
        if _anthropic_sdk is None:
            raise RuntimeError(
                "Anthropic models on Bedrock require the 'anthropic' package: pip install anthropic"
            )
        region = self.agconfig.llm.region or "us-east-1"
        api_key = _require_bedrock_bearer_token(self.agconfig.llm)
        return _anthropic_sdk.AnthropicBedrock(
            aws_region=region, api_key=api_key, timeout=_anthropic_sdk_timeout(timeout)
        )

    def list_models(self) -> list:
        return []  # Bedrock's native invoke_model API has no OpenAI-style /v1/models

    def retrieve_model(self, model: str):
        return None  # ...nor a /v1/models/{id}

    def tokenize_url(self) -> "str | None":
        return None

    def known_context_limit(self, model: str) -> "int | None":
        return _known_anthropic_context_window(model)


# ---------------------------------------------------------------------------
# Bedrock native Converse API -- for models that reject Mantle (see
# _needs_bedrock_converse above), starting with openai.gpt-5.x. Bedrock's own
# unified message shape, distinct from both the OpenAI chat.completions shape
# (openai.py) and the Anthropic Messages shape (anthropic.py) -- e.g. a
# ContentBlock is a single-key dict ({"text": ...} | {"toolUse": {...}} |
# {"toolResult": {...}} | {"reasoningContent": {...}}), not a "type"-tagged
# dict.
# ---------------------------------------------------------------------------

_CONVERSE_TYPE_PREFIX = "bedrock_converse_"
_CONVERSE_METADATA_BLOCK_INDEX = (
    2**31 - 1
)  # reserved index, sorts after any real content-block index


def _converse_native_block_type(native_type: str) -> str:
    return f"{_CONVERSE_TYPE_PREFIX}{native_type}"


_BLOB_B64_KEY = portable_content.BLOB_B64_KEY


def _bytes_to_jsonable(value):
    """Some Converse fields (e.g. reasoningContent.redactedContent) are
    boto3-typed as a raw bytes blob, not JSON-serializable -- and this value
    flows through JSON-lines transport (host_services_client ->
    llm_handler_server) on its way into an agency block. Marked and
    base64-encoded here so it survives that hop; _jsonable_to_bytes() below
    reverses it before replaying the block back to Converse."""
    if isinstance(value, (bytes, bytearray)):
        return {_BLOB_B64_KEY: base64.b64encode(bytes(value)).decode("ascii")}
    if isinstance(value, dict):
        return {k: _bytes_to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_bytes_to_jsonable(v) for v in value]
    return value


def _jsonable_to_bytes(value):
    if isinstance(value, dict):
        if set(value.keys()) == {_BLOB_B64_KEY}:
            return base64.b64decode(value[_BLOB_B64_KEY])
        return {k: _jsonable_to_bytes(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable_to_bytes(v) for v in value]
    return value


# Block slots a Converse field name can collide with; a colliding field rides
# as "<dialect prefix><name>" and is restored under its own name on egress.
_COLLIDING_BLOCK_SLOTS = ("type", "index", "block_type", "data", "ts_start", "ts_end")
_TOOL_USE_COLLIDING_SLOTS = (*_COLLIDING_BLOCK_SLOTS, "id", "arguments")
_TEXT_COLLIDING_SLOTS = (*_COLLIDING_BLOCK_SLOTS, "text")
_THINKING_COLLIDING_SLOTS = (*_COLLIDING_BLOCK_SLOTS, "text", "signature")
# Slots of Agency's own message, for a field of the Converse message itself.
_MESSAGE_COLLIDING_SLOTS = ("role", "blocks")


def _riding_fields(payload: dict, *consumed: str, slots: "tuple[str, ...]") -> dict:
    """The fields of a Converse object that a translation does not consume,
    ready to ride on an Agency block under their own names. A field named like
    one of the block's own *slots* rides under the dialect prefix instead."""
    rest = portable_content.remainder(payload, *consumed)
    renamed = {f"{_CONVERSE_TYPE_PREFIX}{name}": rest.pop(name) for name in slots if name in rest}
    return _bytes_to_jsonable({**rest, **renamed})


def _converse_usage_and_stop_reason(raw_result: dict) -> "tuple[dict, object]":
    """Agency's usage numbers and the stop reason of a Converse response. Both
    are consumed fields: the response itself rides whole on its metadata
    block, which portable_content.provider_envelope reads back."""
    usage = raw_result.get("usage") or {}
    input_tokens = usage.get("inputTokens", 0) or 0
    output_tokens = usage.get("outputTokens", 0) or 0
    # Full copy of Bedrock's usage dict, not a hand-picked subset.
    usage_dict = dict(usage)
    usage_dict["prompt_tokens"] = input_tokens
    usage_dict["completion_tokens"] = output_tokens
    usage_dict["total_tokens"] = usage.get("totalTokens") or (input_tokens + output_tokens)
    usage_dict["cache_read_tokens"] = usage.get("cacheReadInputTokens", 0) or 0
    usage_dict["cache_write_tokens"] = usage.get("cacheWriteInputTokens", 0) or 0
    return usage_dict, raw_result.get("stopReason")


def _record_converse_unknown_fragment(buffered: dict, fragment, riding: dict) -> None:
    """Buffer one stream fragment of an unknown native block, beside the
    fields its own event carried."""
    buffered["deltas"].append(fragment)
    buffered["fields"].update(riding)


def _buffered_converse_tool_use_delta(buffered: dict, index: int) -> dict:
    """The block delta a buffered Converse toolUse becomes. Every field of the
    buffer rides: the call itself, and whatever the provider set on the events
    that carried it."""
    return {
        **buffered["fields"],
        **portable_content.remainder(buffered, "id", "name", "json_parts", "fields"),
        "type": "block_delta",
        "index": index,
        "block_type": "tool_use",
        "id": buffered["id"],
        "name": buffered["name"],
        "arguments": "".join(buffered["json_parts"]),
    }


def _buffered_converse_unknown_delta(buffered: dict, index: int) -> dict:
    """The block delta the buffered stream fragments of an unknown native
    block become. Every field of the buffer rides: the fragments themselves,
    and whatever the provider set on the events that carried them."""
    return {
        **buffered["fields"],
        **portable_content.remainder(buffered, "native_type", "start", "deltas", "fields"),
        "type": "block_delta",
        "index": index,
        "block_type": _converse_native_block_type(buffered["native_type"]),
        "data": _bytes_to_jsonable({"start": buffered["start"], "deltas": buffered["deltas"]}),
    }


def _flatten_unknown_converse_fragment(fragment) -> dict:
    """Undo the streaming path's {"start": ..., "deltas": [...]} accumulation
    wrapper (see _format_stream_to_agency) so a round-tripped unknown block
    reconstructs the same shape Converse itself sent -- concatenating string
    fields across deltas. A non-streaming block's `data` has no such wrapper
    (it's already the final value), so it passes through unchanged. Mirrors
    anthropic.py's identical _flatten_unknown_fragment for its own unknown
    blocks."""
    if not isinstance(fragment, dict):
        return {}
    # Undo the base64-blob marking applied by _bytes_to_jsonable before this
    # was transported/logged as JSON, so blob fields (e.g.
    # reasoningContent.redactedContent) concatenate as bytes below rather
    # than as opaque marker dicts.
    fragment = _jsonable_to_bytes(fragment)
    if "start" in fragment or "deltas" in fragment:
        flat = dict(fragment.get("start") or {})
        for delta in fragment.get("deltas") or []:
            if not isinstance(delta, dict):
                continue
            for k, v in delta.items():
                prev = flat.get(k)
                if isinstance(v, str) and isinstance(prev, str):
                    flat[k] = prev + v
                elif isinstance(v, (bytes, bytearray)) and isinstance(prev, (bytes, bytearray)):
                    flat[k] = bytes(prev) + bytes(v)
                else:
                    flat[k] = v
        return flat
    return dict(fragment)


def _unknown_block_to_converse(b: dict) -> dict:
    return {
        b["type"][len(_CONVERSE_TYPE_PREFIX) :]: _flatten_unknown_converse_fragment(b.get("data"))
    }


def _flush_deferred_converse_text(out: list[dict], deferred: "list[str]") -> None:
    """Converse counterpart of anthropic._flush_deferred_text: text after the
    toolResult blocks of the preceding user message, never between a toolUse
    and its toolResult."""
    if not deferred:
        return
    if out and out[-1]["role"] == "user":
        out[-1]["content"].extend({"text": text} for text in deferred)
    else:
        out.extend({"role": "user", "content": [{"text": text}]} for text in deferred)
    deferred.clear()


def _content_blocks_to_converse(blocks: "list[dict]") -> "list[dict]":
    """Converse content blocks for a user-role message.

    Structural, not a type list: text and portable content get their wire
    shapes, every other block rides the catch-all as its native form."""

    content: "list[dict]" = []
    for b in blocks:
        if b["type"] == "metadata":
            # Host bookkeeping, not model-visible content.
            continue
        if b["type"] == "text":
            content.append({"text": b["text"]})
            marker = b.get("cache_control")
            if isinstance(marker, dict) and marker.get("type") in ("ephemeral", "persistent"):
                ttl = marker.get("ttl")
                content.append(
                    {
                        "cachePoint": {
                            "type": "default",
                            **({"ttl": ttl} if ttl is not None else {}),
                        }
                    }
                )
        elif b["type"] == "image":
            content.append(portable_content.image_to_converse(b))
        elif b["type"] == "document":
            content.append(portable_content.document_to_converse(b))
        elif b["type"].startswith(_CONVERSE_TYPE_PREFIX):
            content.append(_unknown_block_to_converse(b))
        else:
            legacy = portable_content.portable_from_prefixed(b)
            if legacy is not None:
                converter = (
                    portable_content.image_to_converse
                    if legacy["type"] == "image"
                    else portable_content.document_to_converse
                )
                content.append(converter(legacy))
            else:
                # Any other block rides in Converse's own typed-envelope
                # shape: {type_key: value}. A dialect-prefixed block's data
                # is its native payload (minus the redundant type tag); an
                # unprefixed block rides whole (minus index), so every field
                # of either survives.
                prefix = portable_content.dialect_prefix_of(b["type"])
                if prefix is not None:
                    native = portable_content.native_replay(b)
                    native.pop("type", None)
                    data = native.pop("data", None)
                    payload = data if data is not None else native
                    if isinstance(payload, dict):
                        payload = {k: v for k, v in payload.items() if k != "type"}
                    content.append({b["type"][len(prefix) :]: payload})
                else:
                    payload = {k: v for k, v in b.items() if k not in ("index",)}
                    block_type = payload.pop("type")
                    content.append({block_type: payload})
    return content


def _converse_blocks_with_cache_points(blocks: "list[dict]") -> "list[dict]":
    """Wire content blocks with each marked block followed by its cachePoint.

    Converse markers are positional: the cachePoint content block sits
    immediately after the content it covers. A block's marker rides its
    ``cache_control`` field (set by a harness or by agency's placement)."""
    out: "list[dict]" = []
    for block in blocks:
        out.append(block)
        cache_point = prompt_cache.converse_cache_point(block)
        if cache_point is not None:
            out.append(cache_point)
    return out


def _agency_messages_to_converse(messages: list[dict]) -> "tuple[object | None, list[dict]]":
    system_parts: "list" = []
    out: list[dict] = []
    conversation_started = False
    pending_tool_ids: "set[str]" = set()
    deferred_text: "list[str]" = []

    for m in messages:
        role = m.get("role")
        blocks = m.get("blocks") or []
        if role not in _SYSTEM_CLASS_ROLES:
            conversation_started = True
            if role != "tool":
                pending_tool_ids.clear()
                _flush_deferred_converse_text(out, deferred_text)
        if role in _SYSTEM_CLASS_ROLES:
            text = portable_content.text_of(blocks)
            non_text = [b for b in blocks if b["type"] != "text"]
            marker = next(
                (
                    prompt_cache.converse_cache_point(b)
                    for b in reversed(blocks)
                    if b.get("cache_control")
                ),
                None,
            )
            if not text and not non_text:
                continue
            if not conversation_started:
                if non_text:
                    system_parts.append(_content_blocks_to_converse(blocks))
                else:
                    system_parts.append(text)
                if marker is not None:
                    system_parts.append(marker)
            else:
                print(
                    f"[bedrock] WARNING: harness emitted a mid-conversation "
                    f"{role}-role message -- not valid per the Converse API "
                    "(system must be the top-level `system` parameter, never a "
                    "`messages` entry); sending it as `user` content at its "
                    "original position instead (after any pending tool results)"
                )
                if pending_tool_ids:
                    deferred_text.append(text)
                else:
                    out.append({"role": "user", "content": [{"text": text}]})
        elif role == "user":
            content = _converse_blocks_with_cache_points(_content_blocks_to_converse(blocks))
            out.append({"role": "user", "content": content or [{"text": ""}]})
        elif role == "assistant":
            content = []
            for b in blocks:
                if b["type"] == "metadata":
                    # Host bookkeeping, not model-visible content.
                    continue
                if b["type"] == "text":
                    content.append({"text": b["text"]})
                    marker = b.get("cache_control")
                    if isinstance(marker, dict) and marker.get("type") in (
                        "ephemeral",
                        "persistent",
                    ):
                        ttl = marker.get("ttl")
                        content.append(
                            {
                                "cachePoint": {
                                    "type": "default",
                                    **({"ttl": ttl} if ttl is not None else {}),
                                }
                            }
                        )
                elif b["type"] == "thinking":
                    signature = b.get("signature") or ""
                    if signature.startswith(ENCRYPTED_REASONING_TAG):
                        # Another provider's opaque reasoning state cannot be
                        # replayed as Converse reasoningText; the turn's text
                        # and tool calls are kept, like the Anthropic backend.
                        _warn_once(
                            ("converse_drops_foreign_reasoning",),
                            "dropping a reasoning block that carries another provider's opaque "
                            "state: it cannot be replayed on the Converse API, so the model will "
                            "not see that turn's reasoning.",
                        )
                        continue
                    reasoning_text: dict = {"text": b["text"]}
                    if signature:
                        reasoning_text["signature"] = signature
                    content.append({"reasoningContent": {"reasoningText": reasoning_text}})
                elif b["type"] == "tool_use":
                    try:
                        tool_input = json.loads(b["arguments"] or "{}")
                    except ValueError:
                        tool_input = {}
                    restored = {
                        name: b[f"{_CONVERSE_TYPE_PREFIX}{name}"]
                        for name in _TOOL_USE_COLLIDING_SLOTS
                        if f"{_CONVERSE_TYPE_PREFIX}{name}" in b
                    }
                    # Converse's toolUse is a strongly-typed shape with only
                    # toolUseId/name/input (the cache marker's wire form is
                    # the separate, positional cachePoint block below); a
                    # field the no-drop carry put here from elsewhere stays
                    # recorded on the block, never sent. ``restored`` still
                    # rides: a field whose own name collided with one of
                    # these slots is one of Converse's own, round-tripped
                    # back to it, not a foreign carry.
                    tool_use = {
                        **restored,
                        "toolUseId": b["id"],
                        "name": b["name"],
                        "input": tool_input,
                    }
                    content.append({"toolUse": tool_use})
                    tool_cache_point = prompt_cache.converse_cache_point(b)
                    if tool_cache_point is not None:
                        content.append(tool_cache_point)
                else:
                    content.extend(_content_blocks_to_converse([b]))
            # A turn can end with genuinely no text/tool_use/thinking (e.g.
            # gpt-5.6-terra ending a tool-loop with a bare stop, nothing else
            # in the message) -- Converse rejects an empty content array on
            # replay ("The content field in the Message object ... is
            # empty."), confirmed directly against Bedrock. Same fallback the
            # user-role branch above already uses.
            out.append(
                {
                    "role": "assistant",
                    "content": _converse_blocks_with_cache_points(content) or [{"text": ""}],
                }
            )
            pending_tool_ids = {c["toolUse"]["toolUseId"] for c in content if "toolUse" in c}
        elif role == "tool":
            result_block = next((b for b in blocks if b["type"] == "tool_result"), None)
            raw_content = result_block.get("raw_content") if result_block else None
            if raw_content is not None:
                # Structured content rides as its parts: each raw part is
                # already in the dialect's own wire shape (it came from an
                # ingress), so text parts become text blocks and every other
                # part rides verbatim.
                parts = raw_content if isinstance(raw_content, list) else [raw_content]
                content_blocks = []
                for part in parts:
                    if isinstance(part, dict) and part.get("type") == "text":
                        content_blocks.append({"text": part.get("text", "")})
                    elif isinstance(part, dict) and (
                        "text" in part or "image" in part or "document" in part
                    ):
                        content_blocks.append(part)
                    else:
                        content_blocks.append({"text": _jsonable_to_bytes(part).__repr__()})
            else:
                content_blocks = [{"text": result_block.get("text", "") if result_block else ""}]
            tool_result = {
                "toolUseId": result_block.get("tool_call_id", "") if result_block else "",
                "content": content_blocks or [{"text": ""}],
                "status": "error" if result_block and result_block.get("is_error") else "success",
            }
            if result_block and result_block.get("text") and raw_content is not None:
                # The block's own text rides beside the structured content
                # so neither form is lost.
                tool_result["agency_text"] = result_block["text"]
            if result_block:
                # Every other field of the result block rides on the wire
                # block: error flags and future fields alike.
                for key, value in result_block.items():
                    if key not in ("type", "index", "text", "tool_call_id", "raw_content"):
                        tool_result[key] = value
            result = {"toolResult": tool_result}
            cache_point = prompt_cache.converse_cache_point(result_block) if result_block else None
            prev = out[-1] if out and out[-1]["role"] == "user" else None
            if prev is not None:
                prev["content"].append(result)
            else:
                out.append({"role": "user", "content": [result]})
            if cache_point is not None:
                # The marker rides the result block (charged there by the
                # catch-all loop above); its wire form is positional.
                if prev is not None:
                    prev["content"].append(cache_point)
                else:
                    out[-1]["content"].append(cache_point)
                tool_result.pop("cache_control", None)
            pending_tool_ids.discard(result["toolResult"]["toolUseId"])
            if not pending_tool_ids:
                _flush_deferred_converse_text(out, deferred_text)
    _flush_deferred_converse_text(out, deferred_text)
    text_parts = [part for part in system_parts if isinstance(part, str)]
    if len(text_parts) == len(system_parts):
        return ("\n\n".join(system_parts) or None), out
    # Mixed text and block system parts: text becomes text blocks, blocks ride.
    system_blocks = [{"text": part} if isinstance(part, str) else part for part in system_parts]
    return (system_blocks or None), out


def _agency_tools_to_converse(tools: "list[dict] | None") -> "list[dict] | None":
    if not tools:
        return None
    converted = []
    for t in tools:
        fn = t.get("function", t)
        spec = {
            "name": fn.get("name", ""),
            "description": fn.get("description", ""),
            "inputSchema": {"json": fn.get("parameters") or {"type": "object", "properties": {}}},
        }
        # A harness's extra tool fields ride inside the toolSpec, each under
        # its own name; a future tool field survives the round trip.
        for fields_key in (
            "anthropic_tool_fields",
            "responses_tool_fields",
            "chatcompletions_tool_fields",
        ):
            for k, v in (t.get(fields_key) or {}).items():
                spec.setdefault(k, copy.deepcopy(v))
        # A Chat Completions harness's extras ride inside the function dict.
        for k, v in fn.items():
            if k not in ("name", "description", "parameters", "strict"):
                spec.setdefault(k, copy.deepcopy(v))
        # A harness's own tool-level cache marker lowers to the toolSpec's
        # positional cachePoint (Converse's only tool-marker form).
        marker = t.get("cache_control")
        if isinstance(marker, dict) and marker.get("type") in ("ephemeral", "persistent"):
            ttl = marker.get("ttl")
            spec["cachePoint"] = {
                "type": "default",
                **({"ttl": ttl} if ttl is not None else {}),
            }
        converted.append({"toolSpec": spec})
    return converted


def _agency_tool_choice_to_converse(tool_choice):
    """Converse's toolChoice has no "none" option (unlike OpenAI/Anthropic) --
    the caller drops `tools` entirely for that case instead of calling this."""
    if tool_choice == "auto":
        return {"auto": {}}
    if tool_choice == "required":
        return {"any": {}}
    if isinstance(tool_choice, dict):
        name = tool_choice.get("function", {}).get("name") or tool_choice.get("name")
        if name:
            return {"tool": {"name": name}}
    return None


class _BedrockConverseBackend(agllm):
    """Bedrock models that reject Mantle and need the native Converse API
    instead (see _needs_bedrock_converse) -- via boto3's bedrock-runtime
    client directly (no vendor SDK covers this shape)."""

    def make_client(self, timeout: httpx.Timeout):
        import boto3
        from botocore.config import Config as _BotoConfig

        region = self.agconfig.llm.region or "us-east-1"
        api_key = _require_bedrock_bearer_token(self.agconfig.llm)
        # boto3 has no per-client passthrough for a Bedrock API key bearer
        # token -- it's only ever resolved via this env var, read fresh on
        # every signed request (AWS's own documented mechanism for Bedrock
        # API keys). Last write wins if different Bedrock bearer tokens are
        # used concurrently in one process.
        os.environ["AWS_BEARER_TOKEN_BEDROCK"] = api_key
        return boto3.client(
            "bedrock-runtime",
            region_name=region,
            config=_BotoConfig(connect_timeout=timeout.connect, read_timeout=timeout.read),
        )

    def list_models(self) -> list:
        return []  # Bedrock's native Converse API has no OpenAI-style /v1/models

    def tokenize_url(self) -> "str | None":
        return None

    def _format_context_agency_to_backend(self, request: dict) -> dict:
        from .message_store import split_request_envelope

        messages, envelope = split_request_envelope(request["messages"])
        tools, tool_choice = envelope["tools"], envelope["tool_choice"]
        system, converse_messages = _agency_messages_to_converse(messages)
        kwargs: dict = dict(modelId=self.agconfig.llm.model or "", messages=converse_messages)
        if system:
            if isinstance(system, str):
                kwargs["system"] = [{"text": system}]
            else:
                kwargs["system"] = list(system)
        inference_config: dict = {
            "maxTokens": (
                self.agconfig.llm.max_completion_tokens
                or self.agconfig.llm.max_tokens
                or self.agconfig.llm.default_max_tokens
            )
        }
        if self.agconfig.llm.temperature is not None:
            inference_config["temperature"] = self.agconfig.llm.temperature
        if self.agconfig.llm.top_p is not None:
            inference_config["topP"] = self.agconfig.llm.top_p
        if self.agconfig.llm.stop is not None:
            stop = self.agconfig.llm.stop
            inference_config["stopSequences"] = [stop] if isinstance(stop, str) else list(stop)
        kwargs["inferenceConfig"] = inference_config
        converse_tools = None if tool_choice == "none" else _agency_tools_to_converse(tools)
        # Agency's own cache markers (llmconfig.cache_policy, default auto):
        # the last tool definition, the system prompt, the conversation
        # tail, as positional cachePoint blocks within the 4-slot budget.
        # Harness-placed markers (already lowered above) count first.
        policy = self._cache_placement()
        if policy:
            budget = prompt_cache.BreakpointBudget()
            charged = 0
            for message in converse_messages:
                charged += sum(1 for b in message.get("content", []) if "cachePoint" in b)
            if isinstance(kwargs.get("system"), list):
                charged += sum(1 for b in kwargs["system"] if "cachePoint" in b)
            if converse_tools:
                charged += sum(1 for t in converse_tools if "cachePoint" in t.get("toolSpec", {}))
            budget.charge(charged)
            marker = prompt_cache.marker_for(policy)
            cache_point = {
                "cachePoint": {
                    "type": "default",
                    **({"ttl": marker["ttl"]} if "ttl" in marker else {}),
                }
            }
            if policy.get("tools") and converse_tools:
                spec = converse_tools[-1].setdefault("toolSpec", {})
                if "cachePoint" not in spec and budget.take():
                    spec["cachePoint"] = dict(cache_point["cachePoint"])
            if policy.get("system"):
                system_list = kwargs.get("system")
                if isinstance(system_list, list) and system_list:
                    if not any("cachePoint" in b for b in system_list) and budget.take():
                        system_list.append(dict(cache_point))
            tail = int(policy.get("messages_tail", 0) or 0)
            if tail > 0 and converse_messages:
                start = max(0, len(converse_messages) - tail)
                for i in range(len(converse_messages) - 1, start - 1, -1):
                    content = converse_messages[i].get("content")
                    if not content or any("cachePoint" in b for b in content):
                        break
                    if budget.take():
                        content.append(dict(cache_point))
                    break
            budget.warn_dropped("bedrock-converse")
        if converse_tools:
            tool_config: dict = {"tools": converse_tools}
            converse_tool_choice = _agency_tool_choice_to_converse(tool_choice)
            if converse_tool_choice is not None:
                tool_config["toolChoice"] = converse_tool_choice
            kwargs["toolConfig"] = tool_config
        extra_body = self.agconfig.llm.extra_body or {}
        if extra_body:
            kwargs["additionalModelRequestFields"] = extra_body
        # The riding envelope: every harness request field Agency does not
        # consume rides in additionalModelRequestFields (Bedrock's own slot
        # for extra body fields); boto3 rejects unknown kwargs, so headers and
        # query params cannot ride on this wire and stay recorded only.
        # Dialect request fields (cache key, output cap, stream/toolcall/
        # reasoning spellings) are translated, not replayed; Converse has no
        # body slot for the key, so it stays recorded only.
        extra = prompt_cache.strip_dialect_request_fields(envelope["extra"])
        if extra:
            kwargs.setdefault("additionalModelRequestFields", {}).update(copy.deepcopy(extra))
        return kwargs

    def _call_backend(self, backend_request: dict):
        client = self.make_client(self._client_timeout())
        return client.converse(**_jsonable_to_bytes(backend_request))

    def _format_context_backend_to_agency(self, raw_result) -> dict:
        usage_dict, stop_reason = _converse_usage_and_stop_reason(raw_result)
        message = raw_result.get("output", {}).get("message", {})
        blocks: "list[dict]" = []
        for content_block in message.get("content", []):
            if "text" in content_block:
                blocks.append(
                    {
                        **_riding_fields(content_block, "text", slots=_TEXT_COLLIDING_SLOTS),
                        "type": "text",
                        "index": len(blocks),
                        "text": content_block["text"],
                    }
                )
            elif "toolUse" in content_block:
                tu = content_block["toolUse"]
                blocks.append(
                    {
                        **_riding_fields(content_block, "toolUse", slots=_TOOL_USE_COLLIDING_SLOTS),
                        **_riding_fields(
                            tu, "toolUseId", "name", "input", slots=_TOOL_USE_COLLIDING_SLOTS
                        ),
                        "type": "tool_use",
                        "index": len(blocks),
                        "id": tu.get("toolUseId", ""),
                        "name": tu.get("name", ""),
                        "arguments": json.dumps(tu.get("input", {})),
                    }
                )
            elif (
                "reasoningContent" in content_block
                and "reasoningText" in content_block["reasoningContent"]
            ):
                # Plain-text reasoning only -- a model that instead returns
                # opaque encrypted reasoning (openai.gpt-5.x's
                # {"redactedContent": ...}) falls through to the generic
                # unknown-block branch below, which round-trips the whole
                # reasoningContent value byte-for-byte. Mapping *that* to a
                # "thinking" block would silently lose the opaque payload and
                # reconstruct an empty reasoningText on replay -- confirmed
                # directly against Bedrock to 400 ("This model doesn't support
                # the reasoningContent.reasoningText.text field").
                reasoning_content = content_block["reasoningContent"]
                reasoning_text = reasoning_content["reasoningText"]
                blocks.append(
                    {
                        **_riding_fields(
                            content_block, "reasoningContent", slots=_THINKING_COLLIDING_SLOTS
                        ),
                        **_riding_fields(
                            reasoning_content, "reasoningText", slots=_THINKING_COLLIDING_SLOTS
                        ),
                        **_riding_fields(
                            reasoning_text, "text", "signature", slots=_THINKING_COLLIDING_SLOTS
                        ),
                        "type": "thinking",
                        "index": len(blocks),
                        "text": reasoning_text.get("text", ""),
                        "signature": reasoning_text.get("signature", ""),
                    }
                )
            elif content_block:
                # The first key names the block's native type; any further
                # keys ride on the block beside it.
                native_type = next(iter(content_block))
                blocks.append(
                    {
                        **_riding_fields(content_block, native_type, slots=_COLLIDING_BLOCK_SLOTS),
                        "type": _converse_native_block_type(native_type),
                        "index": len(blocks),
                        "data": _bytes_to_jsonable(content_block[native_type]),
                    }
                )
        blocks.append(
            {
                "type": "metadata",
                "index": len(blocks),
                "usage": usage_dict,
                "stop_reason": stop_reason,
                "data": _bytes_to_jsonable(
                    {k: v for k, v in raw_result.items() if k != "ResponseMetadata"}
                ),
            }
        )
        return {
            "message": {
                # Every field of the Converse message that is not its content
                # rides on Agency's own message.
                **_riding_fields(message, "content", "role", slots=_MESSAGE_COLLIDING_SLOTS),
                "role": "assistant",
                "blocks": blocks,
            },
            "usage": usage_dict,
            "stop_reason": stop_reason,
        }

    def _call_backend_stream(self, backend_request: dict, on_client=None):
        client = self.make_client(self._client_timeout())
        if on_client is not None:
            on_client(client)
        raw_stream = client.converse_stream(**_jsonable_to_bytes(backend_request))["stream"]
        return raw_stream, client

    def _format_stream_to_agency(self, raw_stream):
        usage_acc: "dict" = {}
        stop_reason = None
        tool_blocks: "dict[int, dict]" = {}  # index -> {"id", "name", "json_parts", "fields"}
        unknown_blocks: "dict[int, dict]" = {}  # index -> {"native_type", "start", "deltas", "fields"}
        raw_events: "list[dict]" = []

        for event in raw_stream:
            raw_events.append(event)
            if "contentBlockStart" in event:
                start_event = event["contentBlockStart"]
                idx = start_event.get("contentBlockIndex", 0)
                block_start = start_event.get("start") or {}
                start_event_fields = _riding_fields(
                    start_event, "contentBlockIndex", "start", slots=_TOOL_USE_COLLIDING_SLOTS
                )
                if "toolUse" in block_start:
                    tu = block_start["toolUse"]
                    tool_blocks[idx] = {
                        "id": tu.get("toolUseId", ""),
                        "name": tu.get("name", ""),
                        "json_parts": [],
                        "fields": {
                            **start_event_fields,
                            **_riding_fields(
                                block_start, "toolUse", slots=_TOOL_USE_COLLIDING_SLOTS
                            ),
                            **_riding_fields(
                                tu, "toolUseId", "name", slots=_TOOL_USE_COLLIDING_SLOTS
                            ),
                        },
                    }
                elif block_start:
                    # The first key names the block's native type; any further
                    # keys ride on the block beside it.
                    native_type = next(iter(block_start))
                    unknown_blocks[idx] = {
                        "native_type": native_type,
                        "start": block_start[native_type],
                        "deltas": [],
                        "fields": {
                            **start_event_fields,
                            **_riding_fields(
                                block_start, native_type, slots=_COLLIDING_BLOCK_SLOTS
                            ),
                        },
                    }
            elif "contentBlockDelta" in event:
                delta_event = event["contentBlockDelta"]
                idx = delta_event.get("contentBlockIndex", 0)
                delta = delta_event.get("delta") or {}
                if "text" in delta:
                    yield {
                        **_riding_fields(
                            delta_event,
                            "contentBlockIndex",
                            "delta",
                            slots=_TEXT_COLLIDING_SLOTS,
                        ),
                        **_riding_fields(delta, "text", slots=_TEXT_COLLIDING_SLOTS),
                        "type": "block_delta",
                        "index": idx,
                        "block_type": "text",
                        "text": delta["text"],
                    }
                elif "toolUse" in delta:
                    block = tool_blocks.get(idx)
                    if block is not None:
                        block["json_parts"].append(delta["toolUse"].get("input", "") or "")
                        block["fields"].update(
                            _riding_fields(
                                delta_event,
                                "contentBlockIndex",
                                "delta",
                                slots=_TOOL_USE_COLLIDING_SLOTS,
                            )
                        )
                        block["fields"].update(
                            _riding_fields(delta, "toolUse", slots=_TOOL_USE_COLLIDING_SLOTS)
                        )
                        block["fields"].update(
                            _riding_fields(
                                delta["toolUse"], "input", slots=_TOOL_USE_COLLIDING_SLOTS
                            )
                        )
                elif "reasoningContent" in delta:
                    rc = delta["reasoningContent"]
                    if "text" in rc or "signature" in rc:
                        yield {
                            **_riding_fields(
                                delta_event,
                                "contentBlockIndex",
                                "delta",
                                slots=_THINKING_COLLIDING_SLOTS,
                            ),
                            **_riding_fields(
                                delta, "reasoningContent", slots=_THINKING_COLLIDING_SLOTS
                            ),
                            **_riding_fields(
                                rc, "text", "signature", slots=_THINKING_COLLIDING_SLOTS
                            ),
                            "type": "block_delta",
                            "index": idx,
                            "block_type": "thinking",
                            **{name: rc[name] for name in ("text", "signature") if name in rc},
                        }
                    else:
                        # Opaque encrypted reasoning (e.g. openai.gpt-5.x's
                        # {"redactedContent": ...}) -- these models send no
                        # contentBlockStart for this block, so the entry is
                        # created lazily here instead. Preserved as opaque
                        # native data (see _format_context_backend_to_agency's
                        # identical reasoning) rather than mapped to
                        # "thinking", which would silently lose the payload
                        # and break replay (confirmed directly against
                        # Bedrock: replaying an empty reasoningText gets a
                        # 400 "This model doesn't support the
                        # reasoningContent.reasoningText.text field").
                        entry = unknown_blocks.setdefault(
                            idx,
                            {
                                "native_type": "reasoningContent",
                                "start": None,
                                "deltas": [],
                                "fields": {},
                            },
                        )
                        _record_converse_unknown_fragment(
                            entry,
                            rc,
                            {
                                **_riding_fields(
                                    delta_event,
                                    "contentBlockIndex",
                                    "delta",
                                    slots=_COLLIDING_BLOCK_SLOTS,
                                ),
                                **_riding_fields(
                                    delta, "reasoningContent", slots=_COLLIDING_BLOCK_SLOTS
                                ),
                            },
                        )
                elif idx in unknown_blocks:
                    _record_converse_unknown_fragment(
                        unknown_blocks[idx],
                        delta,
                        _riding_fields(
                            delta_event,
                            "contentBlockIndex",
                            "delta",
                            slots=_COLLIDING_BLOCK_SLOTS,
                        ),
                    )
            elif "contentBlockStop" in event:
                stop_event = event["contentBlockStop"]
                idx = stop_event.get("contentBlockIndex", 0)
                block = tool_blocks.pop(idx, None)
                if block is not None:
                    block["fields"].update(
                        _riding_fields(
                            stop_event, "contentBlockIndex", slots=_TOOL_USE_COLLIDING_SLOTS
                        )
                    )
                    yield _buffered_converse_tool_use_delta(block, idx)
                unknown = unknown_blocks.pop(idx, None)
                if unknown is not None:
                    unknown["fields"].update(
                        _riding_fields(
                            stop_event, "contentBlockIndex", slots=_COLLIDING_BLOCK_SLOTS
                        )
                    )
                    yield _buffered_converse_unknown_delta(unknown, idx)
            elif "messageStop" in event:
                stop_reason = event["messageStop"].get("stopReason")
            elif "metadata" in event:
                usage = event["metadata"].get("usage") or {}
                # Don't let a falsy field clobber an earlier real value.
                for k, v in usage.items():
                    if v or k not in usage_acc:
                        usage_acc[k] = v

        # If the stream ended (e.g. stopReason="max_tokens") while a tool_use
        # block was still open, contentBlockStop never fires for it -- flush
        # whatever JSON was collected so far instead of silently dropping the
        # call (same reasoning as anthropic.py's identical flush).
        for idx in sorted(tool_blocks):
            block = tool_blocks[idx]
            print(
                f"[agllm] WARNING: tool_use block {block['name']!r} (id={block['id']}) "
                f"truncated mid-stream (likely hit max_tokens) -- flushing partial "
                f"arguments instead of dropping the call"
            )
            yield _buffered_converse_tool_use_delta(block, idx)
        for idx in sorted(unknown_blocks):
            yield _buffered_converse_unknown_delta(unknown_blocks[idx], idx)

        input_tokens = usage_acc.get("inputTokens") or 0
        output_tokens = usage_acc.get("outputTokens") or 0
        usage_dict = dict(usage_acc)
        usage_dict["prompt_tokens"] = input_tokens
        usage_dict["completion_tokens"] = output_tokens
        usage_dict["total_tokens"] = usage_acc.get("totalTokens") or (input_tokens + output_tokens)
        usage_dict["cache_read_tokens"] = usage_acc.get("cacheReadInputTokens") or 0
        usage_dict["cache_write_tokens"] = usage_acc.get("cacheWriteInputTokens") or 0
        yield {
            "type": "block_delta",
            "index": _CONVERSE_METADATA_BLOCK_INDEX,
            "block_type": "metadata",
            "data": _bytes_to_jsonable(
                {"usage": usage_dict, "stop_reason": stop_reason, "raw_events": raw_events}
            ),
        }
        yield {"type": "usage", "usage": usage_dict, "stop_reason": stop_reason}


class _AnthropicAWSBackend(_AnthropicBackend):
    """Claude Platform on AWS via the anthropic SDK's AnthropicAWS client.

    Auth (resolved by the SDK): SigV4 via the default AWS credential chain,
    explicit aws_access_key/aws_secret_key, or an API key (config `api_key` /
    ANTHROPIC_AWS_API_KEY). Requires workspace_id (config /
    ANTHROPIC_AWS_WORKSPACE_ID) and aws_region (config `region` or
    `aws_region` / AWS_REGION) unless base_url is set.
    """

    def _client_kwargs(self, timeout: httpx.Timeout) -> dict:
        kwargs: dict = dict(timeout=_anthropic_sdk_timeout(timeout))
        api_key = self.agconfig.llm.api_key or os.environ.get("ANTHROPIC_AWS_API_KEY")
        if api_key:
            kwargs["api_key"] = api_key
        for key in ("aws_access_key", "aws_secret_key", "aws_session_token", "aws_profile"):
            value = getattr(self.agconfig.llm, key)
            if value:
                kwargs[key] = value
        region = self.agconfig.llm.aws_region or self.agconfig.llm.region
        if region:
            kwargs["aws_region"] = region
        workspace_id = (
            self.agconfig.llm.workspace_id
            or os.environ.get("ANTHROPIC_AWS_WORKSPACE_ID")
            or os.environ.get("ANTHROPIC_WORKSPACE_ID")
        )
        if workspace_id:
            kwargs["workspace_id"] = workspace_id
        base_url = (
            self.agconfig.llm.base_url
            or os.environ.get("ANTHROPIC_AWS_BASE_URL")
            or os.environ.get("ANTHROPIC_BASE_URL")
        )
        if base_url:
            kwargs["base_url"] = base_url
        return kwargs

    def make_client(self, timeout: httpx.Timeout):
        if _anthropic_sdk is None:
            raise RuntimeError(
                "provider='anthropicAWS' requires the 'anthropic' package: pip install anthropic"
            )
        if not hasattr(_anthropic_sdk, "AnthropicAWS"):
            raise RuntimeError(
                "provider='anthropicAWS' requires a recent 'anthropic' package with AnthropicAWS support"
            )
        return _anthropic_sdk.AnthropicAWS(**self._client_kwargs(timeout))

    def list_models(self) -> list:
        if _anthropic_sdk is None or not hasattr(_anthropic_sdk, "AnthropicAWS"):
            return []
        client = _anthropic_sdk.AnthropicAWS(
            **self._client_kwargs(httpx.Timeout(self.agconfig.llm.model_listing_timeout_seconds))
        )
        return list(client.models.list())

    def tokenize_url(self) -> "str | None":
        return None

    def known_context_limit(self, model: str) -> "int | None":
        return _known_anthropic_context_window(model)

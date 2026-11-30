"""OpenAI (and, via `.vllm`, any other OpenAI-compatible endpoint) backend."""

from __future__ import annotations
import copy
import re
import httpx
import openai

from .agllm import _NON_METADATA_HEADERS, StreamInterruptedError, agllm

# Message fields this ingress turns into structured blocks; every other
# non-empty field falls through to the catch-all as a prefixed block.
_HANDLED_MESSAGE_FIELDS = {"role", "content", "tool_calls", "reasoning_content", "function_call"}
_HANDLED_DELTA_FIELDS = {"role", "content", "reasoning_content", "tool_calls", "function_call"}
_CHATCOMPLETIONS_TYPE_PREFIX = "openai_chatcompletions_"
_METADATA_BLOCK_INDEX = 2**31 - 1  # reserved index, sorts after any real content-block index

_CHATCOMPLETIONS_TOOL_CHOICE_VALUES = {"auto", "required", "none"}

# OpenAI's /v1/models exposes no context metadata, so known limits are
# hardcoded. These are MAX INPUT TOKENS -- what Agency's `context_limit`
# means -- NOT the advertised 1,050,000-token total context window (which
# also has to fit the 128,000-token max output). Storing 1,050,000 here would
# push native's 90% compaction threshold (945,000) past the real 922,000
# input cap. Update when new models ship.
_OPENAI_MAX_INPUT_TOKENS: dict[str, int] = {
    "gpt-6-astra": 922_000,
    "gpt-6-sol": 922_000,
    "gpt-6.1-sol": 922_000,
    "gpt-6-luna": 922_000,
}

# What may follow a known model name and still be that same model: a dated
# snapshot ("-2026-05-18"). Anything else is a different model.
_OPENAI_SNAPSHOT_SUFFIX_RE = re.compile(r"(?:-\d{4}-\d{2}-\d{2})?")


def _known_openai_max_input_tokens(model: "str | None") -> "int | None":
    """Look up the known max input tokens for an OpenAI model ID, matching
    the name exactly or followed only by a dated snapshot suffix."""
    model = model or ""
    for known_id, limit in _OPENAI_MAX_INPUT_TOKENS.items():
        if model.startswith(known_id) and _OPENAI_SNAPSHOT_SUFFIX_RE.fullmatch(
            model[len(known_id) :]
        ):
            return limit
    return None


def _serialize_sdk_object(obj):
    dump = getattr(obj, "model_dump", None)
    if dump is not None:
        return dump()
    # Plain objects (test namespaces, older SDK shapes): read by name, with
    # model_dump's own semantics for pydantic extras (merged, not nested).
    if hasattr(obj, "__dict__") and not isinstance(obj, dict):
        fields = {k: v for k, v in vars(obj).items() if not k.startswith("_")}
        extra = fields.pop("model_extra", None)
        serialized = {k: _serialize_sdk_object(v) for k, v in fields.items()}
        if isinstance(extra, dict):
            for k, v in extra.items():
                serialized[k] = _serialize_sdk_object(v)
        return serialized
    return obj


def _chatcompletions_native_block_type(native_type: str) -> str:
    return f"{_CHATCOMPLETIONS_TYPE_PREFIX}{native_type}"


_TOOL_FIELD_SIDE_KEYS = (
    "anthropic_tool_fields",
    "responses_tool_fields",
    "chatcompletions_tool_fields",
)


def _chatcompletions_tools_of(tools: "list | None") -> "list | None":
    """Chat Completions tool dicts from any harness's tool form: the wire
    shape as the harness sent it, with a foreign dialect's extra tool fields
    merged in under their own names."""
    if not tools:
        return None
    converted = []
    for tool in tools:
        fn = tool.get("function", tool)
        if "function" in tool:
            rendered = copy.deepcopy(tool)
            for fields_key in _TOOL_FIELD_SIDE_KEYS:
                for k, v in (tool.get(fields_key) or {}).items():
                    rendered["function"].setdefault(k, copy.deepcopy(v))
                rendered.pop(fields_key, None)
            # A cache marker has no slot on this wire (implicit prefix
            # caching); it stays recorded in the request_envelope block.
            rendered.pop("cache_control", None)
        else:
            rendered = copy.deepcopy(fn)
            for fields_key in _TOOL_FIELD_SIDE_KEYS:
                for k, v in (tool.get(fields_key) or {}).items():
                    rendered.setdefault(k, copy.deepcopy(v))
            rendered.pop("cache_control", None)
        converted.append(rendered)
    return converted


def _catch_all_block(native_type: str, value, index: int) -> dict:
    """A prefixed block for any native field an agency block doesn't model.

    Falsy values ride too: an empty string or zero is information, not noise."""
    return {
        "type": _chatcompletions_native_block_type(native_type),
        "index": index,
        "data": value,
    }


def _thinking_blocks_signature(thinking_blocks) -> str:
    return "".join(
        b.get("signature") or ""
        for b in thinking_blocks or []
        if isinstance(b, dict) and b.get("type") == "thinking"
    )


def _is_chatcompletions_tool_choice(tool_choice) -> bool:
    if isinstance(tool_choice, str) and tool_choice in _CHATCOMPLETIONS_TOOL_CHOICE_VALUES:
        return True
    return (
        isinstance(tool_choice, dict)
        and tool_choice.get("type") == "function"
        and isinstance(tool_choice.get("function"), dict)
    )


class _OpenAICompatibleBackend(agllm):
    """Default backend: OpenAI, vLLM, litellm, or any other OpenAI-compatible
    endpoint. base_url is always required (see _validate_config) -- the
    openai SDK's own default (api.openai.com) is exactly the kind of silent
    wrong-endpoint footgun this backend exists to avoid: a real OpenAI key
    still needs base_url='https://api.openai.com/v1' spelled out."""

    def _validate_config(self) -> None:
        super()._validate_config()
        if not self.agconfig.llm.base_url:
            raise ValueError(
                f"agconfig.llm with provider={self.agconfig.llm.provider!r} "
                "requires an explicit base_url."
            )

    def make_client(self, timeout: httpx.Timeout) -> openai.OpenAI:
        return openai.OpenAI(
            api_key=self.agconfig.llm.api_key or "EMPTY",
            base_url=self.agconfig.llm.base_url,
            timeout=timeout,
            max_retries=self.agconfig.llm.sdk_max_retries,
        )

    def known_context_limit(self, model: str) -> "int | None":
        return _known_openai_max_input_tokens(model)

    def _response_ids(self, raw_result) -> dict:
        headers = getattr(getattr(raw_result, "response", None), "headers", None)
        get = getattr(headers, "get", None)
        if get is None:
            return {}
        return {
            name: value
            for name, value in headers.items()
            if name.lower() not in _NON_METADATA_HEADERS
        }

    def tokenize_url(self) -> "str | None":
        base_url: str = self.agconfig.llm.base_url or ""
        root = base_url.rstrip("/")
        if root.endswith("/v1"):
            root = root[:-3]
        return root or None

    def _format_context_agency_to_backend(self, request: dict) -> dict:
        from .message_store import split_request_envelope

        messages, envelope = split_request_envelope(request["messages"])
        tools, tool_choice = envelope["tools"], envelope["tool_choice"]
        tools = _chatcompletions_tools_of(tools)
        kwargs = self.build_kwargs(messages, tools)
        # Agency's fallback session-affinity key, when the harness emitted
        # none of its own (prompt_cache.py): OpenAI-family providers route
        # their prompt cache by this body field, capped at 64 characters.
        # A backend whose provider rejects unknown body fields (Gemini)
        # opts out; the key still rides as affinity headers.
        from . import prompt_cache

        affinity = prompt_cache.resolved_affinity_key(envelope, self._session_affinity_key())
        if affinity:
            if getattr(self, "accepts_prompt_cache_key", True):
                kwargs.setdefault("extra_body", {})["prompt_cache_key"] = (
                    prompt_cache.clamp_cache_key(affinity)
                )
            # opencode's rule: header-based affinity flows regardless of the
            # provider's body-field capability.
            kwargs.setdefault("extra_headers", {}).setdefault("x-session-affinity", affinity)
        # Responses-style clients such as Codex may send tool_choice="auto"
        # even after their hosted tools were filtered from a Chat Completions
        # request. OpenAI rejects tool_choice when no tools are present.
        if (
            kwargs.get("tools")
            and tool_choice is not None
            and _is_chatcompletions_tool_choice(tool_choice)
        ):
            kwargs["tool_choice"] = tool_choice
        # The riding envelope: every harness request field Agency did not
        # consume reaches the provider under its own name, and the harness's
        # non-credential headers and query params ride with it. Dialect
        # request fields (cache key, output cap, stream/toolcall/reasoning
        # spellings) are translated, not replayed -- this backend emits its
        # own form of each; the originals stay recorded in the store.
        extra = prompt_cache.strip_dialect_request_fields(envelope["extra"])
        if extra:
            kwargs.setdefault("extra_body", {}).update(copy.deepcopy(extra))
        headers = envelope["headers"]
        if headers:
            kwargs.setdefault("extra_headers", {}).update(copy.deepcopy(headers))
        # A dialect query param (Anthropic's ?beta=...) rides unless this
        # backend's provider rejects unknown query params (Gemini: "Cannot
        # bind query parameter", live-verified); the original stays recorded
        # either way.
        if getattr(self, "accepts_dialect_query_params", True):
            query = envelope["query"]
        else:
            query = prompt_cache.strip_dialect_query_fields(envelope["query"])
        if query:
            kwargs.setdefault("extra_query", {}).update(copy.deepcopy(query))
        return kwargs

    def _call_backend(self, backend_request: dict):
        client = self.make_client(self._client_timeout())
        try:
            return client.chat.completions.create(**backend_request)
        finally:
            client.close()

    def _format_context_backend_to_agency(self, raw_result) -> dict:
        choice = (raw_result.choices or [None])[0]
        usage = _serialize_openai_usage(getattr(raw_result, "usage", None))
        if choice is None:
            return {
                "message": {
                    "role": "assistant",
                    "blocks": [
                        {
                            "type": "metadata",
                            "index": 0,
                            "usage": usage,
                            "stop_reason": None,
                            "data": _serialize_sdk_object(raw_result),
                        }
                    ],
                },
                "usage": usage,
                "stop_reason": None,
            }
        message = choice.message
        blocks = []
        content = getattr(message, "content", None)
        if content:
            blocks.append({"type": "text", "index": 0, "text": content})
        for tc in getattr(message, "tool_calls", None) or []:
            blocks.append(
                {
                    "type": "tool_use",
                    "index": len(blocks),
                    "id": getattr(tc, "id", "") or "",
                    "name": getattr(tc.function, "name", "") or "",
                    "arguments": getattr(tc.function, "arguments", "") or "",
                }
            )
        function_call = getattr(message, "function_call", None)
        if function_call is not None:
            blocks.append(
                {
                    "type": "tool_use",
                    "index": len(blocks),
                    "id": "",
                    "name": getattr(function_call, "name", "") or "",
                    "arguments": getattr(function_call, "arguments", "") or "",
                }
            )
        reasoning = getattr(message, "reasoning_content", None)
        signature = _thinking_blocks_signature(getattr(message, "thinking_blocks", None))
        if reasoning or signature:
            thinking = {"type": "thinking", "index": len(blocks), "text": reasoning or ""}
            if signature:
                thinking["signature"] = signature
            blocks.append(thinking)
        message_dump = _serialize_sdk_object(message)
        if isinstance(message_dump, dict):
            for field, value in message_dump.items():
                if field in _HANDLED_MESSAGE_FIELDS:
                    continue
                if value is None:
                    # An optional SDK field at null is "absent", not
                    # information (refusal=None on every ordinary answer).
                    # Riding it re-emits a null delta field downstream that
                    # strict clients reject.
                    continue
                blocks.append(_catch_all_block(field, value, len(blocks)))
        stop_reason = getattr(choice, "finish_reason", None)
        blocks.append(
            {
                "type": "metadata",
                "index": len(blocks),
                "usage": usage,
                "stop_reason": stop_reason,
                "data": _serialize_sdk_object(raw_result),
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
        # Without stream_options.include_usage, the OpenAI streaming API
        # never sends a usage field on any chunk -- chunk_usage below would
        # be None for the entire stream, and every metadata block's usage
        # would be silently empty.
        raw_stream = client.chat.completions.create(
            **{**backend_request, "stream": True, "stream_options": {"include_usage": True}}
        )
        return raw_stream, client

    def _format_stream_to_agency(self, raw_stream):
        unknown_field_index: "dict[str, int]" = {}
        next_unknown_index = -3
        chunks = 0
        terminated = False
        for chunk in raw_stream:
            chunks += 1
            chunk_usage = getattr(chunk, "usage", None)
            choice = (chunk.choices or [None])[0]
            finish_reason = None
            if choice is not None:
                delta = choice.delta
                content = getattr(delta, "content", None)
                if content:
                    yield {
                        "type": "block_delta",
                        "index": -1,
                        "block_type": "text",
                        "text": content,
                    }
                reasoning = getattr(delta, "reasoning_content", None)
                if reasoning:
                    yield {
                        "type": "block_delta",
                        "index": -2,
                        "block_type": "thinking",
                        "text": reasoning,
                    }
                signature = _thinking_blocks_signature(getattr(delta, "thinking_blocks", None))
                if signature:
                    yield {
                        "type": "block_delta",
                        "index": -2,
                        "block_type": "thinking",
                        "signature": signature,
                    }
                for tc in getattr(delta, "tool_calls", None) or []:
                    fn = getattr(tc, "function", None)
                    yield {
                        "type": "block_delta",
                        "index": getattr(tc, "index", 0),
                        "block_type": "tool_use",
                        "id": getattr(tc, "id", None) or "",
                        "name": (getattr(fn, "name", None) or "") if fn else "",
                        "arguments": (getattr(fn, "arguments", None) or "") if fn else "",
                    }
                delta_dump = _serialize_sdk_object(delta)
                if isinstance(delta_dump, dict):
                    for field, value in delta_dump.items():
                        if field in _HANDLED_DELTA_FIELDS:
                            continue
                        if value is None:
                            # An optional SDK field at null is "absent", not
                            # information (refusal=None on every ordinary
                            # delta). Riding it re-emits a null delta field
                            # downstream that strict clients reject.
                            continue
                        if field not in unknown_field_index:
                            unknown_field_index[field] = next_unknown_index
                            next_unknown_index -= 1
                        yield {
                            "type": "block_delta",
                            "index": unknown_field_index[field],
                            "block_type": _chatcompletions_native_block_type(field),
                            "data": value,
                        }
                finish_reason = getattr(choice, "finish_reason", None)
            if chunk_usage is not None or finish_reason is not None:
                # A finish_reason closes the choice; the usage chunk (sent
                # because of include_usage) only ever follows it.
                terminated = True
                usage = _serialize_openai_usage(chunk_usage) if chunk_usage is not None else None
                # The metadata block is a plain block_delta -- like any other
                # unknown native field, it flows through the host server's
                # generic block accumulator with no dedicated handling
                # required there. All translation of what "usage"/
                # "stop_reason" mean stays in this backend, not the host
                # server.
                yield {
                    "type": "block_delta",
                    "index": _METADATA_BLOCK_INDEX,
                    "block_type": "metadata",
                    "data": {
                        "usage": usage,
                        "stop_reason": finish_reason,
                        "raw_chunk": _serialize_sdk_object(chunk),
                    },
                }
                yield {
                    "type": "usage",
                    "usage": usage,
                    "stop_reason": finish_reason,
                }
        if not terminated and self.agconfig.llm.strict_stream_termination:
            # The connection closed cleanly, but before the chunk that ends a
            # response. Whatever arrived is a fragment (possibly half a tool
            # call), never a finished turn.
            raise StreamInterruptedError(
                f"chat completions stream ended without a finish_reason after {chunks} chunk(s)",
                details={"chunks": chunks},
            )


def _detail(details, name):
    if details is None:
        return None
    return details.get(name) if isinstance(details, dict) else getattr(details, name, None)


def _serialize_openai_usage(usage) -> "dict | None":
    """Full copy of the SDK's usage object, not a hand-picked subset."""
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
    prompt_tokens = fields.pop("prompt_tokens", 0) or 0
    completion_tokens = fields.pop("completion_tokens", 0) or 0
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
        ("prompt_tokens_details", ("cached_tokens", "cache_write_tokens")),
        ("completion_tokens_details", ("reasoning_tokens",)),
    ):
        detail = serialized.get(details)
        if isinstance(detail, dict):
            for name in names:
                if name in detail:
                    serialized[name] = detail[name]
    return serialized

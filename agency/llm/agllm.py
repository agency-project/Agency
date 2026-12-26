from __future__ import annotations
import base64
import binascii
import contextvars
from contextlib import contextmanager, suppress
from typing import Generator
import httpx
import openai  # noqa: F401 — unused directly; tests patch agency.agllm.openai.OpenAI
from . import portable_content
from .message_store import safe_response_headers
from ..configs.agconfig import agconfig as agconfig_cls

try:
    import anthropic as _anthropic_sdk
except ImportError:
    _anthropic_sdk = None

# Mirrors openai.py's/anthropic.py's own prefix constants (can't import
# them: both those modules import this one). Used to reverse their
# unknown-field fallthrough when replaying history in build_kwargs.
_UNKNOWN_FIELD_PREFIXES = ("openai_chatcompletions_", "anthropic_")


def _gemini_wire_signature(signature: str) -> str:
    """A tool_use block's Gemini signature, in the wire's own base64 form.

    Mirrors gemini_api.py's own _encode_signature (duplicated, not
    imported: this module cannot import a harness adapter). A real Gemini
    signature is already wire-form base64 that does not decode as UTF-8
    text -- gemini_api.py's own ingress keeps it exactly as sent under this
    same slot, so re-encoding it here would double-encode it, which Google
    then rejects as corrupted rather than missing. A human-readable one
    (test fixtures) is not valid base64, so it is encoded fresh."""
    try:
        base64.b64decode(signature, validate=True)
        return signature
    except binascii.Error:
        return base64.b64encode(signature.encode("utf-8")).decode("ascii")


# The second-system-class-message warning below repeats on every LLM call of a
# harness that always does this, so it is printed once per process.


# Common per-call generation params every OpenAI-compatible server accepts as
# top-level chat.completions.create() kwargs (see agllm.build_kwargs's
# _OPENAI_GEN_PARAMS). vLLM (and other OpenAI-compatible servers with
# sampling extensions) additionally accept _VLLM_EXTRA_GEN_FIELDS via
# extra_body -- real OpenAI's API does not.
_OPENAI_GEN_FIELDS = frozenset(
    {
        "temperature",
        "max_completion_tokens",
        "max_tokens",
        "top_p",
        "frequency_penalty",
        "presence_penalty",
        "n",
        "stop",
        "logprobs",
        "seed",
        "extra_body",
    }
)
_VLLM_EXTRA_GEN_FIELDS = frozenset(
    {
        "top_k",
        "repetition_penalty",
        "min_p",
        "min_tokens",
        "guided_json",
        "guided_regex",
    }
)


_METADATA_BLOCK_INDEX = 2**31 - 1  # reserved index, sorts after any real content-block index


class UnusableResponseError(RuntimeError):
    """The provider answered, but with nothing an agent can act on.

    An HTTP 200 is not a completed turn: the body can be empty, cut off, or
    carry a provider error in a shape the SDK does not raise for. ``reason``
    names which, ``retryable`` says whether asking again can help (a model
    call has no side effect until its response is delivered, so a retry is
    always safe; it is only pointless for a request the provider rejects),
    and ``details`` keeps whatever identifies the upstream call.

    ``transient`` and ``status_code`` are what LlmHandlerServer copies into
    the error item a harness adapter turns into an HTTP response.
    """

    def __init__(
        self,
        reason: str,
        message: str,
        *,
        retryable: bool = True,
        status_code: int = 502,
        details: "dict | None" = None,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.retryable = retryable
        self.transient = retryable
        self.status_code = status_code
        self.details = dict(details or {})


class StreamInterruptedError(UnusableResponseError):
    """A stream ended without the event that marks a finished response."""

    def __init__(self, message: str, *, details: "dict | None" = None) -> None:
        super().__init__("stream_interrupted", message, details=details)


class ProviderResponseError(UnusableResponseError):
    """The provider reported a failure inside a successful HTTP response."""

    # Failures of the request itself: asking again returns the same answer.
    _REQUEST_ERROR_CODES = frozenset(
        {
            "invalid_prompt",
            "invalid_request_error",
            "context_length_exceeded",
            "content_filter",
            "content_policy_violation",
            "validation_error",
            "unsupported_value",
        }
    )
    # Quota failures are transient, but the caller must back off rather than
    # immediately ask again -- so they are never retried in place.
    _RATE_LIMIT_CODES = frozenset({"rate_limit_exceeded", "insufficient_quota", "throttling"})

    def __init__(self, message: str, *, code: "str | None" = None, details=None) -> None:
        code = str(code) if code else None
        request_error = code in self._REQUEST_ERROR_CODES
        rate_limited = code in self._RATE_LIMIT_CODES
        super().__init__(
            "rate_limited" if rate_limited else "provider_error",
            message,
            retryable=not (request_error or rate_limited),
            status_code=400 if request_error else (429 if rate_limited else 502),
            details={**(details or {}), "code": code},
        )
        self.transient = not request_error


# Which attempt of one harness request the current backend call is. Set by
# LlmHandlerServer around each call so that instrumentation wrapped around a
# backend (the benchmark's API telemetry) can tell a first attempt from a
# retry, and why it was retried, without the backend API carrying it.
_DISPATCH_ATTEMPT: "contextvars.ContextVar[dict | None]" = contextvars.ContextVar(
    "agency_llm_dispatch_attempt", default=None
)


@contextmanager
def dispatch_attempt(**fields):
    token = _DISPATCH_ATTEMPT.set(dict(fields))
    try:
        yield
    finally:
        _DISPATCH_ATTEMPT.reset(token)


def current_dispatch_attempt() -> "dict | None":
    return _DISPATCH_ATTEMPT.get()


_WARNED_ONCE: "set[tuple]" = set()


# Providers that take images in a Chat Completions tool message, which the
# format itself does not allow. LiteLLM converts them for the model behind it,
# and a model that takes no images answers with an error.
_TOOL_RESULT_IMAGE_PROVIDERS = {"litellm"}


def _warn_once(key: tuple, message: str) -> None:
    """A harness that keeps the offending message in its history would
    otherwise repeat the warning on every call of an agent loop; one per
    process per distinct cause is enough. Same as anthropic.py's."""
    if key not in _WARNED_ONCE:
        _WARNED_ONCE.add(key)
        print(f"[agllm] WARNING: {message}")


# ---------------------------------------------------------------------------
# agllm class -- one instance per agconfig, built via agllm.for_config().
# The per-provider backend (config holding, client building, capability
# hooks) and a thin outer wrapper around it, combined into one class. Reads
# every field (model, api_key, temperature, retry/timeout policy, ...)
# straight off self.agconfig -- see agency/configs/agconfig.py.
# ---------------------------------------------------------------------------


class agllm:
    """One instance per agconfig — knows how to build a client, answer
    capability questions (model listing, tokenize endpoint, context limit),
    and build request kwargs. Use `agllm.for_config(agconfig)` to get the
    right concrete subclass; don't instantiate a subclass directly.

    The given agconfig is cloned (self.agconfig) -- so this instance's own
    config is independent of the caller's; mutating the caller's original
    agconfig afterward does not affect it. To change its live config, call
    ``change_config()`` (or, for one-off dynamic fields, mutate
    ``instance.agconfig`` directly since that object is used fresh on every
    call).
    """

    def __init__(self, agconfig: "agconfig_cls") -> None:
        self.change_config(agconfig)

    @property
    def model(self) -> str:
        return self.agconfig.llm.model or ""

    def change_config(self, agconfig: "agconfig_cls") -> None:
        """Replace this instance's agconfig with a clone of the given one,
        then validate it's internally consistent for its own provider."""
        self.agconfig = agconfig.clone() if agconfig is not None else agconfig_cls()
        self._validate_config()

    def _validate_config(self) -> None:
        """No fields are unconditionally required at this base level: bedrock/
        anthropic credentials fall back to environment variables/IAM, and an
        empty model is a real (if useless) request rather than a malformed
        config. Concrete backends override this (calling super() first) to
        add their own checks -- e.g. _OpenAICompatibleBackend requires
        base_url, since that backend has no viable default endpoint for any
        provider name (openai/vllm/litellm/anything else)."""

    def get_config_copy(self) -> "agconfig_cls":
        """Return a clone of this instance's agconfig."""
        return self.agconfig.clone()

    @staticmethod
    def for_config(agconfig: "agconfig_cls") -> "agllm":
        from .bedrock import (
            _is_anthropic_bedrock_model,
            _needs_bedrock_converse,
            _needs_bedrock_responses,
            _AnthropicBedrockBackend,
            _BedrockConverseBackend,
            _BedrockResponsesBackend,
            _OpenAICompatibleBedrockBackend,
            _AnthropicAWSBackend,
        )
        from .anthropic import _AnthropicBackend
        from .openai import _OpenAICompatibleBackend

        provider = agconfig.llm.provider
        model = agconfig.llm.model or ""
        from ..harness.native_auth import NATIVE_PROVIDER

        if provider == NATIVE_PROVIDER:
            from .harness_default import (
                _NativeAnthropicPassthroughBackend,
                _NativeResponsesPassthroughBackend,
            )

            harness = agconfig.agent.harness
            if harness == "claude_code":
                return _NativeAnthropicPassthroughBackend(agconfig)
            if harness == "codex":
                return _NativeResponsesPassthroughBackend(agconfig)
            raise ValueError(
                f"harness_default provider is only supported for claude_code and codex, not {harness!r}"
            )
        if provider == "mock":
            from .mock import _MockBackend

            output = _MockBackend(agconfig)
        elif provider == "bedrock":
            if _is_anthropic_bedrock_model(model):
                output = _AnthropicBedrockBackend(agconfig)
            elif _needs_bedrock_responses(model):
                output = _BedrockResponsesBackend(agconfig)
            elif _needs_bedrock_converse(model):
                output = _BedrockConverseBackend(agconfig)
            else:
                output = _OpenAICompatibleBedrockBackend(agconfig)
        elif provider in ("anthropicAWS", "anthropic_aws"):
            output = _AnthropicAWSBackend(agconfig)
        elif provider == "anthropic":
            output = _AnthropicBackend(agconfig)
        elif provider == "openai_responses":
            from .openai_responses import _OpenAIResponsesBackend

            output = _OpenAIResponsesBackend(agconfig)
        elif provider in ("gemini", "google"):
            from .gemini import _GeminiBackend

            output = _GeminiBackend(agconfig)
        elif provider == "zai":
            from .zai import _ZaiBackend

            output = _ZaiBackend(agconfig)
        else:
            # _OpenAICompatibleBackend.__init__ -> change_config() validates the
            # required base_url -- no need to duplicate that check here just to
            # fail one call frame earlier.
            output = _OpenAICompatibleBackend(agconfig)
        return output

    def _cache_placement(self) -> dict:
        """The effective cache-marker placement policy (llm/prompt_cache.py)
        from this backend's llmconfig.cache_policy."""
        from . import prompt_cache

        return prompt_cache.resolve_policy(self.agconfig.llm.cache_policy)

    def _session_affinity_key(self) -> "str | None":
        """The operator's explicit session affinity key from llmconfig."""
        return self.agconfig.llm.session_affinity

    def make_client(self, timeout: httpx.Timeout):
        """Build and return a client exposing `.chat.completions.create()` and `.close()`."""
        raise NotImplementedError

    def list_models(self) -> list:
        """Best-effort model listing, used for context-limit lookups. Exceptions
        propagate to the caller (fetch_context_limit already wraps this).
        Override to return [] for backends with no listing capability."""
        client = self.make_client(httpx.Timeout(self.agconfig.llm.model_listing_timeout_seconds))
        return list(client.models.list())

    def tokenize_url(self) -> "str | None":
        """Root URL for a vLLM-style /tokenize endpoint, or None if unsupported."""
        return None

    def known_context_limit(self, model: str) -> "int | None":
        """Static fallback context window with no listing API to query.
        None if unknown -- caller falls back to agconfig.default_context_limit."""
        return None

    def retrieve_model(self, model: str):
        """Single-model lookup for an ID the listing didn't contain verbatim
        (e.g. an alias the provider resolves server-side). None when this
        backend has no such lookup or the model is unknown to the provider."""
        return

    @staticmethod
    def _context_limit_of(info) -> "int | None":
        extra = getattr(info, "model_extra", None) or {}
        if "max_model_len" in extra:
            return int(extra["max_model_len"])
        # OpenRouter's listing spells the window "context_length" (a plain
        # attribute on older SDKs, a model_extra field on newer ones).
        context_length = getattr(info, "context_length", None)
        if context_length is None:
            context_length = extra.get("context_length")
        if context_length is not None:
            return int(context_length)
        max_input_tokens = getattr(info, "max_input_tokens", None)
        if max_input_tokens is not None:
            return int(max_input_tokens)
        return None

    def fetch_context_limit(self) -> int:
        """Return this instance's model's context window size. Always live
        (never cached) -- call it fresh whenever the current value matters.

        Priority:
        1. ``self.agconfig.llm.context_limit`` — explicit user override
        2. Live API model listing, exact ID match — vLLM's ``max_model_len``
           (a model_extra field) or the Anthropic API's ``max_input_tokens``
        3. ``self.retrieve_model()`` — resolves aliases the listing only
           carries under another ID (Anthropic: "claude-haiku-4-5" is listed
           as "claude-haiku-4-5-20251001")
        4. A listing with exactly one model — a vLLM-style endpoint serving
           one model under a served-model-name that may differ from ours. A
           multi-model listing never lends another model's window.
        5. ``self.known_context_limit()`` — static fallback (e.g. Bedrock,
           which has no model-listing API at all); also caps 2-4
        6. ``self.agconfig.llm.default_context_limit`` — safe fallback so compaction always runs
        """
        if self.agconfig.llm.context_limit is not None:
            return int(self.agconfig.llm.context_limit)
        model_id = self.agconfig.llm.model or ""
        listed = self._listed_context_limit(model_id)
        known = self.known_context_limit(model_id)
        if listed is not None and known is not None:
            # A proxy's listing can carry the model's total window where the
            # known value is its input cap (LiteLLM lists gpt-6-luna at
            # 1,050,000 for a 922,000-token input cap); it never raises it.
            return min(listed, known)
        if listed is not None:
            return listed
        if known is not None:
            return known
        print(
            f"[agllm] WARNING: context limit unknown, falling back to {self.agconfig.llm.default_context_limit}"
        )
        return self.agconfig.llm.default_context_limit

    def _listed_context_limit(self, model_id: str) -> "int | None":
        """Steps 2-4 of `fetch_context_limit`: the window the API reports."""
        all_models: list = []
        try:
            all_models = self.list_models()
            for info in all_models:
                if info.id == model_id:
                    limit = self._context_limit_of(info)
                    if limit is not None:
                        return limit
        except Exception as _e:
            print(f"[agllm] WARNING: failed to retrieve max_model_len from API: {_e}")
        try:
            info = self.retrieve_model(model_id)
            limit = self._context_limit_of(info) if info is not None else None
            if limit is not None:
                return limit
        except Exception as _e:
            print(f"[agllm] WARNING: failed to retrieve model {model_id!r} from API: {_e}")
        if len(all_models) == 1:
            return self._context_limit_of(all_models[0])
        return None

    def _client_timeout(self) -> httpx.Timeout:
        return httpx.Timeout(
            connect=self.agconfig.llm.http_connect_timeout,
            read=self.agconfig.llm.stream_timeout,
            write=self.agconfig.llm.http_write_timeout,
            pool=self.agconfig.llm.http_pool_timeout,
        )

    def dispatch(self, request: dict) -> dict:
        backend_request = self._format_context_agency_to_backend(request)
        raw_result = self._call_backend(backend_request)
        return self._format_context_backend_to_agency(raw_result)

    def _format_context_agency_to_backend(self, request: dict) -> dict:
        raise NotImplementedError

    def _call_backend(self, backend_request: dict):
        raise NotImplementedError

    def _format_context_backend_to_agency(self, raw_result) -> dict:
        raise NotImplementedError

    def dispatch_stream(self, request: dict, on_client=None) -> "Generator[dict, None, None]":
        backend_request = self._format_context_agency_to_backend(request)
        raw_stream, client = self._call_backend_stream(backend_request, on_client)
        response_ids = self._response_ids(raw_stream)
        # Carried as a metadata fragment so an empty or unusable response is
        # still traceable upstream. Emitted with the first real item (not
        # when headers arrive) so time-to-first-item keeps its meaning, and
        # before it so the last metadata fragment stays the one with usage.
        ids_item = (
            {
                "type": "block_delta",
                "index": _METADATA_BLOCK_INDEX,
                "block_type": "metadata",
                "data": {"response_ids": response_ids},
            }
            if response_ids
            else None
        )
        try:
            try:
                for item in self._format_stream_to_agency(raw_stream):
                    if ids_item is not None:
                        yield ids_item
                        ids_item = None
                    yield item
            except Exception as error:
                if response_ids and not getattr(error, "response_ids", None):
                    with suppress(Exception):  # an exception type that rejects attributes
                        error.response_ids = response_ids
                raise
            if ids_item is not None:
                yield ids_item
        finally:
            close = getattr(client, "close", None)
            if close:
                close()

    def _response_ids(self, raw_result) -> dict:
        """Identifiers of the upstream call behind *raw_result* (an SDK
        result or stream), for tracing an unusable response in the
        provider's logs. {} for a backend that exposes none."""
        headers = getattr(getattr(raw_result, "response", None), "headers", None)
        return safe_response_headers(headers)

    def output_token_cap(self) -> int:
        """The output-token limit this backend sends with every request."""
        llm = self.agconfig.llm
        return int(llm.max_completion_tokens or llm.max_tokens or llm.default_max_tokens)

    def with_output_token_cap(self, tokens: int) -> "agllm":
        """A backend identical to this one except for its output-token limit.
        Used to re-ask after a response was cut off at the limit."""
        config = self.agconfig.clone()
        config.llm.max_completion_tokens = int(tokens)
        config.llm.max_tokens = None
        return agllm.for_config(config)

    def _call_backend_stream(self, backend_request: dict, on_client=None):
        raise NotImplementedError

    def _format_stream_to_agency(self, raw_stream) -> "Generator[dict, None, None]":
        raise NotImplementedError

    def _chatcompletions_user_content(self, blocks: "list[dict]") -> "list[dict]":
        """Chat Completions content parts for a message with non-text blocks.

        Structural, not a type list: text blocks become text parts, portable
        images/documents become their wire parts, and every other block --
        any future or foreign type -- rides as its native form under the
        catch-all. Nothing is dropped for lack of an entry in a table."""

        parts: "list[dict]" = []
        for b in blocks:
            if b["type"] == "metadata":
                # Host bookkeeping, not model-visible content.
                continue
            if b["type"] == "text":
                part = {"type": "text", "text": b.get("text", "")}
                # Every other field of the text block rides on the part,
                # except a cache marker: this wire has no slot (implicit
                # prefix caching), so it stays recorded in the store.
                for key, value in b.items():
                    if key not in ("type", "index", "text", "cache_control"):
                        part[key] = value
                parts.append(part)
            elif b["type"] == "image":
                parts.append(portable_content.image_to_chatcompletions(b))
            elif b["type"] == "document":
                parts.append(portable_content.document_to_chatcompletions(b))
            else:
                legacy = portable_content.portable_from_prefixed(b)
                if legacy is not None:
                    converter = (
                        portable_content.image_to_chatcompletions
                        if legacy["type"] == "image"
                        else portable_content.document_to_chatcompletions
                    )
                    parts.append(converter(legacy))
                else:
                    parts.append(portable_content.native_replay(b))
        return parts

    @staticmethod
    def _blocks_flatten_to_text(blocks: "list[dict]") -> bool:
        """Whether a message's blocks are all plain text blocks: the only
        shape a single content string can carry without loss."""
        return all(b.get("type") == "text" and set(b) <= {"type", "index", "text"} for b in blocks)

    def _recall_tool_call_extra(self, call_id: str):
        """The provider extras this backend saw on tool call *call_id*, for a
        harness that sent the call back without them; None if it kept none."""

    def build_kwargs(self, messages: list[dict], openai_tools: "list | None" = None) -> dict:

        _OPENAI_GEN_PARAMS = {
            "temperature",
            "reasoning_effort",
            "max_completion_tokens",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "n",
            "stop",
            "logprobs",
            "seed",
        }
        _EXTRA_BODY_GEN_PARAMS = {
            "top_k",
            "repetition_penalty",
            "min_p",
            "min_tokens",
            "guided_json",
            "guided_regex",
        }
        # OpenAI's Responses API added "developer" as a companion/successor to
        # "system" -- a harness built against that API (codex.py's generic
        # role-passthrough for its own "message" items) can emit either.
        # Chat-template validation that checks "system message must be at the
        # beginning" treats the two as the same class: a leading `system` at
        # index 0 plus a `developer` at index 1 still trips it, since it's a
        # *second* system-class message, not literally about the word
        # "system". Only the first system-class message encountered (whatever
        # its exact role name) may keep it; anything after becomes a `user`
        # message at its original position.
        _SYSTEM_CLASS_ROLES = {"system", "developer"}
        from .openai_responses import ENCRYPTED_REASONING_TAG

        def is_responses_reasoning(block):
            return block["type"] == "thinking" and (block.get("signature") or "").startswith(
                ENCRYPTED_REASONING_TAG
            )

        wire_messages: list[dict] = []
        conversation_started = False
        system_class_used = False
        for m in messages:
            role = m["role"]
            blocks = m.get("blocks") or []
            is_system_class = role in _SYSTEM_CLASS_ROLES
            if not is_system_class:
                conversation_started = True
            if role == "assistant":
                if any(is_responses_reasoning(b) for b in blocks):
                    # Chat Completions has no slot for a previous turn's
                    # reasoning item, so it cannot be replayed on this wire
                    # format. Say so instead of dropping it unseen.
                    _warn_once(
                        ("chat_drops_reasoning_state", self.agconfig.llm.provider),
                        "this conversation carries reasoning state from earlier turns, "
                        "which the Chat Completions wire format cannot send back -- the "
                        "model will not see its previous reasoning. Use "
                        "provider='openai_responses' to preserve it.",
                    )
                text = portable_content.text_of(blocks)
                tool_calls = []
                for b in blocks:
                    if b["type"] != "tool_use":
                        continue
                    # Every other field of the tool_use block rides on the
                    # tool call under its own name (Gemini's thought-
                    # signature carrier extra_content and future fields).
                    wire_call = {
                        **portable_content.block_remainder(
                            b, "type", "id", "name", "arguments", "function_extra", "signature"
                        ),
                        "id": b["id"],
                        "type": "function",
                        "function": {
                            "name": b["name"],
                            "arguments": b["arguments"],
                            **(b.get("function_extra") or {}),
                        },
                    }
                    if b.get("signature") and "extra_content" not in wire_call:
                        # Gemini attaches a continuity signature to each
                        # function call rather than to a thinking block; its
                        # own dialect (gemini_api.py) stores it under the
                        # same "signature" slot a thinking block would use.
                        # Restored here in the shape Gemini's own Chat
                        # Completions-compatible endpoint reads it in, so a
                        # call that crossed from that harness dialect still
                        # carries it when dispatched here; another
                        # provider's own Chat Completions wire just carries
                        # an extra field it does not read.
                        wire_call["extra_content"] = {
                            "google": {"thought_signature": _gemini_wire_signature(b["signature"])}
                        }
                    if "extra_content" not in wire_call:
                        # A harness that rebuilt the conversation dropped the
                        # call's extras; restore what the backend saw for this id.
                        extra = self._recall_tool_call_extra(b["id"])
                        if extra:
                            wire_call["extra_content"] = extra
                    tool_calls.append(wire_call)
                # Chat Completions permits null assistant content only when
                # the same message carries a tool call. Responses-style
                # clients can emit metadata-only assistant turns after their
                # hosted blocks are filtered, so preserve those as an empty
                # string instead of forwarding an invalid null-only message.
                wire_msg = {
                    "role": "assistant",
                    "content": text if text or not tool_calls else None,
                }
                if tool_calls:
                    wire_msg["tool_calls"] = tool_calls
                reasoning_text = "".join(
                    b["text"]
                    for b in blocks
                    if b["type"] == "thinking" and not is_responses_reasoning(b)
                )
                if reasoning_text:
                    wire_msg["reasoning_content"] = reasoning_text
                # Catch-all replay: any prefixed native block rides the wire
                # as its native form. No prefix list to maintain; the provider
                # decides what it accepts. Metadata blocks are host
                # bookkeeping, not model-visible content.
                for b in blocks:
                    if b["type"] == "metadata":
                        continue
                    prefix = portable_content.dialect_prefix_of(b["type"])
                    if prefix is not None:
                        native = portable_content.native_replay(b)
                        wire_msg[native.pop("type")] = native.get("data", native)
                # LiteLLM's replay shape for signed (Anthropic/Bedrock) thinking; overrides
                # any raw streamed thinking_blocks fragments resent just above.
                signed = [
                    b
                    for b in blocks
                    if b["type"] == "thinking"
                    and b.get("signature")
                    and not is_responses_reasoning(b)
                ]
                if signed:
                    wire_msg["thinking_blocks"] = [
                        {"type": "thinking", "thinking": b["text"], "signature": b["signature"]}
                        for b in signed
                    ]
            elif role == "tool":
                result_block = next((b for b in blocks if b["type"] == "tool_result"), None)
                # Chat Completions tool messages accept text parts only (plus
                # images on some providers): any other part is an error, never
                # silently left out.
                content = ""
                if result_block:
                    parts = portable_content.tool_result_parts_from_agency(
                        result_block,
                        "Chat Completions",
                        text=lambda part: {"type": "text", "text": part["text"]},
                        image=portable_content.image_to_chatcompletions
                        if self.agconfig.llm.provider in _TOOL_RESULT_IMAGE_PROVIDERS
                        else None,
                    )
                    if parts is None:
                        content = result_block.get("text", "")
                    elif all(part["type"] == "text" for part in parts):
                        content = "".join(part["text"] for part in parts)
                    else:
                        content = parts
                wire_msg = {
                    "role": "tool",
                    "tool_call_id": result_block.get("tool_call_id", "") if result_block else "",
                    "content": content,
                }
                if result_block:
                    # The block's other fields (error flags) ride as message
                    # fields -- except a cache marker, which this wire has no
                    # slot for (implicit prefix caching; stays recorded in
                    # the store).
                    for key, value in result_block.items():
                        if key not in (
                            "type",
                            "index",
                            "text",
                            "raw_content",
                            "tool_call_id",
                            "cache_control",
                        ):
                            wire_msg[key] = value
            elif is_system_class and (conversation_started or system_class_used):
                # The wire schema itself allows this role anywhere in the
                # array, but not every server's own chat template does --
                # Qwen3's (via transformers.apply_chat_template inside vLLM)
                # rejects a second system-class message outright ("System
                # message must be at the beginning"), even one that's itself
                # still ahead of the real conversation. Matches
                # anthropic.py's/bedrock.py's own handling of a
                # mid-conversation system message.
                text = portable_content.text_of(blocks)
                if not text and self._blocks_flatten_to_text(blocks):
                    continue
                _warn_once(
                    ("second_system_class", role),
                    f"harness emitted a second system-class "
                    f'(role:"{role}") message -- sending it as a `user` message '
                    "at its original position instead, since not every "
                    "OpenAI-compatible server's chat template tolerates more "
                    "than one (this warning is printed once)",
                )
                wire_msg = {"role": "user", "content": text or None}
                if not self._blocks_flatten_to_text(blocks):
                    wire_msg["content"] = self._chatcompletions_user_content(blocks)
            else:
                if is_system_class:
                    system_class_used = True
                text = portable_content.text_of(blocks)
                if self._blocks_flatten_to_text(blocks):
                    wire_msg = {"role": role, "content": text}
                else:
                    wire_msg = {
                        "role": role,
                        "content": self._chatcompletions_user_content(blocks),
                    }
            wire_messages.append(wire_msg)
        kwargs: dict = dict(
            model=self.agconfig.llm.model or "",
            messages=wire_messages,
        )
        for _p in _OPENAI_GEN_PARAMS:
            val = getattr(self.agconfig.llm, _p)
            if val is not None:
                kwargs[_p] = val
        if self.agconfig.llm.max_tokens is not None:
            print(
                "[agllm] WARNING: llm_config['max_tokens'] is deprecated; use 'max_completion_tokens' instead."
            )
            kwargs.setdefault("max_completion_tokens", self.agconfig.llm.max_tokens)
        if "max_completion_tokens" not in kwargs:
            kwargs["max_completion_tokens"] = self.agconfig.llm.default_max_tokens
        _extra_body: dict = dict(self.agconfig.llm.extra_body or {})
        for _p in _EXTRA_BODY_GEN_PARAMS:
            val = getattr(self.agconfig.llm, _p)
            if val is not None:
                _extra_body[_p] = val
        if _extra_body:
            kwargs["extra_body"] = _extra_body
        if openai_tools:
            kwargs["tools"] = openai_tools
        return kwargs


# Exception-translation tuples so callers (e.g. LlmHandlerServer) can catch
# both backend families without importing the anthropic package directly.
BAD_REQUEST_EXCS: tuple = (openai.BadRequestError, portable_content.UnsupportedContentError) + (
    (_anthropic_sdk.BadRequestError,) if _anthropic_sdk else ()
)
API_CONN_EXCS: tuple = (openai.APIConnectionError,) + (
    (_anthropic_sdk.APIConnectionError,) if _anthropic_sdk else ()
)
RATE_LIMIT_EXCS: tuple = (openai.RateLimitError,) + (
    (_anthropic_sdk.RateLimitError,) if _anthropic_sdk else ()
)
# Base/catch-all API error classes — covers mid-stream server-side error frames
# (e.g. openai._streaming raises openai.APIError directly, with no HTTP status
# to build a more specific subclass from) and any other APIStatusError subclass
# not special-cased above (e.g. InternalServerError). Callers should check the
# more specific tuples above first — BadRequestError/RateLimitError/connection
# errors are all subclasses of these and get their own handling.
API_ERROR_EXCS: tuple = (openai.APIError,) + ((_anthropic_sdk.APIError,) if _anthropic_sdk else ())

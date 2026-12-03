from __future__ import annotations

import asyncio
import copy
import itertools
import json
import queue
import ssl
import threading
import time
import uuid
from concurrent.futures import Future
from contextlib import suppress
from typing import TYPE_CHECKING, Callable

import httpx
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.requests import ClientDisconnect
from starlette.websockets import WebSocketDisconnect

from ...llm import (
    API_CONN_EXCS,
    API_ERROR_EXCS,
    BAD_REQUEST_EXCS,
    RATE_LIMIT_EXCS,
    UnusableResponseError,
)
from ...llm.agllm import agllm, dispatch_attempt
from ...llm.native_passthrough import NativeUpstreamError, native_auth_context
from ...llm.response_check import (
    EMPTY,
    TRUNCATED,
    ResponseVerdict,
    inspect_response,
    mark_incomplete_tool_calls,
)
from ...llm.message_store import (
    CREDENTIAL_HEADER_NAMES,
    MessageStore,
    replace_envelope_headers,
    split_request_envelope,
    split_tool_schema,
)
from ...llm.usage_tracker import LlmUsageTracker

if TYPE_CHECKING:
    from ...configs.agconfig import agconfig as agconfig_cls
    from ...agcontext import agcontext
    from ...observability.agdatalogger import agDataLogger

TRANSIENT_DISPATCH_EXCS = (
    RATE_LIMIT_EXCS + API_CONN_EXCS + API_ERROR_EXCS + (ssl.SSLError, OSError, httpx.TransportError)
)

_STREAM_QUEUE_MAXSIZE = 256
_STREAM_JOIN_TIMEOUT_S = 5.0


def _annotate(span, **metadata) -> None:
    annotate = getattr(span, "annotate", None)
    if annotate is not None:
        annotate(**metadata)


def _blocks_to_message(blocks: "dict[int, dict]") -> dict:
    return {
        "role": "assistant",
        "blocks": [{**blocks[i], "index": i} for i in sorted(blocks)],
    }


def _response_profile_metadata(message: dict, usage: "dict | None", stop_reason) -> dict:
    from ...observability.profiler import agprof

    usage = usage or {}
    input_tokens = usage.get("prompt_tokens")
    output_tokens = usage.get("completion_tokens")
    total_tokens = usage.get("total_tokens")
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens
    response = {
        **message,
        "blocks": [block for block in message.get("blocks", []) if block.get("type") != "metadata"],
    }
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "stop_reason": stop_reason,
        **agprof.detail_metadata("llm.response", response),
    }


def _display_tag(internal_kind: "str | None") -> "str | None":
    """A short, human label for the optional `agency_internal_kind` a
    caller's dispatch/check_tool_policy request carried (e.g.
    "example_worker" -> "Worker") -- None when there's nothing to tag. Kept
    generic (a prefix-strip + capitalize, not a hardcoded per-harness
    mapping) so any future "<namespace>_<role>"-shaped internal_kind value
    gets a reasonable label without this file needing to know about it."""
    if not internal_kind:
        return None
    label = internal_kind.rsplit("_", 1)[-1]
    return label.capitalize() if label else None


def _tag_response_message_for_display(response_message: "dict | None", tag: str) -> "dict | None":
    """A tagged DEEP COPY of `response_message`, for recording only -- the
    caller must keep using the original, untagged dict for anything that
    continues the actual conversation (the model's own context) or matches
    a tool call by name for dispatch. Only text content and tool_use block
    names get the tag; tool_result content is left alone since it's often
    raw JSON a viewer may try to parse, and the adjacent (now-tagged)
    tool_use block already carries the same attribution."""
    if response_message is None:
        return None
    tagged = copy.deepcopy(response_message)
    for block in tagged.get("blocks") or []:
        if block.get("type") == "tool_use" and block.get("name"):
            block["name"] = f"[{tag}] {block['name']}"
        elif block.get("type") == "text" and block.get("text"):
            block["text"] = f"[{tag}] {block['text']}"
    return tagged


def _classify_dispatch_exception(
    error: BaseException, *, native: bool = False
) -> "tuple[int, bool] | None":
    """(status_code, transient) for a known LLM-backend failure category, or
    None if *error* isn't one of them (caller re-raises it unmodified)."""
    if isinstance(error, NativeUpstreamError):
        return error.status_code, error.transient
    if native:
        status = getattr(getattr(error, "response", None), "status_code", None)
        if isinstance(status, int) and 400 <= status <= 599:
            return status, status in {408, 409, 425, 429} or status >= 500
    if isinstance(error, BAD_REQUEST_EXCS):
        return 400, False
    if isinstance(error, UnusableResponseError):
        return error.status_code, error.transient
    if isinstance(error, TRANSIENT_DISPATCH_EXCS):
        return 503, True
    return None


def _retry_in_place(error: BaseException) -> bool:
    """Whether a failure *after the response started* may be asked for again
    by the host itself.

    Nothing of a response reaches the harness before it is complete, so a
    second ask is invisible to it and cannot repeat a side effect. It is
    withheld where it cannot help or would be rude: a request the provider
    rejects, a rate limit (the transport/caller owns bounded backoff), and anything that is not an ordinary exception.
    """
    if not isinstance(error, Exception):
        return False
    if isinstance(error, UnusableResponseError):
        return error.retryable
    return not isinstance(error, BAD_REQUEST_EXCS + RATE_LIMIT_EXCS)


class _ResponsePolicy:
    """llmconfig's handling of unusable responses, read once per request."""

    def __init__(self, llm, *, native: bool = False) -> None:
        self.native = native
        self.unusable_retries = max(0, int(getattr(llm, "unusable_response_retries", 0) or 0))
        self.backoff_s = max(0.0, float(getattr(llm, "unusable_response_backoff_s", 0.0) or 0.0))
        self.fail_on_empty = bool(getattr(llm, "fail_on_empty_response", True))
        self.truncation_retries = max(0, int(getattr(llm, "truncation_retries", 0) or 0))
        self.multiplier = float(getattr(llm, "truncation_output_multiplier", 2.0) or 2.0)
        self.ceiling = getattr(llm, "truncation_max_output_tokens", None)
        if native:
            # A native CLI must see the original response and decide whether
            # to retry. Host regeneration would silently change its attempt
            # count, output budget, and handling of empty responses.
            self.unusable_retries = 0
            self.truncation_retries = 0
            self.fail_on_empty = False

    def inspect(self, message, stop_reason, *, empty_is_unusable=True):
        # The native CLI owns malformed/truncated output handling too. Never
        # turn the provider's original response into a host-generated error.
        if self.native:
            return ResponseVerdict(True)
        return inspect_response(message, stop_reason, empty_is_unusable=empty_is_unusable)

    def next_output_cap(self, current: int) -> "int | None":
        """The larger limit to re-ask with after a cut-off response, or None
        when there is no room left to raise it."""
        raised = int(current * self.multiplier)
        if self.ceiling is not None:
            raised = min(raised, int(self.ceiling))
        return raised if raised > current else None


def _unusable_error(
    reason: str, detail: str, attempts: int, cause: "BaseException | None"
) -> UnusableResponseError:
    """The error reported to the harness once asking again has not helped.
    Keeps the original failure's own text and its upstream identifiers."""
    ids = getattr(cause, "response_ids", None) or {}
    suffix = f"reason={reason}, attempts={attempts}"
    if ids:
        suffix += ", upstream=" + ",".join(f"{k}={v}" for k, v in sorted(ids.items()))
    error = UnusableResponseError(
        reason,
        f"{detail} ({suffix})",
        status_code=getattr(cause, "status_code", None) or 502,
        details={"attempts": attempts, **ids, **(getattr(cause, "details", None) or {})},
    )
    error.__cause__ = cause
    return error


def _response_ids_of(message: "dict | None") -> dict:
    """Upstream call identifiers a backend attached to the metadata block."""
    for block in (message or {}).get("blocks") or []:
        if block.get("type") != "metadata":
            continue
        fragments = block.get("data")
        for fragment in fragments if isinstance(fragments, list) else [fragments]:
            if isinstance(fragment, dict) and isinstance(fragment.get("response_ids"), dict):
                return fragment["response_ids"]
    return {}


# Headers never forwarded with a provider error: credentials and
# transport-internal hop headers. Everything else rides; a provider that
# adds a diagnostic header keeps it.
_CREDENTIAL_HEADERS = CREDENTIAL_HEADER_NAMES | frozenset(
    {
        "host",
        "content-length",
        "transfer-encoding",
        "connection",
        # The error body has already been decoded by httpx; forwarding
        # content-encoding makes the CLI try to decompress plain JSON/text.
        "content-encoding",
    }
)


def _forwardable_headers(headers) -> dict:
    return {
        key: value
        for key, value in (headers or {}).items()
        if key.lower() not in _CREDENTIAL_HEADERS
    }


def _provider_error_fields(error: BaseException) -> dict:
    body = getattr(error, "provider_error", None)
    if body is None:
        response = getattr(error, "response", None)
        if response is not None:
            try:
                body = response.json()
            except (ValueError, AttributeError):
                body = getattr(response, "text", None)
        if body is None:
            body = getattr(error, "body", None)
    fields = {"provider_error": copy.deepcopy(body)} if isinstance(body, (dict, str)) else {}
    headers = getattr(error, "provider_headers", None)
    if headers is None:
        headers = getattr(getattr(error, "response", None), "headers", {})
    safe = _forwardable_headers(headers)
    if safe:
        fields["provider_headers"] = safe
    return fields


class _DispatchError(Exception):
    """Raised by the non-streaming path; carries what build_app()'s route
    needs to translate this into an HTTP response."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        transient: bool,
        provider_error=None,
        provider_headers=None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.transient = transient
        self.provider_error = provider_error
        self.provider_headers = provider_headers


class _RequestAborted(Exception):
    """Internal signal that the HTTP caller disconnected at a safe boundary."""


class _StreamHandle:
    def __init__(
        self,
        q: "queue.Queue[dict]",
        cancel_event: threading.Event,
        call_label: "str | None" = None,
    ) -> None:
        self._queue = q
        self._queue_condition = threading.Condition()
        self._cancel_event = cancel_event
        self.call_label = call_label
        self._thread: "threading.Thread | None" = None
        self._stream_ref_lock = threading.Lock()
        self._stream_ref = None
        self._stream_closed = False
        # This connection's own exchange -- kept on the handle rather than a
        # shared instance-wide list so one connection's in-progress writes
        # can never race another connection's. See
        # LlmHandlerServer.get_all_transcripts(). None until the first
        # register_stream_exchange() call creates it.
        self._entry: "dict | None" = None
        self._transcript_lock = threading.Lock()

    def get_transcript(self) -> "list[dict]":
        with self._transcript_lock:
            return [dict(self._entry)] if self._entry is not None else []

    def register_stream_exchange(self, item: "dict | None" = None, **entry_fields) -> bool:
        with self._queue_condition:
            if item is not None:
                while self._queue.full() and not self._cancel_event.is_set():
                    self._queue_condition.wait()
            if self._cancel_event.is_set():
                return False
            # Transcript fields and queue admission share the same cancel
            # linearization point. A terminal item rejected after disconnect
            # must not make an undelivered response look committed.
            with self._transcript_lock:
                if self._entry is None:
                    self._entry = {
                        "request": None,
                        "response": None,
                        "usage": None,
                        "finish_reason": None,
                        "streaming": True,
                        "ts": time.time(),
                    }
                self._entry.update(entry_fields)
            if item is not None:
                self._queue.put_nowait(item)
                self._queue_condition.notify_all()
            return True

    def _set_stream_ref(self, stream) -> None:
        with self._stream_ref_lock:
            self._stream_ref = stream
        # Cancellation can win just before the backend publishes its client.
        # Re-check after publication so the producer cannot escape the wakeup
        # that cancel_and_join() relies on.
        if self._cancel_event.is_set():
            self._close_stream()

    def _close_stream(self) -> None:
        stream = None
        with self._stream_ref_lock:
            if not (self._stream_closed or self._stream_ref is None):
                self._stream_closed = True
                stream = self._stream_ref
        if stream is not None:
            try:
                stream.close()
            except BaseException:
                # A failed close must remain retryable. In particular, stop()
                # retains the handle after a timeout and may call cancel again.
                with self._stream_ref_lock:
                    if self._stream_ref is stream:
                        self._stream_closed = False
                raise

    def first(self) -> dict:
        with self._queue_condition:
            while self._queue.empty() and not self._cancel_event.is_set():
                self._queue_condition.wait()
            if self._cancel_event.is_set():
                return {
                    "type": "error",
                    "message": "LLM stream cancelled",
                    "transient": False,
                    "status_code": 499,
                }
            item = self._queue.get_nowait()
            self._queue_condition.notify_all()
            return item

    async def _next_item(self) -> dict:
        return await asyncio.to_thread(self.first)

    async def relay(self, first_item: dict):
        try:
            item = first_item
            while True:
                yield json.dumps(item) + "\n"
                if item["type"] in ("done", "error"):
                    return
                item = await self._next_item()
        finally:
            # This intentionally joins synchronously. Starlette cancels the
            # response task on disconnect; awaiting a shielded threadpool join
            # can let ASGI return while that detached join is still running.
            # The producer is made cancellation-aware below, so the join is
            # short and the attempt lease remains held until it is truly done.
            self.cancel_and_join()

    def cancel(self) -> None:
        # Wakes both sides of the bounded queue; this lock is the
        # linearization point after which no later item/field is admitted.
        with self._queue_condition:
            self._cancel_event.set()
            self._queue_condition.notify_all()
        self._close_stream()

    def cancel_and_join(self, timeout: "float | None" = None) -> bool:
        cancel_error: "BaseException | None" = None
        try:
            self.cancel()
        except BaseException as exc:
            cancel_error = exc
            # A transient provider-close failure leaves the close retryable.
            # Retry before an unbounded join so relay cleanup cannot strand
            # itself behind a producer that the first close failed to wake.
            with suppress(BaseException):
                self.cancel()

        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        stopped = thread is None or not thread.is_alive()
        if cancel_error is not None:
            raise cancel_error
        return stopped


class LlmHandlerServer:
    def __init__(
        self,
        agconfig: "agconfig_cls",
        data_logger: "agDataLogger",
        usage_tracker: "LlmUsageTracker",
        *,
        parent_context=None,
        request_id: "str | None" = None,
        skill_name: "str | None" = None,
        context: "agcontext | None" = None,
        outputs_complete: "Callable[[], bool] | None" = None,
    ) -> None:
        self._data_logger = data_logger
        self._usage_tracker = usage_tracker
        self._handles: "list[_StreamHandle]" = []
        self._handles_lock = threading.Lock()
        self._stopping = False
        # HTTP/UDS requests are handled on the host server's own thread, so
        # their contextvars do not automatically inherit the agent run span.
        # Keep the durable OTel context captured by HostServerManager and use
        # it explicitly for every LLM attempt span.
        self._parent_context = parent_context
        self._profile_context_provider = None
        # Non-streaming exchanges only
        self._transcript: "list[dict]" = []
        self._transcript_lock = threading.Lock()
        self._request_id = request_id
        from ...observability.profiler import agprof

        self._profile_attributes = {
            **agprof.current_execution_attributes(),
            **(
                {"request_id": request_id, "agency.run_id": request_id}
                if request_id is not None
                else {}
            ),
        }
        self._skill_name = skill_name
        # The skill run's agcontext. Its ``message_store`` is used here directly:
        # ``message_patch_lookup`` is applied to every request, and every message
        # and block hashed lands in its lookups. The engine sets the agcontext's
        # ``message_hash_list`` once the skill run has committed.
        self._context = context
        self._message_store = context.message_store if context is not None else MessageStore()
        # Per call_label, from the request's arrival until the reply: the hashes of
        # the messages the harness sent and of the patched messages sent to the LLM
        # backend, the harness's own message dicts (for the usage tracker), and the
        # keys of the patches that replaced a block.
        self._call_messages: "dict[str, dict]" = {}
        self._call_messages_lock = threading.Lock()
        self._outputs_complete = outputs_complete
        # The call_label of the latest request the harness itself made. Requests
        # Agency makes on its own behalf carry an ``agency_internal_kind`` (a
        # tool-policy check, the native harness's compaction summary) and are
        # skipped, so latest_request() -- what the context tools list and edit --
        # is always the harness's conversation.
        self._latest_call_label: "str | None" = None
        self._request_seq = itertools.count(1)

        self.change_config(agconfig)

    def _can_finish_empty(self, stop_reason, internal_kind) -> bool:
        # Tool output submission does not itself end a harness turn. Once
        # every required field is recorded, a normal empty stop is a valid
        # finish. Internal helper calls still need an answer of their own.
        return (
            stop_reason == "stop"
            and internal_kind is None
            and self._outputs_complete is not None
            and self._outputs_complete()
        )

    def get_all_transcripts(self) -> "list[dict]":
        with self._transcript_lock:
            entries = [dict(entry) for entry in self._transcript]
        with self._handles_lock:
            handles = list(self._handles)
        for handle in handles:
            entries.extend(handle.get_transcript())
        return entries

    def get_main_history(self, needle: "str | None" = None) -> "list[str]":
        """The skill run's final history as message hashes, which resolve against
        this server's ``message_store``. The main call is the one whose harness
        messages are the longest -- for a stateful harness the last -- and its
        reply goes on the end."""
        entries = [
            entry
            for entry in self.get_all_transcripts()
            if isinstance(entry.get("request"), dict)
            and isinstance(entry.get("response"), dict)
            and entry.get("harness_message_hashes") is not None
        ]
        if not entries:
            return []

        message_store = self._message_store
        candidates = entries
        if needle is not None:
            matching = [
                e
                for e in entries
                if any(
                    payload.get("text") == needle
                    for message_hash in e["harness_message_hashes"]
                    for _block_hash, payload in message_store.payloads(message_hash)
                )
            ]
            if matching:
                candidates = matching
        best = max(candidates, key=lambda e: len(e["harness_message_hashes"]))
        history = [
            message_hash
            for message_hash in best["harness_message_hashes"]
            if message_store.role(message_hash) != "system"
        ]
        history.append(message_store.add_message(best["response"]))
        return history

    def _tag_metadata_block(
        self,
        request_messages: "list[dict]",
        message: dict,
        *,
        ttft_ms: "float | None" = None,
        retries: "list[dict] | None" = None,
    ) -> None:
        """Enrich this exchange's metadata block with its own new (non-
        cumulative) prompt token count and the skill/request it belongs to."""
        blocks = message.get("blocks") or []
        metadata_block = next((b for b in blocks if b.get("type") == "metadata"), None)
        if metadata_block is None:
            return
        if retries:
            # Why earlier asks for this same turn were discarded.
            metadata_block["retries"] = retries
        if "usage" in metadata_block:
            usage = metadata_block.get("usage") or {}
            stop_reason = metadata_block.get("stop_reason")
        else:
            usage = None
            stop_reason = None
            data = metadata_block.get("data")
            if isinstance(data, list):
                for fragment in reversed(data):
                    if not isinstance(fragment, dict):
                        continue
                    if usage is None and fragment.get("usage"):
                        usage = fragment["usage"]
                    if stop_reason is None and fragment.get("stop_reason") is not None:
                        stop_reason = fragment["stop_reason"]
            usage = usage or {}
        prompt_tokens = usage.get("prompt_tokens", 0) or 0
        completion_tokens = usage.get("completion_tokens", 0) or 0
        metadata_block["usage"] = usage
        metadata_block["stop_reason"] = stop_reason
        metadata_block["ttft_ms"] = ttft_ms
        metadata_block["new_prompt_tokens"] = self._usage_tracker.resolve_new_prompt_tokens(
            request_messages, message, prompt_tokens, completion_tokens
        )
        metadata_block["request_id"] = self._request_id
        metadata_block["skill"] = self._skill_name

    def change_config(self, agconfig: "agconfig_cls") -> None:
        self._agconfig = agconfig
        self._backend = agllm.for_config(agconfig)

    def resolve_model(self) -> str:
        return self._backend.model or ""

    def _request_model(self, request: dict) -> str:
        resolved = self.resolve_model()
        if resolved:
            return resolved
        extra = split_tool_schema(request.get("messages") or [])[3]
        for key in ("anthropic_native_request", "openai_responses_native_request"):
            native = extra.get(key)
            if isinstance(native, dict):
                options = native.get("options")
                if isinstance(options, dict) and options.get("model"):
                    return str(options["model"])
        return ""

    def context_limit(self) -> "int | None":
        if self._agconfig.llm.auth_mode == "native":
            return None
        return self._backend.fetch_context_limit()

    def _record_retry(self, call_label, attempt: int, reason: str, detail: str, **extra) -> dict:
        """Durable record that one ask for this turn was discarded and why.
        The discarded attempt's stream fragments are transient; this is what
        remains of it."""
        entry = {"attempt": attempt, "reason": reason, "detail": detail, **extra}
        agname = getattr(self._data_logger, "_default_name", None)
        self._data_logger.record_event(
            type="llm_retry",
            payload={"request_id": self._request_id, "model": self.resolve_model(), **entry},
            call_label=call_label,
            term_message=f"[{agname}] LLM    ↻  attempt {attempt} discarded: {reason}",
            print_to_terminal=False,
        )
        return entry

    def dispatch(
        self,
        request: dict,
        *,
        abort_event: "threading.Event | None" = None,
        native_auth_headers: "dict[str, str] | None" = None,
    ) -> dict:
        from ...observability.profiler import agprof

        internal_kind = split_request_envelope(request.get("messages") or [])[1]["consumed"].get(
            "agency_internal_kind"
        )
        call_label = uuid.uuid4().hex[:12]
        request = self._prepare_request(
            request,
            abort_event=abort_event,
            call_label=call_label,
            internal_kind=internal_kind,
        )
        model_label = self._request_model(request)
        self._data_logger.record_event(
            type="agent_state",
            payload={
                "state": "waiting_llm",
                "causal_evidence": self._request_evidence(request),
                "request_id": self._request_id,
                "model": model_label,
            },
            update_latest_snapshot=True,
            flush=True,
            call_label=call_label,
        )
        finalized = False

        def finalize_error(error: BaseException) -> None:
            nonlocal finalized
            self._finalize_terminal(call_label, kind="error", request=request, error=error)
            finalized = True

        def finalize_cancelled() -> None:
            nonlocal finalized
            self._finalize_terminal(call_label, kind="cancelled", request=request)
            finalized = True

        def complete_failure(error: BaseException) -> None:
            if abort_event is not None and abort_event.is_set():
                finalize_cancelled()
                raise _RequestAborted from error
            finalize_error(error)

        def aborted() -> bool:
            return abort_event is not None and abort_event.is_set()

        policy = _ResponsePolicy(
            self._agconfig.llm,
            native=bool(
                {"anthropic_native_request", "openai_responses_native_request"}
                & split_tool_schema(request.get("messages") or [])[3].keys()
            ),
        )
        backend = self._backend
        unusable_left = policy.unusable_retries
        truncation_left = policy.truncation_retries
        retries: "list[dict]" = []
        attempt = 0
        try:
            while True:
                retry: "tuple | None" = None
                next_cap = None
                with agprof.span(
                    f"llm:attempt[{attempt}]",
                    parent_context=(
                        self._profile_context_provider()
                        if self._profile_context_provider
                        else self._parent_context
                    ),
                ) as attempt_span:
                    _annotate(
                        attempt_span,
                        **self._profile_attributes,
                        model=model_label or backend.model,
                        provider=type(backend).__name__,
                        call_label=call_label,
                        **agprof.detail_metadata("llm.messages", request.get("messages", [])),
                    )
                    t0 = time.perf_counter()
                    try:
                        with (
                            dispatch_attempt(
                                attempt=attempt,
                                retry_reason=retries[-1]["reason"] if retries else None,
                                call_label=call_label,
                            ),
                            native_auth_context(native_auth_headers),
                        ):
                            result = backend.dispatch(request)
                    except BaseException as error:
                        with suppress(BaseException):
                            _annotate(
                                attempt_span,
                                outcome="failure",
                                error_type=type(error).__name__,
                            )
                        if (
                            isinstance(error, UnusableResponseError)
                            and _retry_in_place(error)
                            and unusable_left > 0
                            and not aborted()
                        ):
                            retry = (error.reason, f"{type(error).__name__}: {error}")
                        else:
                            complete_failure(error)
                            classified = _classify_dispatch_exception(error, native=policy.native)
                            if classified is None:
                                raise
                            status_code, transient = classified
                            raise _DispatchError(
                                str(error),
                                status_code=status_code,
                                transient=transient,
                                **_provider_error_fields(error),
                            ) from error
                    else:
                        ttft_ms = round((time.perf_counter() - t0) * 1000, 3)
                        output_complete = self._can_finish_empty(
                            result["stop_reason"], internal_kind
                        )
                        verdict = policy.inspect(
                            result["message"],
                            result["stop_reason"],
                            empty_is_unusable=policy.fail_on_empty and not output_complete,
                        )
                        deliver = verdict.usable
                        if verdict.reason == TRUNCATED:
                            if truncation_left > 0:
                                next_cap = policy.next_output_cap(backend.output_token_cap())
                            if next_cap is None:
                                # No room left to raise the limit: hand the
                                # cut-off turn on, marked so no adapter can
                                # run its partial tool calls.
                                mark_incomplete_tool_calls(result["message"])
                                deliver = True
                        if deliver:
                            _annotate(
                                attempt_span,
                                outcome="success" if verdict.usable else "incomplete",
                                **_response_profile_metadata(
                                    result["message"], result["usage"], result["stop_reason"]
                                ),
                                ttft_ms=ttft_ms,
                            )
                            self._tag_metadata_block(
                                self._tracked_messages(call_label, request),
                                result["message"],
                                ttft_ms=ttft_ms,
                                retries=retries,
                            )
                            with self._transcript_lock:
                                self._transcript.append(
                                    {
                                        "request": request,
                                        "response": result["message"],
                                        "usage": result["usage"],
                                        "finish_reason": result["stop_reason"],
                                        "streaming": False,
                                        "ts": time.time(),
                                        **self._transcript_fields(call_label),
                                    }
                                )
                            self._finalize_success(
                                call_label, request, result["message"], internal_kind=internal_kind
                            )
                            finalized = True
                            result["structured_output_complete"] = output_complete
                            return result
                        _annotate(
                            attempt_span,
                            outcome="retry",
                            retry_reason=verdict.reason,
                            **_response_profile_metadata(
                                result["message"], result["usage"], result["stop_reason"]
                            ),
                        )
                        if verdict.reason != TRUNCATED and (unusable_left <= 0 or aborted()):
                            error = _unusable_error(
                                verdict.reason, verdict.detail, attempt + 1, None
                            )
                            complete_failure(error)
                            raise _DispatchError(
                                str(error), status_code=error.status_code, transient=True
                            ) from error
                        retry = (verdict.reason, verdict.detail)
                reason, detail = retry
                if reason == TRUNCATED:
                    truncation_left -= 1
                    retries.append(
                        self._record_retry(
                            call_label,
                            attempt,
                            reason,
                            detail,
                            output_token_cap=backend.output_token_cap(),
                            next_output_token_cap=next_cap,
                        )
                    )
                    backend = backend.with_output_token_cap(next_cap)
                else:
                    unusable_left -= 1
                    retries.append(self._record_retry(call_label, attempt, reason, detail))
                    delay = policy.backoff_s * (2 ** (len(retries) - 1))
                    if abort_event is not None:
                        abort_event.wait(delay)
                    elif delay:
                        time.sleep(delay)
                attempt += 1
        except BaseException as error:
            if not finalized:
                complete_failure(error)
            raise

    def _new_stream_handle(
        self,
        abort_event: "threading.Event | None" = None,
    ) -> _StreamHandle:
        return _StreamHandle(
            queue.Queue(maxsize=_STREAM_QUEUE_MAXSIZE),
            abort_event if abort_event is not None else threading.Event(),
            uuid.uuid4().hex[:12],
        )

    def start_stream(
        self,
        request: dict,
        *,
        abort_event: "threading.Event | None" = None,
        _handle: "_StreamHandle | None" = None,
        native_auth_headers: "dict[str, str] | None" = None,
    ) -> "_StreamHandle":
        from ...observability.profiler import agprof

        handle = _handle if _handle is not None else self._new_stream_handle(abort_event)
        if abort_event is not None and handle._cancel_event is not abort_event:
            raise ValueError("stream handle and abort event must use the same event")
        internal_kind = split_request_envelope(request.get("messages") or [])[1]["consumed"].get(
            "agency_internal_kind"
        )
        call_label = handle.call_label
        request = self._prepare_request(
            request,
            abort_event=handle._cancel_event,
            call_label=call_label,
            internal_kind=internal_kind,
        )
        model_label = self._request_model(request)
        self._data_logger.record_event(
            type="agent_state",
            payload={
                "state": "waiting_llm",
                "causal_evidence": self._request_evidence(request),
                "request_id": self._request_id,
                "model": model_label,
            },
            update_latest_snapshot=True,
            flush=True,
            call_label=call_label,
        )
        try:
            extra_kwargs = (
                {"native_auth_headers": native_auth_headers}
                if native_auth_headers is not None
                else {}
            )
            thread = agprof.spawn_traced(
                self._run_stream_producer,
                request,
                handle,
                internal_kind=internal_kind,
                daemon=True,
                **extra_kwargs,
            )
            with self._handles_lock:
                if self._stopping:
                    raise RuntimeError("LLM handler server is stopping")
                handle._thread = thread
                # Starting and publishing share the same synchronization
                # boundary as stop()'s snapshot. Shutdown therefore either
                # rejects this producer or observes and joins it.
                thread.start()
                self._handles.append(handle)
            return handle
        except BaseException as error:
            was_cancelled = handle._cancel_event.is_set()
            with suppress(BaseException):
                handle.cancel()
            with self._handles_lock:
                if handle in self._handles:
                    self._handles.remove(handle)
            handle._thread = None
            if was_cancelled:
                self._finalize_terminal(call_label, kind="cancelled", request=request)
                raise _RequestAborted from error
            self._finalize_terminal(call_label, kind="error", request=request, error=error)
            raise

    def stop(self) -> None:
        with self._handles_lock:
            self._stopping = True
            handles = list(self._handles)
        errors: "list[BaseException]" = []
        for handle in handles:
            try:
                handle.cancel()
            except BaseException as error:
                errors.append(error)
        alive: "list[_StreamHandle]" = []
        deadline = time.monotonic() + _STREAM_JOIN_TIMEOUT_S
        for handle in handles:
            thread = handle._thread
            if thread is None:
                continue
            if thread is threading.current_thread():
                alive.append(handle)
                continue
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
            if thread.is_alive():
                alive.append(handle)
        if alive:
            raise RuntimeError(f"{len(alive)} LLM stream producer(s) did not stop")
        if errors:
            raise RuntimeError("failed to cancel an LLM stream producer") from errors[0]

    @staticmethod
    def _spawn_http_worker(target, /, *args, **kwargs) -> "tuple[threading.Thread, Future]":
        from ...observability.profiler import agprof

        result: Future = Future()

        def run() -> None:
            try:
                result.set_result(target(*args, **kwargs))
            except BaseException as error:
                result.set_exception(error)

        thread = agprof.spawn_traced(run, daemon=True)
        thread.name = "llm-http-dispatch"
        thread.start()
        return thread, result

    async def _wait_for_http_worker(
        self,
        request: Request,
        thread: threading.Thread,
        result: Future,
        abort,
        cleanup=None,
    ) -> bool:
        async_result = asyncio.wrap_future(result)
        disconnect_task = asyncio.create_task(self._wait_for_disconnect(request))

        def abort_and_join() -> None:
            errors: "list[BaseException]" = []
            try:
                abort()
            except BaseException as error:
                errors.append(error)
            finally:
                thread.join()
                if cleanup is not None:
                    try:
                        cleanup()
                    except BaseException as error:
                        errors.append(error)
                async_result.cancel()
            if errors:
                raise errors[0]

        try:
            done, _pending = await asyncio.wait(
                {async_result, disconnect_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            # If completion and disconnect become visible in the same loop
            # turn, preserve the disconnect. Otherwise this receive would be
            # consumed and a later response-stage watcher could wait forever.
            if disconnect_task in done:
                abort_and_join()
                return True

            with suppress(BaseException):
                async_result.exception()
            disconnect_task.cancel()
            with suppress(asyncio.CancelledError):
                await disconnect_task
            thread.join()
            return False
        except asyncio.CancelledError:
            abort_and_join()
            raise
        finally:
            if not disconnect_task.done():
                disconnect_task.cancel()
                with suppress(asyncio.CancelledError):
                    await disconnect_task

    @staticmethod
    async def _wait_for_disconnect(request: Request) -> None:
        while True:
            message = await request.receive()
            if message["type"] == "http.disconnect":
                return

    async def _first_stream_item(self, request: Request, handle: _StreamHandle) -> dict:
        worker, result = self._spawn_http_worker(handle.first)
        disconnected = await self._wait_for_http_worker(
            request,
            worker,
            result,
            handle.cancel,
            handle.cancel_and_join,
        )
        if disconnected:
            raise ClientDisconnect
        return result.result()

    def build_app(self) -> FastAPI:
        app = FastAPI()
        # Endpoint caches may outlive this app; only the app owns invocation state.
        app.state.llm_handler_server = self

        @app.post("/dispatch")
        async def _dispatch(http_request: Request):
            server = http_request.app.state.llm_handler_server
            request = await http_request.json()
            # Pop native auth headers before any staging, hashing, logging, or
            # transcript capture so credentials remain strictly in memory.
            raw_auth = request.pop("native_auth_headers", None)
            native_auth_headers = (
                {str(k): str(v) for k, v in raw_auth.items()}
                if isinstance(raw_auth, dict)
                else None
            )
            try:
                if request.pop("stream", False):
                    abort_event = threading.Event()
                    handle = server._new_stream_handle(abort_event)
                    worker, result = server._spawn_http_worker(
                        server.start_stream,
                        request,
                        abort_event=abort_event,
                        _handle=handle,
                        native_auth_headers=native_auth_headers,
                    )
                    disconnected = await server._wait_for_http_worker(
                        http_request,
                        worker,
                        result,
                        handle.cancel,
                        handle.cancel_and_join,
                    )
                    if disconnected:
                        raise ClientDisconnect
                    result.result()
                    item = await server._first_stream_item(http_request, handle)
                    if item["type"] == "error":
                        if not handle.cancel_and_join():
                            raise RuntimeError("LLM stream producer did not stop")
                        return JSONResponse(
                            {
                                "error": {
                                    "message": item["message"],
                                    "transient": item["transient"],
                                    **{
                                        key: item[key]
                                        for key in ("provider_error", "provider_headers")
                                        if key in item
                                    },
                                }
                            },
                            status_code=item["status_code"],
                        )
                    return StreamingResponse(handle.relay(item), media_type="application/x-ndjson")

                abort_event = threading.Event()

                worker, result = server._spawn_http_worker(
                    server.dispatch,
                    request,
                    abort_event=abort_event,
                    native_auth_headers=native_auth_headers,
                )
                disconnected = await server._wait_for_http_worker(
                    http_request,
                    worker,
                    result,
                    abort_event.set,
                )
                if disconnected:
                    raise ClientDisconnect
                return JSONResponse(result.result())
            except _DispatchError as e:
                return JSONResponse(
                    {
                        "error": {
                            "message": str(e),
                            "transient": e.transient,
                            **_provider_error_fields(e),
                        }
                    },
                    status_code=e.status_code,
                )
            except _RequestAborted as error:
                raise ClientDisconnect from error

        @app.post("/native_passthrough")
        async def _native_passthrough(http_request: Request):
            import base64

            server = http_request.app.state.llm_handler_server
            if server._agconfig.llm.auth_mode != "native" or not hasattr(
                server._backend, "passthrough_http"
            ):
                return JSONResponse(
                    {"error": {"message": "native passthrough is not enabled"}}, status_code=404
                )
            payload = await http_request.json()
            raw_auth = payload.pop("native_auth_headers", None)
            native_auth_headers = (
                {str(k): str(v) for k, v in raw_auth.items()}
                if isinstance(raw_auth, dict)
                else None
            )
            method = str(payload.get("method", "POST")).upper()
            path = str(payload.get("path", ""))
            query = str(payload.get("query", ""))
            headers = payload.get("headers") if isinstance(payload.get("headers"), dict) else {}
            body_b64 = payload.get("body_b64") or ""
            try:
                content = base64.b64decode(body_b64) if body_b64 else b""
            except ValueError:
                return JSONResponse(
                    {"error": {"message": "invalid body encoding"}}, status_code=400
                )

            abort_event = threading.Event()
            worker, result = server._spawn_http_worker(
                server._backend.passthrough_http,
                method,
                path,
                query=query,
                headers=headers,
                content=content,
                native_auth_headers=native_auth_headers,
            )
            disconnected = await server._wait_for_http_worker(
                http_request,
                worker,
                result,
                abort_event.set,
            )
            if disconnected:
                raise ClientDisconnect
            try:
                status_code, resp_headers, body_bytes = result.result()
            except httpx.HTTPError:
                return JSONResponse(
                    {"error": {"message": "native upstream connection failed"}}, status_code=502
                )
            return Response(content=body_bytes, status_code=status_code, headers=resp_headers)

        @app.websocket("/ws/responses")
        async def _ws_responses(websocket: WebSocket):
            server = websocket.app.state.llm_handler_server
            await server._handle_native_responses_ws(websocket)

        @app.get("/resolve_model")
        def _resolve_model(http_request: Request) -> JSONResponse:
            server = http_request.app.state.llm_handler_server
            return JSONResponse({"model": server.resolve_model()})

        @app.get("/context_limit")
        def _context_limit(http_request: Request) -> JSONResponse:
            server = http_request.app.state.llm_handler_server
            return JSONResponse({"context_limit": server.context_limit()})

        return app

    async def _handle_native_responses_ws(self, downstream: WebSocket) -> None:
        """Relay native Codex Responses WebSocket turns through MessageStore + agDataLogger."""
        from dataclasses import dataclass, field
        from urllib.parse import urlsplit

        import anyio
        from websockets.asyncio.client import connect as websocket_connect
        from websockets.exceptions import ConnectionClosed, InvalidHandshake, InvalidStatus

        from ...harness.native_auth import AGENCY_NATIVE_TOKEN_HEADER
        from ...harness.protocol import ATTEMPT_TOKEN_HEADER
        from ...llm.message_store import forwardable_headers
        from ...llm.native_passthrough import _safe_response_headers
        from ...llm.responses_native import (
            NATIVE_REQUEST as RESPONSES_NATIVE_REQUEST,
            context_from_request as responses_context_from_request,
            native_result as responses_native_result,
            request_from_agency as responses_request_from_agency,
        )
        from ...observability.profiler import agprof

        if self._agconfig.llm.auth_mode != "native" or not hasattr(
            self._backend, "ws_upstream_target"
        ):
            await downstream.send_denial_response(Response(status_code=404))
            return

        hop_skip = {
            ATTEMPT_TOKEN_HEADER.lower(),
            AGENCY_NATIVE_TOKEN_HEADER.lower(),
            "host",
            "connection",
            "upgrade",
            "keep-alive",
            "proxy-authenticate",
            "proxy-authorization",
            "te",
            "trailer",
            "transfer-encoding",
            "content-length",
        }
        outbound_headers = [
            (k, v)
            for k, v in downstream.headers.items()
            if k.lower() not in hop_skip and not k.lower().startswith("sec-websocket-")
        ]
        # Safe headers (zero credentials) used only for MessageStore projection.
        safe_headers = forwardable_headers(downstream.headers)
        query_params = dict(downstream.query_params)
        ws_url, ssl_ctx = self._backend.ws_upstream_target(
            downstream.headers, "v1/responses", downstream.url.query
        )
        ws_host = urlsplit(ws_url).hostname
        proxy_arg = None if ws_host in {"127.0.0.1", "::1", "localhost"} else True

        @dataclass
        class _WsTurn:
            call_label: str
            request: dict
            model: str
            started_perf: float
            ttft_ms: "float | None" = None
            events: "list[dict]" = field(default_factory=list)
            finished: bool = False

        active_turns: "list[_WsTurn]" = []
        turns_by_id: "dict[str, _WsTurn]" = {}
        client_left = False

        def _parse_json_obj(data) -> "dict | None":
            try:
                parsed = json.loads(data)
            except (ValueError, UnicodeError):
                return None
            return parsed if isinstance(parsed, dict) else None

        def _prepare_ws_turn(raw_data, body: dict):
            call_label = uuid.uuid4().hex[:12]
            agency_ctx = responses_context_from_request(body, safe_headers, query_params)
            prepared = self._prepare_request(agency_ctx, call_label=call_label)
            model_label = self._request_model(prepared)
            self._data_logger.record_event(
                type="agent_state",
                payload={
                    "state": "waiting_llm",
                    "causal_evidence": self._request_evidence(prepared),
                    "request_id": self._request_id,
                    "model": model_label,
                },
                update_latest_snapshot=True,
                flush=True,
                call_label=call_label,
            )
            call = self._call_messages_of(call_label)
            outbound_data = raw_data
            if call and call.get("applied_patch_keys"):
                # Reconstruct the patched Responses frame only when a patch modified blocks.
                msgs, env = split_request_envelope(prepared["messages"])
                native = env["extra"][RESPONSES_NATIVE_REQUEST]
                rebuilt = responses_request_from_agency(
                    msgs, env["tools"], env["tool_choice"], native, self._agconfig.llm
                )
                patched_body = dict(rebuilt.get("extra_body") or {})
                if rebuilt.get("model"):
                    patched_body["model"] = rebuilt["model"]
                patched_body.setdefault("type", body.get("type", "response.create"))
                outbound_data = json.dumps(patched_body)
            turn = _WsTurn(
                call_label=call_label,
                request=prepared,
                model=model_label,
                started_perf=time.perf_counter(),
            )
            active_turns.append(turn)
            return outbound_data

        def _finalize_ws_turn(
            turn: _WsTurn,
            *,
            terminal_event: "dict | None" = None,
            cancelled: bool = False,
            error: "BaseException | None" = None,
        ) -> None:
            if turn.finished:
                return
            turn.finished = True
            for key in [k for k, t in turns_by_id.items() if t is turn]:
                del turns_by_id[key]
            if turn in active_turns:
                active_turns.remove(turn)
            with agprof.span(
                "llm:attempt[0]",
                parent_context=(
                    self._profile_context_provider()
                    if self._profile_context_provider
                    else self._parent_context
                ),
            ) as span:
                _annotate(
                    span,
                    **self._profile_attributes,
                    model=turn.model,
                    provider=type(self._backend).__name__,
                    call_label=turn.call_label,
                    transport="websocket",
                    **agprof.detail_metadata("llm.messages", turn.request.get("messages", [])),
                )
                if cancelled:
                    _annotate(span, outcome="cancelled")
                    self._finalize_terminal(turn.call_label, kind="cancelled", request=turn.request)
                    return
                if error is not None:
                    _annotate(span, outcome="failure", error_type=type(error).__name__)
                    self._finalize_terminal(
                        turn.call_label, kind="error", request=turn.request, error=error
                    )
                    return
                response_body = (
                    terminal_event.get("response")
                    if isinstance(terminal_event, dict)
                    and isinstance(terminal_event.get("response"), dict)
                    else {}
                )
                result = responses_native_result(response_body, turn.events)
                self._tag_metadata_block(
                    self._tracked_messages(turn.call_label, turn.request),
                    result["message"],
                    ttft_ms=turn.ttft_ms,
                )
                with self._transcript_lock:
                    self._transcript.append(
                        {
                            "request": turn.request,
                            "response": result["message"],
                            "usage": result["usage"],
                            "finish_reason": result["stop_reason"],
                            "streaming": False,
                            "ts": time.time(),
                            **self._transcript_fields(turn.call_label),
                        }
                    )
                etype = terminal_event.get("type") if isinstance(terminal_event, dict) else None
                if etype == "response.cancelled":
                    _annotate(span, outcome="cancelled")
                    self._finalize_terminal(turn.call_label, kind="cancelled", request=turn.request)
                elif etype in {"response.failed", "error"}:
                    _annotate(span, outcome="failure")
                    self._finalize_terminal(
                        turn.call_label,
                        kind="error",
                        request=turn.request,
                        error=RuntimeError(f"upstream websocket {etype}"),
                    )
                else:
                    _annotate(
                        span,
                        outcome="success",
                        ttft_ms=turn.ttft_ms,
                        **_response_profile_metadata(
                            result["message"], result["usage"], result["stop_reason"]
                        ),
                    )
                    self._finalize_success(turn.call_label, turn.request, result["message"])

        try:
            async with websocket_connect(
                ws_url,
                additional_headers=outbound_headers,
                proxy=proxy_arg,
                max_size=None,
                subprotocols=downstream.scope.get("subprotocols") or None,
                user_agent_header=None,
                **({"ssl": ssl_ctx} if ssl_ctx is not None else {}),
            ) as upstream:
                resp_headers = _safe_response_headers(list(upstream.response.headers.raw_items()))
                accept_headers = [
                    (k.lower().encode("latin-1"), v.encode("latin-1"))
                    for k, v in resp_headers.items()
                    if not k.lower().startswith("sec-websocket-")
                    and k.lower() not in {"date", "server"}
                ]
                await downstream.accept(subprotocol=upstream.subprotocol, headers=accept_headers)

                async with anyio.create_task_group() as group:

                    async def client_messages() -> None:
                        nonlocal client_left
                        try:
                            while True:
                                message = await downstream.receive()
                                if message["type"] == "websocket.disconnect":
                                    client_left = True
                                    break
                                data = message.get("text")
                                if data is None:
                                    data = message.get("bytes", b"")
                                body = _parse_json_obj(data)
                                outbound_data = data
                                if (
                                    body is not None
                                    and body.get("type") == "response.create"
                                    and body.get("generate") is not False
                                ):
                                    outbound_data = await asyncio.to_thread(
                                        _prepare_ws_turn, data, body
                                    )
                                await upstream.send(outbound_data)
                        except (WebSocketDisconnect, ConnectionClosed, OSError):
                            client_left = True
                        finally:
                            group.cancel_scope.cancel()

                    async def provider_messages() -> None:
                        nonlocal client_left
                        try:
                            async for data in upstream:
                                if isinstance(data, str):
                                    await downstream.send_text(data)
                                else:
                                    await downstream.send_bytes(data)
                                value = _parse_json_obj(data)
                                if value is None:
                                    continue
                                response_obj = value.get("response")
                                response_id = (
                                    response_obj.get("id")
                                    if isinstance(response_obj, dict)
                                    else None
                                ) or value.get("response_id")
                                turn = turns_by_id.get(response_id) if response_id else None
                                if turn is None:
                                    turn = next((t for t in active_turns if not t.finished), None)
                                if turn is None:
                                    continue
                                if response_id:
                                    turns_by_id[response_id] = turn
                                if turn.ttft_ms is None:
                                    turn.ttft_ms = round(
                                        (time.perf_counter() - turn.started_perf) * 1000, 3
                                    )
                                turn.events.append(value)
                                if value.get("type") in {
                                    "response.completed",
                                    "response.incomplete",
                                    "response.failed",
                                    "response.cancelled",
                                    "error",
                                }:
                                    await asyncio.to_thread(
                                        _finalize_ws_turn, turn, terminal_event=value
                                    )
                            await downstream.close(code=upstream.close_code or 1000)
                        except ConnectionClosed as exc:
                            code = exc.rcvd.code if exc.rcvd else 1006
                            with suppress(Exception):
                                await downstream.close(
                                    code=code if code not in (1005, 1006, 1015) else 1011
                                )
                        except (WebSocketDisconnect, OSError):
                            client_left = True
                        finally:
                            group.cancel_scope.cancel()

                    group.start_soon(client_messages)
                    group.start_soon(provider_messages)
        except InvalidStatus as exc:
            response = exc.response
            safe_err_headers = _safe_response_headers(list(response.headers.raw_items()))
            await downstream.send_denial_response(
                Response(
                    content=bytes(response.body or b""),
                    status_code=response.status_code,
                    headers=safe_err_headers,
                )
            )
        except (OSError, TimeoutError, InvalidHandshake):
            await downstream.send_denial_response(Response(status_code=502))
        finally:
            for turn in list(active_turns):
                if not turn.finished:
                    if client_left:
                        _finalize_ws_turn(turn, cancelled=True)
                    else:
                        _finalize_ws_turn(
                            turn, error=RuntimeError("upstream websocket closed mid-response")
                        )

    # ------------------------------------------------------------------
    # internal
    # ------------------------------------------------------------------

    def _prepare_request(
        self,
        request: dict,
        *,
        abort_event: "threading.Event | None" = None,
        call_label: "str | None" = None,
        internal_kind: "str | None" = None,
    ) -> dict:
        prepared = copy.deepcopy(request)
        if abort_event is not None and abort_event.is_set():
            raise _RequestAborted
        if call_label is not None:
            # Hash once, right after translation; everything below (the patches,
            # the record, the committed history) reuses these hashes.
            self._stage_request(prepared, call_label, internal_kind=internal_kind)
        return prepared

    def _inject_session_affinity_messages(self, messages: "list[dict]") -> None:
        """Attach the resolved cache-affinity key when the harness emitted none.

        The harness's own key (a prompt_cache_key body field or an
        x-session-affinity header) already rides the envelope untouched and
        wins. Otherwise the resolved key -- llmconfig.session_affinity, else
        the conversation's minted key -- rides as agency affinity headers on
        the request_envelope message's request_headers block, and each backend
        lowers it to its wire's native form. Called on the patched copy the
        backend is dispatched with, after the harness's messages were hashed
        for the record. A request with no request_envelope message gets none
        fabricated: agency's additions ride only the envelope the harness
        actually sent."""
        from ...llm import prompt_cache
        from ...llm.message_store import REQUEST_ENVELOPE_ROLE

        if not any(message.get("role") == REQUEST_ENVELOPE_ROLE for message in messages):
            return
        envelope = split_request_envelope(messages)[1]
        if prompt_cache.harness_cache_key(envelope) or prompt_cache.header_affinity_key(envelope):
            # The harness owns this request's affinity; agency adds nothing.
            return
        key = self._agconfig.llm.session_affinity
        if key is None and self._context is not None:
            key = self._context.resolved_session_affinity_key()
        if not key:
            return
        headers = {
            name: key
            for name in prompt_cache.AGENCY_AFFINITY_HEADER_NAMES
            if envelope["headers"].get(name) is None
        }
        if not headers:
            return
        replace_envelope_headers(messages, {**envelope["headers"], **headers})

    # ------------------------------------------------------------------
    # Message hashing and the persistent message_patch_lookup (llm/message_store.py)
    # ------------------------------------------------------------------

    def _stage_request(
        self, prepared: dict, call_label: str, *, internal_kind: "str | None" = None
    ) -> None:
        """Hash the harness's (translated) messages, then replace the request's
        messages with the same messages rebuilt through ``message_patch_lookup``."""
        harness_messages = prepared.get("messages")
        if not isinstance(harness_messages, list):
            return
        applied_patch_keys: "set[str]" = set()
        with self._message_store:
            harness_message_hashes = self._message_store.add_messages(harness_messages)
            patched_messages = self._message_store.materialize(
                harness_message_hashes, applied_patch_keys
            )
            # Affinity injection on the patched copy, after the harness-side
            # hashing: the headers are agency's addition, not the harness's
            # emission, so the harness's recorded messages stay exactly what
            # it sent and the patched hashes match what the backend sees.
            if self._agconfig.llm.auth_mode != "native":
                self._inject_session_affinity_messages(patched_messages)
            patched_message_hashes = self._message_store.add_messages(patched_messages)
        prepared["messages"] = patched_messages
        with self._call_messages_lock:
            self._call_messages[call_label] = {
                "harness_message_hashes": harness_message_hashes,
                "patched_message_hashes": patched_message_hashes,
                "harness_messages": harness_messages,
                "applied_patch_keys": frozenset(applied_patch_keys),
                "seq": next(self._request_seq),
            }
            if internal_kind is None:  # not one of Agency's own calls
                self._latest_call_label = call_label

    def latest_request(self) -> "dict | None":
        """The latest request a harness itself made, as staged:
        ``harness_message_hashes`` (resolving against ``message_store``),
        ``applied_patch_keys`` (the patches that replaced a block of it) and ``seq``
        (requests are numbered from 1 in arrival order). ``None`` before the first."""
        with self._call_messages_lock:
            call = self._call_messages.get(self._latest_call_label)
            if call is None:
                return None
            return {
                "harness_message_hashes": list(call["harness_message_hashes"]),
                "applied_patch_keys": call["applied_patch_keys"],
                "seq": call["seq"],
            }

    @property
    def message_store(self) -> MessageStore:
        """The skill run's ``MessageStore``, whose patches every request goes through."""
        return self._message_store

    def _call_messages_of(self, call_label: "str | None") -> "dict | None":
        with self._call_messages_lock:
            return self._call_messages.get(call_label) if call_label is not None else None

    def _tracked_messages(self, call_label: "str | None", request: dict) -> "list[dict]":
        """The messages the usage tracker should match branches by: what the
        harness sent, not what ``message_patch_lookup`` turned it into, or a patched
        prefix would break the match with the harness's next, unpatched request. The
        ``request_envelope`` message is left out as well: the tools a harness sends can
        change between the calls of one conversation."""
        call = self._call_messages_of(call_label)
        messages = call["harness_messages"] if call is not None else request["messages"]
        return split_tool_schema(messages)[0]

    def _transcript_fields(self, call_label: "str | None") -> dict:
        """What every transcript entry carries besides request and response."""
        fields: dict = {"call_label": call_label}
        call = self._call_messages_of(call_label)
        if call is not None:
            fields["harness_message_hashes"] = call["harness_message_hashes"]
        return fields

    def _finalize_terminal(
        self,
        call_label: "str | None",
        *,
        kind: str,
        request: "dict | None" = None,
        error: "BaseException | None" = None,
    ) -> None:
        """Record this exchange's non-success outcome, retaining the attempted
        prompt even when a request fails or is cancelled. The response is one
        assistant message holding a single ``error`` or ``cancelled`` block."""
        agname = getattr(self._data_logger, "_default_name", None)
        if kind == "cancelled":
            block = {"type": "cancelled"}
            suffix = "cancelled"
        else:
            suffix = f"{type(error).__name__}: {error}"
            block = {"type": "error", "error": suffix}
        call = self._call_messages_of(call_label) if request else None
        with self._message_store:
            if call is not None:
                harness_message_hashes = call["harness_message_hashes"]
                patched_message_hashes = call["patched_message_hashes"]
            elif request:
                harness_message_hashes = patched_message_hashes = self._message_store.add_messages(
                    request.get("messages") or []
                )
            else:
                harness_message_hashes = patched_message_hashes = []
            response_message_hashes = [
                self._message_store.add_message({"role": "assistant", "blocks": [block]})
            ]
        self._data_logger.record_llm_exchange(
            call_label,
            exchange_type=f"llm_stream_{kind}",
            message_store=self._message_store,
            harness_message_hashes=harness_message_hashes,
            patched_message_hashes=patched_message_hashes,
            response_message_hashes=response_message_hashes,
            term_message=f"[{agname}] LLM    ✗  {suffix}",
            print_to_terminal=False,
        )

    def _request_evidence(self, request: dict) -> dict:
        from ...observability.agwebui.causal_graph import exchange_evidence

        return exchange_evidence(self._prompt_payloads(request), [])

    @staticmethod
    def _prompt_payloads(request: dict) -> "list[dict]":
        """This exchange's prompt as ordered ``{role, **block}`` payloads; the
        request envelope travels as its own ``request_envelope`` message."""
        return [
            {"role": message.get("role"), **block}
            for message in request.get("messages") or []
            for block in message.get("blocks") or []
        ]

    def _finalize_success(
        self,
        call_label: "str | None",
        request: dict,
        response_message: "dict | None",
        *,
        internal_kind: "str | None" = None,
    ) -> None:
        tag = _display_tag(internal_kind)
        if tag is not None:
            response_message = _tag_response_message_for_display(response_message, tag)
        call = self._call_messages_of(call_label)
        with self._message_store:
            if call is not None:
                harness_message_hashes = call["harness_message_hashes"]
                patched_message_hashes = call["patched_message_hashes"]
            else:
                harness_message_hashes = patched_message_hashes = self._message_store.add_messages(
                    request.get("messages") or []
                )
            response_message_hashes = (
                [self._message_store.add_message(response_message)]
                if response_message is not None
                else []
            )
        if patched_message_hashes or response_message_hashes:
            self._data_logger.record_llm_exchange(
                call_label,
                exchange_type="llm_block",
                message_store=self._message_store,
                harness_message_hashes=harness_message_hashes,
                patched_message_hashes=patched_message_hashes,
                response_message_hashes=response_message_hashes,
            )

    def _run_stream_producer(
        self,
        request: dict,
        handle: "_StreamHandle",
        internal_kind: "str | None" = None,
        native_auth_headers: "dict[str, str] | None" = None,
    ) -> None:
        from ...observability.profiler import agprof

        model_label = self._request_model(request)

        finalized = False
        entry_fields = self._transcript_fields(handle.call_label)

        def finalize_error(error: BaseException) -> None:
            nonlocal finalized
            if finalized:
                return
            self._finalize_terminal(handle.call_label, kind="error", request=request, error=error)
            finalized = True

        def finalize_cancelled() -> None:
            nonlocal finalized
            if finalized:
                return
            self._finalize_terminal(handle.call_label, kind="cancelled", request=request)
            finalized = True

        def finalize_success(response_message: dict) -> None:
            nonlocal finalized
            if finalized:
                return
            self._finalize_success(
                handle.call_label, request, response_message, internal_kind=internal_kind
            )
            finalized = True

        def publish_error(
            exception: BaseException,
            *,
            status_code: int,
            transient: bool,
            **entry_fields,
        ) -> bool:
            if finalized:
                return False
            entry_fields.setdefault("request", request)
            enqueued = handle.register_stream_exchange(
                {
                    "type": "error",
                    "message": str(exception),
                    "transient": getattr(exception, "transient", transient),
                    "status_code": getattr(exception, "status_code", status_code),
                    **_provider_error_fields(exception),
                },
                **entry_fields,
            )
            if enqueued:
                finalize_error(exception)
            else:
                finalize_cancelled()
            return enqueued

        policy = _ResponsePolicy(
            self._agconfig.llm,
            native=bool(
                {"anthropic_native_request", "openai_responses_native_request"}
                & split_tool_schema(request.get("messages") or [])[3].keys()
            ),
        )
        retries: "list[dict]" = []

        def run_attempt(attempt: int, backend) -> tuple:
            """One ask of the provider. Returns ("stop",) once this producer
            has published its terminal item, ("ok" | "truncated", message,
            usage, stop_reason, ttft_ms, verdict) for an assembled response,
            or ("retry", reason, detail, cause) for one to discard."""
            with agprof.span(
                f"llm:attempt[{attempt}]",
                parent_context=(
                    self._profile_context_provider()
                    if self._profile_context_provider
                    else self._parent_context
                ),
            ) as attempt_span:
                _annotate(
                    attempt_span,
                    **self._profile_attributes,
                    model=model_label or backend.model,
                    provider=type(backend).__name__,
                    call_label=handle.call_label,
                    **agprof.detail_metadata("llm.messages", request.get("messages", [])),
                )
                t0 = time.perf_counter()
                output = None
                try:
                    with native_auth_context(native_auth_headers):
                        stream_iter = iter(
                            backend.dispatch_stream(request, on_client=handle._set_stream_ref)
                        )
                        first_item = next(stream_iter)
                except StopIteration:
                    empty_message = {"role": "assistant", "blocks": []}
                    _annotate(attempt_span, **_response_profile_metadata(empty_message, None, None))
                    if policy.fail_on_empty:
                        _annotate(attempt_span, outcome="retry", retry_reason=EMPTY)
                        output = ("retry", EMPTY, "provider stream carried no events", None)
                    else:
                        _annotate(attempt_span, outcome="success")
                        enqueued = handle.register_stream_exchange(
                            {
                                "type": "done",
                                "message": empty_message,
                                "usage": None,
                                "stop_reason": None,
                            },
                            request=request,
                            response=empty_message,
                            streaming=False,
                            **entry_fields,
                        )
                        if not enqueued:
                            finalize_cancelled()
                        else:
                            finalize_success(empty_message)
                        output = ("stop",)
                except BaseException as e:
                    # A producer thread must always publish a first terminal
                    # item. Otherwise the synchronous route remains blocked in
                    # handle.first() when setup or the first read fails.
                    _annotate(attempt_span, outcome="failure", error_type=type(e).__name__)
                    if handle._cancel_event.is_set():
                        finalize_cancelled()
                        output = ("stop",)
                    elif isinstance(e, UnusableResponseError) and _retry_in_place(e):
                        # The provider answered and the answer was unusable;
                        # a transport failure before any answer is left to the
                        # SDK's own retries and to the harness.
                        output = ("retry", e.reason, f"{type(e).__name__}: {e}", e)
                    else:
                        classified = _classify_dispatch_exception(e, native=policy.native)
                        status_code, transient = (
                            classified if classified is not None else (500, False)
                        )
                        publish_error(e, status_code=status_code, transient=transient)
                        output = ("stop",)
                if output is None:
                    ttft_ms = round((time.perf_counter() - t0) * 1000, 3)
                    _annotate(attempt_span, ttft_ms=ttft_ms)

                    handle.register_stream_exchange(
                        request=request,
                        response={"role": "assistant", "blocks": []},
                        **entry_fields,
                    )
                    blocks: "dict[int, dict]" = {}
                    usage = None
                    stop_reason = None
                    try:
                        for stream_item in itertools.chain([first_item], stream_iter):
                            if handle._cancel_event.is_set():
                                break
                            self._data_logger.record_stream_delta(
                                type="llm_stream_delta",
                                payload=stream_item,
                                call_label=handle.call_label,
                            )
                            if stream_item["type"] == "usage":
                                if stream_item.get("usage") is not None:
                                    usage = stream_item["usage"]
                                if stream_item.get("stop_reason") is not None:
                                    stop_reason = stream_item["stop_reason"]
                                continue
                            idx = stream_item["index"]
                            now = time.time()
                            block = blocks.setdefault(
                                idx,
                                {
                                    "type": stream_item["block_type"],
                                    "ts_start": now,
                                },
                            )
                            # Every field the stream item carries rides onto
                            # the block: a backend that adds a field keeps it,
                            # with no list here to rot. String fragments
                            # concatenate; lists extend; every other whole
                            # value (a metadata dict, a tool id) accumulates
                            # as a fragment list so later fragments never
                            # clobber earlier ones.
                            for key, value in stream_item.items():
                                if key in ("type", "index", "block_type"):
                                    continue
                                existing = block.get(key)
                                if isinstance(value, str) and isinstance(existing, str):
                                    block[key] = existing + value
                                elif isinstance(value, list) and isinstance(existing, list):
                                    block[key] = existing + value
                                else:
                                    # `data` is the stream protocol's fragment
                                    # slot (backends emit whole dicts/strings
                                    # per delta); every other whole value
                                    # replaces, as the backends define.
                                    if key == "data":
                                        fragments = existing
                                        if not isinstance(fragments, list):
                                            fragments = [] if fragments is None else [fragments]
                                        fragments.append(value)
                                        block[key] = fragments
                                    else:
                                        block[key] = value
                            block["ts_end"] = now
                            message = _blocks_to_message(blocks)
                            handle.register_stream_exchange(response=message)
                    except BaseException as e:
                        partial = _blocks_to_message(blocks)
                        _annotate(
                            attempt_span,
                            outcome="failure",
                            error_type=type(e).__name__,
                            **_response_profile_metadata(partial, usage, stop_reason),
                        )
                        if handle._cancel_event.is_set():
                            finalize_cancelled()
                            output = ("stop",)
                        elif _retry_in_place(e):
                            if not getattr(e, "response_ids", None):
                                with suppress(Exception):
                                    e.response_ids = _response_ids_of(partial)
                            output = (
                                "retry",
                                getattr(e, "reason", "stream_interrupted"),
                                f"{type(e).__name__}: {e}",
                                e,
                            )
                        else:
                            classified = _classify_dispatch_exception(e, native=policy.native)
                            status_code, transient = (
                                classified if classified is not None else (500, False)
                            )
                            publish_error(
                                e,
                                status_code=status_code,
                                transient=transient,
                                streaming=False,
                                error=f"{type(e).__name__}: {e}",
                            )
                            output = ("stop",)

                    if output is None:
                        if handle._cancel_event.is_set():
                            finalize_cancelled()
                            output = ("stop",)
                        else:
                            message = _blocks_to_message(blocks)
                            verdict = policy.inspect(
                                message,
                                stop_reason,
                                empty_is_unusable=(
                                    policy.fail_on_empty
                                    and not self._can_finish_empty(stop_reason, internal_kind)
                                ),
                            )
                            _annotate(
                                attempt_span,
                                outcome="success" if verdict.usable else "unusable",
                                **({} if verdict.usable else {"unusable_reason": verdict.reason}),
                                **_response_profile_metadata(message, usage, stop_reason),
                            )
                            if verdict.usable:
                                output = ("ok", message, usage, stop_reason, ttft_ms, verdict)
                            elif verdict.reason == TRUNCATED:
                                output = (
                                    "truncated",
                                    message,
                                    usage,
                                    stop_reason,
                                    ttft_ms,
                                    verdict,
                                )
                            else:
                                cause = UnusableResponseError(verdict.reason, verdict.detail)
                                cause.response_ids = _response_ids_of(message)
                                output = ("retry", verdict.reason, verdict.detail, cause)
            return output

        def deliver(message, usage, stop_reason, ttft_ms) -> None:
            enqueued = handle.register_stream_exchange(
                {
                    "type": "done",
                    "message": message,
                    "usage": usage,
                    "stop_reason": stop_reason,
                    "structured_output_complete": self._can_finish_empty(
                        stop_reason, internal_kind
                    ),
                },
                request=request,
                response=message,
                usage=usage,
                finish_reason=stop_reason,
                streaming=False,
            )
            if not enqueued:
                finalize_cancelled()
                return
            self._tag_metadata_block(
                self._tracked_messages(handle.call_label, request),
                message,
                ttft_ms=ttft_ms,
                retries=retries,
            )
            finalize_success(message)

        try:
            backend = self._backend
            unusable_left = policy.unusable_retries
            truncation_left = policy.truncation_retries
            attempt = 0
            while True:
                if handle._cancel_event.is_set():
                    finalize_cancelled()
                    return
                with dispatch_attempt(
                    attempt=attempt,
                    retry_reason=retries[-1]["reason"] if retries else None,
                    call_label=handle.call_label,
                ):
                    outcome = run_attempt(attempt, backend)
                kind = outcome[0]
                if kind == "stop":
                    return
                if kind == "ok":
                    deliver(*outcome[1:5])
                    return
                if kind == "truncated":
                    _, message, usage, stop_reason, ttft_ms, verdict = outcome
                    next_cap = (
                        policy.next_output_cap(backend.output_token_cap())
                        if truncation_left > 0
                        else None
                    )
                    if next_cap is None:
                        # No room left to raise the limit. The turn goes on
                        # with its stop reason intact and its partial tool
                        # calls marked, so an adapter reports it as incomplete
                        # and can never run them.
                        mark_incomplete_tool_calls(message)
                        deliver(message, usage, stop_reason, ttft_ms)
                        return
                    truncation_left -= 1
                    retries.append(
                        self._record_retry(
                            handle.call_label,
                            attempt,
                            TRUNCATED,
                            verdict.detail,
                            output_token_cap=backend.output_token_cap(),
                            next_output_token_cap=next_cap,
                            usage=usage,
                            **_response_ids_of(message),
                        )
                    )
                    backend = backend.with_output_token_cap(next_cap)
                    attempt += 1
                    continue
                _, reason, detail, cause = outcome
                if unusable_left <= 0:
                    error = _unusable_error(reason, detail, attempt + 1, cause)
                    publish_error(
                        error,
                        status_code=error.status_code,
                        transient=True,
                        streaming=False,
                        error=f"{type(error).__name__}: {error}",
                    )
                    return
                unusable_left -= 1
                retries.append(
                    self._record_retry(
                        handle.call_label,
                        attempt,
                        reason,
                        detail,
                        **(getattr(cause, "response_ids", None) or {}),
                    )
                )
                # Cancellation ends the wait at once; the loop head sees it.
                handle._cancel_event.wait(policy.backoff_s * (2 ** (len(retries) - 1)))
                attempt += 1
        except BaseException as e:
            if not finalized:
                if handle._cancel_event.is_set():
                    finalize_cancelled()
                else:
                    publish_error(
                        e,
                        status_code=500,
                        transient=False,
                        streaming=False,
                        error=f"{type(e).__name__}: {e}",
                    )
        finally:
            handle._close_stream()

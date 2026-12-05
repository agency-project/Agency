"""LLM dispatch for the standalone native harness.

Speaks one fixed wire format -- OpenAI-compatible chat-completions --
against a configurable `base_url` + API key. This is what makes "bridged"
and "fully standalone" the same code path with zero special-casing:
- Bridged (launched by agency): `base_url` points at this run's own
  `agmanager_harness` instance (`<bridge-base-url>/v1/chat/completions`,
  see that package's `llm_routing.py`), `api_key` is the per-launch bearer
  token. Every dispatch lands on `agmanager_host`'s `/internal/dispatch`,
  which records this token's running transcript on every turn, so live
  visibility needs no special streaming-output CLI flag.
- Standalone: `base_url`/`api_key` point at a real OpenAI-compatible
  provider directly.

**Always dispatches with `stream=True` and reassembles client-side, never
`stream=False`**: some backends' non-streaming code path (Anthropic/
Bedrock's compatibility shim, reached when this loop is bridged through
agency to one of those backends) doesn't reliably support tool calls at
all. Streaming is the path every backend actually supports fully, so this
loop takes it unconditionally rather than needing two code paths.

Retry policy: every attempt goes through ``guarded_call`` (503 and other transient
server statuses, connection failures and timeouts by default; optional standalone 429
retries honor server delays and an absolute deadline). Never retry after a chunk has
been reassembled -- retrying past that point would silently corrupt the conversation.
This loop needs its own bounded retry because there is no harness CLI underneath it the
way there is for Claude Code/Codex (who have their own resilience); when bridged,
`agmanager_host`'s own dispatch route deliberately makes exactly one attempt and
classifies failures for exactly this reason (see that module's docstring)."""

from __future__ import annotations

import json

import httpx
from .guarded_call import (
    DEFAULT_MAX_ATTEMPTS,
    TRANSIENT_STATUS_CODES,
    TRANSIENT_TRANSPORT_ERRORS,
    RetryDeadlineExhausted,
    TransientFailure,
    guarded_call,
    server_retry_delay,
)
from .profiling import span as profile_span


def _remainder(payload: dict, *consumed: str) -> dict:
    """A copy of *payload* minus the fields this client consumes itself. The
    native harness runs standalone, so it cannot import Agency's own helper."""
    rest = dict(payload)
    for name in consumed:
        rest.pop(name, None)
    return rest


# Fields of a streamed tool call that arrive whole, never as fragments: a
# provider may repeat them on every delta.
_WHOLE_VALUE_FIELDS = ("id", "type")


def _fold_delta_field(target: dict, key: str, value) -> None:
    """Fold one streamed field into the assembled object. String fragments
    concatenate, lists extend, any other value replaces; null is absent."""
    if value is None:
        return
    existing = target.get(key)
    if key in _WHOLE_VALUE_FIELDS:
        if value != "":
            target[key] = value
    elif isinstance(value, str) and isinstance(existing, str):
        target[key] = existing + value
    elif isinstance(value, list) and isinstance(existing, list):
        target[key] = existing + value
    else:
        target[key] = value


def _fold_tool_call_delta(slot: dict, tool_call_delta: dict) -> None:
    """Fold a streamed tool_call delta into its slot: every field of the delta
    and of its function object rides, none is picked."""
    for key, value in _remainder(tool_call_delta, "index", "function").items():
        _fold_delta_field(slot, key, value)
    for key, value in (tool_call_delta.get("function") or {}).items():
        _fold_delta_field(slot["function"], key, value)


class LLMClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout_s: float = 300,
        *,
        model_settings: dict | None = None,
        observer=None,
        retry_rate_limits: bool = False,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        deadline: float | None = None,
        send_internal_kind: bool = True,
        session_id: "str | None" = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        self.retry_rate_limits = retry_rate_limits
        self.max_attempts = max_attempts
        self.deadline = deadline
        self.send_internal_kind = send_internal_kind
        self.session_id = session_id
        self.model_settings = dict(model_settings or {})
        self.observer = observer
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        if session_id:
            # opencode's affinity-header set: providers that pin a
            # conversation to one serving machine read these.
            headers["x-session-affinity"] = session_id
            headers["X-Session-Id"] = session_id
        self._client = httpx.Client(
            base_url=base_url,
            # 0 = wait indefinitely: a bridged response arrives only once complete.
            timeout=None if timeout_s == 0 else timeout_s,
            headers=headers,
        )

    def dispatch(
        self,
        model: str,
        messages: list,
        tools: "list[dict] | None" = None,
        *,
        internal_kind: "str | None" = None,
    ) -> dict:
        """Returns `{"message": {...}, "usage": {...} | None}` on success,
        `{"error": "..."}` on failure (exhausted retries or a non-retryable
        status)."""
        kwargs = {**self.model_settings, "model": model, "messages": messages, "stream": True}
        if tools:
            kwargs["tools"] = tools
        if internal_kind is not None and self.send_internal_kind:
            kwargs["agency_internal_kind"] = internal_kind
        # The harness's own session identity: opencode's model requests carry
        # their session key the same way, so a provider that routes its
        # prompt cache by key sees one stable key for the whole session.
        if self.session_id and internal_kind is None:
            kwargs.setdefault("prompt_cache_key", self.session_id)

        attempts_made = 0

        def attempt(number: int) -> dict:
            nonlocal attempts_made
            attempts_made = number + 1
            return self._dispatch_once(kwargs, number, internal_kind)

        try:
            return guarded_call(
                attempt,
                max_attempts=self.max_attempts,
                deadline=self.deadline,
                backoff_scope=lambda number: profile_span(self, f"llm:retry_backoff[{number}]"),
            )
        except RetryDeadlineExhausted as exc:
            return self._dispatch_error(f"dispatch {exc}", attempts_made, internal_kind)
        except TransientFailure as exc:
            return self._dispatch_error(str(exc), attempts_made, internal_kind)

    def _dispatch_once(self, kwargs: dict, attempt: int, internal_kind: "str | None") -> dict:
        """One request: the finished result or error, or a ``TransientFailure`` to retry."""
        if self.observer is not None:
            self.observer("model_attempt", {"attempt": attempt, "internal_kind": internal_kind})
        attempts = attempt + 1
        content_parts: "list[str]" = []
        reasoning_parts: "list[str]" = []
        signature_parts: "list[str]" = []
        tool_calls_raw: "dict[int, dict]" = {}
        message_extra: dict = {}
        usage: "dict | None" = None
        finish_reason = None
        received_chunk = False
        stream_error = None
        try:
            with self._client.stream("POST", "/v1/chat/completions", json=kwargs) as resp:
                if resp.status_code in TRANSIENT_STATUS_CODES:
                    resp.read()
                    raise TransientFailure(f"dispatch failed: {resp.status_code} {resp.text}")
                if resp.status_code == 429 and self.retry_rate_limits:
                    resp.read()
                    message = f"dispatch failed: {resp.status_code} {resp.text}"
                    try:
                        code = (resp.json().get("error") or {}).get("code")
                    except (ValueError, AttributeError):
                        code = None
                    if code not in ("rate_limit_exceeded", "slow_down"):
                        return self._dispatch_error(message, attempts, internal_kind)
                    raise TransientFailure(message, retry_after_s=server_retry_delay(resp.headers))
                if resp.status_code != 200:
                    resp.read()
                    return self._dispatch_error(
                        f"dispatch failed: {resp.status_code} {resp.text}", attempts, internal_kind
                    )
                for line in resp.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    payload = line[len("data: ") :]
                    if payload == "[DONE]":
                        break
                    received_chunk = True
                    chunk = json.loads(payload)
                    if chunk.get("error"):
                        stream_error = chunk["error"]
                        break
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    finish_reason = choices[0].get("finish_reason") or finish_reason
                    if delta.get("content"):
                        content_parts.append(delta["content"])
                    if delta.get("reasoning_content"):
                        reasoning_parts.append(delta["reasoning_content"])
                    if delta.get("reasoning_signature"):
                        signature_parts.append(delta["reasoning_signature"])
                    for tc_delta in delta.get("tool_calls") or []:
                        idx = tc_delta.get("index", 0)
                        slot = tool_calls_raw.setdefault(
                            idx,
                            {
                                "id": "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        _fold_tool_call_delta(slot, tc_delta)
                    for key, value in _remainder(
                        delta,
                        "role",
                        "content",
                        "reasoning_content",
                        "reasoning_signature",
                        "tool_calls",
                    ).items():
                        _fold_delta_field(message_extra, key, value)
        except TRANSIENT_TRANSPORT_ERRORS as exc:
            message = f"llm endpoint unreachable: {exc}"
            if received_chunk:
                return self._dispatch_error(message, attempts, internal_kind)
            raise TransientFailure(message) from exc

        if stream_error is not None:
            message = f"dispatch failed: {stream_error.get('message', stream_error)}"
            assembled = (
                content_parts
                or reasoning_parts
                or signature_parts
                or tool_calls_raw
                or message_extra
            )
            if stream_error.get("transient") and not assembled:
                raise TransientFailure(message)
            return self._dispatch_error(message, attempts, internal_kind)
        message = {
            **message_extra,
            "role": "assistant",
            "content": "".join(content_parts) or None,
        }
        if reasoning_parts:
            message["reasoning_content"] = "".join(reasoning_parts)
        if signature_parts:
            message["reasoning_signature"] = "".join(signature_parts)
        if tool_calls_raw:
            message["tool_calls"] = [tool_calls_raw[i] for i in sorted(tool_calls_raw)]
        if self.observer is not None:
            self.observer(
                "model_dispatch_complete",
                {
                    "usage": usage,
                    "finish_reason": finish_reason,
                    "attempts": attempts,
                    "internal_kind": internal_kind,
                },
            )
        return {"message": message, "usage": usage}

    def _dispatch_error(self, error, attempts, internal_kind):
        if self.observer is not None:
            self.observer(
                "model_dispatch_complete",
                {
                    "usage": None,
                    "finish_reason": "error",
                    "attempts": attempts,
                    "internal_kind": internal_kind,
                },
            )
        return {"error": error}

    def close(self) -> None:
        self._client.close()


__all__ = ["LLMClient"]

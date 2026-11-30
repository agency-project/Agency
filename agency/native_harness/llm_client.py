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

Retry policy: this loop owns its own bounded retry (503 / connection
failure by default; optional standalone 429 retries honor server delays and
an absolute deadline). Never retry after a chunk has been reassembled -- retrying
past that point would silently corrupt the conversation), needed because
there is no harness CLI underneath THIS loop the way there is for Claude
Code/Codex (who have their own resilience); when bridged, `agmanager_host`'s
own dispatch route deliberately makes exactly one attempt and classifies
failures for exactly this reason (see that module's docstring)."""

from __future__ import annotations

import json
import math
import random
import time
from email.utils import parsedate_to_datetime

import httpx
from .profiling import span as profile_span

_DISPATCH_MAX_RETRIES = 4
_DISPATCH_BASE_BACKOFF_S = 0.5
_DISPATCH_MAX_BACKOFF_S = 8.0


def _retry_backoff_s(attempt: int) -> float:
    return random.uniform(0, min(_DISPATCH_MAX_BACKOFF_S, _DISPATCH_BASE_BACKOFF_S * (2**attempt)))


def _server_retry_delay(headers) -> float | None:
    """Honor numeric and HTTP-date hints; never shorten a valid server delay."""
    for key, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        raw = headers.get(key)
        if raw is None:
            continue
        try:
            delay = float(raw) * scale
        except ValueError:
            try:
                delay = parsedate_to_datetime(raw).timestamp() - time.time()
            except (TypeError, ValueError, OverflowError):
                continue
        if math.isfinite(delay) and delay >= 0:
            return delay
    return None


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
        max_attempts: int = _DISPATCH_MAX_RETRIES,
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

        last_error = "dispatch failed with no attempts made"
        output = None
        for attempt in range(self.max_attempts):
            if self.deadline is not None and time.monotonic() >= self.deadline:
                output = self._dispatch_error("dispatch deadline exhausted", attempt, internal_kind)
                break
            if self.observer is not None:
                self.observer("model_attempt", {"attempt": attempt, "internal_kind": internal_kind})
            content_parts: "list[str]" = []
            reasoning_parts: "list[str]" = []
            signature_parts: "list[str]" = []
            tool_calls_raw: "dict[int, dict]" = {}
            usage: "dict | None" = None
            finish_reason = None
            received_chunk = False
            stream_error = None
            try:
                with self._client.stream("POST", "/v1/chat/completions", json=kwargs) as resp:
                    if resp.status_code == 503:
                        resp.read()
                        last_error = f"dispatch failed: {resp.status_code} {resp.text}"
                        if attempt < self.max_attempts - 1:
                            with profile_span(self, f"llm:retry_backoff[{attempt}]"):
                                time.sleep(_retry_backoff_s(attempt))
                            continue
                        output = self._dispatch_error(last_error, attempt + 1, internal_kind)
                    elif resp.status_code == 429 and self.retry_rate_limits:
                        resp.read()
                        last_error = f"dispatch failed: {resp.status_code} {resp.text}"
                        try:
                            code = (resp.json().get("error") or {}).get("code")
                        except (ValueError, AttributeError):
                            code = None
                        if code not in ("rate_limit_exceeded", "slow_down"):
                            output = self._dispatch_error(last_error, attempt + 1, internal_kind)
                        elif attempt < self.max_attempts - 1:
                            hint = _server_retry_delay(resp.headers)
                            delay = (
                                hint + random.uniform(0, 0.25)
                                if hint is not None
                                else _retry_backoff_s(attempt)
                            )
                            if (
                                self.deadline is not None
                                and time.monotonic() + delay >= self.deadline
                            ):
                                output = self._dispatch_error(
                                    "dispatch deadline exhausted before rate-limit retry",
                                    attempt + 1,
                                    internal_kind,
                                )
                            else:
                                with profile_span(self, f"llm:retry_backoff[{attempt}]"):
                                    time.sleep(delay)
                                continue
                        else:
                            output = self._dispatch_error(last_error, attempt + 1, internal_kind)
                    elif resp.status_code != 200:
                        resp.read()
                        output = self._dispatch_error(
                            f"dispatch failed: {resp.status_code} {resp.text}",
                            attempt + 1,
                            internal_kind,
                        )
                    else:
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
                                if tc_delta.get("id"):
                                    slot["id"] = tc_delta["id"]
                                fn_delta = tc_delta.get("function") or {}
                                if fn_delta.get("name"):
                                    slot["function"]["name"] += fn_delta["name"]
                                if fn_delta.get("arguments"):
                                    slot["function"]["arguments"] += fn_delta["arguments"]

                if output is None:
                    if stream_error is not None:
                        last_error = f"dispatch failed: {stream_error.get('message', stream_error)}"
                        assembled = (
                            content_parts or reasoning_parts or signature_parts or tool_calls_raw
                        )
                        if (
                            stream_error.get("transient")
                            and not assembled
                            and attempt < self.max_attempts - 1
                        ):
                            with profile_span(self, f"llm:retry_backoff[{attempt}]"):
                                time.sleep(_retry_backoff_s(attempt))
                            continue
                        output = self._dispatch_error(last_error, attempt + 1, internal_kind)
                    else:
                        message = {"role": "assistant", "content": "".join(content_parts) or None}
                        if reasoning_parts:
                            message["reasoning_content"] = "".join(reasoning_parts)
                        if signature_parts:
                            message["reasoning_signature"] = "".join(signature_parts)
                        if tool_calls_raw:
                            message["tool_calls"] = [
                                tool_calls_raw[i] for i in sorted(tool_calls_raw)
                            ]
                        output = {"message": message, "usage": usage}
                        if self.observer is not None:
                            self.observer(
                                "model_dispatch_complete",
                                {
                                    "usage": usage,
                                    "finish_reason": finish_reason,
                                    "attempts": attempt + 1,
                                    "internal_kind": internal_kind,
                                },
                            )

            except (httpx.ConnectError, httpx.TimeoutException) as e:
                last_error = f"llm endpoint unreachable: {e}"
                if received_chunk:
                    output = self._dispatch_error(last_error, attempt + 1, internal_kind)
                elif attempt < self.max_attempts - 1:
                    with profile_span(self, f"llm:retry_backoff[{attempt}]"):
                        time.sleep(_retry_backoff_s(attempt))
                    continue
                else:
                    output = self._dispatch_error(last_error, attempt + 1, internal_kind)
            if output is not None:
                break

        if output is None:
            output = self._dispatch_error(last_error, self.max_attempts, internal_kind)
        return output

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

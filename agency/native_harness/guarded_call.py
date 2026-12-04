"""The one guarded path for every call the native harness makes over HTTP or MCP.

A call is attempted a bounded number of times, with a randomized, growing wait between
attempts. Each call site says which failures are worth another attempt: a failure before
the request left this process is safe for any call, while a failure after the server may
have acted on it is safe only for a call that can be repeated.

Only the standard library and httpx are imported: the native harness process runs without
the rest of the agency package, and the sandbox-side services import this module too."""

from __future__ import annotations

import math
import random
import time
from contextlib import nullcontext
from email.utils import parsedate_to_datetime
from typing import Callable, ContextManager, TypeVar

import httpx

DEFAULT_MAX_ATTEMPTS = 4
_BASE_BACKOFF_S = 0.5
_MAX_BACKOFF_S = 8.0
_RETRY_AFTER_JITTER_S = 0.25
TRANSIENT_STATUS_CODES = frozenset({500, 502, 503, 504})
# Failures after which a server may or may not have seen the request.
TRANSIENT_TRANSPORT_ERRORS = (
    httpx.NetworkError,
    httpx.TimeoutException,
    httpx.RemoteProtocolError,
)

_Result = TypeVar("_Result")


class TransientFailure(Exception):
    """Raised by an attempt that decided its own failure is worth another attempt.

    *retry_after_s*, when given, is a delay the server asked for."""

    def __init__(self, message: str, retry_after_s: "float | None" = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class RetryDeadlineExhausted(Exception):
    """The deadline left no time for another attempt; ``__cause__`` is the last failure."""

    def __init__(self, message: str, *, before_retry: bool) -> None:
        super().__init__(message)
        self.before_retry = before_retry


def request_never_sent(exc: Exception) -> bool:
    """Whether a failure happened before any request bytes reached the server."""
    return isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout))


def may_be_repeated(exc: Exception) -> bool:
    """Whether a failure of a call that can safely be repeated is worth another attempt."""
    if isinstance(exc, TRANSIENT_TRANSPORT_ERRORS):
        return True
    return isinstance(exc, httpx.HTTPStatusError) and (
        exc.response.status_code in TRANSIENT_STATUS_CODES
    )


def any_failure(_exc: Exception) -> bool:
    return True


def retry_backoff_s(attempt: int) -> float:
    return random.uniform(0, min(_MAX_BACKOFF_S, _BASE_BACKOFF_S * (2**attempt)))


def server_retry_delay(headers) -> "float | None":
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


def _delay_before_retry(exc: Exception, attempt: int) -> float:
    hint = exc.retry_after_s if isinstance(exc, TransientFailure) else None
    if hint is None:
        return retry_backoff_s(attempt)
    return hint + random.uniform(0, _RETRY_AFTER_JITTER_S)


def guarded_call(
    attempt: "Callable[[int], _Result]",
    *,
    retry_if: "Callable[[Exception], bool]" = request_never_sent,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    deadline: "float | None" = None,
    backoff_scope: "Callable[[int], ContextManager] | None" = None,
) -> _Result:
    """Return ``attempt(n)`` for the first attempt number *n* that does not fail.

    A failure is retried when it is a ``TransientFailure`` or *retry_if* accepts it. The
    last failure is raised once attempts run out or a failure is not retried; the
    *deadline* (a ``time.monotonic()`` value) raises ``RetryDeadlineExhausted`` instead of
    starting or waiting for an attempt it would pass. *backoff_scope(n)* wraps the wait."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    last_failure: "Exception | None" = None
    for number in range(max_attempts):
        if deadline is not None and time.monotonic() >= deadline:
            raise RetryDeadlineExhausted("deadline exhausted", before_retry=False) from last_failure
        try:
            return attempt(number)
        except Exception as exc:
            if number == max_attempts - 1 or not (
                isinstance(exc, TransientFailure) or retry_if(exc)
            ):
                raise
            last_failure = exc
            delay = _delay_before_retry(exc, number)
            if deadline is not None and time.monotonic() + delay >= deadline:
                raise RetryDeadlineExhausted(
                    "deadline exhausted before retry", before_retry=True
                ) from exc
            with backoff_scope(number) if backoff_scope is not None else nullcontext():
                time.sleep(delay)
    raise AssertionError("unreachable: the last attempt returns or raises")


__all__ = [
    "DEFAULT_MAX_ATTEMPTS",
    "RetryDeadlineExhausted",
    "TRANSIENT_STATUS_CODES",
    "TRANSIENT_TRANSPORT_ERRORS",
    "TransientFailure",
    "any_failure",
    "guarded_call",
    "may_be_repeated",
    "request_never_sent",
    "retry_backoff_s",
    "server_retry_delay",
]

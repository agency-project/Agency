"""How big a prompt was, from the usage dict Agency's LLM backends report.

Stdlib only, so the native harness can use it as well as the host-side harness
adapters.

Agency's convention, for every backend: `prompt_tokens` is the whole prompt,
and `cache_read_tokens` / `cache_write_tokens` are parts of it -- what the
provider bills as input. The backends get there from two provider shapes:

* OpenAI and OpenAI Responses report the whole prompt; `cached_tokens` and
  `cache_write_tokens` are already parts of it.
* Anthropic, and Claude or Converse on Bedrock, report `input_tokens` /
  `inputTokens`: only the part of the prompt that was neither read from nor
  written to the cache. Cache reads and writes are beside it. With prompt
  caching most of a long prompt is cache reads, so taking `input_tokens` as the
  prompt's size undercounts it a hundredfold.

`prompt_tokens()` reads either shape, and also runs recorded before the
backends normalized (when Anthropic's `prompt_tokens` was its `input_tokens`):
the provider's own fields, kept whole on the usage dict, decide.
"""

from __future__ import annotations

from typing import NamedTuple


def _count(usage: dict, key: "str | tuple[str, ...]") -> "int | None":
    """The count under `key` (a name, or a path into nested dicts), or None."""
    value = usage
    for part in key if isinstance(key, tuple) else (key,):
        value = value.get(part) if isinstance(value, dict) else None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _first(usage: dict, keys) -> "int | None":
    return next((n for n in (_count(usage, key) for key in keys) if n is not None), None)


# Names where the cache counts are PARTS of the prompt count: Agency's own
# fields first, then OpenAI-compatible ones, flat or nested in a details object.
_PROMPT = ("prompt_tokens", "input_tokens")
_CACHE_READ = (
    "cache_read_tokens",
    "cached_tokens",
    ("prompt_tokens_details", "cached_tokens"),
    ("input_tokens_details", "cached_tokens"),
)
_CACHE_WRITE = (
    "cache_write_tokens",
    ("prompt_tokens_details", "cache_write_tokens"),
    ("prompt_tokens_details", "created_cache_tokens"),
    ("input_tokens_details", "cache_write_tokens"),
)


class PromptTokens(NamedTuple):
    total: int
    """The whole prompt, cached or not."""
    cache_read: "int | None"
    cache_write: "int | None"

    @property
    def uncached(self) -> "int | None":
        if self.cache_read is None and self.cache_write is None:
            return None
        return max(0, self.total - (self.cache_read or 0) - (self.cache_write or 0))

    @classmethod
    def from_usage(cls, usage) -> "PromptTokens | None":
        """The one place that reads a provider's usage. None when it has no prompt count."""
        if not isinstance(usage, dict):
            return None
        for input_key, read_key, write_key in _BESIDE_INPUT:
            if input_key in usage and (read_key in usage or write_key in usage):
                read, write = _count(usage, read_key), _count(usage, write_key)
                total = (_count(usage, input_key) or 0) + (read or 0) + (write or 0)
                return cls(total, read, write)
        total = _first(usage, _PROMPT)
        if total is None:
            return None
        return cls(total, _first(usage, _CACHE_READ), _first(usage, _CACHE_WRITE))


def _int(value) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


# Provider-native names where the cache counts sit BESIDE the input count:
# Anthropic, then Bedrock Converse.
_BESIDE_INPUT = (
    ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"),
    ("inputTokens", "cacheReadInputTokens", "cacheWriteInputTokens"),
)


def prompt_tokens(usage: "dict | None") -> PromptTokens:
    """The whole prompt and its cached parts, whichever way the backend counted."""
    return PromptTokens.from_usage(usage) or PromptTokens(0, None, None)


def reported_prompt_tokens(usage) -> "int | None":
    """The whole prompt, or None when the usage carries no prompt count."""
    prompt = PromptTokens.from_usage(usage)
    return prompt.total if prompt else None


def normalize_prompt_usage(usage: dict) -> dict:
    """Set Agency's convention on a backend's usage dict, in place: the whole
    prompt in `prompt_tokens`, its cached parts in `cache_read_tokens` and
    `cache_write_tokens`. Every provider field stays as the provider sent it."""
    prompt = prompt_tokens(usage)
    usage["prompt_tokens"] = prompt.total
    usage["cache_read_tokens"] = prompt.cache_read
    usage["cache_write_tokens"] = prompt.cache_write
    return usage


PER_CALL_PROMPT_FIELDS = ("tokens", "cache_read_tokens", "cache_write_tokens", "uncached_tokens")


def per_call_prompt_fields(usage) -> dict:
    """One model call's prompt, for the dashboard: the whole prompt in `tokens`,
    and its cache read / cache write / uncached parts, None when unreported."""
    prompt = PromptTokens.from_usage(usage)
    if prompt is None:
        return dict.fromkeys(PER_CALL_PROMPT_FIELDS)
    return dict(
        zip(
            PER_CALL_PROMPT_FIELDS,
            (prompt.total, prompt.cache_read, prompt.cache_write, prompt.uncached),
        )
    )


__all__ = [
    "PER_CALL_PROMPT_FIELDS",
    "per_call_prompt_fields",
    "PromptTokens",
    "normalize_prompt_usage",
    "prompt_tokens",
    "reported_prompt_tokens",
]

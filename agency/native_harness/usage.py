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


class PromptTokens(NamedTuple):
    total: int
    """The whole prompt, cached or not."""
    cache_read: int
    cache_write: int

    @property
    def uncached(self) -> int:
        return max(0, self.total - self.cache_read - self.cache_write)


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
    usage = usage or {}
    for input_key, read_key, write_key in _BESIDE_INPUT:
        if input_key in usage and (read_key in usage or write_key in usage):
            read, write = _int(usage.get(read_key)), _int(usage.get(write_key))
            return PromptTokens(_int(usage[input_key]) + read + write, read, write)
    # Agency's convention (and OpenAI's): the cache counts are parts of the prompt.
    reported = _int(usage.get("prompt_tokens", usage.get("input_tokens")))
    read = _int(usage.get("cache_read_tokens", usage.get("cached_tokens")))
    write = _int(usage.get("cache_write_tokens"))
    return PromptTokens(max(reported, read + write), read, write)


def reported_prompt_tokens(usage) -> "int | None":
    """The whole prompt, or None when the usage carries no prompt count."""
    if not isinstance(usage, dict) or not any(
        key in usage for key in ("prompt_tokens", "input_tokens", "inputTokens")
    ):
        return None
    return prompt_tokens(usage).total


def normalize_prompt_usage(usage: dict) -> dict:
    """Set Agency's convention on a backend's usage dict, in place: the whole
    prompt in `prompt_tokens`, its cached parts in `cache_read_tokens` and
    `cache_write_tokens`. Every provider field stays as the provider sent it."""
    prompt = prompt_tokens(usage)
    usage["prompt_tokens"] = prompt.total
    usage["cache_read_tokens"] = prompt.cache_read
    usage["cache_write_tokens"] = prompt.cache_write
    return usage


# Any of these on a usage dict means the backend reported its cache counts.
_CACHE_KEYS = frozenset(
    {"cache_read_tokens", "cache_write_tokens", "cached_tokens"}
    | {key for _, read, write in _BESIDE_INPUT for key in (read, write)}
)
# The prompt fields trajectory.py puts on every model call.
PER_CALL_PROMPT_FIELDS = ("tokens", "cache_read_tokens", "cache_write_tokens", "uncached_tokens")


def per_call_prompt_fields(usage):
    """
    One model call's prompt, for the dashboard: the whole prompt in `tokens`,
    and its cache read / cache write / uncached parts.

    The parts are None when the backend reported no cache count at all: the
    dashboard shows them as unreported, not as a cache miss."""

    fields = dict.fromkeys(PER_CALL_PROMPT_FIELDS)
    total = reported_prompt_tokens(usage)
    if total is None:
        return fields
    fields["tokens"] = total
    if any(key in usage for key in _CACHE_KEYS):
        prompt = prompt_tokens(usage)
        fields["cache_read_tokens"] = prompt.cache_read
        fields["cache_write_tokens"] = prompt.cache_write
        fields["uncached_tokens"] = prompt.uncached
    return fields


__all__ = [
    "PER_CALL_PROMPT_FIELDS",
    "per_call_prompt_fields",
    "PromptTokens",
    "normalize_prompt_usage",
    "prompt_tokens",
    "reported_prompt_tokens",
]

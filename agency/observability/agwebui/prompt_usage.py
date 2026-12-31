"""One model call's prompt as the dashboard shows it, read through PromptTokens."""

from __future__ import annotations

from ...native_harness.usage import PromptTokens

PER_CALL_PROMPT_FIELDS = ("tokens", "cache_read_tokens", "cache_write_tokens", "uncached_tokens")


def per_call_prompt_fields(usage) -> dict:
    """The whole prompt in `tokens`, and its cache read / cache write /
    uncached parts, None when unreported."""
    prompt = PromptTokens.from_usage(usage)
    if prompt is None:
        return dict.fromkeys(PER_CALL_PROMPT_FIELDS)
    return dict(
        zip(
            PER_CALL_PROMPT_FIELDS,
            (prompt.total, prompt.cache_read, prompt.cache_write, prompt.uncached),
        )
    )


def reported_prompt_tokens(usage) -> "int | None":
    """The whole prompt, or None when the usage carries no prompt count."""
    return per_call_prompt_fields(usage)["tokens"]

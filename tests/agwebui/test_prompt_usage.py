import pytest

from agency.observability.agwebui.prompt_usage import (
    PER_CALL_PROMPT_FIELDS,
    per_call_prompt_fields,
    reported_prompt_tokens,
)


@pytest.mark.parametrize(
    "usage,expected",
    [
        (
            {
                "input_tokens": 4,
                "cache_read_input_tokens": 16000,
                "cache_creation_input_tokens": 78,
            },
            (16082, 16000, 78, 4),
        ),
        ({"prompt_tokens": 9880, "cached_tokens": 9536}, (9880, 9536, None, 344)),
        ({"prompt_tokens": 29891, "completion_tokens": 112}, (29891, None, None, None)),
        ({"completion_tokens": 3}, (None, None, None, None)),
        (None, (None, None, None, None)),
    ],
    ids=["anthropic", "openai", "cache-unreported", "no-prompt-count", "no-usage"],
)
def test_per_call_prompt_fields_leave_unreported_cache_counts_none(usage, expected):
    fields = per_call_prompt_fields(usage)
    assert tuple(fields[key] for key in PER_CALL_PROMPT_FIELDS) == expected


def test_reported_prompt_tokens_is_the_whole_prompt_or_none():
    assert reported_prompt_tokens({"input_tokens": 4, "cache_read_input_tokens": 16000}) == 16004
    assert reported_prompt_tokens({"completion_tokens": 3}) is None

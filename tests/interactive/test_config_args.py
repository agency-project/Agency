"""``--namespace.field=value`` overrides of an agconfig."""

from __future__ import annotations

import pytest

from agency.configs.agconfig import agconfig
from agency.interactive.config_args import ConfigOverrideError, apply_override, is_override


def _apply(*assignments):
    config = agconfig()
    for assignment in assignments:
        apply_override(config, assignment)
    return config


def test_string_field_by_namespace_field_name_and_by_class_name():
    assert _apply("--llm.model=gpt-6").llm.model == "gpt-6"
    assert _apply("--llmconfig.model=gpt-6").llm.model == "gpt-6"


def test_value_may_contain_equals_and_colons():
    config = _apply("--llmconfig.base_url=https://router.example/v1?a=b")
    assert config.llm.base_url == "https://router.example/v1?a=b"


@pytest.mark.parametrize(
    ("assignment", "expected"),
    [
        ("--llmconfig.temperature=0.25", 0.25),
        ("--llmconfig.context_limit=64000", 64000),
        ("--llmconfig.fail_on_empty_response=false", False),
        ("--llmconfig.context_limit=none", None),
        ('--llmconfig.extra_body={"a": 1}', {"a": 1}),
    ],
)
def test_values_are_read_as_the_declared_type(assignment, expected):
    field = assignment.split("=", 1)[0].split(".", 1)[1]
    assert getattr(_apply(assignment).llm, field) == expected


def test_tuple_field_from_json_list():
    config = _apply('--ptraceconfig.syscalls=["execve", "connect"]')
    assert config.ptrace.syscalls == ("execve", "connect")


def test_a_string_valued_none_stays_text_for_a_plain_string_field():
    assert _apply("--llmconfig.model=none").llm.model == "none"


@pytest.mark.parametrize(
    ("assignment", "message"),
    [
        ("--nonsense.model=x", "unknown config namespace"),
        ("--llmconfig.nonsense=x", "has no field"),
        ("--llmconfig._SENSITIVE_FIELDS=x", "has no field"),
        ("--llmconfig.temperature=hot", "cannot read"),
        ("--llmconfig.model", "expected namespace.field=value"),
        ("--llmconfig=x", "expected namespace.field=value"),
    ],
)
def test_bad_overrides_are_rejected_with_the_reason(assignment, message):
    with pytest.raises(ConfigOverrideError, match=message):
        _apply(assignment)


def test_recognizing_an_override_token():
    assert is_override("--llmconfig.model=x")
    assert not is_override("--cwd=/tmp")
    assert not is_override("--resume")
    assert not is_override("claude")

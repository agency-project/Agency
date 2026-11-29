"""Canonical message fixtures for the preservation-policy contract tests.

One corpus serves both directions: every block family the Agency format
carries, in one place, so "backend X preserves citations" and "harness Y
preserves citations" assert the same shape. Family names map to rows of
tests/preservation_policy.py.
"""

from __future__ import annotations

from agency.llm.agllm import _UNKNOWN_FIELD_PREFIXES
from agency.llm.anthropic import _ANTHROPIC_TYPE_PREFIX
from agency.llm.openai_responses import ENCRYPTED_REASONING_TAG, _RESPONSES_TYPE_PREFIX

CHATCOMPLETIONS_PREFIX = _UNKNOWN_FIELD_PREFIXES[0]

# A tool result whose content is a multipart list (text plus an image part).
TOOL_RESULT_RAW_CONTENT = [
    {"type": "text", "text": "the screenshot shows the error"},
    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "abc123"}},
]


def user_text(text: str) -> dict:
    return {"role": "user", "blocks": [{"type": "text", "index": 0, "text": text}]}


def assistant_text(text: str) -> dict:
    return {"role": "assistant", "blocks": [{"type": "text", "index": 0, "text": text}]}


def assistant_tool_call(call_id: str = "call1", name: str = "get_weather") -> dict:
    return {
        "role": "assistant",
        "blocks": [
            {
                "type": "tool_use",
                "index": 0,
                "id": call_id,
                "name": name,
                "arguments": '{"city": "SF"}',
            }
        ],
    }


def tool_result_message(
    call_id: str = "call1",
    text: str = "sunny, 18C",
    raw_content=None,
    is_error: "bool | None" = None,
) -> dict:
    block = {"type": "tool_result", "index": 0, "tool_call_id": call_id, "text": text}
    if raw_content is not None:
        block["raw_content"] = raw_content
    if is_error is not None:
        block["is_error"] = is_error
    return {"role": "tool", "blocks": [block]}


def assistant_thinking(text: str = "pondering", signature: str = "sig123") -> dict:
    return {
        "role": "assistant",
        "blocks": [{"type": "thinking", "index": 0, "text": text, "signature": signature}],
    }


def assistant_responses_reasoning(text: str = "pondering", encrypted: str = "enc42") -> dict:
    return {
        "role": "assistant",
        "blocks": [
            {
                "type": "thinking",
                "index": 0,
                "text": text,
                "signature": f"{ENCRYPTED_REASONING_TAG}{encrypted}",
            }
        ],
    }


def assistant_unsigned_thinking(text: str = "freeform trace") -> dict:
    return {"role": "assistant", "blocks": [{"type": "thinking", "index": 0, "text": text}]}


def text_with_citations(text: str = "per the docs") -> dict:
    return {
        "role": "user",
        "blocks": [
            {
                "type": "text",
                "index": 0,
                "text": text,
                "citations": [
                    {
                        "type": "document_content",
                        "document_index": 0,
                        "start_char_offset": 0,
                        "end_char_offset": 3,
                    }
                ],
            }
        ],
    }


def anthropic_unknown_user_block() -> dict:
    return {
        "role": "user",
        "blocks": [
            {
                "type": f"{_ANTHROPIC_TYPE_PREFIX}search_result",
                "index": 0,
                "data": {
                    "type": "search_result",
                    "source": {"type": "text"},
                    "title": "doc",
                    "citations": [],
                },
            }
        ],
    }


def responses_unknown_item() -> dict:
    return {
        "role": "assistant",
        "blocks": [
            {
                "type": f"{_RESPONSES_TYPE_PREFIX}local_shell_call",
                "index": 0,
                "data": {"type": "local_shell_call", "call_id": "c1"},
            }
        ],
    }


def chatcompletions_refusal() -> dict:
    return {
        "role": "assistant",
        "blocks": [
            {
                "type": f"{CHATCOMPLETIONS_PREFIX}refusal",
                "index": 0,
                "data": "cannot help with that",
            }
        ],
    }


def system_message(text: str = "be helpful") -> dict:
    return {"role": "system", "blocks": [{"type": "text", "index": 0, "text": text}]}


def mid_conversation_system(text: str = "switch to plan mode") -> dict:
    return {"role": "system", "blocks": [{"type": "text", "index": 0, "text": text}]}


TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


# One assistant turn per block family, for response-direction (egress) tests.
EGRESS_RESPONSE_BLOCKS = {
    "plain text": [assistant_text("hello world")],
    "tool call identity": [assistant_tool_call()],
    "signed thinking (own dialect)": [assistant_thinking()],
    "text citations": [
        {
            "role": "assistant",
            "blocks": [
                {
                    "type": "text",
                    "index": 0,
                    "text": "per the docs",
                    "citations": [
                        {
                            "type": "document_content",
                            "document_index": 0,
                            "start_char_offset": 0,
                            "end_char_offset": 3,
                        }
                    ],
                }
            ],
        }
    ],
    "own-dialect unknown block": [responses_unknown_item()],
    "foreign-dialect block": [anthropic_unknown_user_block()],
    "refusal": [chatcompletions_refusal()],
}

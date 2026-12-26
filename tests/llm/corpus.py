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
from agency.llm.portable_content import BLOB_B64_KEY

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


# --- portable modality content (images and documents) ---------------------
# Each carrier form, in every dialect's native wire shape, so the cross-
# dialect matrix asserts the same content through every translation.

IMAGE_PNG_B64 = "aVBTTkcx"  # a stable marker that survives every encoding
IMAGE_JPEG_B64 = "aGVsbG8="
IMAGE_URL = "https://example.com/photo.png"
PDF_B64 = "JVBERi0xLjQK"
PDF_URL = "https://example.com/report.pdf"
DOC_TITLE = "Q3 report"


def user_image_b64(media_type: str = "image/png", data: str = IMAGE_PNG_B64) -> dict:
    """A first-class portable image block (base64 payload)."""
    return {
        "role": "user",
        "blocks": [{"type": "image", "index": 0, "media_type": media_type, "data": data}],
    }


def user_image_url(url: str = IMAGE_URL) -> dict:
    """A first-class portable image block (URL payload)."""
    return {"role": "user", "blocks": [{"type": "image", "index": 0, "url": url}]}


def user_document_b64(
    media_type: str = "application/pdf", data: str = PDF_B64, title: str = DOC_TITLE
) -> dict:
    """A first-class portable document block (base64 payload)."""
    return {
        "role": "user",
        "blocks": [
            {"type": "document", "index": 0, "media_type": media_type, "data": data, "title": title}
        ],
    }


def user_document_url(url: str = PDF_URL, title: str = DOC_TITLE) -> dict:
    """A first-class portable document block (URL payload)."""
    return {
        "role": "user",
        "blocks": [{"type": "document", "index": 0, "url": url, "title": title}],
    }


# Each dialect's native image/document wire shape, as that dialect's harness
# emits it, for harness-ingress tests. Keys are dialect letters.
NATIVE_IMAGE_WIRE = {
    "A": {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": IMAGE_PNG_B64},
    },
    "R": {"type": "input_image", "image_url": f"data:image/png;base64,{IMAGE_PNG_B64}"},
    "C": {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{IMAGE_PNG_B64}"}},
    "B": {"image": {"format": "png", "source": {"bytes": {BLOB_B64_KEY: IMAGE_PNG_B64}}}},
}

NATIVE_IMAGE_URL_WIRE = {
    "A": {"type": "image", "source": {"type": "url", "url": IMAGE_URL}},
    "R": {"type": "input_image", "image_url": IMAGE_URL},
    "C": {"type": "image_url", "image_url": {"url": IMAGE_URL}},
    "B": {"image": {"source": {"type": "url", "url": IMAGE_URL}}},
}

NATIVE_DOCUMENT_WIRE = {
    "A": {
        "type": "document",
        "title": DOC_TITLE,
        "source": {"type": "base64", "media_type": "application/pdf", "data": PDF_B64},
    },
    "R": {
        "type": "input_file",
        "file_data": f"data:application/pdf;base64,{PDF_B64}",
        "filename": DOC_TITLE,
    },
    "C": {
        "type": "file",
        "file": {"file_data": f"data:application/pdf;base64,{PDF_B64}", "filename": DOC_TITLE},
    },
    "B": {
        "document": {
            "format": "pdf",
            "name": DOC_TITLE,
            "source": {"bytes": {BLOB_B64_KEY: PDF_B64}},
        }
    },
}

NATIVE_DOCUMENT_URL_WIRE = {
    "A": {"type": "document", "title": DOC_TITLE, "source": {"type": "url", "url": PDF_URL}},
    "R": {"type": "input_file", "file_data": PDF_URL, "filename": DOC_TITLE},
    "C": {"type": "file", "file": {"file_data": PDF_URL, "filename": DOC_TITLE}},
    "B": {
        "document": {"format": "pdf", "name": DOC_TITLE, "source": {"type": "url", "url": PDF_URL}}
    },
}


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
    "image (base64)": [user_image_b64()],
    "image (url)": [user_image_url()],
    "document (base64)": [user_document_b64()],
    "document (url)": [user_document_url()],
}

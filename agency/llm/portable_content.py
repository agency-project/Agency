"""Portable content blocks and the generic native-block catch-all replay.

Two mechanisms keep agency-format messages lossless:

* **portable content** -- image and document blocks carry no provider-opaque
  state, so they are first-class agency blocks every dialect translates into
  its own wire shape;
* **catch-all replay** -- any block whose type carries a dialect prefix is
  replayed to the wire as its native form. A provider that cannot accept it
  says so itself; agency never silently decides.

Both directions are structural: a block type unknown today rides the
catch-all without any list in this module needing an entry.
"""

from __future__ import annotations

import json

_CHATCOMPLETIONS_PREFIX = "openai_chatcompletions_"
_RESPONSES_PREFIX = "openai_responses_"
_ANTHROPIC_PREFIX = "anthropic_"
_CONVERSE_PREFIX = "bedrock_converse_"

DIALECT_PREFIXES = (
    _CHATCOMPLETIONS_PREFIX,
    _RESPONSES_PREFIX,
    _ANTHROPIC_PREFIX,
    _CONVERSE_PREFIX,
)


def text_of(blocks: "list[dict]") -> str:
    """The concatenated text of a message's text blocks.

    Total over arbitrary payloads: only string values concatenate; a text
    block carrying a non-string value (None, a list, ...) contributes
    nothing here but still rides the wire through its block, so no value
    is lost."""
    parts = []
    for block in blocks:
        if block.get("type") != "text":
            continue
        value = block.get("text")
        if isinstance(value, str):
            parts.append(value)
        elif value not in (None, ""):
            parts.append(json.dumps(value, default=str))
    return "".join(parts)


def dialect_prefix_of(block_type: str) -> "str | None":
    for prefix in DIALECT_PREFIXES:
        if isinstance(block_type, str) and block_type.startswith(prefix):
            return prefix
    return None


def native_replay(block: dict) -> dict:
    """The native payload of a block, in the provider's own shape.

    A dict payload spreads back into the native block (own-dialect ingress
    stores the whole native block, so this reconstructs it byte-identically);
    the replayed type is set last, and a payload type that differs from it
    is kept beside it so no value is lost. An unprefixed block rides whole."""
    prefix = dialect_prefix_of(block.get("type"))
    if prefix is None:
        return {key: value for key, value in block.items() if key != "index"}
    native_type = block["type"][len(prefix) :]
    data = block.get("data")
    if isinstance(data, dict):
        native = dict(data)
        original_type = native.get("type")
        native["type"] = native_type
        if original_type is not None and original_type != native_type:
            native["original_type"] = original_type
        return native
    return {"type": native_type, "data": data}


def native_field_value(block: dict) -> dict:
    """The whole block (minus its index) as an opaque message-field value.

    Used where a wire has no content-block slot for foreign blocks but
    accepts message-level fields: the full block travels, so nothing is
    lost even when the value crosses back through another ingress."""
    return {key: value for key, value in block.items() if key != "index"}


# ---------------------------------------------------------------------------
# Portable image blocks: {"type": "image", "media_type", "data" | "url"}
# ---------------------------------------------------------------------------


def _image_block(media_type: "str | None", data: "str | None", url: "str | None") -> dict:
    block = {"type": "image"}
    if media_type:
        block["media_type"] = media_type
    if data:
        block["data"] = data
    if url:
        block["url"] = url
    return block


def image_from_anthropic(native: dict) -> "dict | None":
    source = native.get("source") or {}
    if source.get("type") == "base64":
        return _image_block(source.get("media_type"), source.get("data"), None)
    if source.get("type") == "url":
        return _image_block(None, None, source.get("url"))
    return None


def image_to_anthropic(block: dict) -> dict:
    if block.get("url"):
        return {"type": "image", "source": {"type": "url", "url": block["url"]}}
    media_type = block.get("media_type") or "image/png"
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": media_type, "data": block.get("data", "")},
    }


def _data_url(block: dict) -> str:
    if block.get("url"):
        return block["url"]
    media_type = block.get("media_type") or "image/png"
    return f"data:{media_type};base64,{block.get('data', '')}"


def image_from_chatcompletions(part: dict) -> "dict | None":
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    if not isinstance(url, str) or not url:
        return None
    if url.startswith("data:"):
        media_type, _, data = url.removeprefix("data:").partition(";base64,")
        return _image_block(media_type, data, None)
    return _image_block(None, None, url)


def image_to_chatcompletions(block: dict) -> dict:
    return {"type": "image_url", "image_url": {"url": _data_url(block)}}


def image_from_responses(part: dict) -> "dict | None":
    url = part.get("image_url")
    if not isinstance(url, str) or not url:
        return None
    if url.startswith("data:"):
        media_type, _, data = url.removeprefix("data:").partition(";base64,")
        return _image_block(media_type, data, None)
    return _image_block(None, None, url)


def image_to_responses(block: dict) -> dict:
    return {"type": "input_image", "image_url": _data_url(block)}


def image_from_converse(content_block: dict) -> "dict | None":
    image = content_block.get("image") or {}
    source = image.get("source") or {}
    if source.get("type") == "bytes":
        return _image_block(f"image/{image.get('format', 'png')}", source.get("bytes"), None)
    if source.get("type") == "url":
        return _image_block(None, None, source.get("url"))
    return None


def image_to_converse(block: dict) -> dict:
    if block.get("url"):
        return {"image": {"source": {"type": "url", "url": block["url"]}}}
    media_type = (block.get("media_type") or "image/png").removeprefix("image/")
    return {
        "image": {
            "format": media_type,
            "source": {"type": "bytes", "bytes": block.get("data", "")},
        }
    }


# A prefixed image block from any dialect's older histories, as a first-class
# image block. Keyed by the agency type the older ingress produced.
_IMAGE_INGRESS_BY_PREFIX_TYPE = {
    _ANTHROPIC_PREFIX + "image": image_from_anthropic,
    _CHATCOMPLETIONS_PREFIX + "image_url": image_from_chatcompletions,
    _CHATCOMPLETIONS_PREFIX + "image": image_from_chatcompletions,
    _RESPONSES_PREFIX + "input_image": image_from_responses,
    _CONVERSE_PREFIX + "image": image_from_converse,
}


def image_from_prefixed(block: dict) -> "dict | None":
    """A first-class image block from a legacy prefixed one, or None."""
    convert = _IMAGE_INGRESS_BY_PREFIX_TYPE.get(block.get("type"))
    if convert is None:
        return None
    data = block.get("data")
    if not isinstance(data, dict):
        return None
    return convert(data)


# ---------------------------------------------------------------------------
# Portable document blocks: {"type": "document", "media_type", "data" | "url", "title"?}
# ---------------------------------------------------------------------------


def _document_block(media_type, data, url, title) -> dict:
    block = {"type": "document"}
    if media_type:
        block["media_type"] = media_type
    if data:
        block["data"] = data
    if url:
        block["url"] = url
    if title:
        block["title"] = title
    return block


def document_from_anthropic(native: dict) -> "dict | None":
    source = native.get("source") or {}
    if source.get("type") == "base64":
        return _document_block(
            source.get("media_type"), source.get("data"), None, native.get("title")
        )
    if source.get("type") == "url":
        return _document_block(None, None, source.get("url"), native.get("title"))
    return None


def document_to_anthropic(block: dict) -> dict:
    source = (
        {"type": "url", "url": block["url"]}
        if block.get("url")
        else {
            "type": "base64",
            "media_type": block.get("media_type") or "application/pdf",
            "data": block.get("data", ""),
        }
    )
    document = {"type": "document", "source": source}
    if block.get("title"):
        document["title"] = block["title"]
    return document


def _file_data_url(block: dict) -> str:
    if block.get("url"):
        return block["url"]
    media_type = block.get("media_type") or "application/pdf"
    return f"data:{media_type};base64,{block.get('data', '')}"


def document_from_chatcompletions(part: dict) -> "dict | None":
    file_field = part.get("file")
    if isinstance(file_field, dict):
        file_data = file_field.get("file_data")
        if isinstance(file_data, str) and file_data.startswith("data:"):
            media_type, _, data = file_data.removeprefix("data:").partition(";base64,")
            return _document_block(media_type, data, None, file_field.get("filename"))
        if isinstance(file_data, str) and file_data:
            return _document_block(None, None, file_data, file_field.get("filename"))
    return None


def document_to_chatcompletions(block: dict) -> dict:
    file = {"file_data": _file_data_url(block)}
    if block.get("title"):
        file["filename"] = block["title"]
    return {"type": "file", "file": file}


def document_from_responses(part: dict) -> "dict | None":
    file_data = part.get("file_data")
    if isinstance(file_data, str) and file_data.startswith("data:"):
        media_type, _, data = file_data.removeprefix("data:").partition(";base64,")
        return _document_block(media_type, data, None, part.get("filename"))
    if isinstance(file_data, str) and file_data:
        return _document_block(None, None, file_data, part.get("filename"))
    return None


def document_to_responses(block: dict) -> dict:
    part = {"type": "input_file", "file_data": _file_data_url(block)}
    if block.get("title"):
        part["filename"] = block["title"]
    return part


def document_from_converse(content_block: dict) -> "dict | None":
    document = content_block.get("document") or {}
    source = document.get("source") or {}
    if source.get("type") == "bytes":
        return _document_block(
            document.get("format"), source.get("bytes"), None, document.get("name")
        )
    if source.get("type") == "url":
        return _document_block(None, None, source.get("url"), document.get("name"))
    return None


def document_to_converse(block: dict) -> dict:
    media_type = block.get("media_type") or "pdf"
    source = (
        {"type": "url", "url": block["url"]}
        if block.get("url")
        else {"type": "bytes", "bytes": block.get("data", "")}
    )
    document = {"format": media_type.removeprefix("application/"), "source": source}
    if block.get("title"):
        document["name"] = block["title"]
    return {"document": document}


_DOCUMENT_INGRESS_BY_PREFIX_TYPE = {
    _ANTHROPIC_PREFIX + "document": document_from_anthropic,
    _CHATCOMPLETIONS_PREFIX + "file": document_from_chatcompletions,
    _RESPONSES_PREFIX + "input_file": document_from_responses,
    _CONVERSE_PREFIX + "document": document_from_converse,
}


def document_from_prefixed(block: dict) -> "dict | None":
    """A first-class document block from a legacy prefixed one, or None."""
    convert = _DOCUMENT_INGRESS_BY_PREFIX_TYPE.get(block.get("type"))
    if convert is None:
        return None
    data = block.get("data")
    if not isinstance(data, dict):
        return None
    return convert(data)


def portable_from_prefixed(block: dict) -> "dict | None":
    """A first-class image or document block from a legacy prefixed one."""
    return image_from_prefixed(block) or document_from_prefixed(block)

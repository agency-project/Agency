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

A portable block is agency's own format, so a dialect's image or document
part has to arrive whole. Its payload fills the portable slots (``media_type``,
``data`` or ``url``, ``title``) and every field the translation does not
consume -- of the part and of its nested ``source``/``image_url``/``file``/
``image``/``document`` object alike -- rides in two slots beside them:

* ``native_dialect`` -- the dialect the native part came from;
* ``native_fields`` -- what the portable slots do not hold, nested exactly as
  the wire nested it, so a native name that collides with a portable slot
  stays distinguishable and the whole native part stays restorable.

Egress to that same dialect merges the carry back into the wire shape, so a
part round-trips; every other dialect's wire has no slot for those fields and
never sees them. A legacy prefixed block's own agency-level fields ride at the
top level of the portable block it becomes, and one whose name a portable slot
already holds rides in ``shadowed_block_fields``.
"""

from __future__ import annotations

import copy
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


# Converse takes a payload as raw bytes, which no JSON message can hold: it is
# carried as base64 under this key until the request is sent (llm/bedrock.py).
BLOB_B64_KEY = "__bedrock_blob_b64__"


def _converse_bytes(value):
    """The base64 payload of a Converse ``bytes`` source, out of its carrier."""
    return value[BLOB_B64_KEY] if isinstance(value, dict) and BLOB_B64_KEY in value else value


# Fields the host adds to a block while assembling a response; they describe
# the assembly, not the content, so a wire never carries them.
BLOCK_BOOKKEEPING_FIELDS = ("ts_start", "ts_end")


def remainder(payload: dict, *consumed: str) -> dict:
    """A copy of *payload* with only the fields a translation consumes taken
    out, so that every other field, known today or added later, rides along."""
    rest = dict(payload)
    for name in consumed:
        rest.pop(name, None)
    return rest


def block_remainder(block: dict, *consumed: str) -> dict:
    """The fields of an Agency block that belong on a wire: *remainder* of the
    block, its index and the host's bookkeeping."""
    return remainder(block, "index", *BLOCK_BOOKKEEPING_FIELDS, *consumed)


def lift_cache_marker(parts: list) -> "tuple[list, dict]":
    """A tool result's content parts without their ``cache_control``, and that
    marker as a field for the tool_result block, where every backend looks for
    it. Left on a part, it keeps plain text from being sent as plain text, and
    Bedrock rejects it inside a tool_result's content."""
    lifted, marker = [], {}
    for part in parts:
        if isinstance(part, dict) and "cache_control" in part:
            marker = {"cache_control": part["cache_control"]}
            part = remainder(part, "cache_control")
        lifted.append(part)
    return lifted, marker


def provider_envelope(message: dict) -> dict:
    """Every field of the provider's raw response that is not a message block,
    from the message's metadata blocks. One fragment merges flat; the fragments
    of a streamed response can repeat a field, so they ride whole as a list."""
    fragments: "list[dict]" = []
    for block in message.get("blocks", []):
        if block.get("type") != "metadata":
            continue
        data = block.get("data")
        fragments.extend(
            copy.deepcopy(fragment)
            for fragment in (data if isinstance(data, list) else [data])
            if isinstance(fragment, dict)
        )
    if len(fragments) == 1:
        return fragments[0]
    return {"provider_response_fragments": fragments} if fragments else {}


def foreign_block_fields_from_agency(message: dict, *own_types: str, own_prefix: str = "") -> dict:
    """The blocks of a message that no object of a wire can stand for (another
    dialect's native blocks), as message-level fields: every block of a type,
    whole, in a list under that type's name. *own_types* and blocks of the
    wire's own dialect (*own_prefix*) are the wire's to place."""
    fields: "dict[str, list[dict]]" = {}
    for block in message.get("blocks", []):
        kind = block["type"]
        if kind in own_types or (own_prefix and kind.startswith(own_prefix)):
            continue
        fields.setdefault(kind, []).append(copy.deepcopy(block_remainder(block)))
    return fields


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
# The carry that makes a portable block lossless: the native part's own
# fields, named by the dialect they came from.
# ---------------------------------------------------------------------------

_ANTHROPIC_DIALECT = _ANTHROPIC_PREFIX.removesuffix("_")
_CHATCOMPLETIONS_DIALECT = _CHATCOMPLETIONS_PREFIX.removesuffix("_")
_RESPONSES_DIALECT = _RESPONSES_PREFIX.removesuffix("_")
_CONVERSE_DIALECT = _CONVERSE_PREFIX.removesuffix("_")


def _native_carry(dialect: str, fields: dict) -> dict:
    """The slots a portable block carries its native part's unconsumed fields
    in. Named with the dialect, because only that wire has a shape for them."""
    if not fields:
        return {}
    return {"native_dialect": dialect, "native_fields": fields}


def _nested_remainder(rest: dict, key: str, sub_remainder: dict) -> dict:
    """*rest* with the unconsumed fields of a nested wire object back under the
    key that object sat at, so the carry keeps the wire's own nesting."""
    if sub_remainder:
        rest[key] = sub_remainder
    return rest


def _carried_native_fields(block: dict, dialect: str) -> dict:
    """The native fields a portable block carries, for the wire they came from.
    A block from another dialect carries nothing this wire has a slot for."""
    fields = block.get("native_fields")
    if block.get("native_dialect") != dialect or not isinstance(fields, dict):
        return {}
    return copy.deepcopy(fields)


def _carried_sub_fields(carried: dict, key: str) -> dict:
    """The carried fields of one nested wire object, taken out of the level
    above so each level rebuilds its own shape."""
    sub = carried.pop(key, None)
    return dict(sub) if isinstance(sub, dict) else {}


# The names a portable block gives its own meaning to. A field of another
# origin that uses one of them rides where it cannot be mistaken for the slot.
_PORTABLE_SLOTS = (
    "type",
    "media_type",
    "data",
    "url",
    "title",
    "native_dialect",
    "native_fields",
    "shadowed_block_fields",
)


def _with_prefixed_block_remainder(portable: "dict | None", fields: dict) -> "dict | None":
    """A portable block carrying the other fields of the legacy prefixed block
    it came from: those are agency's own, so they ride at the top level; one
    named like a portable slot rides where it stays distinguishable."""
    if portable is None:
        return None
    shadowed = {name: value for name, value in fields.items() if name in _PORTABLE_SLOTS}
    carried = {name: value for name, value in fields.items() if name not in _PORTABLE_SLOTS}
    carried.update(portable)
    if shadowed:
        carried["shadowed_block_fields"] = shadowed
    return carried


# ---------------------------------------------------------------------------
# Portable image blocks: {"type": "image", "media_type", "data" | "url"}
# ---------------------------------------------------------------------------


def _image_block(
    media_type: "str | None", data: "str | None", url: "str | None", carry: "dict | None" = None
) -> dict:
    block = {"type": "image"}
    if media_type:
        block["media_type"] = media_type
    if data:
        block["data"] = data
    if url:
        block["url"] = url
    if carry:
        block.update(carry)
    return block


def image_from_anthropic(native: dict) -> "dict | None":
    source = native.get("source") or {}
    rest = remainder(native, "type", "source")
    if source.get("type") == "base64":
        carry = _native_carry(
            _ANTHROPIC_DIALECT,
            _nested_remainder(rest, "source", remainder(source, "type", "media_type", "data")),
        )
        return _image_block(source.get("media_type"), source.get("data"), None, carry)
    if source.get("type") == "url":
        carry = _native_carry(
            _ANTHROPIC_DIALECT,
            _nested_remainder(rest, "source", remainder(source, "type", "url")),
        )
        return _image_block(None, None, source.get("url"), carry)
    return None


def image_to_anthropic(block: dict) -> dict:
    carried = _carried_native_fields(block, _ANTHROPIC_DIALECT)
    source = _carried_sub_fields(carried, "source")
    if block.get("url"):
        source.update({"type": "url", "url": block["url"]})
    else:
        source.update(
            {
                "type": "base64",
                "media_type": block.get("media_type") or "image/png",
                "data": block.get("data", ""),
            }
        )
    return {"type": "image", **carried, "source": source}


def _data_url(block: dict) -> str:
    if block.get("url"):
        return block["url"]
    media_type = block.get("media_type") or "image/png"
    return f"data:{media_type};base64,{block.get('data', '')}"


def image_from_chatcompletions(part: dict) -> "dict | None":
    image_url = part.get("image_url")
    url = image_url.get("url") if isinstance(image_url, dict) else image_url
    if not isinstance(url, str) or not url:
        return None
    rest = remainder(part, "type", "image_url")
    if isinstance(image_url, dict):
        _nested_remainder(rest, "image_url", remainder(image_url, "url"))
    carry = _native_carry(_CHATCOMPLETIONS_DIALECT, rest)
    if url.startswith("data:"):
        media_type, _, data = url.removeprefix("data:").partition(";base64,")
        return _image_block(media_type, data, None, carry)
    return _image_block(None, None, url, carry)


def image_to_chatcompletions(block: dict) -> dict:
    carried = _carried_native_fields(block, _CHATCOMPLETIONS_DIALECT)
    image_url = _carried_sub_fields(carried, "image_url")
    image_url["url"] = _data_url(block)
    return {"type": "image_url", **carried, "image_url": image_url}


def image_from_responses(part: dict) -> "dict | None":
    url = part.get("image_url")
    if not isinstance(url, str) or not url:
        return None
    carry = _native_carry(_RESPONSES_DIALECT, remainder(part, "type", "image_url"))
    if url.startswith("data:"):
        media_type, _, data = url.removeprefix("data:").partition(";base64,")
        return _image_block(media_type, data, None, carry)
    return _image_block(None, None, url, carry)


def image_to_responses(block: dict) -> dict:
    carried = _carried_native_fields(block, _RESPONSES_DIALECT)
    return {"type": "input_image", **carried, "image_url": _data_url(block)}


def image_from_converse(content_block: dict) -> "dict | None":
    image = content_block.get("image") or {}
    source = image.get("source") or {}
    rest = remainder(content_block, "image")
    if "bytes" in source:
        image_rest = _nested_remainder(
            remainder(image, "format", "source"),
            "source",
            remainder(source, "type", "bytes"),
        )
        carry = _native_carry(_CONVERSE_DIALECT, _nested_remainder(rest, "image", image_rest))
        data = _converse_bytes(source["bytes"])
        return _image_block(f"image/{image.get('format', 'png')}", data, None, carry)
    if source.get("type") == "url":
        # The url carrier has no media type, so the format is unconsumed and
        # rides the carry.
        image_rest = _nested_remainder(
            remainder(image, "source"), "source", remainder(source, "type", "url")
        )
        carry = _native_carry(_CONVERSE_DIALECT, _nested_remainder(rest, "image", image_rest))
        return _image_block(None, None, source.get("url"), carry)
    return None


def image_to_converse(block: dict) -> dict:
    carried = _carried_native_fields(block, _CONVERSE_DIALECT)
    image = _carried_sub_fields(carried, "image")
    source = _carried_sub_fields(image, "source")
    if block.get("url"):
        source.update({"type": "url", "url": block["url"]})
    else:
        source["bytes"] = {BLOB_B64_KEY: block.get("data", "")}
        image["format"] = (block.get("media_type") or "image/png").removeprefix("image/")
    image["source"] = source
    return {**carried, "image": image}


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
    data = block.get("data")
    if convert is None or not isinstance(data, dict):
        return None
    return _with_prefixed_block_remainder(convert(data), block_remainder(block, "type", "data"))


# ---------------------------------------------------------------------------
# Portable document blocks: {"type": "document", "media_type", "data" | "url", "title"?}
# ---------------------------------------------------------------------------


def _document_block(media_type, data, url, title, carry: "dict | None" = None) -> dict:
    block = {"type": "document"}
    if media_type:
        block["media_type"] = media_type
    if data:
        block["data"] = data
    if url:
        block["url"] = url
    if title:
        block["title"] = title
    if carry:
        block.update(carry)
    return block


def document_from_anthropic(native: dict) -> "dict | None":
    source = native.get("source") or {}
    rest = remainder(native, "type", "source", "title")
    if source.get("type") == "base64":
        carry = _native_carry(
            _ANTHROPIC_DIALECT,
            _nested_remainder(rest, "source", remainder(source, "type", "media_type", "data")),
        )
        return _document_block(
            source.get("media_type"), source.get("data"), None, native.get("title"), carry
        )
    if source.get("type") == "url":
        carry = _native_carry(
            _ANTHROPIC_DIALECT,
            _nested_remainder(rest, "source", remainder(source, "type", "url")),
        )
        return _document_block(None, None, source.get("url"), native.get("title"), carry)
    return None


def document_to_anthropic(block: dict) -> dict:
    carried = _carried_native_fields(block, _ANTHROPIC_DIALECT)
    source = _carried_sub_fields(carried, "source")
    if block.get("url"):
        source.update({"type": "url", "url": block["url"]})
    else:
        source.update(
            {
                "type": "base64",
                "media_type": block.get("media_type") or "application/pdf",
                "data": block.get("data", ""),
            }
        )
    document = {"type": "document", **carried, "source": source}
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
        carry = _native_carry(
            _CHATCOMPLETIONS_DIALECT,
            _nested_remainder(
                remainder(part, "type", "file"),
                "file",
                remainder(file_field, "file_data", "filename"),
            ),
        )
        if isinstance(file_data, str) and file_data.startswith("data:"):
            media_type, _, data = file_data.removeprefix("data:").partition(";base64,")
            return _document_block(media_type, data, None, file_field.get("filename"), carry)
        if isinstance(file_data, str) and file_data:
            return _document_block(None, None, file_data, file_field.get("filename"), carry)
    return None


def document_to_chatcompletions(block: dict) -> dict:
    carried = _carried_native_fields(block, _CHATCOMPLETIONS_DIALECT)
    file = _carried_sub_fields(carried, "file")
    file["file_data"] = _file_data_url(block)
    if block.get("title"):
        file["filename"] = block["title"]
    return {"type": "file", **carried, "file": file}


def document_from_responses(part: dict) -> "dict | None":
    file_data = part.get("file_data")
    carry = _native_carry(_RESPONSES_DIALECT, remainder(part, "type", "file_data", "filename"))
    if isinstance(file_data, str) and file_data.startswith("data:"):
        media_type, _, data = file_data.removeprefix("data:").partition(";base64,")
        return _document_block(media_type, data, None, part.get("filename"), carry)
    if isinstance(file_data, str) and file_data:
        return _document_block(None, None, file_data, part.get("filename"), carry)
    return None


def document_to_responses(block: dict) -> dict:
    carried = _carried_native_fields(block, _RESPONSES_DIALECT)
    part = {"type": "input_file", **carried, "file_data": _file_data_url(block)}
    if block.get("title"):
        part["filename"] = block["title"]
    return part


def document_from_converse(content_block: dict) -> "dict | None":
    document = content_block.get("document") or {}
    source = document.get("source") or {}
    rest = remainder(content_block, "document")
    if "bytes" in source:
        document_rest = _nested_remainder(
            remainder(document, "format", "source", "name"),
            "source",
            remainder(source, "type", "bytes"),
        )
        carry = _native_carry(_CONVERSE_DIALECT, _nested_remainder(rest, "document", document_rest))
        return _document_block(
            document.get("format"),
            _converse_bytes(source["bytes"]),
            None,
            document.get("name"),
            carry,
        )
    if source.get("type") == "url":
        # The url carrier has no media type, so the format is unconsumed and
        # rides the carry.
        document_rest = _nested_remainder(
            remainder(document, "source", "name"), "source", remainder(source, "type", "url")
        )
        carry = _native_carry(_CONVERSE_DIALECT, _nested_remainder(rest, "document", document_rest))
        return _document_block(None, None, source.get("url"), document.get("name"), carry)
    return None


def document_to_converse(block: dict) -> dict:
    carried = _carried_native_fields(block, _CONVERSE_DIALECT)
    document = _carried_sub_fields(carried, "document")
    source = _carried_sub_fields(document, "source")
    if block.get("url"):
        source.update({"type": "url", "url": block["url"]})
    else:
        source["bytes"] = {BLOB_B64_KEY: block.get("data", "")}
    # A format carried from Converse is the document's own; the portable
    # media type stands in only where there is none.
    document.setdefault("format", (block.get("media_type") or "pdf").removeprefix("application/"))
    document["source"] = source
    document["name"] = block.get("title") or "document"  # Converse requires a name
    return {**carried, "document": document}


_DOCUMENT_INGRESS_BY_PREFIX_TYPE = {
    _ANTHROPIC_PREFIX + "document": document_from_anthropic,
    _CHATCOMPLETIONS_PREFIX + "file": document_from_chatcompletions,
    _RESPONSES_PREFIX + "input_file": document_from_responses,
    _CONVERSE_PREFIX + "document": document_from_converse,
}


def document_from_prefixed(block: dict) -> "dict | None":
    """A first-class document block from a legacy prefixed one, or None."""
    convert = _DOCUMENT_INGRESS_BY_PREFIX_TYPE.get(block.get("type"))
    data = block.get("data")
    if convert is None or not isinstance(data, dict):
        return None
    return _with_prefixed_block_remainder(convert(data), block_remainder(block, "type", "data"))


def portable_from_prefixed(block: dict) -> "dict | None":
    """A first-class image or document block from a legacy prefixed one."""
    return image_from_prefixed(block) or document_from_prefixed(block)


# ---------------------------------------------------------------------------
# Tool results that are not plain text
# ---------------------------------------------------------------------------


class UnsupportedContentError(ValueError):
    """A tool result holds content the provider's tool results cannot carry. The
    model must not miss it without anyone knowing, so the request fails."""


# The parts a harness puts in a tool result, by their wire type. ``image`` and
# ``document`` are Anthropic's; the other names each belong to one dialect too.
_PART_INGRESS_BY_TYPE = {
    "image": image_from_anthropic,
    "image_url": image_from_chatcompletions,
    "input_image": image_from_responses,
    "document": document_from_anthropic,
    "file": document_from_chatcompletions,
    "input_file": document_from_responses,
}
_TEXT_PART_TYPES = ("text", "input_text", "output_text")


def _portable_part(part) -> "dict | None":
    """One part of a tool result as a text, image or document block, whichever
    harness wrote it, or None for a part of any other kind."""
    if not isinstance(part, dict):
        return None
    if part.get("type") in _TEXT_PART_TYPES and isinstance(part.get("text"), str):
        return {**part, "type": "text"}
    if part.get("type") in ("image", "document") and "source" not in part:
        return part  # already Agency's own, from a history patch
    convert = _PART_INGRESS_BY_TYPE.get(part.get("type"))
    return convert(part) if convert is not None else None


def tool_result_text(block: dict) -> str:
    """What a tool_result block says, for a reader that shows text only: every
    part that is not text is named in its place."""
    raw_content = block.get("raw_content")
    if raw_content is None:
        return block.get("text") or ""
    shown = []
    for part in raw_content if isinstance(raw_content, list) else [raw_content]:
        portable = _portable_part(part)
        if portable is not None and portable["type"] == "text":
            shown.append(portable["text"])
        else:
            kind = part.get("type") if isinstance(part, dict) else None
            shown.append(f"[{(portable or {}).get('type') or kind or 'content'}]")
    return "\n".join(shown)


def tool_result_parts_from_agency(
    block: dict, wire: str, *, text, image=None, document=None, other=None
) -> "list | None":
    """The ``raw_content`` of a tool_result block as the parts of a provider's
    *wire*, or None for a plain-text result.

    Each part goes to the converter for its kind; *other* gets the parts no
    kind here fits, as the harness sent them. A missing converter, or one that
    returns None, means the wire cannot carry the part."""
    raw_content = block.get("raw_content")
    if raw_content is None:
        return None
    converters = {"text": text, "image": image, "document": document}
    parts = []
    for part in raw_content if isinstance(raw_content, list) else [raw_content]:
        portable = _portable_part(part)
        convert = other if portable is None else converters[portable["type"]]
        converted = None if convert is None else convert(part if portable is None else portable)
        if converted is None:
            raise UnsupportedContentError(_unsupported_part_message(block, wire, portable or part))
        parts.append(converted)
    return parts


def _unsupported_part_message(block: dict, wire: str, part) -> str:
    kind = part.get("type") if isinstance(part, dict) else type(part).__name__
    detail = ""
    if isinstance(part, dict) and (part.get("media_type") or part.get("url")):
        detail = f" ({part.get('media_type') or 'by URL'})"
    return (
        f"Tool result {block.get('tool_call_id')!r} contains content of type {kind!r}{detail}, "
        f"which {wire} tool results cannot carry. Use a provider that accepts it in a tool "
        "result, or replace this tool result with agent.patch_history()."
    )

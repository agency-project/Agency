"""Lossless content-addressed storage of LLM messages, plus a patch overlay.

One scheme serves both the SQLite data collector and ``agcontext``:

* a **block** is one ``{"role": role, **block}`` payload, keyed by the SHA-256
  of its canonical JSON. The key covers the block's content (tool-call arguments,
  tool-result content, ``citations``, ...), so two blocks that differ in any of
  it are two entries, and the same block has one key wherever it sits in its
  message: a harness that inserts a block in front of another (Claude Code's
  ``<system-reminder>`` blocks, say) does not change it, and a patch still
  applies. Two identical blocks are one entry, and a patch replaces both;
* a **message** is a record ``{"role", "blocks": [block hashes], "extra"?}``
  keyed the same way. It keeps message boundaries, the order of the blocks and
  any message-level fields (a flat chain of blocks cannot tell two messages
  from one);
* a **history** is just an ordered list of message hashes.

The patch lookup sits on top: it maps the hash of an original block to the
ordered hashes of the blocks that stand in for it (none = the block is
removed). Both sides are ordinary rows of ``message_block_lookup``. Patches are
applied whenever a message list is *rebuilt* (``MessageStore.materialize``), which
is also how a request is built before it is sent, never by rewriting the stored
originals, so the original tables stay a faithful record
of what the harness sent and a patch can be dropped again.
"""

from __future__ import annotations

import copy
import hashlib
import json
import functools
import threading
from typing import Any, Iterable, Mapping

# A block that itself has a top-level "role" key cannot be flattened next to the
# message role without one overwriting the other, so it is nested instead.
_NESTED = "agency_nested_block"

# The role of the one message that carries a request's whole envelope (see
# with_request_envelope): tool definitions, tool_choice, and the request's
# non-message fields (extra body fields, consumed originals, headers, query
# params) as one block per item.
REQUEST_ENVELOPE_ROLE = "request_envelope"

# Agency's own message roles, beyond the conversation roles a harness's wire
# dialect already carries (system, developer, user, assistant, tool). A role
# is a claim about what the message IS, not how to render it: translation
# seams dispatch on block types, never on roles, so a role nobody recognizes
# rides as an ordinary conversation message.
#
# * "request_envelope" -- the request's transport/identity layer as one
#   message: tool_definition, tool_choice, request_extra, request_consumed,
#   request_headers, request_query blocks (with_request_envelope).
AGENCY_MESSAGE_ROLES = (REQUEST_ENVELOPE_ROLE,)


def content_hash(payload) -> str:
    """SHA-256 over the complete canonical JSON of *payload*."""
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def block_payload(role, block: dict) -> dict:
    """The stored form of one block: the message role plus the block."""
    fields = {key: value for key, value in block.items() if key != "index"}
    if "role" in fields:
        return {"role": role, _NESTED: fields}
    return {"role": role, **fields}


def block_of(payload: dict) -> dict:
    """Inverse of ``block_payload``: the block, without its role."""
    if _NESTED in payload:
        return payload[_NESTED]
    return {key: value for key, value in payload.items() if key != "role"}


# Where a natively translated Claude block (llm/anthropic_translator.py) keeps the
# wire fields Agency's own block has no slot for, its cache marker included.
_NATIVE_FIELDS = "anthropic_fields"


def split_cache_marker(block: dict) -> "tuple[dict, dict]":
    """*block* without its cache marker, and that marker as the fields that
    ``with_cache_marker`` puts back (empty if it has none)."""
    rest, marker = dict(block), {}
    if "cache_control" in rest:
        marker["cache_control"] = rest.pop("cache_control")
    native = rest.get(_NATIVE_FIELDS)
    if isinstance(native, dict) and "cache_control" in native:
        native = dict(native)
        marker[_NATIVE_FIELDS] = {"cache_control": native.pop("cache_control")}
        if native:
            rest[_NATIVE_FIELDS] = native
        else:
            del rest[_NATIVE_FIELDS]
    return rest, marker


def with_cache_marker(block: dict, marker: dict) -> dict:
    """*block* with a *marker* that ``split_cache_marker`` took off another."""
    marked = {**block, **marker}
    if _NATIVE_FIELDS in marker:
        marked[_NATIVE_FIELDS] = {**(block.get(_NATIVE_FIELDS) or {}), **marker[_NATIVE_FIELDS]}
    return marked


# Who made a patch (``MessageStore.message_patch_origin``). A patch with no entry
# was made by the operator, through ``agent.patch_history``.
OPERATOR_ORIGIN = "operator"
MODEL_ORIGIN = "model"


def with_tool_schema(
    messages: "list[dict]",
    tools: "list | None" = None,
    tool_choice: Any = None,
    extra: "dict | None" = None,
    consumed: "dict | None" = None,
    headers: "dict | None" = None,
    query: "dict | None" = None,
    tool_choice_fields: "dict | None" = None,
) -> "list[dict]":
    """*messages* with the ``request_envelope`` message in front: the harness's
    *tools*, its *tool_choice* and the whole request envelope. Nothing to
    carry adds no message.

    A message is any data exchanged between a harness and an LLM backend, so a
    request's tools, ``tool_choice`` and other fields are messages too. A harness
    adapter writes them into the request's ``messages`` with this function and an
    LLM backend reads them back with ``split_tool_schema`` just before building its
    own wire format; hashing, patching and recording see only the message list.

    The message has ``role: "request_envelope"`` and one block per item, holding
    every key it was given:

    * ``{"type": "tool_definition", "tool": <the whole tool dict>}`` per tool;
    * ``{"type": "tool_choice", "value": <tool_choice>}``;
    * ``{"type": "request_extra", "value": {<every non-consumed field>}}`` --
      these ride onto the backend wire;
    * ``{"type": "request_consumed", "value": {<every consumed field, with its
      original value>}}`` -- Agency replaces these (model, stream, ...); the
      original is kept for the record and never replayed;
    * ``{"type": "request_headers", "value": {<non-credential headers>}}``;
    * ``{"type": "request_query", "value": {<query parameters>}}``;
    * ``{"type": "tool_choice_fields", "value": {<dialect key>: {<fields>}}}`` --
      what a harness's own tool_choice says that Agency's neutral form cannot
      hold, keyed by the dialect that wrote it, so a backend speaking that
      dialect sends it back and no other backend mistakes it for its own."""
    blocks: "list[dict]" = [{"type": "tool_definition", "tool": tool} for tool in tools or ()]
    if tool_choice is not None:
        blocks.append({"type": "tool_choice", "value": tool_choice})
    if extra:
        blocks.append({"type": "request_extra", "value": dict(extra)})
    if consumed:
        blocks.append({"type": "request_consumed", "value": dict(consumed)})
    if headers:
        blocks.append({"type": "request_headers", "value": dict(headers)})
    if query:
        blocks.append({"type": "request_query", "value": dict(query)})
    if tool_choice_fields:
        blocks.append({"type": "tool_choice_fields", "value": dict(tool_choice_fields)})
    if not blocks:
        return list(messages)
    return [{"role": REQUEST_ENVELOPE_ROLE, "blocks": blocks}, *messages]


def split_tool_schema(messages: "list[dict]") -> "tuple[list[dict], list | None, Any, dict]":
    """Inverse of ``with_tool_schema``: ``(chat messages, tools, tool_choice, extra)``.
    ``tools`` is ``None`` and ``extra`` is ``{}`` when the request carries none."""
    chat: "list[dict]" = []
    tools: list = []
    tool_choice = None
    extra: dict = {}
    for message in messages:
        if message.get("role") != REQUEST_ENVELOPE_ROLE:
            chat.append(message)
            continue
        for block in message.get("blocks") or ():
            kind = block.get("type")
            if kind == "tool_definition":
                tools.append(block["tool"])
            elif kind == "tool_choice":
                tool_choice = block["value"]
            elif kind == "request_extra":
                extra.update(block["value"])
    return chat, tools or None, tool_choice, extra


def split_request_envelope(messages: "list[dict]") -> "tuple[list[dict], dict]":
    """``(chat messages, envelope)`` where *envelope* holds every block of the
    ``request_envelope`` message: ``tools``, ``tool_choice``,
    ``tool_choice_fields`` (what the harness's own tool_choice said that the
    neutral form cannot hold), ``extra`` (rides the wire), ``consumed``
    (replaced by Agency, kept for the record), ``headers`` and ``query``. The chat messages are returned unchanged."""
    chat: "list[dict]" = []
    envelope: dict = {
        "tools": None,
        "tool_choice": None,
        "tool_choice_fields": {},
        "extra": {},
        "consumed": {},
        "headers": {},
        "query": {},
    }
    for message in messages:
        if message.get("role") != REQUEST_ENVELOPE_ROLE:
            chat.append(message)
            continue
        for block in message.get("blocks") or ():
            kind = block.get("type")
            if kind == "tool_definition":
                if envelope["tools"] is None:
                    envelope["tools"] = []
                envelope["tools"].append(block["tool"])
            elif kind == "tool_choice":
                envelope["tool_choice"] = block["value"]
            elif kind == "tool_choice_fields":
                envelope["tool_choice_fields"].update(block["value"])
            elif kind == "request_extra":
                envelope["extra"].update(block["value"])
            elif kind == "request_consumed":
                envelope["consumed"].update(block["value"])
            elif kind == "request_headers":
                envelope["headers"].update(block["value"])
            elif kind == "request_query":
                envelope["query"].update(block["value"])
    return chat, envelope


# Request fields Agency itself consumes and replaces: routing, transport and
# bookkeeping. Their original values ride in a request_consumed block (kept
# for the record in the data collector) and never replay to the provider.
CONSUMED_REQUEST_FIELDS = frozenset(
    {
        "model",  # Agency resolves the real model behind the harness's alias
        "stream",  # transport property of the proxy connection, not content
        "agency_internal_kind",  # host bookkeeping
    }
)

# Credential and account-identifying headers: never stored in MessageStore,
# never written to logs/traces/archives, and never forwarded as error/metadata
# headers.
CREDENTIAL_HEADER_NAMES = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "set-cookie",
        "x-api-key",
        "x-goog-api-key",
        "api-key",
        "anthropic-api-key",
        "chatgpt-account-id",
        "openai-organization",
        "openai-project",
        "x-amz-security-token",
        "x-amz-date",
        "x-agency-token",
        "x-agency-attempt-token",
    }
)

# Subset of credential/account headers that belong to the caller's upstream
# provider session (never Agency/proxy hop credentials). Passed strictly in
# memory during native-auth passthrough.
NATIVE_UPSTREAM_AUTH_HEADER_NAMES = frozenset({"authorization", "chatgpt-account-id"})

_RESPONSE_EXCLUSIONS = CREDENTIAL_HEADER_NAMES | frozenset(
    {
        "host",
        "content-length",
        "transfer-encoding",
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "te",
        "trailer",
        "upgrade",
        "content-encoding",
        # The backend's HTTP client negotiates and decodes its own response
        # encoding. Replaying the harness's (e.g. br/zstd) asks the provider
        # for an encoding that client may not decode, so a provider error
        # surfaces as undecodable bytes instead of its message.
        "accept-encoding",
    }
)


def safe_response_headers(headers) -> dict[str, str]:
    """Exclude credentials and framing for the already-decoded upstream body."""
    return {k: v for k, v in (headers or {}).items() if k.lower() not in _RESPONSE_EXCLUSIONS}


def extract_native_auth_headers(headers) -> "dict[str, str]":
    """Extract upstream provider auth/account headers for in-memory passthrough."""
    if not headers:
        return {}
    items = headers.items() if hasattr(headers, "items") else headers
    return {
        key.lower(): value
        for key, value in items
        if key.lower() in NATIVE_UPSTREAM_AUTH_HEADER_NAMES and value
    }


def forwardable_headers(headers, *, preserve_content_type: bool = False) -> dict[str, str]:
    """Raw auxiliary requests keep their media type. JSON clients supply their own."""
    forwarded = {key.lower(): value for key, value in safe_response_headers(headers).items()}
    if not preserve_content_type:
        forwarded.pop("content-type", None)
    return forwarded


def request_envelope_parts(
    body: dict, headers=None, query_params=None
) -> "tuple[dict, dict, dict, dict]":
    """``(extra, consumed, headers, query)`` for a raw harness request body.

    Total carry by denial: every body field that Agency does not itself consume
    rides in *extra*; the consumed originals ride in *consumed* (recorded, then
    replaced); non-credential headers and query params ride whole."""
    consumed = {key: body[key] for key in CONSUMED_REQUEST_FIELDS if key in body}
    extra = {key: value for key, value in body.items() if key not in CONSUMED_REQUEST_FIELDS}
    return extra, consumed, forwardable_headers(headers), dict(query_params or {})


def replace_envelope_headers(messages: "list[dict]", headers: dict) -> None:
    """Replace the request_headers block's value in the request_envelope
    message, in place. A message list with no request_envelope message gains
    one when *headers* is non-empty (the LLM handler server's affinity
    injection is the caller)."""
    if not headers:
        return
    for message in messages:
        if message.get("role") != REQUEST_ENVELOPE_ROLE:
            continue
        for block in message.get("blocks") or ():
            if block.get("type") == "request_headers":
                block["value"] = dict(headers)
                return
        message.setdefault("blocks", []).append({"type": "request_headers", "value": dict(headers)})
        return
    messages.insert(
        0,
        {
            "role": REQUEST_ENVELOPE_ROLE,
            "blocks": [{"type": "request_headers", "value": dict(headers)}],
        },
    )


class MessageBlock:
    """One content block of a message in the agency block format, together with
    the role of the message that carries it. Immutable.

    ``hash`` is the key of the block's row in ``message_block_lookup``: the SHA-256
    of the block's payload ``{"role", **fields}``, so blocks that differ in content
    or in role are different blocks. ``MessageBlock("user", {...})`` copies its
    fields, so later changes to the dict passed in do not reach the block."""

    __slots__ = ("_role", "_fields", "_hash")

    def __init__(self, role: str, fields: "Mapping[str, Any]") -> None:
        if not isinstance(role, str) or not role:
            raise TypeError("a MessageBlock's role must be a non-empty string")
        if isinstance(fields, MessageBlock) or not isinstance(fields, Mapping):
            raise TypeError(
                f"a MessageBlock's fields must be a mapping, not {type(fields).__name__}"
            )
        object.__setattr__(self, "_role", role)
        object.__setattr__(self, "_fields", copy.deepcopy(dict(fields)))
        object.__setattr__(self, "_hash", content_hash(block_payload(role, self._fields)))

    @classmethod
    def from_payload(cls, payload: "Mapping[str, Any]") -> "MessageBlock":
        """Inverse of ``payload``: a block from a row of ``message_block_lookup``."""
        return cls(payload["role"], block_of(dict(payload)))

    def __setattr__(self, name, value) -> None:
        raise AttributeError("a MessageBlock is immutable")

    @property
    def role(self) -> str:
        return self._role

    @property
    def type(self) -> "str | None":
        return self._fields.get("type")

    @property
    def hash(self) -> str:
        return self._hash

    @property
    def payload(self) -> dict:
        """The row stored in ``message_block_lookup`` (a copy)."""
        return copy.deepcopy(block_payload(self._role, self._fields))

    def to_dict(self) -> dict:
        """The block in the agency block format, without its role (a copy)."""
        return copy.deepcopy(self._fields)

    def __eq__(self, other) -> bool:
        return isinstance(other, MessageBlock) and self._hash == other._hash

    def __hash__(self) -> int:
        return hash(self._hash)

    def __repr__(self) -> str:
        return f"MessageBlock({self._role!r}, {self._fields!r})"


def _exclusive(method):
    """Run a ``MessageStore`` method holding the store's lock."""

    @functools.wraps(method)
    def locked(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return locked


class MessageStore:
    """The three lookup tables, all keyed by content hash:

    * ``message_block_lookup``: block hash -> block payload (the content);
    * ``message_structure_lookup``: message hash -> message record, which names
      the blocks of one message in order (the structure);
    * ``message_patch_lookup``: original block hash -> ordered list of the
      hashes of the blocks that replace it (an empty list removes the block).
      A block is matched without its cache marker (``patch_key``).

    ``message_patch_origin`` says who made a patch (patch key -> ``"model"``);
    a key it does not name was made by the operator.

    The dicts are shared, not copied, when passed in. Stored payloads are never
    mutated; every read hands out a copy.

    Access is exclusive: every method holds one reentrant lock, so a patch
    added, removed or cleared from another thread is never seen halfway through
    a request or a rebuild. Code that reads the lookups directly, or needs several
    calls to see one state, does so inside ``with store:``."""

    def __init__(
        self,
        message_block_lookup: "dict | None" = None,
        message_structure_lookup: "dict | None" = None,
        message_patch_lookup: "dict | None" = None,
        message_patch_origin: "dict | None" = None,
    ) -> None:
        self.message_block_lookup: "dict[str, dict]" = (
            message_block_lookup if message_block_lookup is not None else {}
        )
        self.message_structure_lookup: "dict[str, dict]" = (
            message_structure_lookup if message_structure_lookup is not None else {}
        )
        self.message_patch_lookup: "dict[str, list[str]]" = (
            message_patch_lookup if message_patch_lookup is not None else {}
        )
        self.message_patch_origin: "dict[str, str]" = (
            message_patch_origin if message_patch_origin is not None else {}
        )
        self._lock = threading.RLock()

    def __enter__(self) -> "MessageStore":
        self._lock.acquire()
        return self

    def __exit__(self, *exc) -> None:
        self._lock.release()

    @_exclusive
    def __len__(self) -> int:
        return len(self.message_structure_lookup)

    # -- writing -----------------------------------------------------------

    @_exclusive
    def add_block(self, block: MessageBlock) -> str:
        """Store *block* in ``message_block_lookup`` (once, whatever the number of
        calls) and return its hash."""
        if not isinstance(block, MessageBlock):
            raise TypeError(f"add_block takes a MessageBlock, not {type(block).__name__}")
        if block.hash not in self.message_block_lookup:
            self.message_block_lookup[block.hash] = block.payload
        return block.hash

    @_exclusive
    def add_message(self, message) -> str:
        """Store a message and its blocks and return the message's hash. A message
        that is not in the agency shape is kept whole."""
        blocks = message.get("blocks") if isinstance(message, dict) else None
        if not isinstance(blocks, list) or not all(isinstance(b, Mapping) for b in blocks):
            # Not the agency shape: keep it whole rather than lose anything.
            record: dict = {"opaque": message}
        else:
            role = message.get("role")
            record = {
                "role": role,
                "blocks": [self.add_block(MessageBlock(role, b)) for b in blocks],
            }
            extra = {k: v for k, v in message.items() if k not in ("role", "blocks")}
            if extra:
                record["extra"] = extra
        digest = content_hash(record)
        with self._lock:
            if digest not in self.message_structure_lookup:
                self.message_structure_lookup[digest] = copy.deepcopy(record)
        return digest

    @_exclusive
    def add_messages(self, messages: "Iterable") -> "list[str]":
        return [self.add_message(message) for message in messages]

    # -- patches -----------------------------------------------------------

    def _unmarked(self, block_hash: str) -> "tuple[str, dict]":
        """The hash of a block without its cache marker, and that marker."""
        payload = self.message_block_lookup.get(block_hash)
        if payload is None:
            return block_hash, {}
        block, marker = split_cache_marker(block_of(payload))
        if not marker:
            return block_hash, {}
        return content_hash(block_payload(payload["role"], block)), marker

    @_exclusive
    def patch_key(self, block_hash: str) -> str:
        """The key of a patch on this block: its hash without a cache marker. A
        harness moves its marker to the newest message on every call, so the
        marker says nothing about which block this is. A patch saved under a
        marked block's own hash still matches that exact block."""
        if block_hash in self.message_patch_lookup:
            return block_hash
        return self._unmarked(block_hash)[0]

    @_exclusive
    def add_patch(
        self, old_hash: str, new_hashes: "list[str]", *, origin: str = OPERATOR_ORIGIN
    ) -> str:
        """Replace every block whose hash is *old_hash* with the blocks *new_hashes*,
        in order (none removes it). Both sides are rows of ``message_block_lookup``;
        *old_hash* need not be there yet, but every hash in *new_hashes* must be
        (``add_block`` stores a new one). *origin* records who made the patch.
        Returns the key (``patch_key``): *old_hash*, unless that block carries a
        cache marker. A marker the new blocks copied from it is left out, because
        a replacement takes the marker its original has in each request."""
        if not isinstance(old_hash, str) or not all(isinstance(h, str) for h in new_hashes):
            raise TypeError("a patch links a block hash to a list of block hashes")
        missing = [h for h in new_hashes if h not in self.message_block_lookup]
        if missing:
            raise KeyError(f"not in message_block_lookup (add_block them first): {missing}")
        key, marker = self._unmarked(old_hash)
        if marker:
            self.remove_patch(old_hash)
            new_hashes = [self._without_marker(h, marker) for h in new_hashes]
        self.message_patch_lookup[key] = list(new_hashes)
        if origin == OPERATOR_ORIGIN:
            self.message_patch_origin.pop(key, None)
        else:
            self.message_patch_origin[key] = origin
        return key

    def _without_marker(self, block_hash: str, marker: dict) -> str:
        """The hash of the stored block without its cache marker, if that is *marker*."""
        payload = self.message_block_lookup[block_hash]
        block, own_marker = split_cache_marker(block_of(payload))
        if own_marker != marker:
            return block_hash
        return self.add_block(MessageBlock(payload["role"], block))

    @_exclusive
    def remove_patch(self, key: str) -> bool:
        key = self.patch_key(key)
        self.message_patch_origin.pop(key, None)
        return self.message_patch_lookup.pop(key, None) is not None

    @_exclusive
    def clear_patches(self) -> None:
        self.message_patch_lookup.clear()
        self.message_patch_origin.clear()

    @_exclusive
    def patch_origin(self, key: str) -> str:
        return self.message_patch_origin.get(key, OPERATOR_ORIGIN)

    @_exclusive
    def patch_keys_for(self, block_hashes: "Iterable[str]") -> "dict[str, str]":
        """block hash -> the key of the patch that replaces it, for each of
        *block_hashes* that some patch matches."""
        keys = {h: self.patch_key(h) for h in block_hashes}
        return {h: key for h, key in keys.items() if key in self.message_patch_lookup}

    @_exclusive
    def tool_call_extras(self) -> "dict[str, dict]":
        """The ``extra_content`` a provider attached to its tool calls (Gemini's
        thought signature), by tool call id."""
        return {
            block["id"]: copy.deepcopy(block["extra_content"])
            for block in self.message_block_lookup.values()
            if block.get("type") == "tool_use" and block.get("id") and block.get("extra_content")
        }

    @_exclusive
    def outdated_patch_keys(self) -> "list[str]":
        """Patches made on a tool result stored the old way, as raw_content plus a
        text copy. The adapters now keep only one of them, so such a block no
        longer has the hash its patch is matched by."""
        return [
            key
            for key in self.message_patch_lookup
            if {"text", "raw_content"} <= set(self.message_block_lookup.get(key, ()))
        ]

    # -- reading -----------------------------------------------------------

    @_exclusive
    def _block_hashes(self, digest: str) -> "list[str]":
        return list(self.message_structure_lookup[digest].get("blocks") or [])

    @_exclusive
    def role(self, digest: str):
        record = self.message_structure_lookup[digest]
        if "opaque" in record:
            opaque = record["opaque"]
            return opaque.get("role") if isinstance(opaque, dict) else None
        return record.get("role")

    @_exclusive
    def payloads(self, digest: str) -> "list[tuple[str, dict]]":
        """``(block hash, stored payload)`` for each block of a message."""
        return [(h, self.message_block_lookup[h]) for h in self._block_hashes(digest)]

    @_exclusive
    def _message(self, digest: str, applied: "set[str] | None" = None) -> "dict | None":
        """The message as a dict, with the patch lookup applied. ``None`` if the
        patches removed every block it had."""
        record = self.message_structure_lookup[digest]
        if "opaque" in record:
            return copy.deepcopy(record["opaque"])
        blocks: "list[dict]" = []
        patched = False
        for block_hash in record["blocks"]:
            key = self.patch_key(block_hash)
            replacement = self.message_patch_lookup.get(key)
            if replacement is None:
                blocks.append(block_of(self.message_block_lookup[block_hash]))
            else:
                patched = True
                if applied is not None:
                    applied.add(key)
                new_blocks = [block_of(self.message_block_lookup[h]) for h in replacement]
                marker = self._unmarked(block_hash)[1]
                if marker and new_blocks and not any(split_cache_marker(b)[1] for b in new_blocks):
                    new_blocks[-1] = with_cache_marker(new_blocks[-1], marker)
                blocks.extend(new_blocks)
        if patched and not blocks and record["blocks"]:
            return None
        message = {"role": record["role"], **record.get("extra", {}), "blocks": blocks}
        return copy.deepcopy(message)

    @_exclusive
    def materialize(self, digests: "Iterable[str]", applied: "set[str] | None" = None) -> list:
        """Rebuild the message list, patched blocks superseding the originals. The
        key of every patch that replaced a block is added to *applied*, if given."""
        out = []
        for digest in digests:
            message = self._message(digest, applied)
            if message is not None:
                out.append(message)
        return out

    @_exclusive
    def copy(self) -> "MessageStore":
        # Stored payloads are immutable by convention, so sharing them is safe.
        return MessageStore(
            dict(self.message_block_lookup),
            dict(self.message_structure_lookup),
            {key: list(value) for key, value in self.message_patch_lookup.items()},
            dict(self.message_patch_origin),
        )

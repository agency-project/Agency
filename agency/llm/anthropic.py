"""Claude backend, via the first-party Anthropic API (api.anthropic.com)."""

from __future__ import annotations
import copy
import json
import os
import re
from dataclasses import dataclass

import httpx

from . import portable_content, prompt_cache
from .agllm import agllm
from .openai_responses import ENCRYPTED_REASONING_TAG

try:
    import anthropic as _anthropic_sdk
except ImportError:
    _anthropic_sdk = None

_anthropic_timeout_type = _anthropic_sdk.Timeout if _anthropic_sdk is not None else None


def _anthropic_sdk_timeout(timeout: httpx.Timeout):
    """The installed anthropic SDK validates its `timeout` kwarg against its
    own Timeout type -- httpx.Timeout in older SDK releases, the separate
    httpx2 package's Timeout in newer ones -- and rejects the other one with
    a TypeError (older releases fail worse: they accept it, then break deep
    in socket setup). `anthropic.Timeout` is the SDK's own stable alias for
    whichever one this installed version actually needs (confirmed via
    identity check against both), so construct through it directly instead
    of guessing which package is installed."""
    if _anthropic_sdk is None or _anthropic_timeout_type is None:
        return timeout
    return _anthropic_timeout_type(
        connect=timeout.connect, read=timeout.read, write=timeout.write, pool=timeout.pool
    )


# Matches the region + "anthropic." prefix Bedrock model IDs carry (e.g.
# "us.anthropic.claude-sonnet-5-...") -- a no-op substitution on plain
# api.anthropic.com model IDs ("claude-sonnet-5"), which carry no such
# prefix, so _known_anthropic_context_window() below is shared as-is by both
# this module's _AnthropicBackend and .bedrock's Anthropic-family backends.
_ANTHROPIC_BEDROCK_MODEL_RE = re.compile(r"^(?:(?:us|eu|apac|global)\.)?anthropic\.")

_EFFORT_ALL = frozenset({"low", "medium", "high", "xhigh", "max"})
_EFFORT_NO_XHIGH = frozenset({"low", "medium", "high", "max"})
_EFFORT_BASIC = frozenset({"low", "medium", "high"})


@dataclass(frozen=True)
class _AnthropicModelInfo:
    """What Agency knows about one Claude model's request surface. `None`
    means unverified: the request field passes through untouched and the
    API decides, exactly as for a model missing from the table."""

    context_window: int
    # False: tool_choice {"type": "any"} / {"type": "tool"} is a 400.
    forced_tool_choice: "bool | None" = None
    # "none": temperature other than 1.0, and any top_p/top_k, are a 400.
    # "exclusive": each is accepted alone, but temperature + top_p is a 400.
    sampling: "str | None" = None
    # Accepted output_config.effort levels; empty = effort is a 400.
    effort: "frozenset[str] | None" = None
    # Whether role:"system" is accepted inside `messages`. Informational for
    # now: mid-conversation system-class messages are still sent as `user`
    # on every model (the native form has placement rules of its own).
    mid_conversation_system: "bool | None" = None
    # True: a thinking block is bound to the conversation before it, and
    # replaying it after that prefix changed is a 400 on enforced accounts
    # ("preserved thinking"). Omitting `thinking` runs adaptive on these.
    preserved_thinking: "bool | None" = None


# Keyed by the bare model name, after stripping the region and "anthropic."
# prefix Bedrock IDs carry — see _anthropic_model_info below. Context windows
# are also the static fallback for Bedrock, whose invoke_model API has no
# /v1/models endpoint; where the first-party Models API lists a model, the
# value here is its max_input_tokens. The restriction fields were verified
# against the live API on 2026-09-29 (Mythos entries: Anthropic's docs, same
# surface as their Fable counterparts). Update when new models ship.
_ANTHROPIC_MODELS: "dict[str, _AnthropicModelInfo]" = {
    "claude-fable-5-1": _AnthropicModelInfo(1_000_000, False, "none", _EFFORT_ALL, True, True),
    "claude-mythos-5-1": _AnthropicModelInfo(1_000_000, False, "none", _EFFORT_ALL, True),
    "claude-fable-5": _AnthropicModelInfo(1_000_000, True, "none", _EFFORT_ALL, True),
    "claude-mythos-5": _AnthropicModelInfo(1_000_000, True, "none", _EFFORT_ALL, True),
    "claude-mythos-preview": _AnthropicModelInfo(1_000_000),
    "claude-opus-5-5": _AnthropicModelInfo(1_000_000, False, "none", _EFFORT_ALL, True, True),
    "claude-opus-5": _AnthropicModelInfo(1_000_000, True, "none", _EFFORT_ALL, True),
    "claude-opus-4-8": _AnthropicModelInfo(1_000_000, True, "none", _EFFORT_ALL, True),
    "claude-opus-4-7": _AnthropicModelInfo(1_000_000, True, "none", _EFFORT_ALL, False),
    "claude-opus-4-6": _AnthropicModelInfo(1_000_000, True, "exclusive", _EFFORT_NO_XHIGH, False),
    "claude-opus-4-5": _AnthropicModelInfo(200_000, True, "exclusive", _EFFORT_BASIC, False),
    "claude-opus-4-1": _AnthropicModelInfo(1_000_000),
    "claude-opus-4-0": _AnthropicModelInfo(1_000_000),
    "claude-sonnet-5-5": _AnthropicModelInfo(1_000_000, False, "none", _EFFORT_ALL, True, True),
    "claude-sonnet-5": _AnthropicModelInfo(1_000_000, True, "none", _EFFORT_ALL, True),
    "claude-sonnet-4-6": _AnthropicModelInfo(1_000_000, True, "exclusive", _EFFORT_NO_XHIGH, False),
    "claude-sonnet-4-5": _AnthropicModelInfo(1_000_000, True, "exclusive", frozenset(), False),
    "claude-sonnet-4-0": _AnthropicModelInfo(1_000_000),
    "claude-haiku-4-5": _AnthropicModelInfo(200_000, True, "exclusive", frozenset(), False),
    "claude-haiku-5-5": _AnthropicModelInfo(1_000_000, preserved_thinking=True),
}

# What may follow a known bare model name and still be that same model: a
# dated snapshot ("-20251001") and/or a Bedrock version tag ("-v1:0"). Anything
# else is a different model -- "claude-fable-5-1" is a new model, not a
# snapshot of "claude-fable-5", and must never inherit its metadata.
_ANTHROPIC_SNAPSHOT_SUFFIX_RE = re.compile(r"(?:-\d{8})?(?:-v\d+(?::\d+)?)?")


def _anthropic_model_info(model: str) -> "_AnthropicModelInfo | None":
    """Look up what's known about an Anthropic model ID (plain or Bedrock).
    Strips region/"anthropic." prefixes, then matches the bare name exactly
    or followed only by a snapshot/version suffix -- never a family prefix,
    so an unlisted model inherits no restrictions."""
    bare = _ANTHROPIC_BEDROCK_MODEL_RE.sub("", model or "")
    for known_id, info in _ANTHROPIC_MODELS.items():
        if bare.startswith(known_id) and _ANTHROPIC_SNAPSHOT_SUFFIX_RE.fullmatch(
            bare[len(known_id) :]
        ):
            return info
    return None


def _known_anthropic_context_window(model: str) -> "int | None":
    info = _anthropic_model_info(model)
    return info.context_window if info is not None else None


# Asks the API to drop a replayed thinking block whose conversation changed
# since it was produced (and every thinking block after it), instead of
# rejecting the request. Message patches (llm/message_store.py) and harnesses
# that rewrite their own history both change it.
_THINKING_BINDING_BETA = "thinking-binding-controls-2026-08-01"
_DROP_MISMATCHED_THINKING = {
    "type": "adaptive",
    "block_binding": {"prefix_mismatch_behavior": "drop_block"},
}


def _serialize_sdk_object(obj, *, exclude_unset=False):
    dump = getattr(obj, "model_dump", None)
    if dump is not None and exclude_unset:
        try:
            return dump(exclude_unset=True)
        except TypeError:
            pass  # Older SDK/test objects need only the original dump API.
    return dump() if dump is not None else obj


def _sdk_object_fields_to_agency(obj) -> dict:
    """Every field the provider set on an SDK object -- a content block, a
    stream event -- as a plain dict. Null values are the SDK's placeholder for
    an absent field and do not ride."""
    dumped = _serialize_sdk_object(obj, exclude_unset=True)
    if not isinstance(dumped, dict):
        try:
            dumped = vars(dumped)
        except TypeError:
            return {}
    return {name: value for name, value in dumped.items() if value is not None}


_ANTHROPIC_TYPE_PREFIX = "anthropic_"
_METADATA_BLOCK_INDEX = 2**31 - 1  # reserved index, sorts after any real content-block index


def _anthropic_native_block_type(native_type: str) -> str:
    return f"{_ANTHROPIC_TYPE_PREFIX}{native_type}"


def _sdk_fields_to_dict(obj) -> dict:
    """Every field of an SDK object as a real dict, even when
    _serialize_sdk_object can't: reading one by name needs no getattr."""
    if obj is None:
        return {}
    dumped = _serialize_sdk_object(obj)
    if isinstance(dumped, dict):
        return dumped
    try:
        return dict(vars(dumped))
    except TypeError:
        return {}


def _merge_usage(acc: dict, dump: dict) -> None:
    """Merges without letting a later falsy field clobber an earlier real one."""
    for k, v in dump.items():
        if v or k not in acc:
            acc[k] = v


def _serialize_anthropic_usage(usage) -> dict:
    """Full copy of the SDK's usage object, not a hand-picked subset."""
    dumped = _sdk_fields_to_dict(usage)
    input_tokens = dumped.get("input_tokens") or 0
    output_tokens = dumped.get("output_tokens") or 0
    dumped["prompt_tokens"] = input_tokens
    dumped["completion_tokens"] = output_tokens
    dumped["total_tokens"] = input_tokens + output_tokens
    dumped["cache_read_tokens"] = dumped.get("cache_read_input_tokens") or 0
    dumped["cache_write_tokens"] = dumped.get("cache_creation_input_tokens") or 0
    return dumped


def _response_usage_and_stop_reason(raw_result) -> "tuple[dict, object]":
    """Agency's usage numbers and the stop reason of a Messages response. Both
    are consumed fields: the response itself rides whole on its metadata
    block, which portable_content.provider_envelope reads back."""
    fields = _sdk_fields_to_dict(raw_result)
    return _serialize_anthropic_usage(fields.get("usage")), fields.get("stop_reason")


def _content_block_delta_record(event) -> dict:
    return {
        "event": "content_block_delta",
        "data": _serialize_sdk_object(event, exclude_unset=True),
    }


def _buffered_unknown_delta(buffered: dict, index: int) -> dict:
    """The block delta the buffered stream fragments of an unknown native
    block become. Every field of the buffer rides: the fragments themselves,
    and whatever the provider set on the events that carried them."""
    return {
        **buffered["extra_fields"],
        **portable_content.remainder(buffered, "native_type", "start", "deltas", "extra_fields"),
        "type": "block_delta",
        "index": index,
        "block_type": _anthropic_native_block_type(buffered["native_type"]),
        "data": {"start": buffered["start"], "deltas": buffered["deltas"]},
    }


def _flatten_unknown_fragment(fragment) -> dict:
    if not isinstance(fragment, dict):
        return {}
    if "start" in fragment or "deltas" in fragment:
        flat = dict(fragment.get("start") or {})
        for delta in fragment.get("deltas") or []:
            if not isinstance(delta, dict):
                continue
            for k, v in delta.items():
                if isinstance(v, str) and isinstance(flat.get(k), str):
                    flat[k] += v
                else:
                    flat[k] = v
        return flat
    return dict(fragment)


def _unknown_block_to_anthropic(b: dict) -> dict:
    """An anthropic-prefixed block back on the Anthropic wire.

    A list of stream fragments is merged (concatenating string fields) into
    the block the provider originally sent; every other payload rides
    nested under ``data`` so it reconstructs byte-identically and no payload
    key can collide with the wire's field names."""
    data = b.get("data")
    if (
        isinstance(data, list)
        and data
        and all(
            isinstance(fragment, dict) and ("start" in fragment or "deltas" in fragment)
            for fragment in data
        )
    ):
        merged: dict = {}
        for fragment in data:
            flat = _flatten_unknown_fragment(fragment)
            for k, v in flat.items():
                if isinstance(v, str) and isinstance(merged.get(k), str):
                    merged[k] += v
                else:
                    merged[k] = v
        merged["type"] = b["type"][len(_ANTHROPIC_TYPE_PREFIX) :]
        return merged
    if isinstance(data, dict):
        # Own-dialect ingress stored the whole native block; spreading it
        # back reconstructs it byte-identically.
        native = dict(data)
        original_type = native.get("type")
        native["type"] = b["type"][len(_ANTHROPIC_TYPE_PREFIX) :]
        if original_type is not None and original_type != native["type"]:
            native["original_type"] = original_type
        return native
    return {"type": b["type"][len(_ANTHROPIC_TYPE_PREFIX) :], "data": data}


def _foreign_block_to_anthropic(block: dict) -> dict:
    """A foreign-dialect block on the Anthropic wire: its native form via the
    catch-all. A provider that cannot accept it says so itself; agency never
    silently decides what to drop."""

    legacy = portable_content.portable_from_prefixed(block)
    if legacy is not None:
        converter = (
            portable_content.image_to_anthropic
            if legacy["type"] == "image"
            else portable_content.document_to_anthropic
        )
        return converter(legacy)
    return portable_content.native_replay(block)


def _text_block_to_anthropic(b: dict) -> dict:
    block = {"type": "text", "text": b["text"]}
    if b.get("citations"):
        block["citations"] = b["citations"]
    marker = prompt_cache.anthropic_marker(b)
    if marker is not None:
        block["cache_control"] = marker
    return block


# OpenAI's Responses API added "developer" as a companion/successor to
# "system" (Codex emits it); both are operator instructions. Same set as
# agllm.build_kwargs's _SYSTEM_CLASS_ROLES.
_SYSTEM_CLASS_ROLES = ("system", "developer")


def _flush_deferred_text(out: list[dict], deferred: "list[str]") -> None:
    """Emit system-class text held back while tool results were pending:
    after the tool_result blocks of the same user message when there is one
    (text may follow tool results there, never precede them), else as its
    own user message."""
    if not deferred:
        return
    prev_content = out[-1]["content"] if out and out[-1]["role"] == "user" else None
    if isinstance(prev_content, list):
        prev_content.extend({"type": "text", "text": text} for text in deferred)
    else:
        out.extend({"role": "user", "content": text} for text in deferred)
    deferred.clear()


def _content_blocks_to_anthropic(blocks: "list[dict]") -> "list[dict]":
    """Anthropic content blocks for a user-role message.

    Structural, not a type list: text, thinking, tool_use and portable
    content get their wire shapes, every other block rides the catch-all
    as its native form. Nothing is dropped for lack of a table entry."""

    content_blocks: "list[dict]" = []
    for b in blocks:
        if b["type"] == "metadata":
            # Host bookkeeping, not model-visible content.
            continue
        if b["type"] == "text":
            content_blocks.append(_text_block_to_anthropic(b))
        elif b["type"] == "image":
            content_blocks.append(portable_content.image_to_anthropic(b))
        elif b["type"] == "document":
            content_blocks.append(portable_content.document_to_anthropic(b))
        elif b["type"].startswith(_ANTHROPIC_TYPE_PREFIX):
            content_blocks.append(_unknown_block_to_anthropic(b))
        else:
            legacy = portable_content.portable_from_prefixed(b)
            if legacy is not None:
                converter = (
                    portable_content.image_to_anthropic
                    if legacy["type"] == "image"
                    else portable_content.document_to_anthropic
                )
                content_blocks.append(converter(legacy))
            else:
                content_blocks.append(portable_content.native_replay(b))
    return content_blocks


def _agency_messages_to_anthropic(messages: list[dict]) -> "tuple[object | None, list[dict]]":
    system_parts: "list" = []
    out: list[dict] = []
    conversation_started = False
    # tool_use ids of the latest assistant turn still waiting for a result,
    # and system-class text that arrived meanwhile: nothing may sit between
    # a tool_use and its tool_result message (a 400).
    pending_tool_ids: "set[str]" = set()
    deferred_text: "list[str]" = []

    for m in messages:
        role = m.get("role")
        blocks = m.get("blocks") or []
        if role not in _SYSTEM_CLASS_ROLES:
            conversation_started = True
            if role != "tool":
                pending_tool_ids.clear()
                _flush_deferred_text(out, deferred_text)
        if role in _SYSTEM_CLASS_ROLES:
            text = portable_content.text_of(blocks)
            non_text = [b for b in blocks if b["type"] != "text"]
            if not text and not non_text:
                continue
            if not conversation_started:
                if non_text:
                    # System blocks, not just system text: the whole message
                    # rides; the provider decides what a system block means.
                    system_parts.append(_content_blocks_to_anthropic(blocks))
                else:
                    system_parts.append(text)
            else:
                print(
                    f"[anthropic] WARNING: harness emitted a mid-conversation "
                    f"{role}-role message -- not valid per the Anthropic Messages "
                    "API (system must be the top-level `system` field, never a "
                    "`messages` entry); sending it as `user` content at its "
                    "original position instead (after any pending tool results)"
                )
                if pending_tool_ids:
                    deferred_text.append(text)
                else:
                    out.append({"role": "user", "content": text})
        elif role == "user":
            has_non_text = not all(
                b.get("type") == "text" and set(b) <= {"type", "index", "text"} for b in blocks
            )
            if not has_non_text:
                text = portable_content.text_of(blocks)
                out.append({"role": "user", "content": text})
            else:
                out.append({"role": "user", "content": _content_blocks_to_anthropic(blocks)})
        elif role == "assistant":
            anthropic_blocks: list[dict] = []
            dropped_thinking = 0
            for b in blocks:
                if b["type"] == "metadata":
                    # Host bookkeeping, not model-visible content.
                    continue
                if b["type"] == "text":
                    anthropic_blocks.append(_text_block_to_anthropic(b))
                elif b["type"] == "thinking":
                    signature = b.get("signature") or ""
                    if not signature or signature.startswith(ENCRYPTED_REASONING_TAG):
                        # Only Claude-signed blocks can be replayed: an
                        # unsigned one (vLLM/Chat Completions reasoning_content,
                        # Converse reasoningText without a signature) or
                        # OpenAI encrypted reasoning from provider=
                        # "openai_responses" is a 400 ("Invalid `signature`"),
                        # on every Claude model. Only the rest of the turn is
                        # replayed; nothing is ever re-signed.
                        dropped_thinking += 1
                        continue
                    anthropic_blocks.append(
                        {
                            "type": "thinking",
                            "thinking": b["text"],
                            "signature": b.get("signature", ""),
                        }
                    )
                elif b["type"] == "tool_use":
                    try:
                        tool_input = json.loads(b["arguments"] or "{}")
                    except ValueError:
                        tool_input = {}
                    tool_use_block = {
                        "type": "tool_use",
                        "id": b["id"],
                        "name": b["name"],
                        "input": tool_input,
                    }
                    # Anthropic's tool_use content block is a closed schema
                    # (type/id/name/input/cache_control): a field the no-drop
                    # carry put here from elsewhere is a real 400 ("Extra
                    # inputs are not permitted"), not a forward-compatible
                    # extra -- it stays recorded on the block, never sent.
                    if "cache_control" in b:
                        tool_use_block["cache_control"] = copy.deepcopy(b["cache_control"])
                    anthropic_blocks.append(tool_use_block)
                elif b["type"].startswith(_ANTHROPIC_TYPE_PREFIX):
                    anthropic_blocks.append(_unknown_block_to_anthropic(b))
                else:
                    anthropic_blocks.append(_foreign_block_to_anthropic(b))
            if dropped_thinking:
                _warn_once(
                    ("thinking", "unsigned"),
                    "history carries thinking blocks without a Claude signature "
                    "(another provider's reasoning); they are not sent to Anthropic",
                )
                if not anthropic_blocks:
                    # Nothing but foreign reasoning -- an empty assistant turn
                    # would itself be rejected.
                    continue
            text_only = portable_content.text_of(blocks)
            out.append({"role": "assistant", "content": anthropic_blocks or text_only})
            pending_tool_ids = {b["id"] for b in anthropic_blocks if b["type"] == "tool_use"}
        elif role == "tool":
            result_block = next((b for b in blocks if b["type"] == "tool_result"), None)
            content = result_block.get("text", "") if result_block else ""
            raw_content = result_block.get("raw_content") if result_block else None
            result = {
                "type": "tool_result",
                "tool_use_id": result_block.get("tool_call_id", "") if result_block else "",
            }
            if raw_content is not None:
                # Structured content rides in the content slot, with the
                # block's own text as a leading text part so neither is lost.
                parts = raw_content if isinstance(raw_content, list) else [raw_content]
                result["content"] = ([{"type": "text", "text": content}] if content else []) + list(
                    parts
                )
            else:
                result["content"] = content
            if result_block:
                # Anthropic's tool_result content block is a closed schema
                # (type/tool_use_id/content/is_error/cache_control), like
                # tool_use above: a field carried from another dialect (e.g.
                # Codex's responses_item_id) is a real 400 ("Extra inputs are
                # not permitted") -- it stays recorded on the block, never sent.
                for key in ("is_error", "cache_control"):
                    if key in result_block:
                        result[key] = copy.deepcopy(result_block[key])
            prev_content = out[-1]["content"] if out and out[-1]["role"] == "user" else None
            if isinstance(prev_content, list):
                prev_content.append(result)
            else:
                out.append({"role": "user", "content": [result]})
            pending_tool_ids.discard(result["tool_use_id"])
            if not pending_tool_ids:
                _flush_deferred_text(out, deferred_text)
    _flush_deferred_text(out, deferred_text)
    text_parts = [part for part in system_parts if isinstance(part, str)]
    if len(text_parts) == len(system_parts):
        return ("\n\n".join(system_parts) or None), out
    # Mixed text and block system parts: the wire system field is a content
    # block list, so text parts become text blocks and block parts ride.
    system_blocks = [
        {"type": "text", "text": part} if isinstance(part, str) else part for part in system_parts
    ]
    return (system_blocks or None), out


def _agency_tools_to_anthropic(tools: "list[dict] | None") -> "list[dict] | None":
    if not tools:
        return None
    converted = []
    for t in tools:
        fn = t.get("function", t)
        tool = {
            "name": fn.get("name", ""),
            "description": fn.get("description", ""),
            "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
        }
        # Anthropic strict tool use has the same schema precondition as
        # OpenAI's (additionalProperties: false on every object), so a schema
        # a harness marked strict for OpenAI is valid here too. Only an
        # explicit True is forwarded.
        if fn.get("strict") is True:
            tool["strict"] = True
        # A harness's extra tool fields ride back out, each under its own
        # name; a future tool field survives the round trip.
        for fields_key in (
            "anthropic_tool_fields",
            "responses_tool_fields",
            "chatcompletions_tool_fields",
        ):
            for k, v in (t.get(fields_key) or {}).items():
                tool.setdefault(k, copy.deepcopy(v))
        # A Chat Completions harness's extras ride inside the function dict.
        for k, v in fn.items():
            if k not in ("name", "description", "parameters", "strict"):
                tool.setdefault(k, copy.deepcopy(v))
        # A harness's own tool-level cache marker rides the wire tool.
        if t.get("cache_control") is not None:
            tool.setdefault("cache_control", copy.deepcopy(t["cache_control"]))
        converted.append(tool)
    return converted


# Where a harness speaking Anthropic Messages parks the tool_choice fields
# Agency's neutral form cannot hold, in the request envelope.
ANTHROPIC_TOOL_CHOICE_FIELDS = "anthropic_tool_choice_fields"


def _agency_tool_choice_to_anthropic(tool_choice, native_fields: "dict | None" = None):
    if tool_choice is None:
        return None
    rendered = None
    if tool_choice == "auto":
        rendered = {"type": "auto"}
    elif tool_choice == "required":
        rendered = {"type": "any"}
    elif tool_choice == "none":
        rendered = {"type": "none"}
    elif isinstance(tool_choice, dict):
        name = tool_choice.get("function", {}).get("name") or tool_choice.get("name")
        if name:
            rendered = {"type": "tool", "name": name}
    if rendered is None:
        return None
    # An Anthropic-speaking harness's own fields go back on the wire they came
    # from; the neutral slots this translation fills always win.
    return {**copy.deepcopy(native_fields or {}), **rendered}


_WARNED_ONCE: "set[tuple]" = set()


def _warn_once(key: tuple, message: str) -> None:
    """Config-driven warnings would otherwise repeat on every call of an
    agent loop; one per process per distinct (model, cause) is enough."""
    if key not in _WARNED_ONCE:
        _WARNED_ONCE.add(key)
        print(f"[anthropic] WARNING: {message}")


def _tool_choice_for_model(tool_choice, model: str, info: "_AnthropicModelInfo | None"):
    """Degrade forced tool choice to `auto` on models that reject it.

    Semantic tradeoff: `required` ("at least one tool call") and a named tool
    ("call exactly this one") cannot be enforced by the provider on these
    models -- the API 400s on {"type": "any"} / {"type": "tool"} regardless
    of thinking settings. Agency itself never requests forced choice (its
    own must-call contract, structured output via submit_output, is enforced
    by prompt + engine retry); only a harness does, and a harness validates
    its own tool loop. Degrading keeps the attempt alive where a hard error
    would end it. No steering text is injected: a per-request message that
    the harness doesn't keep in its history would edit the transcript and
    invalidate later thinking blocks. Models not verified to reject forced
    choice (older Claude, unknown IDs) keep it unchanged."""
    if not isinstance(tool_choice, dict) or tool_choice.get("type") not in ("any", "tool"):
        return tool_choice
    if info is None or info.forced_tool_choice is not False:
        return tool_choice
    requested = (
        "required" if tool_choice["type"] == "any" else f"named tool {tool_choice.get('name')!r}"
    )
    # Every occurrence, not once: each one is a request whose tool call the
    # provider no longer guarantees.
    print(
        f"[anthropic] WARNING: {model} does not support provider-level tool "
        f"enforcement; the requested tool_choice ({requested}) was converted to "
        f"`auto`, so tool use is no longer guaranteed by the provider for this request"
    )
    return {"type": "auto"}


def _sampling_for_model(sampling: dict, model: str, info: "_AnthropicModelInfo | None") -> dict:
    """Drop the sampling fields a known model would 400 on. Unknown models,
    and models whose sampling rules are unverified, get everything as set."""
    policy = info.sampling if info is not None else None
    kept = dict(sampling)
    if policy == "none":
        dropped = [k for k in ("top_p", "top_k") if k in kept]
        if "temperature" in kept and kept["temperature"] != 1:
            dropped.insert(0, "temperature")
        for key in dropped:
            del kept[key]
        if dropped:
            _warn_once(
                (model, "sampling", tuple(dropped)),
                f"{model} rejects sampling parameters (only temperature=1.0 is "
                f"accepted); not sending {', '.join(dropped)}",
            )
    elif policy == "exclusive" and "temperature" in kept and "top_p" in kept:
        # Deterministic: temperature is the more commonly set knob.
        del kept["top_p"]
        _warn_once(
            (model, "sampling", "top_p"),
            f"{model} accepts temperature or top_p but not both; sending temperature and not top_p",
        )
    return kept


def _effort_for_model(effort: "str | None", model: str, info: "_AnthropicModelInfo | None"):
    """Agency's reasoning_effort as output_config.effort, only where this
    model is verified to accept that exact level. Everything else -- OpenAI-
    only values ("none", "minimal"), levels a model lacks, models that reject
    effort, and models with unverified effort support -- is omitted (the
    model's own default applies) rather than mapped or guessed."""
    if effort is None:
        return None
    if info is not None and info.effort is not None and effort in info.effort:
        return effort
    if info is None or info.effort is None:
        reason = "its effort support is unverified"
    elif not info.effort:
        reason = "it does not support the effort parameter"
    else:
        reason = f"it accepts only {', '.join(sorted(info.effort))}"
    _warn_once(
        (model, "effort", effort),
        f"not sending reasoning_effort={effort!r} to {model}: {reason}; "
        f"the model's default effort applies",
    )
    return None


class _NativeBackendRequest(dict):
    """Transport marker, kept out of the provider's JSON/keyword arguments."""


class _AnthropicBackend(agllm):
    """Claude models via the first-party Anthropic API (api.anthropic.com) —
    the anthropic SDK's plain Anthropic client (Messages API shape).

    For Claude Platform on AWS, prefer provider='anthropicAWS' and the
    AnthropicAWS client instead — it handles SigV4/API-key auth, region-
    derived base URLs, and the workspace header natively.
    """

    def _client_kwargs(self, timeout: httpx.Timeout) -> dict:
        kwargs: dict = dict(
            api_key=self.agconfig.llm.api_key or os.environ.get("ANTHROPIC_API_KEY"),
            timeout=_anthropic_sdk_timeout(timeout),
        )
        if self.agconfig.llm.base_url:
            kwargs["base_url"] = self.agconfig.llm.base_url
        workspace_id = self.agconfig.llm.workspace_id or os.environ.get("ANTHROPIC_WORKSPACE_ID")
        if workspace_id:
            kwargs["default_headers"] = {"anthropic-workspace-id": workspace_id}
        return kwargs

    def make_client(self, timeout: httpx.Timeout):
        if _anthropic_sdk is None:
            raise RuntimeError(
                "provider='anthropic' requires the 'anthropic' package: pip install anthropic"
            )
        return _anthropic_sdk.Anthropic(**self._client_kwargs(timeout))

    def list_models(self) -> list:
        if _anthropic_sdk is None:
            return []
        return list(
            self.make_client(
                httpx.Timeout(self.agconfig.llm.model_listing_timeout_seconds)
            ).models.list()
        )

    def retrieve_model(self, model: str):
        # GET /v1/models/{id} resolves aliases ("claude-haiku-4-5") that the
        # listing only carries under their dated ID.
        if _anthropic_sdk is None or not model:
            return None
        client = self.make_client(httpx.Timeout(self.agconfig.llm.model_listing_timeout_seconds))
        try:
            return client.models.retrieve(model)
        except _anthropic_sdk.NotFoundError:
            return None
        finally:
            self._close(client)

    def tokenize_url(self) -> "str | None":
        return None

    def known_context_limit(self, model: str) -> "int | None":
        # Fallback only: list_models() usually finds the real value first.
        return _known_anthropic_context_window(model)

    @staticmethod
    def _close(client) -> None:
        close = getattr(client, "close", None)
        if close:
            close()

    def _format_context_agency_to_backend(self, request: dict) -> dict:
        from .message_store import split_request_envelope

        model = self.agconfig.llm.model or ""
        info = _anthropic_model_info(model)
        messages, envelope = split_request_envelope(request["messages"])
        tools, tool_choice = envelope["tools"], envelope["tool_choice"]
        from .anthropic_native import NATIVE_REQUEST, request_from_agency

        if NATIVE_REQUEST in envelope["extra"]:
            return _NativeBackendRequest(
                request_from_agency(
                    messages,
                    tools,
                    tool_choice,
                    envelope["extra"][NATIVE_REQUEST],
                    self.agconfig.llm,
                )
            )
        system, anthropic_messages = _agency_messages_to_anthropic(messages)
        kwargs: dict = dict(
            model=model,
            messages=anthropic_messages,
            max_tokens=self.agconfig.llm.max_completion_tokens
            or self.agconfig.llm.max_tokens
            or self.agconfig.llm.default_max_tokens,
        )
        if isinstance(system, str):
            system_blocks = [{"type": "text", "text": system}]
        else:
            system_blocks = list(system or [])
        sampling: dict = {}
        if self.agconfig.llm.temperature is not None:
            sampling["temperature"] = self.agconfig.llm.temperature
        if self.agconfig.llm.top_p is not None:
            sampling["top_p"] = self.agconfig.llm.top_p
        # The first-class field wins; extra_body.top_k is the older spelling.
        extra_body = self.agconfig.llm.extra_body or {}
        if self.agconfig.llm.top_k is not None:
            sampling["top_k"] = self.agconfig.llm.top_k
        elif "top_k" in extra_body:
            sampling["top_k"] = extra_body["top_k"]
        kwargs.update(_sampling_for_model(sampling, model, info))
        stop = self.agconfig.llm.stop
        if stop:
            kwargs["stop_sequences"] = [stop] if isinstance(stop, str) else list(stop)
        effort = _effort_for_model(self.agconfig.llm.reasoning_effort, model, info)
        if effort is not None:
            kwargs["output_config"] = {"effort": effort}
        anthropic_tools = _agency_tools_to_anthropic(tools)
        if anthropic_tools:
            kwargs["tools"] = anthropic_tools
        anthropic_tool_choice = _tool_choice_for_model(
            _agency_tool_choice_to_anthropic(
                tool_choice, envelope["tool_choice_fields"].get(ANTHROPIC_TOOL_CHOICE_FIELDS)
            ),
            model,
            info,
        )
        if anthropic_tool_choice is not None:
            kwargs["tool_choice"] = anthropic_tool_choice
        if (
            info is not None
            and info.preserved_thinking
            and any(
                isinstance(m["content"], list)
                and any(b.get("type") == "thinking" for b in m["content"])
                for m in anthropic_messages
                if m["role"] == "assistant"
            )
        ):
            # Not typed by the SDK yet, hence extra_*. Bedrock's client moves
            # the header into the body's anthropic_beta.
            kwargs["extra_headers"] = {"anthropic-beta": _THINKING_BINDING_BETA}
            kwargs["extra_body"] = {"thinking": _DROP_MISMATCHED_THINKING}
        # Agency's own cache markers (llmconfig.cache_policy, default auto):
        # last tool definition, system prompt, conversation tail, within the
        # 4-breakpoint budget. Harness-placed markers already lowered onto
        # the wire above count against the budget and are never duplicated.
        prompt_cache.mark_anthropic_request(
            system_blocks, anthropic_messages, anthropic_tools, self._cache_placement()
        )
        if system_blocks:
            kwargs["system"] = system_blocks
        # Agency's fallback session-affinity key, when the harness emitted
        # none of its own (prompt_cache.py): the Anthropic Messages wire has
        # no cache-key body field, so the key rides metadata.user_id (the
        # same slot Claude Code uses for its session identity).
        affinity = prompt_cache.resolved_affinity_key(envelope, self._session_affinity_key())
        if affinity:
            kwargs.setdefault("extra_body", {}).setdefault("metadata", {})["user_id"] = (
                prompt_cache.clamp_cache_key(affinity)
            )
        # The riding envelope: every harness request field Agency did not
        # consume reaches the provider under its own name, plus the harness's
        # non-credential headers and query params. Dialect request fields
        # (cache key, output cap, stream/toolcall/reasoning spellings) are
        # translated, not replayed -- this backend emits its own form of
        # each; the originals stay recorded in the store.
        extra = prompt_cache.strip_dialect_request_fields(envelope["extra"])
        if extra:
            kwargs.setdefault("extra_body", {}).update(copy.deepcopy(extra))
        headers = envelope["headers"]
        if headers:
            kwargs.setdefault("extra_headers", {}).update(copy.deepcopy(headers))
        query = envelope["query"]
        if query:
            kwargs.setdefault("extra_query", {}).update(copy.deepcopy(query))
        return kwargs

    def _call_backend(self, backend_request: dict):
        client = self.make_client(self._client_timeout())
        if isinstance(backend_request, _NativeBackendRequest):
            # The CLI already owns retries. An SDK retry here multiplies its
            # attempts and hides upstream errors from its own backoff policy.
            client.max_retries = 0
        try:
            return client.messages.create(**backend_request)
        finally:
            self._close(client)

    def _format_context_backend_to_agency(self, raw_result) -> dict:
        usage_dict, stop_reason = _response_usage_and_stop_reason(raw_result)
        blocks: "list[dict]" = []
        for i, b in enumerate(raw_result.content):
            fields = _sdk_object_fields_to_agency(b)
            btype = fields.get("type")
            if btype == "text":
                block = {
                    **portable_content.remainder(fields, "type", "text", "citations"),
                    "type": "text",
                    "index": i,
                    "text": b.text,
                }
                citations = fields.get("citations")
                if citations:
                    block["citations"] = [_serialize_sdk_object(c) for c in citations]
                blocks.append(block)
            elif btype == "tool_use":
                blocks.append(
                    {
                        **portable_content.remainder(fields, "type", "id", "name", "input"),
                        "type": "tool_use",
                        "index": i,
                        "id": b.id,
                        "name": b.name,
                        "arguments": json.dumps(b.input),
                    }
                )
            elif btype == "thinking":
                blocks.append(
                    {
                        **portable_content.remainder(fields, "type", "thinking", "signature"),
                        "type": "thinking",
                        "index": i,
                        "text": fields.get("thinking") or "",
                        "signature": fields.get("signature") or "",
                    }
                )
            else:
                blocks.append(
                    {
                        "type": _anthropic_native_block_type(btype),
                        "index": i,
                        "data": _serialize_sdk_object(b),
                    }
                )
        blocks.append(
            {
                "type": "metadata",
                "index": len(blocks),
                "usage": usage_dict,
                "stop_reason": stop_reason,
                "data": _serialize_sdk_object(raw_result, exclude_unset=True),
            }
        )
        return {
            "message": {"role": "assistant", "blocks": blocks},
            "usage": usage_dict,
            "stop_reason": stop_reason,
        }

    def _call_backend_stream(self, backend_request: dict, on_client=None):
        client = self.make_client(self._client_timeout())
        if isinstance(backend_request, _NativeBackendRequest):
            client.max_retries = 0
        if on_client is not None:
            on_client(client)
        raw_stream = client.messages.create(stream=True, **backend_request)
        return raw_stream, client

    def _format_stream_to_agency(self, raw_stream):
        """Tool-call JSON input is buffered per content block and emitted as
        a single item on content_block_stop, rather than fragment-by-
        fragment. Partial tool-call arguments are never rendered to a live
        viewer anyway, so nothing is lost — and emitting one complete item
        instead of many small ones avoids relying on every fragment
        individually surviving whatever consumes this generator."""
        usage_acc: "dict" = {}
        stop_reason = None
        # index -> {"id", "name", "json_parts", "extra_fields"}
        tool_blocks: "dict[int, dict]" = {}
        # index -> {"native_type", "start", "deltas", "extra_fields"}
        unknown_blocks: "dict[int, dict]" = {}
        metadata_events: "list[dict]" = []  # raw message_start/message_delta events, for the metadata block

        for event in raw_stream:
            event_fields = _sdk_object_fields_to_agency(event)
            etype = event_fields.get("type")
            # Whatever the provider set on the event itself beyond the fields
            # read here rides on the block the event belongs to.
            event_extra = portable_content.remainder(
                event_fields, "type", "index", "content_block", "delta", "message", "usage"
            )
            if etype == "message_start":
                metadata_events.append(
                    {
                        "event": "message_start",
                        "data": _serialize_sdk_object(event, exclude_unset=True),
                    }
                )
                usage = _sdk_fields_to_dict(event_fields.get("message")).get("usage")
                if usage is not None:
                    usage_dump = _sdk_fields_to_dict(usage)
                    _merge_usage(usage_acc, usage_dump)
            elif etype == "content_block_start":
                block = event.content_block
                if block.type == "tool_use":
                    tool_blocks[event.index] = {
                        "id": block.id,
                        "name": block.name,
                        "json_parts": [],
                        "extra_fields": {
                            **event_extra,
                            **portable_content.remainder(
                                _sdk_object_fields_to_agency(block), "type", "id", "name", "input"
                            ),
                        },
                    }
                elif block.type == "text":
                    extra_fields = {
                        **event_extra,
                        **portable_content.remainder(
                            _sdk_object_fields_to_agency(block), "type", "text", "citations"
                        ),
                    }
                    if extra_fields:
                        yield {
                            **extra_fields,
                            "type": "block_delta",
                            "index": event.index,
                            "block_type": "text",
                            "text": block.text,
                        }
                elif block.type == "thinking":
                    extra_fields = {
                        **event_extra,
                        **portable_content.remainder(
                            _sdk_object_fields_to_agency(block), "type", "thinking", "signature"
                        ),
                    }
                    if extra_fields:
                        yield {
                            **extra_fields,
                            "type": "block_delta",
                            "index": event.index,
                            "block_type": "thinking",
                            "text": block.thinking,
                            "signature": block.signature,
                        }
                elif block.type not in ("text", "thinking"):
                    unknown_blocks[event.index] = {
                        "native_type": block.type,
                        "start": _serialize_sdk_object(block),
                        "deltas": [],
                        "extra_fields": dict(event_extra),
                    }
            elif etype == "content_block_delta":
                delta = event.delta
                delta_fields = _sdk_object_fields_to_agency(delta)
                kind = delta_fields.get("type")
                if event.index in unknown_blocks:
                    unknown_blocks[event.index]["deltas"].append(_serialize_sdk_object(delta))
                    unknown_blocks[event.index]["extra_fields"].update(event_extra)
                elif kind == "text_delta":
                    yield {
                        **event_extra,
                        **portable_content.remainder(delta_fields, "type", "text"),
                        "type": "block_delta",
                        "index": event.index,
                        "block_type": "text",
                        "text": delta.text,
                    }
                elif kind == "thinking_delta":
                    yield {
                        **event_extra,
                        **portable_content.remainder(delta_fields, "type", "thinking"),
                        "type": "block_delta",
                        "index": event.index,
                        "block_type": "thinking",
                        "text": delta.thinking,
                    }
                elif kind == "signature_delta":
                    yield {
                        **event_extra,
                        **portable_content.remainder(delta_fields, "type", "signature"),
                        "type": "block_delta",
                        "index": event.index,
                        "block_type": "thinking",
                        "signature": delta.signature,
                    }
                elif kind == "input_json_delta":
                    block = tool_blocks.get(event.index)
                    if block is not None:
                        block["json_parts"].append(delta.partial_json or "")
                        block["extra_fields"].update(event_extra)
                        block["extra_fields"].update(
                            portable_content.remainder(delta_fields, "type", "partial_json")
                        )
                    else:
                        metadata_events.append(_content_block_delta_record(event))
                elif kind == "citations_delta":
                    yield {
                        **event_extra,
                        **portable_content.remainder(delta_fields, "type", "citation"),
                        "type": "block_delta",
                        "index": event.index,
                        "block_type": "text",
                        "citations": [_serialize_sdk_object(delta_fields.get("citation"))],
                    }
                else:
                    # A delta kind this backend does not read stays on record
                    # whole, beside the message events.
                    metadata_events.append(_content_block_delta_record(event))
            elif etype == "content_block_stop":
                block = tool_blocks.pop(event.index, None)
                if block is not None:
                    yield {
                        **block["extra_fields"],
                        **event_extra,
                        "type": "block_delta",
                        "index": event.index,
                        "block_type": "tool_use",
                        "id": block["id"],
                        "name": block["name"],
                        "arguments": "".join(block["json_parts"]),
                    }
                unknown = unknown_blocks.pop(event.index, None)
                if unknown is not None:
                    unknown["extra_fields"].update(event_extra)
                    yield _buffered_unknown_delta(unknown, event.index)
            elif etype == "message_delta":
                usage = event_fields.get("usage")
                if usage is not None:
                    usage_dump = _sdk_fields_to_dict(usage)
                    _merge_usage(usage_acc, usage_dump)
                delta_stop_reason = _sdk_fields_to_dict(event_fields.get("delta")).get(
                    "stop_reason"
                )
                if delta_stop_reason is not None:
                    stop_reason = delta_stop_reason
                metadata_events.append(
                    {
                        "event": "message_delta",
                        "data": _serialize_sdk_object(event, exclude_unset=True),
                    }
                )

        # If the stream ended (e.g. stop_reason="max_tokens") while a tool_use
        # block was still open, content_block_stop never fires for it and the
        # tool call would otherwise vanish with no trace — the assistant turn
        # comes out completely empty and callers loop forever re-requesting it.
        # Flush whatever JSON was collected so far instead; a downstream
        # json.loads() failure on truncated arguments is at least visible.
        for index in sorted(tool_blocks):
            block = tool_blocks[index]
            print(
                f"[agllm] WARNING: tool_use block {block['name']!r} "
                f"(id={block['id']}) truncated mid-stream (likely hit max_tokens) "
                f"— flushing partial arguments instead of dropping the call"
            )
            yield {
                **block["extra_fields"],
                "type": "block_delta",
                "index": index,
                "block_type": "tool_use",
                "id": block["id"],
                "name": block["name"],
                "arguments": "".join(block["json_parts"]),
            }

        for index in sorted(unknown_blocks):
            yield _buffered_unknown_delta(unknown_blocks[index], index)

        input_tokens = usage_acc.get("input_tokens") or 0
        output_tokens = usage_acc.get("output_tokens") or 0
        usage_dict = dict(usage_acc)
        usage_dict["prompt_tokens"] = input_tokens
        usage_dict["completion_tokens"] = output_tokens
        usage_dict["total_tokens"] = input_tokens + output_tokens
        usage_dict["cache_read_tokens"] = usage_acc.get("cache_read_input_tokens") or 0
        usage_dict["cache_write_tokens"] = usage_acc.get("cache_creation_input_tokens") or 0
        # The metadata block is a plain block_delta -- like any other unknown
        # native block, it flows through the host server's generic block
        # accumulator with no dedicated handling required there. All
        # translation of what "usage"/"stop_reason" mean stays in this
        # backend, not the host server.
        yield {
            "type": "block_delta",
            "index": _METADATA_BLOCK_INDEX,
            "block_type": "metadata",
            "data": {
                "usage": usage_dict,
                "stop_reason": stop_reason,
                "raw_events": metadata_events,
            },
        }
        yield {
            "type": "usage",
            "usage": usage_dict,
            "stop_reason": stop_reason,
        }

"""Prompt-cache session affinity and marker placement.

Two independent concerns, both following the harness-first rule: what the
harness itself emits always rides untouched, and agency only adds its own
when the harness emitted none.

Session affinity
----------------
The key that tells a provider "these requests share one conversation, route
them to the same cache". Sources, in priority order:

1. a harness-emitted cache-key body field (native's and Codex's
   ``prompt_cache_key``), riding the request envelope's extra slot;
2. a harness-emitted affinity header (opencode's ``x-session-affinity``);
3. ``llmconfig.session_affinity``, the operator's explicit key;
4. the conversation's minted key (``agcontext.session_affinity_key``),
   injected as headers by the LLM handler server.

The LLM handler server resolves this list and, when the harness itself
emitted nothing, injects the resolved key as affinity headers on the
request envelope. Each backend lowers a harness body-field key to its own
wire's native form (Anthropic: ``metadata.user_id``; OpenAI family:
``prompt_cache_key`` rides the body as sent; Converse: recorded only).

Marker placement
----------------
``cache_control`` markers name the cacheable prefix boundaries. A harness's
own markers ride the agency block's ``cache_control`` field (like
citations) and are lowered to each wire's native marker form:
``cache_control`` on the Anthropic Messages family, ``cachePoint`` content
blocks on Bedrock Converse, nothing on the OpenAI family (implicit prefix
caching). Agency's own placement (``llmconfig.cache_policy``, default
"auto") follows opencode's auto policy -- the last tool definition, the
system prompt, and the conversation tail -- within the provider's
breakpoint budget (Anthropic's cap is 4). Markers the harness already
placed count against that budget and are never duplicated.
"""

from __future__ import annotations

import copy

# The marker value agency's own auto placement emits. Same shape as the
# Anthropic Messages API's ephemeral cache_control.
EPHEMERAL_MARKER = {"type": "ephemeral"}

# Anthropic-family wires cap explicit cache breakpoints per request.
ANTHROPIC_BREAKPOINT_CAP = 4

# OpenAI's prompt_cache_key is capped at 64 characters; DeepSeek and Zai
# inherit the same limit through their OpenAI-compatible APIs.
OPENAI_CACHE_KEY_MAX_LENGTH = 64

# The body fields that carry a cache key on OpenAI-family wires. A harness
# that sets one owns this request's affinity.
CACHE_KEY_BODY_FIELDS = ("prompt_cache_key",)

# A harness's cache-key body field is a dialect field: the backend consumes
# it from the riding envelope (never replayed raw -- strict providers 400 on
# unknown body fields) and re-emits it in its own wire's native form (the
# resolved key from prompt_cache.resolved_affinity_key). The consumed
# original stays recorded in the request_envelope message's request_extra block.
DIALECT_CACHE_KEY_FIELDS = frozenset(CACHE_KEY_BODY_FIELDS)

# Request-body fields whose meaning is per wire dialect. Like the cache-key
# fields, a backend consumes them from the riding envelope instead of
# replaying them raw, and re-emits its own form from llmconfig where the
# wire has one. The harness's originals stay recorded in the request_envelope
# message's request_extra block. Two groups:
#
# Agency-owned parameters -- every backend emits these itself, so a replayed
# harness copy alongside the backend's own is a conflict or duplicate:
# * max_tokens / max_completion_tokens / max_output_tokens -- the three
#   dialect spellings of the output cap ("cannot both be set", Gemini;
#   "not supported with this model", Responses gpt models).
# * reasoning -- the effort/summary config; backends build it from
#   llmconfig.reasoning_effort/reasoning_summary ("Cannot find field",
#   Gemini; "Unknown parameter", the Bedrock gateway).
# * store / include / client_metadata -- Responses-dialect options the
#   Responses backend sets itself (store=False, include encrypted
#   reasoning) and no other wire has.
# * stream_options -- Chat-Completions streaming transport; Agency owns
#   streaming and sets include_usage itself ("Extra inputs are not
#   permitted", strict chat endpoints).
#
# Anthropic-dialect semantics -- valid body fields on the Anthropic Messages
# wire that other wires reject, and that the Anthropic backend re-emits from
# llmconfig where configured (metadata.user_id for the affinity key,
# thinking/output_config from reasoning_effort):
# * metadata, thinking, context_management, output_config, parallel_tool_calls.
DIALECT_REQUEST_FIELDS = (
    frozenset(
        {
            "max_tokens",
            "max_completion_tokens",
            "max_output_tokens",
            "reasoning",
            "store",
            "include",
            "client_metadata",
            "stream_options",
            "metadata",
            "thinking",
            "context_management",
            "output_config",
            "parallel_tool_calls",
        }
    )
    | DIALECT_CACHE_KEY_FIELDS
)

# Query parameters that are dialect-specific. Anthropic Messages versions
# its API through ?beta=... (Claude Code sends it); Gemini's OpenAI-
# compatible endpoint rejects unknown query params outright ("Cannot bind
# query parameter"), and no other wire has the parameter. The Anthropic
# backends replay it where the harness sent it (same dialect); every other
# wire omits it. Like the body dialect fields, the original stays recorded
# in the request_envelope message's request_query block.
DIALECT_QUERY_FIELDS = frozenset({"beta"})


def strip_dialect_cache_keys(extra: dict) -> dict:
    """The envelope's extra fields minus the dialect cache-key fields, which
    each backend translates rather than replays."""
    return {k: v for k, v in extra.items() if k not in DIALECT_CACHE_KEY_FIELDS}


def strip_dialect_request_fields(extra: dict) -> dict:
    """The envelope's extra fields minus every dialect request field: the
    parameters each wire spells differently (or lacks entirely). Backends
    emit their own form from llmconfig; the harness's originals stay
    recorded in the request_extra block, never replayed raw."""
    return {k: v for k, v in extra.items() if k not in DIALECT_REQUEST_FIELDS}


def strip_dialect_query_fields(query: dict) -> dict:
    """The envelope's query params minus the dialect-specific ones (Anthropic
    Messages' ?beta=... versioning). The original stays recorded in the
    request_query block; foreign wires have no such parameter and strict
    endpoints (Gemini) reject unknown query params outright."""
    return {k: v for k, v in query.items() if k not in DIALECT_QUERY_FIELDS}


# Affinity headers: the ones harnesses emit (opencode's, Claude Code's)
# and the ones the LLM handler server injects for a resolved fallback key.
HARNESS_AFFINITY_HEADER_NAMES = (
    "x-session-affinity",
    "x-claude-code-session-id",
    "x-opencode-session",
    "x-opencode-session-id",
)
AGENCY_AFFINITY_HEADER_NAMES = ("x-session-affinity", "x-agency-session-id")

# Claude Code carries its session identity inside metadata.user_id (a JSON
# blob whose session_id field is the conversation key -- litellm's
# prompt_cache_key_from_user_id parses the same shape).
_CLAUDE_METADATA_FIELDS = ("user_id",)


def _claude_code_session_id(user_id) -> "str | None":
    """The per-session key inside Claude Code's ``metadata.user_id`` JSON
    blob, or None for any other user_id shape (a plain string names a
    person, not a conversation -- litellm's prompt_cache_key_from_user_id
    parses the same way for the same reason)."""
    import json

    if not isinstance(user_id, str):
        return None
    try:
        value = json.loads(user_id)
    except ValueError:
        return None
    if not isinstance(value, dict):
        return None
    session_id = value.get("session_id")
    return session_id if isinstance(session_id, str) and session_id else None


def resolve_policy(cache_policy) -> dict:
    """The effective placement policy from llmconfig's ``cache_policy``.

    ``None`` and "auto" resolve to the auto placement; "none" to no agency
    placement; a dict pins each part. Unknown strings resolve to no
    placement with a warning, so a typo cannot silently keep marking."""
    if cache_policy is None or cache_policy == "auto":
        return {"tools": True, "system": True, "messages_tail": 1}
    if cache_policy == "none":
        return {}
    if isinstance(cache_policy, dict):
        # opencode's rule: a dict that pins no part is the auto shape with
        # that lifetime ("{ttl}" means "auto with this ttl").
        pins_part = any(
            cache_policy.get(k) is not None for k in ("tools", "system", "messages_tail")
        )
        if not pins_part:
            return {"tools": True, "system": True, "messages_tail": 1, "ttl": cache_policy["ttl"]}
        return {
            "tools": bool(cache_policy.get("tools", False)),
            "system": bool(cache_policy.get("system", False)),
            "messages_tail": max(0, int(cache_policy.get("messages_tail", 0) or 0)),
            **({"ttl": cache_policy["ttl"]} if "ttl" in cache_policy else {}),
        }
    print(
        f"[prompt_cache] WARNING: unknown cache_policy {cache_policy!r}; "
        "treating it as 'none' -- agency places no cache markers"
    )
    return {}


def marker_for(policy: dict) -> dict:
    """The marker value for agency's own placement under ``policy``."""
    ttl = policy.get("ttl")
    return {"type": "ephemeral", **({"ttl": ttl} if ttl is not None else {})}


def harness_cache_key(envelope: dict) -> "str | None":
    """The harness's own cache key from a request envelope, or None.

    Body fields only (the extra slot's unconsumed body fields and the
    consumed slot); header keys are resolved separately so a backend can
    tell a harness body field (translated per wire) from an affinity
    header (rides as a header). Claude Code's key rides inside
    ``metadata.user_id``'s JSON blob -- parsed, never replaced."""
    for slot in (envelope["extra"], envelope["consumed"]):
        for field in CACHE_KEY_BODY_FIELDS:
            value = slot.get(field)
            if isinstance(value, str) and value:
                return value
        metadata = slot.get("metadata")
        if isinstance(metadata, dict):
            for field in _CLAUDE_METADATA_FIELDS:
                key = _claude_code_session_id(metadata.get(field))
                if key:
                    return key
    return None


def header_affinity_key(envelope: dict) -> "str | None":
    """The affinity key riding the envelope's headers: a harness's own
    (opencode's, Claude Code's) or one the LLM handler server injected for
    the resolved fallback key."""
    for names in (HARNESS_AFFINITY_HEADER_NAMES, AGENCY_AFFINITY_HEADER_NAMES):
        for name in names:
            value = envelope["headers"].get(name)
            if isinstance(value, str) and value:
                return value
    return None


def resolved_affinity_key(envelope: dict, config_key: "str | None") -> "str | None":
    """The key to lower to a wire's native body form: the harness's body
    field, else the (harness- or agency-injected) header key, else the
    operator's llmconfig key."""
    return harness_cache_key(envelope) or header_affinity_key(envelope) or config_key


def clamp_cache_key(key: str) -> str:
    """Unicode-aware clamp to the OpenAI-family cache-key length cap."""
    chars = list(key)
    if len(chars) <= OPENAI_CACHE_KEY_MAX_LENGTH:
        return key
    return "".join(chars[:OPENAI_CACHE_KEY_MAX_LENGTH])


class BreakpointBudget:
    """Spends breakpoint slots up to a provider's per-request cap.

    Markers the harness already placed are charged up front (opencode's
    rule: manual placements count against the budget; auto only fills the
    remaining slots)."""

    def __init__(self, cap: int = ANTHROPIC_BREAKPOINT_CAP) -> None:
        self.cap = cap
        self.remaining = cap
        self.dropped = 0

    def charge(self, marked: int) -> None:
        self.remaining = max(0, self.remaining - marked)

    def take(self) -> bool:
        if self.remaining <= 0:
            self.dropped += 1
            return False
        self.remaining -= 1
        return True

    def warn_dropped(self, provider: str) -> None:
        if self.dropped:
            print(
                f"[prompt_cache] WARNING: {provider}: dropped {self.dropped} cache "
                f"breakpoint(s); the API allows at most {self.cap} per request"
            )


def _wire_cache_control(holder: dict) -> bool:
    marker = holder.get("cache_control")
    return isinstance(marker, dict) and marker.get("type") in ("ephemeral", "persistent")


def count_anthropic_markers(system, messages: "list[dict]", tools: "list[dict] | None") -> int:
    """Markers already on an Anthropic-wire request: system blocks, message
    content blocks, and tool definitions."""
    count = 0
    for block in system or ():
        if _wire_cache_control(block):
            count += 1
    for message in messages or ():
        content = message.get("content")
        if isinstance(content, list):
            for block in content:
                if _wire_cache_control(block):
                    count += 1
    for tool in tools or ():
        if _wire_cache_control(tool):
            count += 1
    return count


def mark_anthropic_request(
    system_blocks: "list[dict]",
    anthropic_messages: "list[dict]",
    anthropic_tools: "list[dict] | None",
    policy: dict,
) -> None:
    """Place agency's own cache markers on an Anthropic-wire request, in
    place, skipping positions the harness already marked and staying within
    the breakpoint budget. Follows opencode's auto shape: the last tool
    definition, the system prompt, the conversation tail."""
    if not policy:
        return
    marker = copy.deepcopy(marker_for(policy))
    budget = BreakpointBudget()
    budget.charge(count_anthropic_markers(system_blocks, anthropic_messages, anthropic_tools))
    if policy.get("tools") and anthropic_tools and not _wire_cache_control(anthropic_tools[-1]):
        if budget.take():
            anthropic_tools[-1]["cache_control"] = copy.deepcopy(marker)
    if policy.get("system") and system_blocks and not _wire_cache_control(system_blocks[-1]):
        if budget.take():
            system_blocks[-1] = {**system_blocks[-1], "cache_control": copy.deepcopy(marker)}
    tail = int(policy.get("messages_tail", 0) or 0)
    if tail > 0 and anthropic_messages:
        start = max(0, len(anthropic_messages) - tail)
        for i in range(len(anthropic_messages) - 1, start - 1, -1):
            message = anthropic_messages[i]
            if isinstance(message.get("content"), str):
                if budget.take():
                    message["content"] = [
                        {"type": "text", "text": message["content"], "cache_control": marker}
                    ]
                break
            content = message.get("content")
            if not isinstance(content, list) or not content:
                continue
            if _wire_cache_control(content[-1]):
                break
            if budget.take():
                content[-1] = {**content[-1], "cache_control": copy.deepcopy(marker)}
            break
    budget.warn_dropped("anthropic")


def anthropic_marker(block: dict) -> "dict | None":
    """The ``cache_control`` field of an agency block, as the Anthropic
    Messages wire wants it (the same shape; ttl included when present)."""
    marker = block.get("cache_control")
    if isinstance(marker, dict) and marker.get("type") in ("ephemeral", "persistent"):
        return marker
    return None


def converse_cache_point(block: dict) -> "dict | None":
    """The marker as a Bedrock Converse ``cachePoint`` value.

    Converse markers are positional: a ``cachePoint`` content block sits
    immediately after the content it covers, so the backend inserts it
    after the marked block."""
    marker = block.get("cache_control")
    if not isinstance(marker, dict) or marker.get("type") not in (
        "ephemeral",
        "persistent",
    ):
        return None
    ttl = marker.get("ttl")
    return {"cachePoint": {"type": "default", **({"ttl": ttl} if ttl is not None else {})}}


__all__ = [
    "AGENCY_AFFINITY_HEADER_NAMES",
    "ANTHROPIC_BREAKPOINT_CAP",
    "BreakpointBudget",
    "CACHE_KEY_BODY_FIELDS",
    "DIALECT_CACHE_KEY_FIELDS",
    "EPHEMERAL_MARKER",
    "HARNESS_AFFINITY_HEADER_NAMES",
    "OPENAI_CACHE_KEY_MAX_LENGTH",
    "anthropic_marker",
    "clamp_cache_key",
    "converse_cache_point",
    "count_anthropic_markers",
    "harness_cache_key",
    "header_affinity_key",
    "mark_anthropic_request",
    "marker_for",
    "resolve_policy",
    "resolved_affinity_key",
    "strip_dialect_cache_keys",
    "strip_dialect_query_fields",
    "strip_dialect_request_fields",
]

"""The preservation policy that governs information crossing Agency.

Agency is the pivot: every LLM backend and harness adapter translates
between its own wire dialect and Agency's block format. This module is the
executable statement of what each information family may lose in each
direction, consumed by the shared contract tests (tests/llm/
test_all_backends_contract.py and tests/harness/adapters/
test_translation_contract.py) so equal coverage is enforced by iteration
rather than by hand-written per-dialect copies.

Dialect keys:
    A -- Anthropic Messages (claude_code harness; anthropic,
         bedrock-anthropic, anthropicAWS backends)
    R -- OpenAI Responses (codex harness; openai_responses backend)
    C -- OpenAI Chat Completions (native/grok/kimi/opencode harnesses;
         openai, vllm, bedrock-openai backends)
    B -- Bedrock Converse (backend only)
    G -- Gemini generateContent (antigravity harness only; no backend speaks
         it, so it is not in DIALECTS and has no policy cell)

Policy values per (family, dialect, direction):
    PRESERVED     round-trips losslessly
    TRANSLATED    carried into the dialect's equivalent shape (lossy in a
                  defined way)
    DROPPED       not sent on that dialect (the wire format has no slot)
    NATIVE        bypasses translation entirely (native request path)
    REJECTED      the request fails with an error that names the content: the
                  wire has no slot for it, and leaving it out would hide from
                  everyone that the model never saw it (LiteLLM takes images
                  in a Chat Completions tool result and is tested on its own)
"""

from __future__ import annotations

from agency.llm.agllm import _UNKNOWN_FIELD_PREFIXES
from agency.llm.anthropic import _ANTHROPIC_TYPE_PREFIX
from agency.llm.openai_responses import _RESPONSES_TYPE_PREFIX

CHATCOMPLETIONS_TYPE_PREFIX = _UNKNOWN_FIELD_PREFIXES[0]

# Every wire dialect, in canonical order.
DIALECTS = ("A", "R", "C", "B")

PRESERVED = "preserved"
TRANSLATED = "translated"
DROPPED = "dropped"
NATIVE = "native"
REJECTED = "rejected"

# The block-type prefix each dialect's unknown-content blocks carry. Blocks
# whose prefix is not the egress dialect's own are foreign and never sent.
DIALECT_PREFIXES = {
    "A": _ANTHROPIC_TYPE_PREFIX,
    "R": _RESPONSES_TYPE_PREFIX,
    "C": CHATCOMPLETIONS_TYPE_PREFIX,
    "B": "bedrock_converse_",
}

# (family, ingress policy per dialect, egress policy per dialect). Ingress is
# dialect wire -> Agency; egress is Agency -> dialect wire. A value of
# NATIVE in egress marks the untranslated native-request path.
POLICY: "dict[tuple[str, str], str]" = {
    # --- text -------------------------------------------------------------
    ("plain text", "egress"): {d: PRESERVED for d in DIALECTS},
    ("plain text", "ingress"): {d: PRESERVED for d in DIALECTS},
    ("text citations", "ingress"): {"A": PRESERVED, "R": DROPPED, "C": DROPPED, "B": DROPPED},
    ("text citations", "egress"): {"A": PRESERVED, "R": DROPPED, "C": DROPPED, "B": DROPPED},
    # --- reasoning --------------------------------------------------------
    ("signed thinking (own dialect)", "ingress"): {
        "A": PRESERVED,
        "R": TRANSLATED,
        "C": TRANSLATED,
        "B": TRANSLATED,
    },
    ("signed thinking (own dialect)", "egress"): {
        "A": PRESERVED,
        "R": TRANSLATED,
        "C": TRANSLATED,
        "B": TRANSLATED,
    },
    ("unsigned thinking", "egress"): {"A": DROPPED, "R": DROPPED, "C": TRANSLATED, "B": TRANSLATED},
    ("foreign reasoning state", "egress"): {d: DROPPED for d in DIALECTS},
    ("redacted thinking", "ingress"): {"A": PRESERVED, "R": DROPPED, "C": DROPPED, "B": DROPPED},
    ("redacted thinking", "egress"): {"A": PRESERVED, "R": DROPPED, "C": DROPPED, "B": DROPPED},
    # --- refusal ----------------------------------------------------------
    # Every dialect carries a foreign refusal through the catch-all now;
    # the provider decides what it accepts.
    ("refusal", "ingress"): {"A": TRANSLATED, "R": PRESERVED, "C": PRESERVED, "B": DROPPED},
    ("refusal", "egress"): {
        "A": PRESERVED,
        "R": PRESERVED,
        "C": PRESERVED,
        "B": PRESERVED,
    },  # --- tools ------------------------------------------------------------
    ("tool call identity", "egress"): {d: PRESERVED for d in DIALECTS},
    ("tool call identity", "ingress"): {d: PRESERVED for d in DIALECTS},
    # A field the no-drop carry puts on a tool_use/tool_result block that
    # none of that dialect's own fields collide with: not a known slot,
    # not a modeled extra (a real field name of the wire's own, like
    # Responses' own "status" on a function_call item). Live-measured
    # against every live backend with a nonsense field name no dialect
    # could coincidentally already model:
    #   A (Anthropic Messages, direct and Bedrock-Anthropic): the real API
    #     400s ("Extra inputs are not permitted") -- the content block
    #     schema is closed, so this must never reach the wire.
    #   R (OpenAI Responses): the real API 400s ("Unknown parameter") the
    #     same way. Bedrock's own Responses-compatible route (gpt-6-luna)
    #     currently accepts it, but that is that gateway's own leniency,
    #     not the documented contract, and it has 400'd other unmodeled
    #     fields in this same family (see "tool result error flag"); R is
    #     DROPPED here to match the spec every R-speaking harness is
    #     written against, not the one gateway that happens not to check.
    #   C (Chat Completions): the real OpenAI API, the real Gemini API and
    #     a third-party Chat Completions gateway (litellm) all accept it.
    #   B (Bedrock Converse): no model in the live product currently
    #     routes to this backend (every OpenAI model on Bedrock now
    #     matches the Responses route, which supersedes Converse for
    #     every id that used to need it -- see bedrock.py's routing
    #     predicates). Not live-verified; DROPPED here only because
    #     Converse's wire shape is as strongly-typed as Anthropic
    #     Messages', so the same rejection is the expected failure mode
    #     if a model ever does route there, not a measurement.
    ("tool call block (field no dialect models)", "egress"): {
        "A": DROPPED,
        "R": DROPPED,
        "C": PRESERVED,
        "B": DROPPED,
    },
    ("tool result text", "egress"): {d: PRESERVED for d in DIALECTS},
    ("tool result text", "ingress"): {d: PRESERVED for d in DIALECTS},
    # A tool result is sent once, each part in the wire's own shape. What a wire
    # cannot carry inside a tool result fails the request. A part of a type no
    # converter knows is sent as it came on A and R, whose APIs check part types.
    ("tool result image or document (base64)", "egress"): {
        "A": TRANSLATED,
        "R": TRANSLATED,
        "C": REJECTED,
        "B": TRANSLATED,
    },
    ("tool result image or document (url)", "egress"): {
        "A": TRANSLATED,
        "R": TRANSLATED,
        "C": REJECTED,
        "B": REJECTED,
    },
    ("tool result part (unknown type)", "egress"): {
        "A": PRESERVED,
        "R": PRESERVED,
        "C": REJECTED,
        "B": REJECTED,
    },
    ("tool result raw content", "ingress"): {
        "A": PRESERVED,
        "R": PRESERVED,
        "C": PRESERVED,
        "B": DROPPED,
    },
    ("tool result error flag", "egress"): {
        "A": PRESERVED,
        # Live-verified: a literal "is_error" key on Responses'
        # function_call_output is a real 400 ("Unknown parameter"). R has no
        # slot for it, and the real wire does not tolerate an unmodeled one
        # the way C's does (see "tool call block (field no dialect
        # models)"); code must stop sending it, matching this cell.
        "R": DROPPED,
        # Live-verified against the real OpenAI, Gemini and a third-party
        # Chat Completions gateway: an unmodeled field on the tool-role
        # message (Chat Completions has no is_error slot either) is
        # accepted, not rejected -- consistent with C's general leniency
        # about fields none of its own dialect models (see that same row).
        "C": TRANSLATED,
        "B": TRANSLATED,
    },
    ("tool result error flag", "ingress"): {
        "A": PRESERVED,
        "R": DROPPED,
        "C": DROPPED,
        "B": DROPPED,
    },
    # --- unknown content --------------------------------------------------
    ("own-dialect unknown block", "egress"): {
        "A": PRESERVED,
        "R": PRESERVED,
        "C": PRESERVED,
        "B": PRESERVED,
    },
    ("own-dialect unknown block", "ingress"): {
        "A": PRESERVED,
        "R": PRESERVED,
        "C": PRESERVED,
        "B": PRESERVED,
    },
    # Foreign blocks ride every wire through the catch-all: the provider,
    # not agency, decides what it accepts. Zero dropped information.
    ("foreign-dialect block", "egress"): {d: PRESERVED for d in DIALECTS},
    # --- portable modality content ------------------------------------------
    # First-class in the agency format: every dialect translates the payload
    # into its own wire shape (lossy in the encoding, total in the content).
    ("image (base64)", "egress"): {d: TRANSLATED for d in DIALECTS},
    ("image (base64)", "ingress"): {d: TRANSLATED for d in DIALECTS},
    ("image (url)", "egress"): {d: TRANSLATED for d in DIALECTS},
    ("image (url)", "ingress"): {d: TRANSLATED for d in DIALECTS},
    ("document (base64)", "egress"): {d: TRANSLATED for d in DIALECTS},
    ("document (base64)", "ingress"): {d: TRANSLATED for d in DIALECTS},
    ("document (url)", "egress"): {d: TRANSLATED for d in DIALECTS},
    ("document (url)", "ingress"): {d: TRANSLATED for d in DIALECTS},
    # A modality no dialect knows (audio, video, future) rides the same
    # catch-all as any unknown block: native form, provider decides.
    ("unknown modality block", "egress"): {d: PRESERVED for d in DIALECTS},
    ("unknown modality block", "ingress"): {d: PRESERVED for d in DIALECTS},
    # --- non-message request content -----------------------------------------
    # Tool definitions ride whole: every field of every tool dict, including
    # fields no dialect models and native tools without schemas.
    ("tool definition fields (unknown)", "harness_ingress"): {d: PRESERVED for d in DIALECTS},
    ("tool definition fields (unknown)", "backend_egress"): {d: PRESERVED for d in DIALECTS},
    ("tool choice", "harness_ingress"): {d: PRESERVED for d in DIALECTS},
    ("tool choice", "backend_egress"): {d: TRANSLATED for d in DIALECTS},
    # Generation and routing parameters a harness sets ride unless the
    # backend's own config replaces them (consumed-and-replaced originals
    # recorded through the envelope).
    ("generation parameters", "harness_ingress"): {d: PRESERVED for d in DIALECTS},
    ("generation parameters", "backend_egress"): {d: PRESERVED for d in DIALECTS},
    # --- system -----------------------------------------------------------
    ("system (string)", "egress"): {d: TRANSLATED for d in DIALECTS},
    ("system (string)", "ingress"): {d: TRANSLATED for d in DIALECTS},
    ("mid-conversation system", "ingress"): {
        "A": TRANSLATED,
        "R": PRESERVED,
        "C": PRESERVED,
        "B": TRANSLATED,
    },
    ("mid-conversation system", "egress"): {
        "A": TRANSLATED,
        "R": PRESERVED,
        "C": TRANSLATED,
        "B": TRANSLATED,
    },
    # --- usage and metadata -------------------------------------------------
    ("usage prompt/completion", "ingress"): {d: PRESERVED for d in DIALECTS},
    ("usage absent fields", "ingress"): {d: PRESERVED for d in DIALECTS},
    ("stop reason", "egress"): {"A": PRESERVED, "R": TRANSLATED, "C": TRANSLATED, "B": TRANSLATED},
    ("response ids", "ingress"): {d: PRESERVED for d in DIALECTS},
    # --- errors -------------------------------------------------------------
    ("provider error status/body", "egress"): {d: PRESERVED for d in DIALECTS},
    # --- native passthrough ---------------------------------------------------
    ("native request/response", "egress"): {"A": NATIVE, "R": NATIVE, "C": NATIVE, "B": DROPPED},
    # --- request envelope (the whole harness body, not just messages) --------
    # Total carry by denial: every body field either rides to the provider
    # (request_extra) or is consumed-and-replaced by Agency with its original
    # recorded (request_consumed -> data collector). Headers ride minus
    # credentials; query params ride whole.
    ("request body fields (unknown)", "harness_ingress"): {d: PRESERVED for d in DIALECTS},
    ("request body fields (unknown)", "backend_egress"): {d: PRESERVED for d in DIALECTS},
    ("request body fields (consumed originals)", "harness_ingress"): {
        d: PRESERVED for d in DIALECTS
    },
    ("request body fields (consumed originals)", "backend_egress"): {d: DROPPED for d in DIALECTS},
    ("request headers (non-credential)", "harness_ingress"): {d: PRESERVED for d in DIALECTS},
    ("request headers (non-credential)", "backend_egress"): {
        "A": PRESERVED,
        "R": PRESERVED,
        "C": PRESERVED,
        "B": DROPPED,
    },
    ("request query params", "harness_ingress"): {d: PRESERVED for d in DIALECTS},
    ("request query params", "backend_egress"): {
        "A": PRESERVED,
        "R": PRESERVED,
        "C": PRESERVED,
        "B": DROPPED,
    },
    # --- response envelope (the whole provider result, not just the message) --
    ("response envelope fields (unknown)", "backend_ingress"): {d: PRESERVED for d in DIALECTS},
    ("response envelope fields (unknown)", "harness_egress"): {d: PRESERVED for d in DIALECTS},
    # --- prompt-cache markers and session affinity ------------------------------
    # A harness-placed cache_control marker rides the agency block and lowers
    # to each wire's native form: cache_control on the Anthropic Messages
    # family, a positional cachePoint on Converse. The OpenAI family has no
    # inline-marker slot (implicit prefix caching); the marker stays recorded
    # in the message store, like citations on wires without a slot.
    ("cache marker (text block)", "egress"): {
        "A": PRESERVED,
        "R": DROPPED,
        "C": DROPPED,
        "B": TRANSLATED,
    },
    ("cache marker (tool definition)", "egress"): {
        "A": PRESERVED,
        "R": DROPPED,
        "C": DROPPED,
        "B": TRANSLATED,
    },
    ("cache marker (tool result)", "egress"): {
        "A": PRESERVED,
        "R": DROPPED,
        "C": DROPPED,
        "B": TRANSLATED,
    },
    # The session-affinity key a harness emits rides the envelope: body
    # fields are translated to each wire's native form (prompt_cache_key on
    # the OpenAI family, metadata.user_id on the Anthropic Messages wire);
    # Converse's client takes no extra fields, so the key stays recorded
    # only there. Headers ride minus credentials on every wire that has a
    # header slot.
    ("session affinity key (body field)", "egress"): {
        "A": TRANSLATED,
        "R": PRESERVED,
        "C": PRESERVED,
        "B": DROPPED,
    },
    ("session affinity key (header)", "egress"): {
        "A": PRESERVED,
        "R": PRESERVED,
        "C": PRESERVED,
        "B": DROPPED,
    },
}


def policy(family: str, direction: str, dialect: str) -> str:
    """The policy cell for one (family, direction, dialect)."""
    try:
        return POLICY[(family, direction)][dialect]
    except KeyError:
        raise ValueError(f"no policy for family={family!r} direction={direction!r}") from None


def dialect_of(backend_class) -> str:
    """The wire dialect a backend class speaks, from its module."""
    from agency.llm.anthropic import _AnthropicBackend
    from agency.llm.bedrock import (
        _AnthropicAWSBackend,
        _AnthropicBedrockBackend,
        _BedrockConverseBackend,
        _BedrockResponsesBackend,
        _OpenAICompatibleBedrockBackend,
    )
    from agency.llm.gemini import _GeminiBackend
    from agency.llm.openai import _OpenAICompatibleBackend
    from agency.llm.openai_responses import _OpenAIResponsesBackend
    from agency.llm.zai import _ZaiBackend

    if backend_class in (_AnthropicBackend, _AnthropicBedrockBackend, _AnthropicAWSBackend):
        return "A"
    if backend_class is _OpenAIResponsesBackend or backend_class is _BedrockResponsesBackend:
        return "R"
    if backend_class is _BedrockConverseBackend:
        return "B"
    if backend_class in (
        _OpenAICompatibleBackend,
        _OpenAICompatibleBedrockBackend,
        _GeminiBackend,
        _ZaiBackend,
    ):
        return "C"
    raise ValueError(f"unknown backend class {backend_class!r}")

"""The executable backend -> wire routing table.

One row per (provider, model) shape: which backend class `agllm.for_config`
must build, which wire dialect it speaks, and why that wire. A routing
change (extending the Converse regex, adding a provider) that silently moves
a model to a different wire fails here before it reaches a run -- the wire
determines what information can carry (see preservation_policy.py's per-
dialect families) and which cache-marker form is placed.

Also pins the new provider backends (gemini, zai): their capability gates
(body-field cache key) and known-limit tables are what the live matrix
verified against real providers.
"""

from __future__ import annotations

import pytest

from agency.configs.agconfig import agconfig, llmconfig
from agency.llm.agllm import agllm
from tests.preservation_policy import DIALECTS, dialect_of

# (provider, model, backend class name, wire dialect, why)
ROUTING = [
    (
        "anthropic",
        "claude-haiku-5-5",
        "_AnthropicBackend",
        "A",
        "first-party Anthropic Messages: only wire with Claude thinking "
        "signatures, citations, cache_control markers",
    ),
    (
        "anthropicAWS",
        "claude-haiku-5-5",
        "_AnthropicAWSBackend",
        "A",
        "same Messages wire, Bedrock bearer/SigV4 auth and region URLs",
    ),
    (
        "bedrock",
        "anthropic.claude-haiku-5-5",
        "_AnthropicBedrockBackend",
        "A",
        "Claude on Bedrock: native invoke_model via the anthropic SDK",
    ),
    (
        "bedrock",
        "us.anthropic.claude-haiku-5-5",
        "_AnthropicBedrockBackend",
        "A",
        "regional/inference-profile prefixed Claude IDs take the same path",
    ),
    (
        "bedrock",
        "us.openai.gpt-5.6-terra",
        "_BedrockResponsesBackend",
        "R",
        "gpt-5 and later ride the gateway's Responses API: chat-completions "
        "400s for them; Responses serves tools at any effort and preserves "
        "thinking (encrypted_content) -- live-verified for terra/luna/sol "
        "including the full tool-call + replay round trip",
    ),
    (
        "bedrock",
        "us.openai.gpt-6-luna",
        "_BedrockResponsesBackend",
        "R",
        "same Responses route for gpt-6+; live-verified for luna",
    ),
    (
        "bedrock",
        "us.amazon.nova-1",
        "_OpenAICompatibleBedrockBackend",
        "C",
        "every other model rides the OpenAI gateway's chat-completions",
    ),
    (
        "openai",
        "gpt-6-luna",
        "_OpenAICompatibleBackend",
        "C",
        "the universal dialect; reasoning state does not survive turns "
        "(use openai_responses when it must)",
    ),
    (
        "openai_responses",
        "gpt-6-luna",
        "_OpenAIResponsesBackend",
        "R",
        "only wire that preserves OpenAI reasoning items (encrypted_content)",
    ),
    (
        "vllm",
        "zai-org/GLM-5.3",
        "_OpenAICompatibleBackend",
        "C",
        "vLLM's OpenAI-compatible surface",
    ),
    (
        "litellm",
        "GLM-5.3",
        "_OpenAICompatibleBackend",
        "C",
        "litellm proxy's OpenAI-compatible surface",
    ),
    (
        "openrouter",
        "z-ai/glm-5.3-flash",
        "_OpenAICompatibleBackend",
        "C",
        "OpenRouter's OpenAI-compatible surface (context_length in listing)",
    ),
    (
        "zai",
        "glm-5.3-flash",
        "_ZaiBackend",
        "C",
        "Z.ai's OpenAI-compatible coding endpoint; listing has no window "
        "metadata, so known limits are tabulated",
    ),
    (
        "gemini",
        "gemini-3.1-flash-lite",
        "_GeminiBackend",
        "C",
        "Google's OpenAI-compatible endpoint; rejects unknown body fields "
        "(no prompt_cache_key -- affinity rides headers), known limits "
        "tabulated",
    ),
]


@pytest.mark.parametrize(
    "provider,model,backend_class,dialect,why",
    ROUTING,
    ids=[f"{p}:{m}" for p, m, *_ in ROUTING],
)
def test_provider_routes_to_its_wire(provider, model, backend_class, dialect, why):
    backend = agllm.for_config(
        agconfig(
            llmconfig(
                provider=provider,
                model=model,
                api_key="test-key",
                base_url="http://test/v1"
                if provider not in ("anthropic", "bedrock", "anthropicAWS", "anthropic_aws")
                else None,
                region="us-east-1" if provider == "bedrock" else None,
            )
        )
    )
    assert type(backend).__name__ == backend_class, (
        f"provider={provider!r} model={model!r} routed to "
        f"{type(backend).__name__}, expected {backend_class} ({why})"
    )
    assert dialect_of(type(backend)) == dialect
    assert dialect in DIALECTS


def test_every_wire_dialect_is_reachable():
    """The routing table covers the wire dialects with a default route. A
    dialect nobody routes to is a dead code path; a dialect missing from
    the table is an unpinned route. Converse ("B") is deliberately absent:
    its backend class remains (a valid Bedrock wire, kept for explicit
    future routing), but no model routes there by default since gpt-5+
    moved to the gateway's Responses API, which live tests verified serves
    them completely."""
    covered = {dialect for *_rest, dialect, _why in ROUTING}
    assert covered == {"A", "R", "C"}


def test_converse_backend_is_buildable_but_unrouted():
    """The Converse backend class still constructs and speaks its dialect,
    so an explicit future route (or a test) can use it directly."""
    from agency.configs.agconfig import agconfig, llmconfig
    from agency.llm.agllm import agllm
    from agency.llm.bedrock import _BedrockConverseBackend

    backend = _BedrockConverseBackend(
        agconfig(llmconfig(provider="bedrock", api_key="k", model="us.openai.gpt-5.6-terra"))
    )
    assert dialect_of(type(backend)) == "B"
    # ...but no provider+model shape routes to it by default anymore.
    routed = agllm.for_config(
        agconfig(llmconfig(provider="bedrock", api_key="k", model="us.openai.gpt-5.6-terra"))
    )
    assert type(routed) is not _BedrockConverseBackend


def test_gemini_rejects_body_cache_key_and_zai_does_not():
    """The capability gates the live matrix verified: Gemini 400s on
    prompt_cache_key (its backend must not emit the body field), Z.ai
    accepts it."""
    from agency.llm.gemini import _GeminiBackend
    from agency.llm.zai import _ZaiBackend

    assert _GeminiBackend.accepts_prompt_cache_key is False
    assert getattr(_ZaiBackend, "accepts_prompt_cache_key", True) is True

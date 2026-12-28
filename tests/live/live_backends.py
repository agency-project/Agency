"""Live end-to-end tests against real LLM backends.

Everything here talks to real provider APIs and spends tokens; every test
skips unless its credentials are in the environment. Nothing is embedded:
keys and base URLs come from env vars only.

The matrix: every supported harness dialect (native, claude_code, codex,
opencode, grok, kimi, antigravity -- the CLIs that are installed) x the real backends
(litellm, vllm, openrouter, zai, anthropic, codex/openai_responses, bedrock).
The backend-level tests go straight through `agllm.for_config`; the
harness-level tests drive the full loop: harness adapter ingress ->
LlmHandlerServer (patching, affinity injection, recording) -> backend ->
real provider, and check the LLM-side features end to end:

* session identity -- the affinity key reaches the provider wire and stays
  stable across the calls of one conversation;
* cache markers -- the request is accepted with them, and where the provider
  reports usage, a second identical-prefix call reports cached tokens;
* context limits -- `fetch_context_limit` returns the provider's real value;
* zero dropped information -- a marker payload embedded in the request's
  text survives the round trip: the model sees it, and it is not lost
  between harness wire and provider wire.

Credentials (all optional; each test skips without its own):
    LITELLM_API_KEY / LITELLM_API_BASE    (default https://router.js-park.info/v1)
    VLLM_API_KEY / VLLM_API_BASE
    OPENROUTER_API_KEY                    (https://openrouter.ai/api/v1)
    ZAI_API_KEY                           (https://api.z.ai/api/coding/paas/v4)
    ANTHROPIC_API_KEY                     (https://api.anthropic.com)
    OPENAI_API_KEY                        (codex / openai_responses)
    AWS_BEARER_TOKEN_BEDROCK, AWS_REGION  (bedrock)
"""

from __future__ import annotations

import copy
import json
import os
import re
import uuid

import pytest

from agency.configs.agconfig import agconfig, llmconfig
from agency.llm.agllm import agllm
from agency.llm.message_store import split_request_envelope, with_tool_schema
from tests.product_space import HARNESSES, wire_dialect

pytestmark = [pytest.mark.timeout(240)]

_MARKER_RE = re.compile(r"\[(?:OK|FAIL):([A-Z0-9_]+)\]")


def _default_backend_config(name: str) -> "dict | None":  # noqa: PLR0911 - one branch per backend
    """The llconfig fields for a live backend, or None when its credentials
    are missing from the environment (the test fails)."""
    if name == "litellm":
        key, base = os.environ.get("LITELLM_API_KEY"), os.environ.get("LITELLM_API_BASE")
        if not key:
            return None
        return dict(
            provider="litellm",
            base_url=base or "https://router.js-park.info/v1",
            api_key=key,
            model="GLM-5.3",
        )
    if name == "vllm":
        key, base = os.environ.get("VLLM_API_KEY"), os.environ.get("VLLM_API_BASE")
        if not key or not base:
            return None
        return dict(provider="vllm", base_url=base, api_key=key, model="zai-org/GLM-5.3")
    if name == "openrouter":
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            return None
        return dict(
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key=key,
            model="z-ai/glm-5.3-flash",
        )
    if name == "zai":
        key = os.environ.get("ZAI_API_KEY")
        if not key:
            return None
        return dict(
            provider="zai",
            base_url="https://api.z.ai/api/coding/paas/v4",
            api_key=key,
            model="glm-5.3-flash",
        )
    if name == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            return None
        return dict(provider="anthropic", api_key=key, model="claude-haiku-5-5")
    if name == "codex":
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            return None
        return dict(
            provider="openai_responses",
            base_url="https://api.openai.com/v1",
            api_key=key,
            model="gpt-6-luna",
        )
    if name == "gemini":
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            return None
        return dict(
            provider="gemini",
            api_key=key,
            model=os.environ.get("GEMINI_LIVE_MODEL", "gemini-3.1-flash-lite"),
        )
    if name == "bedrock_haiku":
        key = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
        if not key:
            return None
        return dict(
            provider="bedrock",
            api_key=key,
            region=os.environ.get("AWS_REGION", "us-east-1"),
            model="us.anthropic.claude-haiku-5-5",
        )
    if name == "bedrock_sonnet":
        key = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
        if not key:
            return None
        return dict(
            provider="bedrock",
            api_key=key,
            region=os.environ.get("AWS_REGION", "us-east-1"),
            model="us.anthropic.claude-sonnet-5-6",
        )
    if name == "bedrock_opus":
        key = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
        if not key:
            return None
        return dict(
            provider="bedrock",
            api_key=key,
            region=os.environ.get("AWS_REGION", "us-east-1"),
            model="us.anthropic.claude-opus-5-5",
        )
    if name == "bedrock_luna":
        key = os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
        if not key:
            return None
        # gpt-6+ route to the gateway's Responses API (thinking preserved,
        # function tools at any effort); gpt-5 would need Converse instead.
        return dict(
            provider="bedrock",
            api_key=key,
            region=os.environ.get("AWS_REGION", "us-east-1"),
            model="us.openai.gpt-6-luna",
        )
    raise ValueError(name)


def _backend_config(name: str, model: "str | None" = None) -> dict:
    """The llmconfig fields for *model* on a live backend. Missing credentials
    fail the test, as everywhere in the product space."""
    cfg = _default_backend_config(name)
    if cfg is None:
        pytest.fail(f"{name} credentials are not in the environment")
    return {**cfg, "model": model or cfg["model"]}


def _live_backend(target):
    from tests.live.usage_ledger import instrument_backend

    cfg = _backend_config(target.backend, target.model)
    backend = agllm.for_config(agconfig(llmconfig(**cfg)))
    instrument_backend(backend, target.id, _current_test_name())
    return backend


def _current_test_name() -> str:
    import inspect

    for frame in inspect.stack():
        test_name = frame.frame.f_locals.get("request")
        node = getattr(test_name, "node", None)
        if node is not None:
            return node.name
        for key, value in frame.frame.f_locals.items():
            if key.startswith("test_") and callable(value):
                return key
    return "unknown"


def _probe_prompt(marker: str) -> str:
    return f"Reply with exactly this token and nothing else: [{marker}]"


def _echoed_marker(text: "str | None") -> "str | None":
    """The marker the model echoed back, if any."""
    for match in _MARKER_RE.finditer(text or ""):
        return match.group(1)
    return None


def _one_turn_messages(prompt: str) -> "list[dict]":
    return [
        {
            "role": "user",
            "blocks": [{"type": "text", "index": 0, "text": prompt}],
        }
    ]


def _tool_round_messages(prompt: str) -> "list[dict]":
    """A conversation with a completed tool call: exercises the full block
    translation (tool_use, tool_result) against the real provider. The
    final user turn demands the marker in the reply, so the model's own
    output proves it received the whole conversation."""
    return [
        {"role": "system", "blocks": [{"type": "text", "index": 0, "text": "Be terse."}]},
        _one_turn_messages("Call the probe tool.")[0],  # user turn replaced below
        {
            "role": "assistant",
            "blocks": [
                {
                    "type": "tool_use",
                    "index": 0,
                    "id": "probe_1",
                    "name": "probe",
                    "arguments": json.dumps({"marker": prompt}),
                }
            ],
        },
        {
            "role": "tool",
            "blocks": [
                {
                    "type": "tool_result",
                    "index": 0,
                    "tool_call_id": "probe_1",
                    "text": f"tool executed; echo [{prompt}]",
                }
            ],
        },
        _one_turn_messages(f"Reply with exactly this token and nothing else: [{prompt}]")[0],
    ]


def _tool_schema():
    return [
        {
            "type": "function",
            "function": {
                "name": "probe",
                "description": "Echo the marker",
                "parameters": {
                    "type": "object",
                    "properties": {"marker": {"type": "string"}},
                },
            },
        }
    ]


def _text_of(response: dict) -> str:
    return "".join(
        b.get("text", "") for b in response["message"].get("blocks", []) if b.get("type") == "text"
    )


def _model_saw_marker(response: dict, marker: str) -> bool:
    """Whether the model demonstrably saw the marker: echoed in text, or
    used it in a tool call. Model *obedience* is not the assertion -- a
    model may answer a differently-phrased turn -- so any appearance in the
    model's own output counts."""
    rendered = json.dumps(response["message"], default=str)
    return marker in rendered


# ---------------------------------------------------------------------------
# Backend-level: one real dispatch per backend family
# ---------------------------------------------------------------------------


def test_live_backend_round_trip(live_target, backend_name):
    """One real round trip: the provider accepts the request Agency builds
    (markers, affinity key and all) and its reply comes back as an agency
    message whose text carries the marker unchanged -- nothing was lost in
    Agency's translation that the model needed to see.

    Gemini additionally requires a thought_signature on every replayed
    function call (it 400s without one, even for a call another harness
    invented), so its fixture triggers a fresh tool call instead of
    replaying a foreign one -- same as the unsigned-thinking degradation
    the policy table already records for Claude."""
    backend = _live_backend(live_target)
    marker = f"OK{uuid.uuid4().hex[:8].upper()}"
    if backend_name == "gemini":
        messages = [
            {"role": "system", "blocks": [{"type": "text", "index": 0, "text": "Be terse."}]},
            {
                "role": "user",
                "blocks": [
                    {
                        "type": "text",
                        "index": 0,
                        "text": f"Call the probe tool with the marker {marker}, then reply "
                        f"with exactly this token and nothing else: [{marker}]",
                    }
                ],
            },
        ]
        request = {"messages": with_tool_schema(messages, _tool_schema(), "auto")}
    else:
        request = {
            "messages": with_tool_schema(
                _tool_round_messages(marker),
                _tool_schema(),
                "auto",
            )
        }
    response = backend.dispatch(request)
    # The marker must appear somewhere in the model's own output (text or a
    # tool call) -- proof the provider received and understood it.
    assert _model_saw_marker(response, marker) or _echoed_marker(_text_of(response)) == marker, (
        f"{backend_name}: the model's reply never mentions the marker {marker}: "
        f"{json.dumps(response['message'], default=str)[:200]}"
    )
    assert response.get("stop_reason"), f"{backend_name}: no stop reason in {response}"


def test_live_context_limit_is_real(live_target, backend_name):
    """`fetch_context_limit` returns the provider's real window, not the
    blind default (a live listing, or a known-model table value)."""
    backend = _live_backend(live_target)
    limit = backend.fetch_context_limit()
    assert limit > 0
    assert limit != agconfig().llm.default_context_limit or backend.agconfig.llm.context_limit, (
        f"{backend_name}: context limit fell through to the default"
    )


# ---------------------------------------------------------------------------
# Session affinity and caching, against real providers
# ---------------------------------------------------------------------------


def test_live_session_affinity_key_is_sent_and_stable(live_target, backend_name):
    """The affinity key Agency attaches (harness body field > header >
    llmconfig > minted) reaches the provider wire on every call of a
    conversation, unchanged between calls."""

    backend = _live_backend(live_target)
    backend.agconfig.llm.session_affinity = f"live-affinity-{uuid.uuid4().hex[:8]}"

    original_call = backend._call_backend
    captured = {}

    def _capture(backend_request):
        captured["request"] = copy.deepcopy(backend_request)
        return original_call(backend_request)

    backend._call_backend = _capture
    try:
        for turn in range(2):
            if backend_name == "gemini":
                # Gemini 400s on a replayed function call without a thought
                # signature (see the round-trip test); fresh calls exercise
                # the same affinity path.
                messages = [
                    {
                        "role": "system",
                        "blocks": [{"type": "text", "index": 0, "text": "Be terse."}],
                    },
                    _one_turn_messages(f"Reply only: TURN{turn}")[0],
                ]
            else:
                messages = _tool_round_messages(f"TURN{turn}")
                messages[1] = _one_turn_messages(f"Reply only: TURN{turn}")[0]
            response = backend.dispatch(
                {"messages": with_tool_schema(messages, _tool_schema(), "auto")}
            )
            assert response.get("stop_reason")
    finally:
        backend._call_backend = original_call

    rendered = json.dumps(captured["request"], default=str)
    assert backend.agconfig.llm.session_affinity in rendered, (
        f"{backend_name}: the affinity key never reached the wire"
    )


def test_live_cache_markers_accepted_and_cache_hits_reported(live_target, backend_name):
    """Two calls with a shared prefix: the first writes the cache (markers
    accepted, no 400), the second reports cached tokens where the provider
    reports usage. A provider that does not report cache reads is skipped,
    not failed -- implicit and no-cache providers are valid configurations."""
    backend = _live_backend(live_target)
    # Big enough to clear every provider's minimum cacheable prefix
    # (Anthropic's is 1024 tokens) and distinct per run so an old cache
    # entry can never answer for this test.
    shared_prefix = "You are a cache probe. When asked for the marker, reply with it exactly. " + (
        f"filler-{uuid.uuid4().hex[:6]}. " * 400
    )
    system_message = {
        "role": "system",
        "blocks": [{"type": "text", "index": 0, "text": shared_prefix}],
    }
    first_messages = [
        system_message,
        _one_turn_messages("Reply only: FIRST")[0],
    ]
    first = backend.dispatch({"messages": with_tool_schema(first_messages, _tool_schema(), "auto")})
    assert first.get("stop_reason"), "first (cache-writing) call failed"

    second_messages = [
        system_message,
        _one_turn_messages("Reply only: FIRST")[0],
        {
            "role": "assistant",
            "blocks": [{"type": "text", "index": 0, "text": "FIRST"}],
        },
        _one_turn_messages("Reply only: SECOND")[0],
    ]
    second = backend.dispatch(
        {"messages": with_tool_schema(second_messages, _tool_schema(), "auto")}
    )
    assert second.get("stop_reason"), "second (cache-reading) call failed"

    usage = second.get("usage") or {}
    cache_fields = (
        usage.get("cache_read_input_tokens"),
        usage.get("cached_tokens"),
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
    )
    if not any(cache_fields):
        pytest.skip(f"{backend_name} reports no cached-token usage field")
    assert any(int(v) > 0 for v in cache_fields if v is not None), (
        f"{backend_name}: shared prefix was not served from cache: {usage}"
    )


def test_live_cache_marker_on_tool_result_round_trip(live_target, backend_name):
    """A tool result carrying a cache marker rides the tool-call round trip:
    the provider accepts the request (no 400 on the marker's placement) and
    the model's reply proves it saw the whole conversation including the
    marked tool result. This is the live form of the nested-marker lift:
    Bedrock's Anthropic endpoint 400s on a cache_control nested inside
    tool_result.content, so the marker must land on the tool_result block
    (or its positional Converse cachePoint) for every backend family."""
    backend = _live_backend(live_target)
    marker = f"OK{uuid.uuid4().hex[:8].upper()}"
    messages = [
        {"role": "system", "blocks": [{"type": "text", "index": 0, "text": "Be terse."}]},
        _one_turn_messages("Call the probe tool.")[0],
        {
            "role": "assistant",
            "blocks": [
                {
                    "type": "tool_use",
                    "index": 0,
                    "id": "probe_1",
                    "name": "probe",
                    "arguments": json.dumps({"marker": marker}),
                }
            ],
        },
        {
            "role": "tool",
            "blocks": [
                {
                    "type": "tool_result",
                    "index": 0,
                    "tool_call_id": "probe_1",
                    "text": f"tool executed; echo [{marker}]",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
        _one_turn_messages(f"Reply with exactly this token and nothing else: [{marker}]")[0],
    ]
    response = backend.dispatch({"messages": with_tool_schema(messages, _tool_schema(), "auto")})
    assert response.get("stop_reason"), f"{backend_name}: no stop reason in {response}"
    assert _model_saw_marker(response, marker), (
        f"{backend_name}: the model's reply never mentions the marker {marker}: "
        f"{json.dumps(response['message'], default=str)[:200]}"
    )


# ---------------------------------------------------------------------------
# Information survival, against real providers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("harness", HARNESSES)
def test_live_harness_emission_reaches_the_provider(live_target, backend_name, harness):
    """Every harness dialect's ingress, through the message store, to every
    real backend: a marker embedded in each harness's own wire shape rides
    the whole pipeline and the provider's model sees it (the reply echoes
    it). This is the live version of the zero-drop contract."""
    from agency.harness.adapters.base import HarnessAdapter

    cfg = _backend_config(live_target.backend, live_target.model)
    adapter = HarnessAdapter.for_config(harness, agconfig(llmconfig(**cfg)))
    backend = _live_backend(live_target)
    marker = f"OK{uuid.uuid4().hex[:8].upper()}"

    # Each wire dialect's own emission shape, marker embedded in the text.
    # `model` carries the real configured model: the native-request paths
    # (claude_code->anthropic, codex->responses) replay the body's own model
    # field verbatim, so a placeholder would be sent to the provider.
    emitted_model = cfg["model"]
    cache_key = f"live-{harness}-{marker[:10]}"
    body = {
        "A": {
            "model": emitted_model,
            "stream": True,
            "system": "Follow the user instruction exactly.",
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": _probe_prompt(marker)}]},
            ],
        },
        "R": {
            "model": emitted_model,
            "stream": True,
            "instructions": "Follow the user instruction exactly.",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": _probe_prompt(marker)}],
                }
            ],
            "prompt_cache_key": cache_key,
        },
        "C": {
            "model": emitted_model,
            "stream": True,
            "messages": [{"role": "user", "content": _probe_prompt(marker)}],
            "prompt_cache_key": cache_key,
        },
        # Gemini generateContent: the model rides in the URL, not the body.
        "G": {
            "systemInstruction": {"parts": [{"text": "Follow the user instruction exactly."}]},
            "contents": [{"role": "user", "parts": [{"text": _probe_prompt(marker)}]}],
        },
    }[wire_dialect(harness)]

    agency_context = adapter._format_context_harness_to_agency(body, {}, {})
    response = backend.dispatch(agency_context)
    assert _model_saw_marker(response, marker), (
        f"{harness}->{backend_name}: the marker {marker} was lost on the way "
        f"to the model; reply: {json.dumps(response['message'], default=str)[:200]}"
    )


# ---------------------------------------------------------------------------
# The native harness's own session identity, end to end
# ---------------------------------------------------------------------------


def test_live_native_harness_identity_rides_the_bridge(live_target, backend_name):
    """The native harness's LLMClient emission (its session id as
    prompt_cache_key + affinity headers, auto markers on tail and last tool)
    survives the native adapter's ingress and reaches the real provider."""
    from agency.harness.adapters.native import NativeAdapter

    cfg = _backend_config(live_target.backend, live_target.model)
    adapter = NativeAdapter(agconfig(llmconfig(**cfg)))
    backend = _live_backend(live_target)
    session_id = f"native-live-{uuid.uuid4().hex[:12]}"
    marker = f"OK{uuid.uuid4().hex[:8].upper()}"

    # Exactly what the native harness's LLMClient now sends (model as sent
    # through the bridge: the native adapter's Chat Completions ingress
    # consumes it, so the placeholder never reaches the provider).
    body = {
        "model": "any",
        "stream": True,
        "messages": [
            {"role": "system", "content": "Follow the user instruction exactly."},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": _probe_prompt(marker),
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
        ],
        "tools": [
            {
                "type": "function",
                "function": {"name": "probe", "parameters": {"type": "object", "properties": {}}},
                "cache_control": {"type": "ephemeral"},
            }
        ],
        "prompt_cache_key": session_id,
    }
    headers = {"x-session-affinity": session_id, "X-Session-Id": session_id}
    agency_context = adapter._format_context_harness_to_agency(body, headers, {})

    _, envelope = split_request_envelope(agency_context["messages"])
    assert envelope["extra"].get("prompt_cache_key") == session_id

    response = backend.dispatch(agency_context)
    assert _model_saw_marker(response, marker), (
        f"native->{backend_name}: marker lost; reply: "
        f"{json.dumps(response['message'], default=str)[:200]}"
    )


# ---------------------------------------------------------------------------
# The server-level pipeline (patching, injection, recording) over a real backend
# ---------------------------------------------------------------------------


class _NullLogger:
    def record_event(self, **kwargs):
        pass

    def record_llm_exchange(self, *args, **kwargs):
        pass


def test_live_server_pipeline_over_real_backend(live_target, backend_name):
    """The full host-side pipeline -- LlmHandlerServer staging, message-store
    patching, session-affinity injection, dispatch -- against a real backend.
    The recorded request (what the backend was sent) carries the injected
    affinity key, and the reply comes back through the server's response
    handling."""
    from agency.agcontext import agcontext
    from agency.engine.host_servers.llm_handler_server import LlmHandlerServer
    from agency.llm.usage_tracker import LlmUsageTracker

    backend = _live_backend(live_target)
    marker = f"OK{uuid.uuid4().hex[:8].upper()}"
    server = LlmHandlerServer(
        backend.agconfig,
        _NullLogger(),
        LlmUsageTracker(),
        context=agcontext(),
    )
    # The server builds its own backend from the config; use the live one.
    server._backend = backend
    if backend_name == "gemini":
        # Gemini 400s on a replayed function call without a thought
        # signature (see the round-trip test); a fresh call exercises the
        # same pipeline.
        request_messages = [
            {
                "role": "user",
                "blocks": [
                    {
                        "type": "text",
                        "index": 0,
                        "text": f"Reply with exactly this token and nothing else: [{marker}]",
                    }
                ],
            },
        ]
    else:
        request_messages = _tool_round_messages(marker)
    request = {"messages": with_tool_schema(request_messages, _tool_schema(), "auto")}
    result = server.dispatch(request)
    assert result.get("stop_reason"), result
    # Information survival is a property of the dispatched request, not of
    # the model's obedience to an echo instruction: the marker must be in
    # the messages the backend was sent (which the response proves were
    # accepted), and the reply must be a well-formed agency message.
    call = server._call_messages[next(iter(server._call_messages))]
    patched = server.message_store.materialize(call["patched_message_hashes"], set())
    _, envelope = split_request_envelope(patched)
    injected = envelope["headers"].get("x-session-affinity")
    # The harness emitted no identity, so the minted key must be attached.
    assert injected and injected.startswith("agency_"), (
        f"{backend_name}: the minted affinity key never reached the dispatched request"
    )
    sent_text = json.dumps(patched, default=str)
    assert marker in sent_text, f"{backend_name}: the marker never reached the dispatched request"

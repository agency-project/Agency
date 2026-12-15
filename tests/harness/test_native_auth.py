"""Unit tests for native CLI auth configuration, validation, and routing."""

from __future__ import annotations

import pytest

from agency.agent import agent
from agency.configs.agconfig import agconfig, agentconfig, llmconfig
from agency.harness.native_auth import (
    CLAUDE_API_BASE_URL,
    CODEX_API_BASE_URL,
    CODEX_CHATGPT_BASE_URL,
    CodexNativeRouting,
    resolve_claude_native_upstream,
    resolve_codex_native_routing,
    validate_llm_auth_config,
    validate_native_upstream,
)


def test_python_default_llm_provider_remains_none():
    assert llmconfig().provider is None


@pytest.mark.parametrize(
    "url",
    [
        "https://api.anthropic.com",
        "https://chatgpt.com/backend-api/codex",
    ],
)
def test_validate_native_upstream_accepts_https(url):
    assert validate_native_upstream(url) == url


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8080",
        "http://localhost:9000/v1",
        "http://[::1]:8000",
    ],
)
def test_validate_native_upstream_requires_opt_in_for_loopback(url):
    with pytest.raises(ValueError, match="native auth upstream"):
        validate_native_upstream(url)
    assert validate_native_upstream(url, allow_loopback=True) == url


@pytest.mark.parametrize(
    "url",
    [
        "",
        "http://example.com/v1",
        "https://user:pass@api.anthropic.com",
        "https://api.anthropic.com/v1?beta=true",
        "https://api.anthropic.com/v1#frag",
        "ftp://api.anthropic.com",
    ],
)
def test_validate_native_upstream_rejects_unsafe_urls(url):
    with pytest.raises(ValueError, match="native auth upstream"):
        validate_native_upstream(url, allow_loopback=True)


def test_validate_llm_auth_config_allows_native_for_claude_and_codex():
    for harness in ("claude_code", "codex"):
        cfg = agconfig(llmconfig(provider="harness_default"), agentconfig(harness=harness))
        validate_llm_auth_config(cfg)


@pytest.mark.parametrize("harness", ["native", "grok", "kimi", "opencode", "antigravity"])
def test_validate_llm_auth_config_rejects_unsupported_harnesses(harness):
    bad_harness = agconfig(llmconfig(provider="harness_default"), agentconfig(harness=harness))
    with pytest.raises(ValueError, match="only supported for"):
        validate_llm_auth_config(bad_harness)


def test_validate_llm_auth_config_rejects_managed_field_conflicts():
    conflict = agconfig(
        llmconfig(provider="harness_default", api_key="sk-test"),
        agentconfig(harness="claude_code"),
    )
    with pytest.raises(ValueError, match="--llmconfig.api_key"):
        validate_llm_auth_config(conflict)


def test_agent_accepts_native_provider_without_model():
    cfg = agconfig(llmconfig(provider="harness_default"), agentconfig(harness="claude_code"))
    ag = agent(agconfig=cfg)
    assert ag.agconfig.llm.provider == "harness_default"
    assert ag.harness == "claude_code"


def test_agent_rejects_invalid_native_provider_config():
    cfg = agconfig(llmconfig(provider="harness_default"), agentconfig(harness="native"))
    with pytest.raises(ValueError, match="only supported for"):
        agent(agconfig=cfg)


def test_resolve_claude_native_upstream_pins_anthropic_and_rejects_conflicts():
    assert resolve_claude_native_upstream(env={}) == CLAUDE_API_BASE_URL
    assert (
        resolve_claude_native_upstream(env={"ANTHROPIC_BASE_URL": "https://api.anthropic.com/"})
        == CLAUDE_API_BASE_URL
    )
    for bad_base in (
        "http://127.0.0.1:4000",
        "https://proxy.example.com",
        "http://insecure.example.com",
    ):
        with pytest.raises(ValueError, match="native"):
            resolve_claude_native_upstream(env={"ANTHROPIC_BASE_URL": bad_base})
    for cloud_var in (
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_FOUNDRY",
    ):
        with pytest.raises(ValueError, match=cloud_var):
            resolve_claude_native_upstream(env={cloud_var: "true"})


def test_codex_native_routing_never_falls_back_to_api_billing_without_account_header():
    routing = CodexNativeRouting()
    # Missing optional ChatGPT-Account-Id must still route to ChatGPT Codex, never api.openai.com.
    no_acct_url = routing.upstream({"Authorization": "Bearer tok"}, "/v1/responses", "a=1")
    assert no_acct_url == f"{CODEX_CHATGPT_BASE_URL}/responses?a=1"
    assert CODEX_API_BASE_URL not in no_acct_url
    assert (
        routing.upstream(
            {"Authorization": "Bearer tok", "ChatGPT-Account-Id": "acct_123"}, "/v1/responses"
        )
        == f"{CODEX_CHATGPT_BASE_URL}/responses"
    )


def test_codex_native_routing_pins_upstream_unless_loopback_test_opt_in():
    with pytest.raises(ValueError, match="pins Codex upstream"):
        CodexNativeRouting(chatgpt_base_url="https://proxy.example.com/codex")
    with pytest.raises(ValueError, match="native auth upstream"):
        CodexNativeRouting(chatgpt_base_url="http://127.0.0.1:9999/v1")

    loopback = CodexNativeRouting(chatgpt_base_url="http://127.0.0.1:9999/v1", allow_loopback=True)
    assert loopback.upstream({}, "/v1/responses") == "http://127.0.0.1:9999/v1/responses"


def test_resolve_codex_native_routing_pins_first_party_and_rejects_overrides_and_profiles(tmp_path):
    env = {"CODEX_HOME": str(tmp_path)}
    assert resolve_codex_native_routing(env=env) == CodexNativeRouting()

    # Rejects OPENAI_BASE_URL env override (including loopback).
    for bad_base in (
        "http://127.0.0.1:9999/v1",
        "https://api.openai.com/v1",
        "https://evil.example/v1",
    ):
        with pytest.raises(ValueError, match="pins Codex upstream"):
            resolve_codex_native_routing(env={**env, "OPENAI_BASE_URL": bad_base})

    # Rejects --oss, --local-provider, non-openai model_provider, and -c openai_base_url.
    with pytest.raises(ValueError, match="--oss"):
        resolve_codex_native_routing(["--oss"], env=env)
    with pytest.raises(ValueError, match="--oss"):
        resolve_codex_native_routing(["--local-provider=ollama"], env=env)
    with pytest.raises(ValueError, match="model_provider='openai'"):
        resolve_codex_native_routing(["-c", 'model_provider="ollama"'], env=env)
    with pytest.raises(ValueError, match="pins Codex upstream"):
        resolve_codex_native_routing(["-c", 'openai_base_url="https://evil.example/v1"'], env=env)
    with pytest.raises(ValueError, match="model_providers.openai.base_url"):
        resolve_codex_native_routing(
            ["-c", 'model_providers.openai.base_url="https://evil.example/v1"'], env=env
        )

    # Rejects profile-scoped overrides.
    (tmp_path / "alt.config.toml").write_text(
        'openai_base_url = "https://evil.example/v1"\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="pins Codex upstream"):
        resolve_codex_native_routing(["-p", "alt"], env=env)

    # Rejects custom chatgpt_base_url in config.toml.
    (tmp_path / "config.toml").write_text(
        'chatgpt_base_url = "https://other.example/backend-api"\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="chatgpt_base_url"):
        resolve_codex_native_routing(env=env)

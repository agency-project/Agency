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


@pytest.mark.parametrize(
    "url",
    [
        "https://api.anthropic.com",
        "https://chatgpt.com/backend-api/codex",
        "http://127.0.0.1:8080",
        "http://localhost:9000/v1",
        "http://[::1]:8000",
    ],
)
def test_validate_native_upstream_accepts_https_and_loopback(url):
    assert validate_native_upstream(url) == url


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
        validate_native_upstream(url)


def test_validate_llm_auth_config_allows_native_for_claude_and_codex():
    for harness in ("claude_code", "codex"):
        cfg = agconfig(llmconfig(provider="harness_default"), agentconfig(harness=harness))
        validate_llm_auth_config(cfg)


def test_validate_llm_auth_config_rejects_unsupported_harness_and_conflicts():
    bad_harness = agconfig(llmconfig(provider="harness_default"), agentconfig(harness="native"))
    with pytest.raises(ValueError, match="only supported for"):
        validate_llm_auth_config(bad_harness)

    conflict = agconfig(
        llmconfig(provider="harness_default", api_key="sk-test"), agentconfig(harness="claude_code")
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


def test_resolve_claude_native_upstream_defaults_and_overrides():
    assert resolve_claude_native_upstream(env={}) == CLAUDE_API_BASE_URL
    assert (
        resolve_claude_native_upstream(env={"ANTHROPIC_BASE_URL": "http://127.0.0.1:4000/"})
        == "http://127.0.0.1:4000"
    )
    with pytest.raises(ValueError, match="CLAUDE_CODE_USE_VERTEX"):
        resolve_claude_native_upstream(env={"CLAUDE_CODE_USE_VERTEX": "true"})
    with pytest.raises(ValueError, match="native auth upstream"):
        resolve_claude_native_upstream(env={"ANTHROPIC_BASE_URL": "http://insecure.example.com"})


def test_codex_native_routing_selects_chatgpt_vs_api_by_account_header():
    routing = CodexNativeRouting()
    assert (
        routing.upstream({"Authorization": "Bearer tok"}, "/v1/responses", "a=1")
        == f"{CODEX_API_BASE_URL}/responses?a=1"
    )
    assert (
        routing.upstream(
            {"Authorization": "Bearer tok", "ChatGPT-Account-Id": "acct_123"}, "/v1/responses"
        )
        == f"{CODEX_CHATGPT_BASE_URL}/responses"
    )


def test_resolve_codex_native_routing_handles_defaults_custom_base_and_rejections(tmp_path):
    env = {"CODEX_HOME": str(tmp_path)}
    assert resolve_codex_native_routing(env=env) == CodexNativeRouting()

    custom = resolve_codex_native_routing(
        env={**env, "OPENAI_BASE_URL": "http://127.0.0.1:9999/v1"}
    )
    assert custom == CodexNativeRouting(
        api_base_url="http://127.0.0.1:9999/v1",
        chatgpt_base_url="http://127.0.0.1:9999/v1",
    )

    with pytest.raises(ValueError, match="--oss"):
        resolve_codex_native_routing(["--oss"], env=env)

    with pytest.raises(ValueError, match="model_provider='openai'"):
        resolve_codex_native_routing(["-c", 'model_provider="ollama"'], env=env)

    (tmp_path / "config.toml").write_text(
        'chatgpt_base_url = "https://other.example/backend-api"\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="chatgpt_base_url"):
        resolve_codex_native_routing(env=env)

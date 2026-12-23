"""Unit tests for native CLI auth configuration, validation, and routing."""

from __future__ import annotations

import pytest

from agency.agent import agent
from agency.configs.agconfig import agconfig, agentconfig, llmconfig
from agency.harness.native_auth import (
    CLAUDE_API_BASE_URL,
    CODEX_CHATGPT_BASE_URL,
    resolve_claude_native_upstream,
    resolve_codex_native_routing,
    validate_llm_auth_config,
)
from tests.product_space import HARNESSES, SUBSCRIPTION_HARNESSES


def test_python_default_llm_provider_remains_none():
    assert llmconfig().provider is None


def test_validate_llm_auth_config_allows_native_for_claude_and_codex():
    assert {"claude_code", "codex"} <= set(SUBSCRIPTION_HARNESSES)
    for harness in SUBSCRIPTION_HARNESSES:
        cfg = agconfig(
            llmconfig(provider="harness_default"), agentconfig(harness=harness, cli_mode=True)
        )
        validate_llm_auth_config(cfg)


@pytest.mark.parametrize(
    "harness", [name for name in HARNESSES if name not in SUBSCRIPTION_HARNESSES]
)
def test_validate_llm_auth_config_rejects_unsupported_harnesses(harness):
    bad_harness = agconfig(llmconfig(provider="harness_default"), agentconfig(harness=harness))
    with pytest.raises(ValueError, match="only supported for"):
        validate_llm_auth_config(bad_harness)


def test_validate_llm_auth_config_rejects_managed_field_conflicts():
    conflict = agconfig(
        llmconfig(provider="harness_default", api_key="sk-test"),
        agentconfig(harness="claude_code", cli_mode=True),
    )
    with pytest.raises(ValueError, match="--llmconfig.api_key"):
        validate_llm_auth_config(conflict)


@pytest.mark.parametrize("harness", SUBSCRIPTION_HARNESSES)
def test_agent_rejects_subscription_outside_cli_mode(harness):
    cfg = agconfig(llmconfig(provider="harness_default"), agentconfig(harness=harness))
    with pytest.raises(ValueError, match="cli_mode"):
        agent(agconfig=cfg)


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


@pytest.mark.parametrize(
    "args",
    [
        ["-c", "model_provider=openai"],
        ["exec", "--config=model_provider=openai"],
        ["-cmodel_provider=openai"],
        ["-c=model_provider=openai"],
    ],
)
def test_codex_explicit_provider_cannot_override_gateway(tmp_path, args):
    env = {"CODEX_HOME": str(tmp_path)}
    (tmp_path / "config.toml").write_text('model_provider = "openai"')
    assert resolve_codex_native_routing(env=env) == CODEX_CHATGPT_BASE_URL
    with pytest.raises(ValueError, match="model_provider"):
        resolve_codex_native_routing(args, env=env)


def test_resolve_codex_native_routing_pins_first_party_and_rejects_overrides_and_profiles(tmp_path):
    env = {"CODEX_HOME": str(tmp_path)}
    assert resolve_codex_native_routing(env=env) == CODEX_CHATGPT_BASE_URL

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
    with pytest.raises(ValueError, match="model_provider"):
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
    for args in (["-p", "alt"], ["-palt"], ["-p=alt"], ["--profile=alt"]):
        with pytest.raises(ValueError, match="pins Codex upstream"):
            resolve_codex_native_routing(args, env=env)

    # Rejects custom chatgpt_base_url in config.toml.
    (tmp_path / "config.toml").write_text(
        'chatgpt_base_url = "https://other.example/backend-api"\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="chatgpt_base_url"):
        resolve_codex_native_routing(env=env)

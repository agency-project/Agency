"""Shared configuration, routing, and pre-flight validation for native CLI login.

Used by interactive CLI entry, agent validation, harness adapters, and
host-side native passthrough backends. Never reads or copies CLI credential
stores (``~/.claude`` tokens or Codex ``auth.json``).
"""

from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Mapping

if TYPE_CHECKING:
    from ..configs.agconfig import agconfig as agconfig_cls

NATIVE_PROVIDER = "harness_default"
NATIVE_AUTH_HARNESSES: "frozenset[str]" = frozenset({"claude_code", "codex"})

# llmconfig fields that configure an explicit Agency LLM backend and therefore
# contradict llmconfig.provider="harness_default" (where the CLI owns auth and routing).
MANAGED_BACKEND_FIELDS: "frozenset[str]" = frozenset(
    {
        "model",
        "base_url",
        "api_key",
        "region",
        "aws_access_key",
        "aws_secret_key",
        "aws_session_token",
        "aws_profile",
        "aws_region",
        "workspace_id",
        "replay_db_path",
    }
)

CLAUDE_API_BASE_URL = "https://api.anthropic.com"
CODEX_CHATGPT_BASE_URL = "https://chatgpt.com/backend-api/codex"
CODEX_NATIVE_PROVIDER_NAME = "agency_native"
AGENCY_NATIVE_TOKEN_HEADER = "x-agency-token"

_CLAUDE_CLOUD_PROVIDER_ENV_VARS = (
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
)


def _truthy_env(value: "str | None") -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def authenticate_request(request, router, *, native: bool, harness: str):
    """Return the validated local token and request-scoped dispatch options."""
    from .common import extract_bearer_token
    from ..llm.message_store import extract_native_auth_headers

    if not native:
        token = extract_bearer_token(request)
        return (token, {}) if token and router.validate_token(token) else (None, {})

    token = request.headers.get(AGENCY_NATIVE_TOKEN_HEADER, "").strip()
    if not token or not router.validate_token(token):
        return None, {}
    auth = extract_native_auth_headers(request.headers)
    scheme, _, bearer = auth.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not bearer.strip() or any(c.isspace() for c in bearer):
        return None, {}
    if harness != "codex":
        auth.pop("chatgpt-account-id", None)
    return token, {"native_auth_headers": auth}


def managed_backend_fields(config: agconfig_cls) -> list[str]:
    """Explicit settings that select a managed backend instead of the CLI login."""
    return sorted(
        name for name in MANAGED_BACKEND_FIELDS if getattr(config.llm, name) not in (None, "")
    )


def validate_llm_auth_config(config: "agconfig_cls") -> None:
    """Validate ``config.llm.provider == 'harness_default'`` and reject contradictory settings."""
    if config.llm.provider != NATIVE_PROVIDER:
        return
    if config.agent.harness not in NATIVE_AUTH_HARNESSES:
        raise ValueError(
            f"harness_default provider (llmconfig.provider='harness_default') is only supported for "
            f"{sorted(NATIVE_AUTH_HARNESSES)}, not {config.agent.harness!r}"
        )
    if not config.agent.cli_mode:
        raise ValueError(
            "harness_default requires interactive CLI mode (agentconfig.cli_mode=True)"
        )
    conflicts = managed_backend_fields(config)
    if conflicts:
        joined = ", ".join(f"--llmconfig.{name}" for name in conflicts)
        raise ValueError(
            f"cannot combine llmconfig.provider='harness_default' with custom backend setting(s): {joined}"
        )


def resolve_native_upstream(config: "agconfig_cls") -> str:
    """The pinned upstream for *config*'s CLI login, or ValueError if its
    environment, config or flags would route elsewhere."""
    if config.agent.harness == "claude_code":
        return resolve_claude_native_upstream()
    if config.agent.harness == "codex":
        return resolve_codex_native_routing(config.agent.cli_arguments)
    raise ValueError(f"no native login upstream for harness {config.agent.harness!r}")


def resolve_claude_native_upstream(*, env: "Mapping[str, str] | None" = None) -> str:
    """Resolve the pinned first-party Anthropic upstream for Claude Code native login."""
    current_env = os.environ if env is None else env
    for name in _CLAUDE_CLOUD_PROVIDER_ENV_VARS:
        if _truthy_env(current_env.get(name)):
            raise ValueError(
                f"native login mode does not support {name}=1; "
                f"unset it or use managed --llmconfig.provider"
            )
    base = current_env.get("ANTHROPIC_BASE_URL")
    if base:
        if base.rstrip("/") != CLAUDE_API_BASE_URL:
            raise ValueError(
                f"native login mode pins Claude upstream to {CLAUDE_API_BASE_URL}; "
                "unset ANTHROPIC_BASE_URL or use managed --llmconfig.provider"
            )
    return CLAUDE_API_BASE_URL


def resolve_codex_native_routing(
    cli_args=(),
    *,
    env: "Mapping[str, str] | None" = None,
) -> str:
    """Resolve Codex native routing from config/profile/flags without reading auth.json."""
    current_env = os.environ if env is None else env
    home = Path(current_env.get("CODEX_HOME") or Path.home() / ".codex")

    def read_toml(path: Path) -> dict:
        try:
            return tomllib.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise ValueError(f"cannot resolve Codex native routing from {path}") from exc

    def merge(target: dict, source: dict) -> None:
        for key, value in source.items():
            if isinstance(value, dict) and isinstance(target.get(key), dict):
                merge(target[key], value)
            else:
                target[key] = value

    config = read_toml(home / "config.toml")
    overrides: dict = {}
    profile = config.get("profile")

    args = iter(cli_args or ())
    for arg in args:
        if arg == "--":
            break
        if arg == "--oss" or arg.startswith("--local-provider"):
            raise ValueError(
                "native login mode requires Codex's OpenAI provider; omit --oss/--local-provider"
            )
        if arg in {"-c", "--config"}:
            value = next(args, "")
        elif arg.startswith("--config="):
            value = arg.split("=", 1)[1]
        elif arg.startswith("-c") and len(arg) > 2:
            value = arg[2:].removeprefix("=")
        elif arg in {"-p", "--profile"}:
            profile = next(args, "")
            continue
        elif arg.startswith("--profile="):
            profile = arg.split("=", 1)[1]
            continue
        elif arg.startswith("-p") and len(arg) > 2:
            profile = arg[2:].removeprefix("=")
            continue
        else:
            continue
        try:
            try:
                parsed = tomllib.loads(value)
            except tomllib.TOMLDecodeError:
                key, literal = value.split("=", 1)
                parsed = tomllib.loads(key + "=" + json.dumps(literal))
        except (tomllib.TOMLDecodeError, ValueError) as exc:
            raise ValueError("native login mode requires valid TOML -c/--config overrides") from exc
        # Caller -c flags follow our overlay. Even "openai" would replace
        # the injected provider, unlike an existing default in config.toml.
        if "model_provider" in parsed:
            raise ValueError("native login mode owns model_provider; omit the CLI override")
        merge(overrides, parsed)

    profile = overrides.get("profile", profile)
    merge(config, overrides)
    if profile:
        if not isinstance(profile, str) or Path(profile).name != profile:
            raise ValueError("invalid Codex profile name for native login mode")
        profiles = config.get("profiles")
        if isinstance(profiles, dict) and isinstance(profiles.get(profile), dict):
            merge(config, profiles[profile])
        merge(config, read_toml(home / f"{profile}.config.toml"))
    merge(config, overrides)

    if config.get("model_provider", "openai") != "openai":
        raise ValueError(
            f"native login mode currently requires model_provider='openai' "
            f"(got {config.get('model_provider')!r})"
        )
    providers = config.get("model_providers")
    if isinstance(providers, dict):
        if CODEX_NATIVE_PROVIDER_NAME in providers:
            raise ValueError(f"{CODEX_NATIVE_PROVIDER_NAME!r} is reserved for Agency native login")
        openai_provider = providers.get("openai")
        if isinstance(openai_provider, dict) and openai_provider.get("base_url"):
            raise ValueError(
                "native login mode does not support custom model_providers.openai.base_url routing"
            )
    chatgpt_base = str(config.get("chatgpt_base_url") or "https://chatgpt.com/backend-api/").rstrip(
        "/"
    )
    if chatgpt_base != "https://chatgpt.com/backend-api":
        raise ValueError("native login mode does not support custom chatgpt_base_url routing")

    base = config.get("openai_base_url") or current_env.get("OPENAI_BASE_URL")
    if base:
        raise ValueError(
            f"native login mode pins Codex upstream to {CODEX_CHATGPT_BASE_URL}; "
            "unset openai_base_url/OPENAI_BASE_URL or use managed --llmconfig.provider"
        )
    return CODEX_CHATGPT_BASE_URL

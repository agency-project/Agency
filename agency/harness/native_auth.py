"""Shared configuration, routing, and pre-flight validation for native CLI login.

Used by interactive CLI entry, agent validation, harness adapters, and
host-side native passthrough backends. Never reads or copies CLI credential
stores (``~/.claude`` tokens or Codex ``auth.json``).
"""

from __future__ import annotations

import json
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Mapping
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from ..configs.agconfig import agconfig as agconfig_cls

VALID_AUTH_MODES: "frozenset[str]" = frozenset({"managed", "native"})
NATIVE_AUTH_HARNESSES: "frozenset[str]" = frozenset({"claude_code", "codex"})

# llmconfig fields that select or configure a managed Agency LLM backend and
# therefore contradict native CLI login mode.
MANAGED_BACKEND_FIELDS: "frozenset[str]" = frozenset(
    {
        "model",
        "provider",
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
CODEX_API_BASE_URL = "https://api.openai.com/v1"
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


def validate_native_upstream(base: str) -> str:
    """Verify a native passthrough upstream URL is safe to send credentials to.

    Requires HTTPS without embedded userinfo, query, or fragment; permits
    loopback HTTP (127.0.0.1 / ::1 / localhost) for local test fixtures.
    """
    if not isinstance(base, str) or not base:
        raise ValueError("native auth upstream must be a URL string")
    url = urlsplit(base)
    if (
        not url.hostname
        or url.username
        or url.password
        or url.query
        or url.fragment
        or not (
            url.scheme == "https"
            or (url.scheme == "http" and url.hostname in {"127.0.0.1", "::1", "localhost"})
        )
    ):
        raise ValueError(
            "native auth upstream must be HTTPS without credentials (or loopback HTTP)"
        )
    # Accessing port also rejects malformed or out-of-range authorities.
    _ = url.port
    return base


def validate_llm_auth_config(config: "agconfig_cls", *, harness: "str | None" = None) -> None:
    """Validate ``config.llm.auth_mode`` and reject contradictory combinations."""
    mode = config.llm.auth_mode
    if mode not in VALID_AUTH_MODES:
        raise ValueError(
            f"unknown llmconfig.auth_mode {mode!r}; expected one of {sorted(VALID_AUTH_MODES)}"
        )
    if mode != "native":
        return
    resolved_harness = harness if harness is not None else config.agent.harness
    if resolved_harness not in NATIVE_AUTH_HARNESSES:
        raise ValueError(
            f"native login mode (llmconfig.auth_mode='native') is only supported for "
            f"{sorted(NATIVE_AUTH_HARNESSES)}, not {resolved_harness!r}"
        )
    conflicts = sorted(
        field_name
        for field_name in MANAGED_BACKEND_FIELDS
        if getattr(config.llm, field_name) not in (None, "")
    )
    if conflicts:
        joined = ", ".join(f"--llmconfig.{name}" for name in conflicts)
        raise ValueError(
            f"cannot combine native login mode with managed LLM backend setting(s): {joined}"
        )


def resolve_claude_native_upstream(*, env: "Mapping[str, str] | None" = None) -> str:
    """Resolve the upstream base URL for Claude Code native login mode."""
    current_env = os.environ if env is None else env
    for name in _CLAUDE_CLOUD_PROVIDER_ENV_VARS:
        if _truthy_env(current_env.get(name)):
            raise ValueError(
                f"native login mode does not support {name}=1; "
                f"unset it or use managed --llmconfig.provider"
            )
    base = current_env.get("ANTHROPIC_BASE_URL")
    if base:
        return validate_native_upstream(base).rstrip("/")
    return CLAUDE_API_BASE_URL


@dataclass(frozen=True)
class CodexNativeRouting:
    """Fixed native upstreams selected by Codex's account header, never by request URL."""

    api_base_url: str = CODEX_API_BASE_URL
    chatgpt_base_url: str = CODEX_CHATGPT_BASE_URL

    def __post_init__(self) -> None:
        validate_native_upstream(self.api_base_url)
        validate_native_upstream(self.chatgpt_base_url)

    def upstream(self, headers: Mapping[str, str], path: str, query: str = "") -> str:
        account_id = None
        for key, value in headers.items():
            if key.lower() == "chatgpt-account-id" and value:
                account_id = value
                break
        base = self.chatgpt_base_url if account_id else self.api_base_url
        clean_path = path.lstrip("/").removeprefix("v1/")
        return base.rstrip("/") + "/" + clean_path + ("?" + query if query else "")


def resolve_codex_native_routing(
    cli_args=(),
    *,
    env: "Mapping[str, str] | None" = None,
) -> CodexNativeRouting:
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
            value = arg[2:]
        elif arg in {"-p", "--profile"}:
            profile = next(args, "")
            continue
        elif arg.startswith("--profile="):
            profile = arg.split("=", 1)[1]
            continue
        elif arg.startswith("-p") and len(arg) > 2:
            profile = arg[2:]
            continue
        else:
            continue
        try:
            try:
                parsed = tomllib.loads(value)
            except tomllib.TOMLDecodeError:
                key, literal = value.split("=", 1)
                parsed = tomllib.loads(key + "=" + json.dumps(literal))
            merge(overrides, parsed)
        except (tomllib.TOMLDecodeError, ValueError) as exc:
            raise ValueError("native login mode requires valid TOML -c/--config overrides") from exc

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
    if isinstance(providers, dict) and CODEX_NATIVE_PROVIDER_NAME in providers:
        raise ValueError(f"{CODEX_NATIVE_PROVIDER_NAME!r} is reserved for Agency native login")
    chatgpt_base = str(config.get("chatgpt_base_url") or "https://chatgpt.com/backend-api/").rstrip(
        "/"
    )
    if chatgpt_base != "https://chatgpt.com/backend-api":
        raise ValueError("native login mode does not support custom chatgpt_base_url routing")

    base = config.get("openai_base_url") or current_env.get("OPENAI_BASE_URL")
    if base:
        return CodexNativeRouting(api_base_url=str(base), chatgpt_base_url=str(base))
    return CodexNativeRouting()

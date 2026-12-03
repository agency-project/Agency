"""Shared configuration, routing, and pre-flight validation for native CLI login.

Used by interactive CLI entry, agent validation, harness adapters, the
Claude native TLS proxy, and host-side native passthrough backends. Never
reads or copies CLI credential stores (``~/.claude`` tokens or Codex
``auth.json``).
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

CLAUDE_API_HOST = "api.anthropic.com"
CLAUDE_API_BASE_URL = "https://api.anthropic.com"
CODEX_API_BASE_URL = "https://api.openai.com/v1"
CODEX_CHATGPT_BASE_URL = "https://chatgpt.com/backend-api/codex"
CODEX_NATIVE_PROVIDER_NAME = "agency_native"
AGENCY_NATIVE_TOKEN_HEADER = "x-agency-token"

_CLAUDE_NETWORK_ENV_NAMES = (
    "NODE_EXTRA_CA_CERTS",
    "SSL_CERT_FILE",
    "CLAUDE_CODE_CERT_STORE",
    "CLAUDE_CODE_CLIENT_CERT",
    "CLAUDE_CODE_CLIENT_KEY",
    "CLAUDE_CODE_CLIENT_KEY_PASSPHRASE",
    "https_proxy",
    "HTTPS_PROXY",
    "http_proxy",
    "HTTP_PROXY",
    "no_proxy",
    "NO_PROXY",
)
_CLAUDE_PATH_ENV_NAMES = frozenset(
    {
        "NODE_EXTRA_CA_CERTS",
        "SSL_CERT_FILE",
        "CLAUDE_CODE_CLIENT_CERT",
        "CLAUDE_CODE_CLIENT_KEY",
    }
)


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


def claude_network_environment(env: Mapping[str, str], cwd: "str | Path") -> "dict[str, str]":
    """Snapshot original proxy and CA env vars before Agency overlays its proxy."""
    result = {
        name: str(env[name]) for name in _CLAUDE_NETWORK_ENV_NAMES if env.get(name) is not None
    }
    base_dir = Path(cwd)
    for name in _CLAUDE_PATH_ENV_NAMES:
        value = result.get(name)
        if value and not Path(value).is_absolute():
            result[name] = str((base_dir / value).resolve())
    return result


def _extract_claude_settings_arg(cli_args) -> "tuple[str | None, set[str]]":
    """Return ``(last --settings value, effective setting sources)`` from CLI args."""
    settings_val: "str | None" = None
    sources: "set[str]" = {"user", "project", "local"}
    args = list(cli_args or ())
    i = 0
    while i < len(args):
        arg = args[i]
        if arg == "--":
            break
        if arg == "--settings":
            if i + 1 >= len(args):
                raise ValueError("Claude Code --settings requires a file path or JSON object")
            settings_val = args[i + 1]
            i += 2
            continue
        if arg.startswith("--settings="):
            settings_val = arg.split("=", 1)[1]
            i += 1
            continue
        if arg in {"--setting-sources", "--settings-sources"}:
            raw = args[i + 1] if i + 1 < len(args) else ""
            sources = set(filter(None, raw.split(",")))
            i += 2
            continue
        if arg.startswith(("--setting-sources=", "--settings-sources=")):
            raw = arg.split("=", 1)[1]
            sources = set(filter(None, raw.split(",")))
            i += 1
            continue
        i += 1
    if not sources <= {"user", "project", "local"}:
        raise ValueError("cannot resolve Claude --setting-sources for native login mode")
    return settings_val, sources


def _load_claude_settings_env(raw: "str | None", cwd: Path) -> "dict[str, str]":
    if raw is None:
        return {}
    stripped = raw.lstrip()
    try:
        if stripped.startswith("{"):
            parsed = json.loads(stripped)
        else:
            path = Path(raw).expanduser()
            if not path.is_absolute():
                path = cwd / path
            parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"cannot load Claude Code --settings: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Claude Code --settings must be a JSON object")
    env = parsed.get("env")
    return dict(env) if isinstance(env, dict) else {}


def validate_claude_native_environment(
    cwd: "str | Path",
    cli_args=(),
    *,
    env: "Mapping[str, str] | None" = None,
) -> "dict[str, str]":
    """Validate that Claude Code is configured for native Anthropic API auth.

    Reads only settings ``env`` dicts (never credentials) and returns the
    user's original proxy/CA network environment snapshot.
    """
    current_env = os.environ if env is None else env
    cwd_path = Path(cwd).resolve()
    settings_arg, sources = _extract_claude_settings_arg(cli_args)
    additional_env = _load_claude_settings_env(settings_arg, cwd_path)

    state = Path(current_env.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    paths: "list[Path]" = [state / "settings.json"] if "user" in sources else []
    ancestors: "list[Path]" = []
    directory = cwd_path
    while True:
        ancestors.append(directory)
        if (directory / ".git").exists() or directory.parent == directory:
            break
        directory = directory.parent
    for directory in reversed(ancestors):
        if "project" in sources:
            paths.append(directory / ".claude" / "settings.json")
        if "local" in sources:
            paths.append(directory / ".claude" / "settings.local.json")

    def read_env(path: Path) -> "dict[str, str]":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            raise ValueError(f"cannot resolve Claude native settings from {path}") from exc
        if isinstance(data, dict) and isinstance(data.get("env"), dict):
            return dict(data["env"])
        return {}

    effective: "dict[str, str]" = {}
    for path in paths:
        effective.update(read_env(path))
    effective.update(additional_env)
    effective.update(read_env(Path("/etc/claude-code/managed-settings.json")))
    managed_dir = Path("/etc/claude-code/managed-settings.d")
    if managed_dir.is_dir():
        for path in sorted(managed_dir.glob("*.json")):
            effective.update(read_env(path))
    effective.update({str(k): str(v) for k, v in current_env.items()})

    for name in ("CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY"):
        if str(effective.get(name, "")).lower() in {"1", "true"}:
            raise ValueError(
                f"native login mode requires Claude's native Anthropic provider ({name} is enabled)"
            )
    base_url = str(effective.get("ANTHROPIC_BASE_URL") or CLAUDE_API_BASE_URL).rstrip("/")
    if base_url != CLAUDE_API_BASE_URL:
        raise ValueError(
            f"native login mode requires {CLAUDE_API_BASE_URL} as ANTHROPIC_BASE_URL "
            f"(got {base_url!r})"
        )
    if str(effective.get("NODE_TLS_REJECT_UNAUTHORIZED", "1")) == "0":
        raise ValueError("native login mode requires TLS certificate verification")
    stores = {
        s.strip()
        for s in str(effective.get("CLAUDE_CODE_CERT_STORE", "bundled,system")).split(",")
        if s.strip()
    }
    if not stores or not stores <= {"bundled", "system"}:
        raise ValueError("unsupported CLAUDE_CODE_CERT_STORE selection")

    return claude_network_environment(effective, cwd_path)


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

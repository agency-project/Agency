"""Run a CLI without Agency, for comparison with the same CLI under Agency.

The CLI gets the same project, terminal, home layout and command line as under
`agency <cli>`, with its model pointed straight at the live backend. Only
OpenAI-compatible backends (the litellm router) are supported, which is all
the comparison tests use.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from agency.harness.adapters.opencode import OpenCodeAdapter
from tests.cli_live.cli_session import Outcome, pinned_binary, run_on_pseudo_terminal

_ENVIRONMENT_PREFIXES_REMOVED = (
    "ANTHROPIC",
    "CODEX",
    "AGPOLICY",
    "AGENCY",
    "XAI",
    "GROK",
    "KIMI",
    "OPENCODE",
    "LITELLM",
    "OPENAI",
)


def _plain_environment(home: Path, project: Path) -> "dict[str, str]":
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(_ENVIRONMENT_PREFIXES_REMOVED)
    }
    # A shell sets PWD when it changes directory; some CLIs trust it over the
    # process's real working directory.
    environment.update(HOME=str(home), PWD=str(project), TERM="xterm-256color")
    return environment


def run_without_agency(
    harness: str,
    cli_arguments: "list[str]",
    *,
    project: Path,
    home: Path,
    overrides: dict,
    timeout_s: float = 300.0,
) -> Outcome:
    base_url = overrides["base_url"].rstrip("/").removesuffix("/v1")
    key, model = overrides["api_key"], overrides["model"]
    environment = _plain_environment(home, project)
    arguments = list(cli_arguments)
    if harness == "claude_code":
        arguments += ["--model", model]
        environment.update(
            ANTHROPIC_BASE_URL=base_url,
            ANTHROPIC_AUTH_TOKEN=key,
            DISABLE_AUTOUPDATER="1",
            CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
        )
    elif harness == "codex":
        provider = f'{{name="router", base_url="{base_url}/v1", env_key="ROUTER_KEY", wire_api="responses"}}'
        arguments = [
            arguments[0],
            "-c",
            f'model="{model}"',
            "-c",
            'model_provider="router"',
            "-c",
            f"model_providers.router={provider}",
            *arguments[1:],
        ]
        environment["ROUTER_KEY"] = key
    elif harness == "grok":
        (home / ".grok").mkdir(parents=True, exist_ok=True)
        (home / ".grok" / "config.toml").write_text(
            'auto_update = false\n[models]\ndefault = "router"\n[model.router]\n'
            f'model = "{model}"\nbase_url = "{base_url}/v1"\napi_key = "{key}"\n'
            'api_backend = "chat_completions"\ncontext_window = 200000\n'
        )
    elif harness == "kimi":
        environment.update(
            KIMI_MODEL_NAME=model,
            KIMI_MODEL_API_KEY=key,
            KIMI_MODEL_BASE_URL=f"{base_url}/v1",
            KIMI_MODEL_PROVIDER_TYPE="openai",
            KIMI_MODEL_CAPABILITIES="tool_use",
            KIMI_CODE_NO_AUTO_UPDATE="1",
        )
    elif harness == "opencode":
        provider_config = OpenCodeAdapter._opencode_provider_config(
            OpenCodeAdapter.__new__(OpenCodeAdapter), base_url, key, model, 200000
        )
        environment.update(
            OPENCODE_CONFIG_CONTENT=json.dumps(provider_config),
            OPENCODE_DISABLE_AUTOUPDATE="true",
        )
    else:
        raise NotImplementedError(f"no plain launch of {harness} is defined for the comparison")
    exit_status, shown, timed_out = run_on_pseudo_terminal(
        [pinned_binary(harness), *arguments], environment, project, timeout_s=timeout_s
    )
    return Outcome(
        exit_status=exit_status,
        terminal_output=shown,
        home=home,
        project=project,
        timed_out=timed_out,
    )

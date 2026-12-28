"""The product space the suite enumerates: harnesses, sandboxes, live LLM targets.

Nothing here is a hand-written list of names. Harnesses come from
`HarnessAdapter.registered_adapters()` and sandboxes from
`registered_backends()`, so a harness or sandbox registered in the product is
covered by every test that enumerates these tuples, with no test edit. Live LLM
targets are the one list kept here, because no product registry says which
provider models a live run may spend tokens on.

Shared harness tests enumerate `HARNESSES` (or a subset derived from adapter
attributes), shared sandbox tests enumerate `SANDBOXES`, the golden tests
enumerate both, and the live tests enumerate both and `LIVE_LLM_TARGETS`.
tests/test_product_space_is_enumerated.py fails if a test file hand-lists them.

Nothing here skips: a harness CLI, sandbox backend or credential that is
missing from the machine fails the tests that need it, as in CI.
"""

from __future__ import annotations

from typing import NamedTuple

from agency.harness.adapters.base import HarnessAdapter
from agency.harness.native_auth import NATIVE_AUTH_HARNESSES
from agency.sandbox.base import registered_backends

_ADAPTERS = HarnessAdapter.registered_adapters()
_BACKENDS = registered_backends()

HARNESSES = tuple(_ADAPTERS)
SANDBOXES = tuple(_BACKENDS)

# Harnesses that run an external CLI (the ones with pinned installs), each
# driven as a terminal session in a pseudo-terminal. Native is not.
EXTERNAL_HARNESSES = tuple(name for name, cls in _ADAPTERS.items() if cls._HARNESS)
PTY_HARNESSES = tuple(
    name for name in EXTERNAL_HARNESSES if getattr(_ADAPTERS[name], "_PTY_DRIVER", None)
)
NATIVE_HARNESSES = tuple(name for name in HARNESSES if name not in EXTERNAL_HARNESSES)
# External harnesses whose adapter can launch its CLI on the caller's terminal
# (`agency <command>`); the rest have no CLI mode launch.
CLI_MODE_HARNESSES = tuple(
    name
    for name in EXTERNAL_HARNESSES
    if _ADAPTERS[name].cli_mode_overlay is not HarnessAdapter.cli_mode_overlay
)

SUBSCRIPTION_HARNESSES = tuple(name for name in HARNESSES if name in NATIVE_AUTH_HARNESSES)
MANAGED_ONLY_CLI_HARNESSES = tuple(
    name for name in CLI_MODE_HARNESSES if name not in SUBSCRIPTION_HARNESSES
)

# Sandboxes that run containers through a daemon, and the one that does not.
CONTAINER_SANDBOXES = tuple(
    name for name, cls in _BACKENDS.items() if getattr(cls, "IMAGE_KIND", None) == "container"
)
NON_CONTAINER_SANDBOXES = tuple(name for name in SANDBOXES if name not in CONTAINER_SANDBOXES)


def adapter_class(harness: str) -> "type[HarnessAdapter]":
    return _ADAPTERS[harness]


def wire_dialect(harness: str) -> str:
    """The wire dialect a harness speaks to the gateway (see `_WIRE_DIALECT`)."""
    dialect = _ADAPTERS[harness]._WIRE_DIALECT
    assert dialect, f"{harness} declares no _WIRE_DIALECT"
    return dialect


def harnesses_speaking(dialect: str) -> "tuple[str, ...]":
    return tuple(name for name in HARNESSES if wire_dialect(name) == dialect)


def sandbox_class(kind: str) -> type:
    return _BACKENDS[kind]


class LiveLlmTarget(NamedTuple):
    """One real provider model a live test may spend tokens on."""

    backend: str
    model: str

    @property
    def id(self) -> str:
        return f"{self.backend}:{self.model}"


# Every model each live backend serves that the live tests cover. litellm's
# list is its router's served models (one alias excluded).
LIVE_LLM_TARGETS = (
    *(
        LiveLlmTarget("litellm", model)
        for model in (
            "GLM-5.3",
            "GLM-5.3-Flash",
            "deepseek-v4-pro-0813",
            "claude-haiku-5-5",
            "claude-sonnet-5-5",
            "claude-opus-5-5",
            "gpt-6-luna",
            "gpt-6.1-terra",
            "gpt-6.2-astra",
            "gpt-6.2-sol",
        )
    ),
    LiveLlmTarget("vllm", "zai-org/GLM-5.3"),
    LiveLlmTarget("openrouter", "z-ai/glm-5.3-flash"),
    LiveLlmTarget("zai", "glm-5.3-flash"),
    LiveLlmTarget("anthropic", "claude-haiku-5-5"),
    LiveLlmTarget("codex", "gpt-6-luna"),
    LiveLlmTarget("gemini", "gemini-3.1-flash-lite"),
    LiveLlmTarget("bedrock_haiku", "us.anthropic.claude-haiku-5-5"),
    LiveLlmTarget("bedrock_sonnet", "us.anthropic.claude-sonnet-5-6"),
    LiveLlmTarget("bedrock_opus", "us.anthropic.claude-opus-5-5"),
    LiveLlmTarget("bedrock_luna", "us.openai.gpt-6-luna"),
)

LIVE_LLM_BACKENDS = tuple(dict.fromkeys(target.backend for target in LIVE_LLM_TARGETS))

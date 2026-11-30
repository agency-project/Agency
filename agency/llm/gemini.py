"""Google Gemini via its OpenAI-compatible endpoint.

Google's generativelanguage API exposes an OpenAI-compatible
``/v1beta/openai`` surface, so this backend rides ``_OpenAICompatibleBackend``
for the wire format. Two things make it a class of its own rather than a
plain provider name:

* it rejects unknown body fields with a 400 (``prompt_cache_key`` among
  them), so the session-affinity key must not be emitted as a body field --
  the ``accepts_prompt_cache_key`` capability is off and the key rides as
  affinity headers only;
* its model listing carries no window metadata, so known context limits
  come from a table (the listing's ``models/``-prefixed IDs never match a
  configured bare model id anyway).
"""

from __future__ import annotations

import re

from .openai import _OpenAICompatibleBackend

_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"

# Max input tokens, from Google's model listing (inputTokenLimit). Matching
# tolerates the listing's "models/" prefix and dated snapshot suffixes.
_GEMINI_MAX_INPUT_TOKENS: "dict[str, int]" = {
    "gemini-2.5-flash": 1_048_576,
    "gemini-2.5-pro": 1_048_576,
    "gemini-2.5-flash-lite": 1_048_576,
    "gemini-3-flash-preview": 1_048_576,
    "gemini-3.1-pro-preview": 1_048_576,
    "gemini-3.1-flash-lite-preview": 1_048_576,
    "gemini-3.1-flash-lite": 1_048_576,
    "gemini-3.5-flash": 1_048_576,
    "gemini-3.5-flash-lite": 1_048_576,
    "gemini-3.6-flash": 1_048_576,
    "gemini-3.7-flash": 1_048_576,
    "gemini-3.8-flash": 1_048_576,
}

_GEMINI_SNAPSHOT_SUFFIX_RE = re.compile(r"(?:-\d{4}-\d{2}-\d{2})?(?:-preview)?(?:-\d+)?$")


class _GeminiBackend(_OpenAICompatibleBackend):
    """Gemini models through Google's OpenAI-compatible endpoint."""

    # Google 400s on unknown body fields; the affinity key rides as headers.
    accepts_prompt_cache_key = False
    # Google 400s on unknown query params too (Anthropic's ?beta= versioning
    # from a Claude Code request: "Cannot bind query parameter",
    # live-verified); dialect query params are consumed, not replayed.
    accepts_dialect_query_params = False

    def _validate_config(self) -> None:
        if not self.agconfig.llm.base_url:
            self.agconfig.llm.base_url = _DEFAULT_BASE_URL
        super()._validate_config()

    def known_context_limit(self, model: str) -> "int | None":
        model = (model or "").removeprefix("models/")
        for known_id, limit in _GEMINI_MAX_INPUT_TOKENS.items():
            if model.startswith(known_id) and _GEMINI_SNAPSHOT_SUFFIX_RE.fullmatch(
                model[len(known_id) :]
            ):
                return limit
        return None


__all__ = ["_GeminiBackend"]

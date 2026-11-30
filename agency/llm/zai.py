"""Z.ai (GLM) via its OpenAI-compatible coding endpoint.

Rides ``_OpenAICompatibleBackend`` for the wire format; exists because Z.ai's
model listing carries no window metadata, so known context limits come from
a table (Z.ai's published model cards).
"""

from __future__ import annotations

import re

from .openai import _OpenAICompatibleBackend

_DEFAULT_BASE_URL = "https://api.z.ai/api/coding/paas/v4"

# Max input tokens, from Z.ai's model cards. Matching tolerates dated
# snapshot suffixes.
_ZAI_MAX_INPUT_TOKENS: "dict[str, int]" = {
    "glm-4.5": 128_000,
    "glm-4.5-air": 128_000,
    "glm-4.6": 200_000,
    "glm-5": 128_000,
    "glm-5-turbo": 128_000,
    "glm-5.1": 128_000,
    "glm-5.2": 128_000,
    "glm-5.3": 128_000,
    "glm-5.3-flash": 128_000,
    "glm-5.3-flashx": 128_000,
    "glm-5.4": 128_000,
}

_ZAI_SNAPSHOT_SUFFIX_RE = re.compile(r"(?:-\d{4}-\d{2}-\d{2})?$")


class _ZaiBackend(_OpenAICompatibleBackend):
    """GLM models through Z.ai's OpenAI-compatible endpoint."""

    def _validate_config(self) -> None:
        if not self.agconfig.llm.base_url:
            self.agconfig.llm.base_url = _DEFAULT_BASE_URL
        super()._validate_config()

    def known_context_limit(self, model: str) -> "int | None":
        model = model or ""
        for known_id, limit in _ZAI_MAX_INPUT_TOKENS.items():
            if model.startswith(known_id) and _ZAI_SNAPSHOT_SUFFIX_RE.fullmatch(
                model[len(known_id) :]
            ):
                return limit
        return None


__all__ = ["_ZaiBackend"]

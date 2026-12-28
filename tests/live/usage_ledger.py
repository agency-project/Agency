"""Token-usage and cost accounting for the live tests.

Every live call goes through ``record_dispatch`` (wired in as an autouse
fixture), which accumulates the usage the provider reported. A session
summary is printed at the end and appended to a JSONL ledger under
/tmp/opencode so credit spend is auditable after the run:

    /tmp/opencode/live_tests_usage/<session-id>.jsonl   one row per call
    /tmp/opencode/live_tests_usage/total.json           per-backend totals

Prices are per-million-token USD constants, editable here as providers
change them; the summary shows both raw counts and the derived cost so an
outdated price is visible as such.
"""

from __future__ import annotations

import json
import os
import time
import uuid

_LEDGER_DIR = "/tmp/opencode/live_tests_usage"

# USD per million tokens, input and output. Prompt-cache reads are counted
# at their input price times 0.1 (the usual provider discount tier).
_PRICES_PER_MTOK: "dict[tuple[str, str], tuple[float, float]]" = {
    # (backend, model) -> (input, output); ("", "") is the fallback.
    ("litellm", "GLM-5.3"): (0.60, 2.20),
    ("vllm", "zai-org/GLM-5.3"): (0.60, 2.20),
    ("openrouter", "z-ai/glm-5.3-flash"): (0.11, 0.42),
    ("zai", "glm-5.3-flash"): (0.11, 0.42),
    ("anthropic", "claude-haiku-5-5"): (1.00, 5.00),
    ("gemini", "gemini-3.1-flash-lite"): (0.10, 0.40),
    ("codex", "gpt-6-luna"): (1.25, 10.00),
    ("bedrock", "us.anthropic.claude-haiku-5-5"): (0.80, 4.00),
    ("bedrock", "us.anthropic.claude-sonnet-5-6"): (2.00, 10.00),
    ("bedrock", "us.anthropic.claude-opus-5-5"): (4.00, 20.00),
    ("bedrock", "us.openai.gpt-6-luna"): (1.25, 10.00),
    ("", ""): (1.00, 3.00),
}


class UsageLedger:
    def __init__(self) -> None:
        self.session_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        self.rows: "list[dict]" = []
        os.makedirs(_LEDGER_DIR, exist_ok=True)

    def record(self, backend: str, model: str, test: str, usage: "dict | None") -> "dict | None":
        """One dispatch's usage; returns the row, or None when the provider
        reported no usage at all (recorded as such)."""
        usage = usage or {}
        prompt = usage.get("prompt_tokens") or 0
        completion = usage.get("completion_tokens") or 0
        cache_read = (
            usage.get("cache_read_input_tokens")
            or (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
            or usage.get("cached_tokens")
            or 0
        )
        row = {
            "ts": time.time(),
            "session": self.session_id,
            "backend": backend,
            "model": model,
            "test": test,
            "prompt_tokens": prompt,
            "cached_tokens": cache_read,
            "completion_tokens": completion,
            "cost_usd": self.cost(backend, model, prompt, cache_read, completion),
        }
        self.rows.append(row)
        self._append_ledger(row)
        return row

    @staticmethod
    def cost(backend: str, model: str, prompt: int, cache_read: int, completion: int) -> float:
        price_in, price_out = _PRICES_PER_MTOK.get((backend, model), _PRICES_PER_MTOK[("", "")])
        fresh_input = max(0, prompt - cache_read)
        return (
            fresh_input * price_in / 1e6
            + cache_read * price_in * 0.1 / 1e6
            + completion * price_out / 1e6
        )

    def _append_ledger(self, row: dict) -> None:
        path = os.path.join(_LEDGER_DIR, f"{self.session_id}.jsonl")
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        except OSError:
            pass  # accounting must never fail a test

    def summary(self) -> str:
        by_key: "dict[tuple[str, str], dict]" = {}
        for row in self.rows:
            key = (row["backend"], row["model"])
            agg = by_key.setdefault(
                key,
                {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "cached_tokens": 0,
                    "completion_tokens": 0,
                    "cost_usd": 0.0,
                },
            )
            agg["calls"] += 1
            agg["prompt_tokens"] += row["prompt_tokens"]
            agg["cached_tokens"] += row["cached_tokens"]
            agg["completion_tokens"] += row["completion_tokens"]
            agg["cost_usd"] += row["cost_usd"]
        total = sum(agg["cost_usd"] for agg in by_key.values())
        lines = [
            "live-test token usage "
            f"({self.session_id}, {len(self.rows)} calls, total ${total:.4f}):"
        ]
        for (backend, model), agg in sorted(by_key.items()):
            lines.append(
                f"  {backend}/{model}: {agg['calls']} calls, "
                f"{agg['prompt_tokens']} prompt ({agg['cached_tokens']} cached), "
                f"{agg['completion_tokens']} completion, ${agg['cost_usd']:.4f}"
            )
        text = "\n".join(lines)
        try:
            with open(os.path.join(_LEDGER_DIR, "total.json"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"session": self.session_id, "total_usd": total}) + "\n")
        except OSError:
            pass
        return text


LEDGER = UsageLedger()


def instrument_backend(backend, backend_name: str, test_name: str) -> None:
    """Wrap a backend's dispatch and dispatch_stream so every live call's
    usage is recorded.

    The response's usage dict is the provider's own report (the full copy
    the backend attaches), so the ledger counts what the provider charged,
    not an estimate. Streaming generators record the final usage item they
    yield -- harness CLIs almost always dispatch with stream=True."""
    original = backend.dispatch
    original_stream = backend.dispatch_stream

    def recording_dispatch(request):
        response = original(request)
        try:
            LEDGER.record(backend_name, backend.model, test_name, response.get("usage"))
        except Exception:  # noqa: S110 - accounting must never fail a test
            pass
        return response

    def recording_dispatch_stream(request, on_client=None):
        def generator():
            usage = None
            try:
                for item in original_stream(request, on_client=on_client):
                    if isinstance(item, dict) and item.get("usage"):
                        usage = item["usage"]
                    yield item
            finally:
                try:
                    LEDGER.record(backend_name, backend.model, test_name, usage)
                except Exception:  # noqa: S110 - accounting must never fail a test
                    pass

        return generator()

    backend.dispatch = recording_dispatch
    backend.dispatch_stream = recording_dispatch_stream

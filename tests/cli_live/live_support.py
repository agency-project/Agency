"""Shared pieces of the live CLI tests: a run's backend, project and home."""

from __future__ import annotations

import uuid
from pathlib import Path

from tests.cli_live.cli_session import Outcome, prepared_home, run_agency
from tests.harness_installs import require_harness
from tests.live.live_backends import _backend_config
from tests.live.usage_ledger import LEDGER
from tests.product_space import LIVE_LLM_TARGETS, LiveLlmTarget

# The backend the feature tests run on: one model that handles tool calls.
FEATURE_BACKEND = "litellm"
FEATURE_TARGET = next(target for target in LIVE_LLM_TARGETS if target.backend == FEATURE_BACKEND)


def target_overrides(target: LiveLlmTarget) -> dict:
    """The llmconfig fields of a live target. Missing credentials fail the test."""
    config = _backend_config(target.backend, target.model)
    return {name: value for name, value in config.items() if value is not None}


def require_cli(harness: str) -> str:
    """The pinned install of *harness*. A missing install fails the test."""
    return str(require_harness(harness))


def new_marker(prefix: str = "OK") -> str:
    return f"{prefix}{uuid.uuid4().hex[:8].upper()}"


class Workspace:
    """A project directory and a home directory for one test."""

    def __init__(self, base: Path) -> None:
        self.base = base
        base.mkdir(parents=True, exist_ok=True)
        self.project = base / "project"
        self.project.mkdir()
        self.home = prepared_home(base)

    def run(
        self,
        harness: str,
        cli_arguments: "list[str]",
        overrides: dict,
        *,
        backend_name: str,
        test_name: str,
        agency_options: "list[str] | None" = None,
        timeout_s: float = 300.0,
    ) -> Outcome:
        outcome = run_agency(
            harness,
            cli_arguments,
            project=self.project,
            home=self.home,
            overrides=overrides,
            agency_options=agency_options,
            timeout_s=timeout_s,
        )
        for exchange in outcome.model_exchanges():
            LEDGER.record(backend_name, overrides.get("model", ""), test_name, exchange["usage"])
        return outcome

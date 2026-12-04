"""Shared pieces of the live CLI tests: a run's backend, project and home."""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest

from tests.cli_live.cli_session import Outcome, pinned_binary, prepared_home, run_agency
from tests.live.live_backends import LIVE_BACKENDS, _backend_config
from tests.live.usage_ledger import LEDGER

ALL_BACKENDS = LIVE_BACKENDS

# The backend the feature tests run on: one model that handles tool calls.
FEATURE_BACKEND = "litellm"


def backend_overrides(backend_name: str) -> dict:
    """The llmconfig fields of a live backend, or a skip without credentials."""
    config = _backend_config(backend_name)
    if config is None:
        pytest.skip(f"{backend_name} credentials not in environment")
    return {name: value for name, value in config.items() if value is not None}


def require_cli(command: str) -> None:
    if pinned_binary(command) is None:
        pytest.skip(f"{command} is not installed; run `agency install-harnesses`")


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
        command: str,
        cli_arguments: "list[str]",
        overrides: dict,
        *,
        backend_name: str,
        test_name: str,
        agency_options: "list[str] | None" = None,
        timeout_s: float = 300.0,
    ) -> Outcome:
        outcome = run_agency(
            command,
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

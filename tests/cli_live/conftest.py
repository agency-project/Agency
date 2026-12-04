"""Live CLI tests: never collected by the default suite.

These run the real, pinned harness CLIs through `agency <cli>` and spend real
tokens. Files are ``live_*.py``, not ``test_*.py``, and run explicitly:

    python -m pytest tests/cli_live/live_cli_matrix.py
    python -m pytest tests/cli_live/live_cli_features.py

Usage from every run's recorded model replies lands in the shared live-test
ledger (tests/live/usage_ledger.py) and is summarised at the end.
"""

from __future__ import annotations

import pytest

from tests.cli_live.cli_table import CLI_MODE_HARNESSES
from tests.live.usage_ledger import LEDGER
from tests.product_space import LIVE_LLM_TARGETS


@pytest.fixture(params=CLI_MODE_HARNESSES)
def cli_harness(request) -> str:
    """Every harness that runs as a CLI: each live CLI test runs once on each."""
    return request.param


@pytest.fixture(params=LIVE_LLM_TARGETS, ids=lambda target: target.id)
def live_target(request):
    """Every live (backend, model) target: the matrix runs once on each."""
    return request.param


def pytest_sessionfinish(session, exitstatus):
    if LEDGER.rows:
        print("\n" + LEDGER.summary())

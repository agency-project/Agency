"""Live CLI tests: never collected by the default suite.

These run the real, pinned harness CLIs through `agency <cli>` and spend real
tokens. Files are ``live_*.py``, not ``test_*.py``, and run explicitly:

    python -m pytest tests/cli_live/live_cli_matrix.py
    python -m pytest tests/cli_live/live_cli_features.py

Usage from every run's recorded model replies lands in the shared live-test
ledger (tests/live/usage_ledger.py) and is summarised at the end.
"""

from __future__ import annotations

from tests.live.usage_ledger import LEDGER


def pytest_sessionfinish(session, exitstatus):
    if LEDGER.rows:
        print("\n" + LEDGER.summary())

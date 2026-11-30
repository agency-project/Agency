"""Live tests: never collected by the default suite.

This directory holds tests that spend real tokens against real provider
APIs. They are excluded from the default pytest run by naming (files are
``live_*.py``, not ``test_*.py``) and run explicitly with:

    AGENCY_TMP_ROOT=/tmp/agency-1000 python -m pytest tests/live/live_backends.py

Every dispatch's provider-reported usage lands in the ledger
(tests/live/usage_ledger.py); a session summary with per-backend token
counts and derived cost is printed at the end and appended under
/tmp/opencode/live_tests_usage/.
"""

from __future__ import annotations


from tests.live.usage_ledger import LEDGER


def pytest_sessionfinish(session, exitstatus):
    if LEDGER.rows:
        print("\n" + LEDGER.summary())

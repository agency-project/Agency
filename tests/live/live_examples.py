"""The tutorial example suite against a live LLM, live.

Runs examples/run_all.py end to end with a real provider -- the functional
successor of the retired AGENCY_RUN_EXAMPLES_LIVE gate. Like the other live
files it is never collected by the default suite (live_*.py) and skips
without credentials.

Credentials: OPENAI_API_KEY by default; set AGENCY_LLM_PROVIDER/AGENCY_LLM_MODEL
to point the tutorials at another provider (see examples/_common.py).

Usage:
    AGENCY_TMP_ROOT=/tmp/agency-1000 python -m pytest tests/live/live_examples.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"

pytestmark = [pytest.mark.timeout(3600)]


def _credentials_problem() -> "str | None":
    provider = os.environ.get("AGENCY_LLM_PROVIDER", "openai")
    if provider in ("openai", "openai_responses"):
        if not os.environ.get("OPENAI_API_KEY"):
            return "OPENAI_API_KEY not in environment for the tutorial LLM"
    elif provider == "litellm":
        if not os.environ.get("LITELLM_API_KEY"):
            return "LITELLM_API_KEY not in environment for the tutorial LLM"
    return None


@pytest.mark.skipif(
    _credentials_problem() is not None,
    reason="requires live LLM credentials for the tutorial suite",
)
def test_example_suite_live() -> None:
    problem = _credentials_problem()
    assert problem is None, problem
    subprocess.run(
        [sys.executable, str(EXAMPLES_DIR / "run_all.py")],
        cwd=EXAMPLES_DIR.parent,
        env=os.environ.copy(),
        check=True,
    )

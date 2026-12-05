"""Fixtures shared by the interactive CLI mode tests."""

from __future__ import annotations

import pytest

from tests.product_space import CLI_MODE_HARNESSES


@pytest.fixture(params=CLI_MODE_HARNESSES)
def cli_harness(request) -> str:
    """Every harness with a CLI mode launch: a test that takes this runs once on each."""
    return request.param

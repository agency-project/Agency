"""The packages baked into every sandbox cover what the harnesses import."""

from __future__ import annotations

from agency.harness.adapters.native import NATIVE_REQUIRED_PACKAGES
from agency.harness.daemon import _REQUIRED_HARNESS_PACKAGES
from agency.sandbox.sandbox_tools import SANDBOX_PYTHON_PACKAGES


def test_every_package_the_daemon_requires_is_baked_into_the_sandbox():
    assert set(_REQUIRED_HARNESS_PACKAGES) <= set(SANDBOX_PYTHON_PACKAGES)


def test_every_package_the_native_harness_requires_is_baked_into_the_sandbox():
    assert set(NATIVE_REQUIRED_PACKAGES) <= set(SANDBOX_PYTHON_PACKAGES)

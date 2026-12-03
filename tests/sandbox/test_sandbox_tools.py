"""The packages baked into every sandbox cover what the harnesses import."""

from __future__ import annotations

import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from agency.harness.adapters.native import NATIVE_REQUIRED_PACKAGES
from agency.harness.daemon import _REQUIRED_HARNESS_PACKAGES
from agency.sandbox.sandbox_tools import SANDBOX_PYTHON_PACKAGES


def _baked_package_names() -> "set[str]":
    return {canonicalize_name(Requirement(r).name) for r in SANDBOX_PYTHON_PACKAGES}


def test_the_baked_packages_are_exactly_the_agency_project_dependencies():
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    declared = tomllib.loads(pyproject.read_text())["project"]["dependencies"]
    assert list(SANDBOX_PYTHON_PACKAGES) == declared


def test_every_package_the_daemon_requires_is_baked_into_the_sandbox():
    required = {canonicalize_name(name) for name in _REQUIRED_HARNESS_PACKAGES}
    assert required <= _baked_package_names()


def test_every_package_the_native_harness_requires_is_baked_into_the_sandbox():
    required = {canonicalize_name(name) for name in NATIVE_REQUIRED_PACKAGES}
    assert required <= _baked_package_names()

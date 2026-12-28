"""The packages baked into every sandbox cover what the harnesses import."""

from __future__ import annotations

import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from agency.harness.adapters.native import NATIVE_REQUIRED_PACKAGES
from agency.engine.harness_daemon_launcher import _REQUIRED_HARNESS_PACKAGES
from agency.sandbox.sandbox_tools import (
    SANDBOX_PYTHON_PACKAGES,
    SANDBOX_PYTHON_PACKAGES_ENV_VAR,
    _locked_runtime_requirements,
    _sandbox_python_packages,
)


def _baked_package_names() -> "set[str]":
    return {canonicalize_name(Requirement(r).name) for r in SANDBOX_PYTHON_PACKAGES}


def test_every_agency_project_dependency_is_baked():
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    declared = tomllib.loads(pyproject.read_text())["project"]["dependencies"]
    assert {canonicalize_name(Requirement(r).name) for r in declared} <= _baked_package_names()


def test_every_baked_package_is_pinned_to_its_version_in_uv_lock():
    lock = tomllib.loads((Path(__file__).resolve().parents[2] / "uv.lock").read_text())
    locked = {canonicalize_name(package["name"]): package["version"] for package in lock["package"]}
    for requirement in map(Requirement, SANDBOX_PYTHON_PACKAGES):
        assert str(requirement.specifier) == f"=={locked[canonicalize_name(requirement.name)]}"


def test_a_package_needed_only_on_some_platforms_keeps_its_condition():
    lock = {
        "package": [
            {"name": "agency", "version": "0", "dependencies": [{"name": "click"}]},
            {
                "name": "click",
                "version": "8.0",
                "dependencies": [{"name": "colorama", "marker": "sys_platform == 'win32'"}],
            },
            {"name": "colorama", "version": "0.4"},
        ]
    }
    assert _locked_runtime_requirements(lock) == (
        "click==8.0",
        "colorama==0.4 ; ((sys_platform == 'win32'))",
    )


def test_an_extra_brings_in_its_own_packages_and_is_kept_on_the_requirement():
    lock = {
        "package": [
            {
                "name": "agency",
                "version": "0",
                "dependencies": [{"name": "botocore", "extra": ["crt"]}],
            },
            {
                "name": "botocore",
                "version": "1.0",
                "optional-dependencies": {"crt": [{"name": "awscrt"}]},
            },
            {"name": "awscrt", "version": "0.3"},
        ]
    }
    assert _locked_runtime_requirements(lock) == ("awscrt==0.3", "botocore[crt]==1.0")


def test_the_environment_variable_replaces_the_whole_baked_list():
    environ = {
        SANDBOX_PYTHON_PACKAGES_ENV_VAR: " torch==2.5.1\n numpy  colorama;sys_platform=='win32' "
    }
    assert _sandbox_python_packages(environ) == (
        "torch==2.5.1",
        "numpy",
        "colorama;sys_platform=='win32'",
    )


def test_without_the_environment_variable_the_baked_list_comes_from_uv_lock():
    lock = tomllib.loads((Path(__file__).resolve().parents[2] / "uv.lock").read_text())
    assert _sandbox_python_packages({}) == _locked_runtime_requirements(lock)


def test_a_blank_environment_variable_keeps_the_uv_lock_list():
    assert _sandbox_python_packages({SANDBOX_PYTHON_PACKAGES_ENV_VAR: "  \n"}) == (
        _sandbox_python_packages({})
    )


def test_every_package_the_daemon_requires_is_baked_into_the_sandbox():
    required = {canonicalize_name(name) for name in _REQUIRED_HARNESS_PACKAGES}
    assert required <= _baked_package_names()


def test_every_package_the_native_harness_requires_is_baked_into_the_sandbox():
    required = {canonicalize_name(name) for name in NATIVE_REQUIRED_PACKAGES}
    assert required <= _baked_package_names()

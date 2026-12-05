"""The set of basic tools every sandbox starts with, regardless of backend.

Container backends build their prepared image from this list; the chroot
backend builds its filesystem template from it. Keeping the lists here means
both kinds of sandbox offer the same tooling, and a harness daemon never
needs to pip-install its own Python packages at startup (they are baked in
ahead of time, so the daemon also works when the sandbox has no network).
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

# System packages installed with the base system's own package manager
# (apt for the Debian-family images and filesystem templates in use).
SANDBOX_SYSTEM_PACKAGES = (
    "ca-certificates",
    "curl",
    "git",
    "procps",
    "libseccomp2",
    "libstdc++6",
)


def _agency_file(packaged_name: str, checkout_name: str) -> Path:
    """A file Agency ships beside its code: a wheel carries a copy, a source checkout the original."""
    here = Path(__file__).resolve()
    for path in (here.parents[1] / "harness" / packaged_name, here.parents[2] / checkout_name):
        if path.is_file():
            return path
    raise RuntimeError(f"Agency's {checkout_name} was not found")


def _locked_runtime_requirements(lock: dict) -> "tuple[str, ...]":
    """Every package Agency needs at runtime, pinned to its version in ``uv.lock``.

    Indirect packages are included, and a package needed only on some platforms or
    Python versions keeps that condition as a marker, for pip to evaluate in the sandbox."""
    packages = {package["name"]: package for package in lock["package"]}
    if "agency" not in packages:
        raise RuntimeError("uv.lock has no entry for agency itself")
    # Per package: the extras requested of it, and the markers along each path to it.
    extras: "dict[str, set[str]]" = {}
    paths: "dict[str, set[tuple[str, ...]]]" = {}
    pending = [(dependency, ()) for dependency in packages["agency"].get("dependencies", [])]
    while pending:
        dependency, conditions = pending.pop()
        name = dependency["name"]
        if dependency.get("marker"):
            conditions = tuple(sorted({*conditions, dependency["marker"]}))
        requested = set(dependency.get("extra", []))
        if conditions in paths.get(name, set()) and requested <= extras.get(name, set()):
            continue
        paths.setdefault(name, set()).add(conditions)
        extras.setdefault(name, set()).update(requested)
        package = packages[name]
        edges = list(package.get("dependencies", []))
        for extra in extras[name]:
            edges += package.get("optional-dependencies", {}).get(extra, [])
        pending += [(edge, conditions) for edge in edges]
    requirements = []
    for name in sorted(paths):
        requirement = name
        if extras[name]:
            requirement += "[" + ",".join(sorted(extras[name])) + "]"
        requirement += "==" + packages[name]["version"]
        if () not in paths[name]:
            requirement += " ; " + " or ".join(
                "(" + " and ".join(f"({marker})" for marker in path) + ")"
                for path in sorted(paths[name])
            )
        requirements.append(requirement)
    return tuple(requirements)


SANDBOX_PYTHON_PACKAGES_ENV_VAR = "AGENCY_SANDBOX_PYTHON_PACKAGES"


def _sandbox_python_packages(environ) -> "tuple[str, ...]":
    """The Python packages to bake into every sandbox.

    *environ*'s ``AGENCY_SANDBOX_PYTHON_PACKAGES``, when set and not blank, replaces the
    whole list: whitespace-separated pip requirement strings, so a requirement with an
    environment marker is written without spaces. Otherwise the list is everything Agency
    itself needs at runtime, at the exact versions in uv.lock."""
    override = environ.get(SANDBOX_PYTHON_PACKAGES_ENV_VAR, "").split()
    if override:
        return tuple(override)
    return _locked_runtime_requirements(
        tomllib.loads(_agency_file("_uv.lock", "uv.lock").read_text())
    )


# Python packages baked into every sandbox (see _sandbox_python_packages()), read
# once per process. Entries are pip requirement strings, not bare names, and must be
# shell-quoted when placed on a command line.
SANDBOX_PYTHON_PACKAGES = _sandbox_python_packages(os.environ)

__all__ = ["SANDBOX_SYSTEM_PACKAGES", "SANDBOX_PYTHON_PACKAGES", "SANDBOX_PYTHON_PACKAGES_ENV_VAR"]

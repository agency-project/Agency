"""The set of basic tools every sandbox starts with, regardless of backend.

Container backends build their prepared image from this list; the chroot
backend builds its filesystem template from it. Keeping the lists here means
both kinds of sandbox offer the same tooling, and a harness daemon never
needs to pip-install its own Python packages at startup (they are baked in
ahead of time, so the daemon also works when the sandbox has no network).
"""

from __future__ import annotations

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


def _agency_project_dependencies() -> "tuple[str, ...]":
    """The requirement strings of ``[project].dependencies`` in Agency's own
    ``pyproject.toml``, exactly as written there (version specifiers and
    extras included)."""
    # A wheel carries a copy of pyproject.toml; a source checkout has it at the root.
    here = Path(__file__).resolve()
    for path in (
        here.parents[1] / "harness" / "_pyproject.toml",
        here.parents[2] / "pyproject.toml",
    ):
        try:
            project = tomllib.loads(path.read_text()).get("project", {})
        except (OSError, tomllib.TOMLDecodeError):
            continue
        if project.get("name") == "agency" and project.get("dependencies"):
            return tuple(str(requirement) for requirement in project["dependencies"])
    raise RuntimeError("[project].dependencies is missing from Agency's pyproject.toml")


# Python packages baked into every sandbox: everything Agency itself depends
# on, so a new dependency in pyproject.toml is baked in without editing this
# module. Entries are pip requirement strings, not bare names, and must be
# shell-quoted when placed on a command line.
SANDBOX_PYTHON_PACKAGES = _agency_project_dependencies()

__all__ = ["SANDBOX_SYSTEM_PACKAGES", "SANDBOX_PYTHON_PACKAGES"]

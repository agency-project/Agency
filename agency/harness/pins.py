"""The harness CLI versions Agency is verified with, and where it keeps them.

``[tool.agency.harnesses]`` in ``pyproject.toml`` names one version per
external harness. ``agency install-harnesses`` (``harness/install.py``) puts
exactly those versions under ``harness_home()``, and Agency runs the binaries
from there unless ``harness_adapter.binary_path`` names another one. Whichever
binary is used must report the pinned version (``executable.py``).
"""

from __future__ import annotations

import os
import platform
import re
import tomllib
from functools import cache
from pathlib import Path

_OS_BY_SYSTEM = {"linux": "linux", "darwin": "darwin"}
_ARCH_BY_MACHINE = {
    "x86_64": "x64",
    "amd64": "x64",
    "x64": "x64",
    "aarch64": "arm64",
    "arm64": "arm64",
}
_CODEX_TARGET_TRIPLES = {
    ("linux", "x64"): "x86_64-unknown-linux-musl",
    ("linux", "arm64"): "aarch64-unknown-linux-musl",
    ("darwin", "arm64"): "aarch64-apple-darwin",
    ("darwin", "x64"): "x86_64-apple-darwin",
}
_STATIC_BINARY_RELPATH = {
    "antigravity": "antigravity",
    "claude_code": "package/claude",
    "grok": "grok",
    "kimi": "kimi",
    "opencode": "package/bin/opencode",
}


def host_target() -> "tuple[str, str] | None":
    """Return ``(os_name, arch)`` for supported Unix hosts, or None."""
    return platform_target(platform.system(), platform.machine())


def platform_target(system: str, machine: str) -> tuple[str, str] | None:
    os_name = _OS_BY_SYSTEM.get(system.lower())
    arch = _ARCH_BY_MACHINE.get(machine.lower())
    return (os_name, arch) if os_name and arch else None


def binary_relpath(harness: str, target: "tuple[str, str] | None" = None) -> str:
    """Relative path of *harness*'s executable inside its install directory."""
    if harness == "codex":
        resolved = target or host_target() or ("linux", "x64")
        triple = _CODEX_TARGET_TRIPLES.get(resolved, _CODEX_TARGET_TRIPLES[("linux", "x64")])
        return f"package/vendor/{triple}/bin/codex"
    return _STATIC_BINARY_RELPATH[harness]


# Where each harness's executable lies inside its install directory on this host.
BINARY_RELPATH = {
    harness: binary_relpath(harness)
    for harness in ("antigravity", "claude_code", "codex", "grok", "kimi", "opencode")
}

HOME_ENV = "AGENCY_HARNESS_HOME"


class HarnessNotInstalled(FileNotFoundError):
    """The pinned version of a harness is not in the agency-managed location."""


@cache
def harness_pins() -> "dict[str, str]":
    """Harness name -> pinned version, from ``[tool.agency.harnesses]``."""
    # A wheel carries a copy of pyproject.toml; a source checkout has it at the root.
    here = Path(__file__).resolve()
    for path in (here.with_name("_pyproject.toml"), here.parents[2] / "pyproject.toml"):
        try:
            data = tomllib.loads(path.read_text())
        except (OSError, tomllib.TOMLDecodeError):
            continue
        pins = data.get("tool", {}).get("agency", {}).get("harnesses")
        if data.get("project", {}).get("name") == "agency" and pins:
            return {str(name): str(version) for name, version in pins.items()}
    raise RuntimeError("[tool.agency.harnesses] is missing from Agency's pyproject.toml")


def harness_home() -> Path:
    """The directory holding the managed installs (``$AGENCY_HARNESS_HOME``,
    else ``~/.agency/harnesses``)."""
    return Path(os.environ.get(HOME_ENV) or Path.home() / ".agency" / "harnesses")


def install_dir(
    harness: str, home: Path | None = None, *, target: tuple[str, str] | None = None
) -> Path:
    resolved = target or host_target()
    if resolved not in _CODEX_TARGET_TRIPLES:
        raise ValueError(f"Unsupported harness installation target {resolved!r}")
    return (home or harness_home()) / "-".join(resolved) / f"{harness}-{harness_pins()[harness]}"


def managed_binary(
    harness: str, home: Path | None = None, *, target: tuple[str, str] | None = None
) -> Path | None:
    """Find the pinned executable for the environment that will run it."""
    resolved = target or host_target()
    if resolved is None or harness not in BINARY_RELPATH or harness not in harness_pins():
        return None
    relpath = binary_relpath(harness, resolved)
    binary = install_dir(harness, home, target=resolved) / relpath
    if binary.is_file() and os.access(binary, os.X_OK):
        return binary
    # The released layout predates other targets and contained Linux x86-64 binaries.
    if resolved == ("linux", "x64"):
        legacy = (home or harness_home()) / f"{harness}-{harness_pins()[harness]}" / relpath
        if legacy.is_file() and os.access(legacy, os.X_OK):
            return legacy
    return None


def reports_version(output: str, version: str) -> bool:
    """Whether the ``--version`` output of a harness names exactly *version*
    (``1.0.7`` is not ``1.0.77``)."""
    return re.search(rf"(?<![\d.]){re.escape(version)}(?![\d]|\.\d)", output) is not None

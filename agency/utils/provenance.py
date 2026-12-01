"""Run provenance: the software identity recorded with every agent run.

The data logger's ``agent_created`` event carries this alongside its config
snapshot so a recorded database answers "what produced this?" months later:
which agency version (and, for a source checkout, which commit), which Python,
and which version of each external harness binary the run was verified
against. Replay-based tests compare a recording's provenance against the
current environment and warn on mismatch -- a recording made against one
harness version can behave very differently when replayed under another (the
request pattern changes; positional replay misaligns).

All lookups are best-effort: an installed wheel has no ``.git``, a frozen
binary may be offline, and none of that may ever fail an agent run. Every
function degrades to ``None`` rather than raising.
"""

from __future__ import annotations

import importlib.metadata
import platform
import subprocess
from functools import cache
from pathlib import Path


@cache
def agency_version() -> "str | None":
    """The installed agency distribution's version, or None."""
    try:
        return importlib.metadata.version("agency")
    except importlib.metadata.PackageNotFoundError:
        return None


@cache
def agency_commit() -> "str | None":
    """The git commit of the agency source tree, or None when not a checkout
    (an installed wheel) or git is unavailable. Best-effort by design: provenance
    must never fail a run."""
    try:
        result = subprocess.run(
            ["git", "-C", str(_package_root()), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    commit = result.stdout.strip()
    return commit or None


def _package_root() -> Path:
    return Path(__file__).resolve().parents[1]


def python_version() -> str:
    return platform.python_version()


def harness_binary_version(harness: str, binary_path: "str | None" = None) -> "str | None":
    """What ``binary --version`` prints for *harness*'s resolved binary (first
    line), or None when it cannot run. The same probe every launch path uses
    to verify the pin; auto-update is disabled for it (executable.py)."""
    import os

    from ..harness.executable import _VERSION_PROBE_ENV
    from ..harness.pins import HarnessNotInstalled, managed_binary

    if harness == "native":
        return None
    try:
        binary = Path(binary_path) if binary_path else managed_binary(harness)
    except HarnessNotInstalled:
        return None
    if binary is None:
        return None
    try:
        result = subprocess.run(
            [str(binary), "--version"],
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ, **_VERSION_PROBE_ENV},
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    output = (result.stdout + result.stderr).strip()
    return output.splitlines()[0] if output else None


def provenance(harness: str, binary_path: "str | None" = None) -> dict:
    """The full provenance record for an agent run: software identity plus the
    harness binary's self-reported version. JSON-safe; nothing here is secret."""
    return {
        "agency_version": agency_version(),
        "agency_commit": agency_commit(),
        "python_version": python_version(),
        "harness": harness,
        "harness_binary_version": harness_binary_version(harness, binary_path),
    }

"""CLI mode: the real CLI on the caller's own terminal.

Unlike a managed attempt, nothing here drives the CLI: no prompt is
submitted, no completion is awaited and no PTY is allocated. The daemon
launches the CLI under its tracer with the terminal it inherited and the
attempt lasts until the CLI exits.
"""

from __future__ import annotations

import datetime
import fcntl
import json
import logging
import os
import re
import shlex
import shutil
import sys
import tempfile
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..base import AttemptResult


@dataclass
class CliModeCommand:
    argv: "list[str]"
    env: "dict[str, str]"
    cwd: str
    # Private scratch state for this launch (hook call records, catalogs).
    state_dir: "Path | None" = None
    cleanups: "list[Callable[[], None]]" = field(default_factory=list)

    def cleanup(self) -> None:
        for callback in reversed(self.cleanups):
            callback()
        if self.state_dir is not None:
            shutil.rmtree(self.state_dir, ignore_errors=True)


@dataclass
class CliModeOverlay:
    """What one harness adds to the caller's own CLI setup: arguments placed
    before the caller's, environment variables, and variables to drop."""

    argv: "list[str]" = field(default_factory=list)
    env: "dict[str, str]" = field(default_factory=dict)
    removed_env: "tuple[str, ...]" = ()
    cleanups: "list[Callable[[], None]]" = field(default_factory=list)


def new_state_dir(prefix: str) -> Path:
    return Path(tempfile.mkdtemp(prefix=prefix))


def permission_hook_command() -> str:
    """The shell command every CLI's tool hook runs: the admission and
    telemetry hook shared by all harnesses."""
    hook_path = Path(__file__).parent.parent.parent / "_harness_permission_hook.py"
    return shlex.join([sys.executable, str(hook_path)])


def tool_hooks(events: "tuple[str, ...]") -> "dict[str, list[dict]]":
    """The permission hook registered for each event, in the matcher-group
    layout Claude Code, Grok and Kimi share."""
    group = {"hooks": [{"type": "command", "command": permission_hook_command()}]}
    return {event: [group] for event in events}


def merged_toml_text(existing_text: str, additions: dict) -> str:
    """*existing_text* with *additions* merged in: tables merge, lists are
    extended and any other value is replaced. Comments in the original are
    not kept."""
    merged = _merge_settings(tomllib.loads(existing_text), additions)
    return "".join(f"{_toml_key(key)} = {_toml_value(value)}\n" for key, value in merged.items())


def _merge_settings(base: dict, additions: dict) -> dict:
    merged = dict(base)
    for key, value in additions.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = _merge_settings(current, value)
        elif isinstance(current, list) and isinstance(value, list):
            merged[key] = [*current, *value]
        else:
            merged[key] = value
    return merged


def _toml_key(key: str) -> str:
    return key if re.fullmatch(r"[A-Za-z0-9_-]+", key) else json.dumps(key)


def _toml_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_toml_key(k)} = {_toml_value(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    return json.dumps(value)


def agency_cli_homes_root() -> Path:
    return Path.home() / ".local" / "share" / "agency" / "cli_homes"


def write_owner_only_file(path: Path, text: str) -> None:
    """Replace *path* with *text* in one step. The file is created owner-only,
    so it is never readable by others, even briefly."""
    pending = path.with_name(f".{path.name}.pending")
    pending.unlink(missing_ok=True)
    descriptor = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        stream.write(text)
    os.replace(pending, path)


def home_with_replaced_files(
    real_home: Path,
    private_home: Path,
    replacements: "dict[str, str]",
    unshared: "tuple[str, ...]" = (),
) -> Path:
    """Bring *private_home*, a CLI home Agency owns, up to date: every entry
    of the caller's *real_home* is linked, so sessions, credentials and caches
    stay shared, except the *unshared* names that would tie the CLI to another
    running instance. *replacements* maps file names to the text they get
    instead, readable only by the owner. Anything else already in *private_home*
    is left as it is."""
    private_home.mkdir(parents=True, exist_ok=True)
    for entry in private_home.iterdir():
        stale = entry.is_symlink() and (
            entry.name in replacements
            or entry.name in unshared
            or not (real_home / entry.name).exists()
        )
        if stale:
            entry.unlink()
    if real_home.is_dir():
        for entry in real_home.iterdir():
            target = private_home / entry.name
            if entry.name in replacements or entry.name in unshared or os.path.lexists(target):
                continue
            target.symlink_to(entry)
    for name, text in replacements.items():
        write_owner_only_file(private_home / name, text)
    return private_home


def cli_home(name: str, state_dir: Path, cleanups: "list[Callable[[], None]]") -> Path:
    """Where a CLI that reads its settings only from its home runs: one
    directory per CLI that outlives the session, so what the CLI keeps there
    persists. Its config.toml holds this session's gateway address, so only
    one session can use it at a time; a concurrent session gets a throwaway
    home inside *state_dir*."""
    root = agency_cli_homes_root()
    root.mkdir(parents=True, exist_ok=True)
    lock = open(root / f"{name}.lock", "w")  # noqa: SIM115
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return state_dir / f"{name}-home"
    cleanups.append(lock.close)
    return root / name


def scrub_secret_at_cleanup(path: Path, secret: str, cleanups: "list[Callable[[], None]]") -> None:
    """Remove *secret* from the file at *path* when the session's cleanups run,
    keeping the rest of the file. Added after the home's lock, it runs before
    the lock is released, so no later session can race it."""

    def scrub() -> None:
        try:
            text = path.read_text()
            if secret and secret in text:
                write_owner_only_file(path, text.replace(secret, ""))
        except FileNotFoundError:
            return
        except OSError as exc:
            logging.getLogger(__name__).warning(
                "Could not remove the session secret from %s: %s", path, type(exc).__name__
            )

    cleanups.append(scrub)


def policy_environment(runtime, state_dir: Path) -> "dict[str, str]":
    """What the permission hook needs to reach this attempt's host services.

    ``AGPOLICY_NATIVE_APPROVALS`` makes an Agency allow silent, so the CLI's
    own approval prompts still decide whether a tool runs."""
    return {
        "AGPOLICY_BASE_URL": runtime.harness_base_url,
        "AGPOLICY_TOKEN": runtime.token,
        "AGPOLICY_STATE_DIR": str(state_dir),
        "AGPOLICY_NATIVE_APPROVALS": "1",
    }


def run_cli_mode_attempt(adapter, runtime) -> AttemptResult:
    from ...ptrace.supervisor import agProxyPtrace

    launch = adapter.prepare_cli_mode(runtime)
    handle = None
    try:
        handle = agProxyPtrace(runtime.agconfig, allow_initial_exec=True).launch(
            launch.argv,
            launch.env,
            cwd=launch.cwd,
            inherit_stdio=True,
            policy=runtime.syscall_policy,
            ag=None,
            on_job_stop=runtime.on_job_stop,
        )
        runtime.register_control_handle(handle)
        # The CLI's own exit ends the session, not the exit of everything it started.
        exit_code = handle.wait_for_root_exit()
    except BaseException:
        if handle is not None:
            handle.close()
        launch.cleanup()
        raise
    leftover_processes = len(handle.pids())
    try:
        # Background processes the CLI left running must not outlive the session.
        handle.close()
    finally:
        launch.cleanup()
    ok = exit_code == 0
    return AttemptResult(
        ok=ok,
        exit_code=exit_code,
        error_message="" if ok else f"{os.path.basename(launch.argv[0])} exited with {exit_code}",
        leftover_processes_killed=leftover_processes,
        launch_files_removed=launch.state_dir is None or not launch.state_dir.exists(),
    )

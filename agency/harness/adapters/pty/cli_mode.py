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
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..._native_hooks import resolve_supervision_mode
from ...terminal import InheritedTerminal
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


class _UnsupervisedCliHandle:
    """Control handle for a CLI-mode process launched without ptrace supervision.

    Owns foreground terminal handoff/restoration and process-group termination.
    Process-tree pause/resume and syscall interception are unavailable here.
    """

    def __init__(
        self,
        proc: subprocess.Popen,
        terminal: InheritedTerminal,
        on_job_stop: "Callable[[int], None] | None" = None,
    ) -> None:
        self._proc = proc
        self._terminal = terminal
        self._on_job_stop = on_job_stop
        self._lock = threading.Lock()
        self._finished = threading.Event()
        self._waiting = False
        self._closing = False
        self._returncode: "int | None" = None
        self._terminal_restored = False

    @classmethod
    def launch(
        cls,
        argv: "list[str]",
        env: "dict[str, str]",
        *,
        cwd: str,
        on_job_stop: "Callable[[int], None] | None" = None,
    ) -> "_UnsupervisedCliHandle":
        terminal = InheritedTerminal()
        proc = None
        try:
            proc = subprocess.Popen(argv, env=env, cwd=cwd, process_group=0)
            terminal.claim(proc.pid)
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGCONT)
            return cls(proc, terminal, on_job_stop=on_job_stop)
        except BaseException:
            if proc is not None and proc.poll() is None:
                with suppress(ProcessLookupError, PermissionError):
                    os.killpg(proc.pid, signal.SIGKILL)
                with suppress(OSError):
                    proc.wait(timeout=5)
            terminal.restore()
            raise

    @property
    def root_pid(self) -> int:
        return self._proc.pid

    @property
    def returncode(self) -> "int | None":
        with self._lock:
            return self._returncode

    def _signal_group(self, sig: int) -> None:
        pid = self._proc.pid
        try:
            os.killpg(pid, sig)
        except (ProcessLookupError, PermissionError):
            with suppress(ProcessLookupError, PermissionError):
                os.kill(pid, sig)

    def terminate(self) -> None:
        self._signal_group(signal.SIGTERM)

    def kill(self) -> None:
        self._signal_group(signal.SIGKILL)

    def pause(self) -> None:
        raise NotImplementedError(
            "process-tree pause is unavailable when ptrace supervision is disabled"
        )

    def resume(self) -> None:
        raise NotImplementedError(
            "process-tree resume is unavailable when ptrace supervision is disabled"
        )

    def wait_paused(self, timeout: "float | None" = None) -> bool:
        raise NotImplementedError(
            "process-tree pause is unavailable when ptrace supervision is disabled"
        )

    def suspend_terminal(self) -> None:
        self._terminal.suspend(self._proc.pid)

    def _control_snapshot(self) -> dict:
        with self._lock:
            if self._returncode is not None:
                return {
                    "local_state": "exited",
                    "task_count": 0,
                    "returncode": self._returncode,
                }
        return {"local_state": "continued", "task_count": 1}

    def wait(self, timeout: "float | None" = None) -> "tuple[str, str, int]":
        with self._lock:
            if self._returncode is not None:
                return "", "", self._returncode
            if self._closing:
                already_closing = True
            else:
                already_closing = False
                self._waiting = True
        if already_closing:
            if not self._finished.wait(timeout=timeout):
                raise TimeoutError("unsupervised CLI process did not exit within timeout")
            with self._lock:
                return "", "", self._returncode if self._returncode is not None else -signal.SIGKILL

        pid = self._proc.pid
        flags = os.WUNTRACED if self._on_job_stop is not None else 0
        code = -signal.SIGKILL
        try:
            while True:
                try:
                    _got, status = os.waitpid(pid, flags)
                except InterruptedError:
                    continue
                except ChildProcessError:
                    with self._lock:
                        code = self._returncode if self._returncode is not None else 0
                    break
                if os.WIFSTOPPED(status):
                    if self._on_job_stop is not None:
                        self._on_job_stop(os.WSTOPSIG(status))
                    continue
                if os.WIFEXITED(status):
                    code = os.WEXITSTATUS(status)
                    break
                if os.WIFSIGNALED(status):
                    code = -os.WTERMSIG(status)
                    break
        finally:
            with self._lock:
                self._waiting = False
                if self._returncode is None:
                    self._returncode = code
                else:
                    code = self._returncode
                self._proc.returncode = code
                self._finished.set()
        return "", "", code

    def _reap(self, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        pid = self._proc.pid
        while time.monotonic() < deadline:
            try:
                got, status = os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                with self._lock:
                    if self._returncode is None:
                        self._returncode = (
                            self._proc.returncode
                            if self._proc.returncode is not None
                            else -signal.SIGKILL
                        )
                    self._finished.set()
                break
            if got == pid and (os.WIFEXITED(status) or os.WIFSIGNALED(status)):
                code = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -os.WTERMSIG(status)
                with self._lock:
                    self._returncode = code
                    self._proc.returncode = code
                    self._finished.set()
                break
            time.sleep(0.01)

    def close(self) -> None:
        with self._lock:
            self._closing = True
            waiting = self._waiting
            finished = self._finished.is_set()
        self.kill()
        try:
            if not finished:
                if waiting:
                    self._finished.wait(timeout=10)
                else:
                    self._reap(timeout=10)
        finally:
            if not self._terminal_restored:
                self._terminal_restored = True
                self._terminal.restore()


def run_cli_mode_attempt(adapter, runtime) -> AttemptResult:
    mode = resolve_supervision_mode(runtime.agconfig)
    launch = adapter.prepare_cli_mode(runtime)
    handle = None
    try:
        if mode == "native_hooks":
            handle = _UnsupervisedCliHandle.launch(
                launch.argv,
                launch.env,
                cwd=launch.cwd,
                on_job_stop=runtime.on_job_stop,
            )
        else:
            from ...ptrace.supervisor import agProxyPtrace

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

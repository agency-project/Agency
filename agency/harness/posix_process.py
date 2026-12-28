"""Launch a harness in its own POSIX process group."""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from contextlib import suppress
from typing import Callable

from .terminal import InheritedTerminal


class PosixProcess:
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
        inherit_stdio: bool = True,
        policy=None,
        ag=None,
        stdin_data: bytes | None = None,
        pty_size: tuple[int, int] | None = None,
    ) -> "PosixProcess":
        if not inherit_stdio or stdin_data is not None or pty_size is not None:
            raise NotImplementedError("This supervisor only supports inherited terminals")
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

    def wait_for_root_exit(self, timeout: float | None = None) -> int | None:
        return self.wait(timeout)[2]

    def pids(self) -> set[int]:
        return {self.root_pid} if self.returncode is None else set()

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

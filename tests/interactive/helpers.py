"""Stand-ins for the real CLIs and a pseudo-terminal to run `agency` on."""

from __future__ import annotations

import os
import pty
import select
import signal
import socket
import sys
import time
from pathlib import Path

from agency.harness.pins import harness_pins

REPO = Path(__file__).resolve().parents[2]

# What the stand-in does after printing its banner: read one line, answer it,
# exit with 7. It records how it was launched in $FAKE_OUT.
_BODY = r"""
import json, os, sys
out = os.environ.get("FAKE_OUT")
if out:
    with open(out, "w") as f:
        json.dump({"argv": sys.argv[1:], "cwd": os.getcwd(), "tty": [os.isatty(0), os.isatty(1)],
                   "pid": os.getpid(), "parent": os.getppid(), "env": dict(os.environ)}, f)
os.write(1, b"FAKE-CLI-READY\r\n")
line = sys.stdin.readline()
os.write(1, ("GOT:" + line.strip() + "\r\n").encode())
raise SystemExit(7)
"""


def write_fake_cli(path: Path, harness: str, *, daemon_option: bool = True) -> Path:
    """A stand-in for *harness*'s CLI that reports its pinned version, so the
    install check passes, and otherwise runs the body above."""
    version = f"{harness} {harness_pins()[harness]}"
    help_text = "usage: cli\n  --no-daemon" if daemon_option else "usage: cli"
    path.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        f"if '--version' in sys.argv: print({version!r}); raise SystemExit(0)\n"
        f"if '--help' in sys.argv: print({help_text!r}); raise SystemExit(0)\n" + _BODY
    )
    path.chmod(0o755)
    return path


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def run_on_terminal(argv, *, cwd, env, answer: bytes = b"hello\r", timeout=120.0, terminate=False):
    """Run *argv* with a pseudo-terminal as its terminal. Returns what the
    terminal showed and the exit status."""
    pid, fd = pty.fork()
    if pid == 0:
        os.chdir(cwd)
        os.execvpe(argv[0], argv, env)
    shown = b""
    answered = False
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        ready, _, _ = select.select([fd], [], [], 1)
        if ready:
            try:
                data = os.read(fd, 4096)
            except OSError:
                break
            if not data:
                break
            shown += data
            if b"FAKE-CLI-READY" in shown and not answered:
                if terminate:
                    os.kill(pid, signal.SIGTERM)
                else:
                    os.write(fd, answer)
                answered = True
    else:
        os.kill(pid, 9)
    _, status = os.waitpid(pid, 0)
    os.close(fd)
    return shown, os.waitstatus_to_exitcode(status)


def agency_command(*arguments: str) -> "list[str]":
    return [sys.executable, "-m", "agency.cli", *arguments]


def agency_environment(home: Path, **extra) -> "dict[str, str]":
    # The caller's own CLI settings must not reach the session under test.
    env = {
        k: v
        for k, v in os.environ.items()
        if k != "AGENCY_API_KEY_INPUT"
        and not k.startswith(
            ("OPENAI", "ANTHROPIC", "CODEX", "AGPOLICY", "XAI", "GROK", "KIMI", "OPENCODE")
        )
    }
    env.update(HOME=str(home), PYTHONPATH=str(REPO), **extra)
    return env


def run_with_keyboard_stop(argv, *, cwd, env, timeout=120.0):
    """Like `run_on_terminal`, but presses Ctrl-Z once the CLI is up, checks the
    session's whole job stopped, then continues it the way a shell's `fg` does.
    Returns (shown, exit status, stopped_signal)."""
    pid, fd = pty.fork()
    if pid == 0:
        os.chdir(cwd)
        os.execvpe(argv[0], argv, env)
    shown = b""
    phase = "boot"
    stopped_signal = None
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        ready, _, _ = select.select([fd], [], [], 0.2)
        if ready:
            try:
                data = os.read(fd, 4096)
            except OSError:
                data = b""
            if not data:
                _, status = os.waitpid(pid, 0)
                os.close(fd)
                return shown, os.waitstatus_to_exitcode(status), stopped_signal
            shown += data
            if phase == "boot" and b"FAKE-CLI-READY" in shown:
                os.write(fd, b"\x1a")
                phase = "stopping"
        done, status = os.waitpid(pid, os.WNOHANG | os.WUNTRACED)
        if done and os.WIFSTOPPED(status) and phase == "stopping":
            stopped_signal = os.WSTOPSIG(status)
            os.killpg(pid, signal.SIGCONT)
            os.write(fd, b"hello\r")
            phase = "continued"
        elif done and not os.WIFSTOPPED(status):
            os.close(fd)
            return shown, os.waitstatus_to_exitcode(status), stopped_signal
    os.kill(pid, 9)
    os.waitpid(pid, 0)
    os.close(fd)
    raise TimeoutError(f"phase={phase} shown={shown!r}")

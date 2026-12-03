"""Run `agency <cli>` the way a user does -- on a pseudo-terminal, in a project
directory, with a home directory of its own -- and read back what happened.

A temporary home keeps the tester's real CLI settings, logins and sessions
out of every run; the harness binaries are the pinned installs, passed by path
because the temporary home has no managed installs.
"""

from __future__ import annotations

import json
import os
import pty
import select
import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from agency.harness.pins import managed_binary
from tests.cli_live.launch_agency import ARGUMENTS_VARIABLE, OVERRIDES_VARIABLE

REPO = Path(__file__).resolve().parents[2]

# agency command name -> the harness name pinned installs are keyed by.
HARNESS_OF_COMMAND = {
    "claude": "claude_code",
    "codex": "codex",
    "grok": "grok",
    "kimi": "kimi",
    "opencode": "opencode",
}

# What the CLIs ask a terminal before drawing; an unanswered query stalls some.
_TERMINAL_QUERIES = (
    (b"\x1b[>0q", b"\x1bP>|xterm(388)\x1b\\"),
    (b"\x1b[?u", b"\x1b[?0u"),
    (b"\x1b[c", b"\x1b[?62;c"),
    (b"\x1b[5n", b"\x1b[0n"),
    (b"\x1b[6n", b"\x1b[1;1R"),
)


@dataclass
class Outcome:
    exit_status: int
    terminal_output: str
    home: Path
    project: Path
    timed_out: bool = False

    def run_directories(self) -> "list[Path]":
        root = self.home / ".local" / "share" / "agency" / "runs"
        return sorted(root.glob("*")) if root.is_dir() else []

    def interactive_logs(self) -> "list[Path]":
        return [
            path
            for run in self.run_directories()
            for path in (run / "logs").glob("interactive-*.log")
        ]

    def data_logger_databases(self) -> "list[Path]":
        return [
            path for run in self.run_directories() for path in (run / "logs").glob("*_data.sqlite3")
        ]

    def model_exchanges(self) -> "list[dict]":
        """Every model reply the host recorded: the model that answered and the
        provider's usage."""
        exchanges: "list[dict]" = []
        for database in self.data_logger_databases():
            with sqlite3.connect(database) as connection:
                rows = connection.execute(
                    "SELECT b.payload FROM exchanges e "
                    "JOIN exchange_chain ec ON ec.call_label = e.call_label "
                    "JOIN message_block_lookup b ON b.hash = ec.hash "
                    "WHERE e.type = 'llm_block'"
                ).fetchall()
            for (payload,) in rows:
                block = json.loads(payload)
                if block.get("type") != "metadata":
                    continue
                chunks = [item for item in block.get("data", []) if "raw_chunk" in item]
                models = [item["raw_chunk"].get("model") for item in chunks]
                exchanges.append(
                    {
                        "model": next((model for model in models if model), None),
                        "usage": block.get("usage") or {},
                    }
                )
        return exchanges


def pinned_binary(command: str) -> "str | None":
    path = managed_binary(HARNESS_OF_COMMAND[command])
    return str(path) if path is not None else None


def prepared_home(base: Path) -> Path:
    home = base / "home"
    home.mkdir(parents=True, exist_ok=True)
    return home


def agency_environment(home: Path, arguments: "list[str]", overrides: dict) -> "dict[str, str]":
    environment = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(
            ("ANTHROPIC", "CODEX", "AGPOLICY", "AGENCY", "XAI", "KIMI", "OPENCODE")
        )
    }
    environment.update(
        HOME=str(home),
        PYTHONPATH=str(REPO),
        TERM="xterm-256color",
        **{
            ARGUMENTS_VARIABLE: json.dumps(arguments),
            OVERRIDES_VARIABLE: json.dumps(overrides),
        },
    )
    return environment


def run_on_pseudo_terminal(
    argv: "list[str]", environment: "dict[str, str]", cwd: Path, *, timeout_s: float
) -> "tuple[int, str, bool]":
    """Run *argv* with a pseudo-terminal as its terminal until it exits,
    answering the terminal queries CLIs send. Returns the exit status, what
    the terminal showed and whether the run had to be killed at the timeout."""
    pid, terminal = pty.fork()
    if pid == 0:
        os.chdir(cwd)
        os.execvpe(argv[0], argv, environment)
    shown = b""
    timed_out = False
    deadline = time.monotonic() + timeout_s
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            os.kill(pid, 9)
            timed_out = True
            break
        ready, _, _ = select.select([terminal], [], [], min(remaining, 5.0))
        if not ready:
            continue
        try:
            data = os.read(terminal, 65536)
        except OSError:
            break
        if not data:
            break
        shown += data
        for query, reply in _TERMINAL_QUERIES:
            if query in data:
                os.write(terminal, reply)
    _, status = os.waitpid(pid, 0)
    os.close(terminal)
    return (
        os.waitstatus_to_exitcode(status),
        shown.decode("utf-8", errors="replace"),
        timed_out,
    )


def run_agency(
    command: str,
    cli_arguments: "list[str]",
    *,
    project: Path,
    home: Path,
    overrides: dict,
    agency_options: "list[str] | None" = None,
    timeout_s: float = 300.0,
) -> Outcome:
    """`agency [options] <command> <cli_arguments>` on a pseudo-terminal until
    it exits. Returns what the terminal showed and the exit status."""
    binary = pinned_binary(command)
    arguments = [
        f"--cwd={project}",
        f"--harnessadapterconfig.binary_path={binary}",
        *(agency_options or []),
        command,
        *cli_arguments,
    ]
    argv = [sys.executable, str(Path(__file__).parent / "launch_agency.py")]
    environment = agency_environment(home, arguments, overrides)
    exit_status, shown, timed_out = run_on_pseudo_terminal(
        argv, environment, project, timeout_s=timeout_s
    )
    return Outcome(
        exit_status=exit_status,
        terminal_output=shown,
        home=home,
        project=project,
        timed_out=timed_out,
    )

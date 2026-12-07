"""Exec commands in the sandbox through the harness daemon.

The host sends a command over the daemon's Unix socket instead of starting a process through
the container runtime's own daemon. This module holds what both sides share (the token header,
the bound on recorded output, the record of one command) and the daemon's side: the runner, the
service that runs commands on its own worker threads, and the check that keeps a traced process
from reaching the socket.

It imports the standard library only, so the daemon and the host can both load it cheaply.
"""

from __future__ import annotations

import base64
import concurrent.futures
import hmac
import os
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from typing import Callable, Mapping

EXEC_TOKEN_HEADER = "X-Agency-Exec-Token"
SANDBOX_EXEC_EVENT_TYPE = "sandbox_exec"
TRANSPORT_HARNESS_DAEMON = "harness_daemon"

# The daemon is started through a shell that replaces PATH and PYTHONPATH; the launch records the
# originals under these names so a command run by the daemon sees what a fresh exec would.
ORIGINAL_PATH_VARIABLE = "AGENCY_EXEC_ORIGINAL_PATH"
ORIGINAL_PYTHONPATH_VARIABLE = "AGENCY_EXEC_ORIGINAL_PYTHONPATH"

# Commands the daemon runs at the same time; a request over the limit waits for a free worker.
MAXIMUM_CONCURRENT_COMMANDS = 16
# What a killed command's output collection may take before it is abandoned.
_AFTER_KILL_COLLECTION_TIMEOUT_S = 5.0
_REPORT_ATTEMPTS = 3
_REPORT_THREADS = 2

COMMAND_START_FAILURE_RETURN_CODE = 126


def bounded_output(data: bytes, maximum_bytes: int) -> dict:
    """The part of *data* to record: at most *maximum_bytes* of it, followed by a marker that names
    the bytes cut and the full size when it was cut, with both numbers also as fields."""
    total = len(data)
    kept = data[: max(0, maximum_bytes)]
    text = kept.decode("utf-8", errors="replace")
    cut = total - len(kept)
    if cut > 0:
        text += f"\n[output cut: {cut} of {total} bytes not recorded]"
    return {"output": text, "output_total_bytes": total, "output_truncated_bytes": cut}


def build_exec_record(
    *,
    exec_id: str,
    command: str,
    workdir: str,
    shell: str,
    returncode: int,
    started_at: float,
    duration_s: float,
    transport: str,
    output: bytes,
    maximum_output_bytes: int,
    stdin_bytes: int,
    timeout_s: "float | int | None",
) -> dict:
    """The record of one command, as the data log holds it. The command is bounded like the
    output; input fed to the command is only counted."""
    bounded_command = bounded_output(
        command.encode("utf-8", errors="replace"), maximum_output_bytes
    )
    return {
        "exec_id": exec_id,
        "command": bounded_command["output"],
        "command_total_bytes": bounded_command["output_total_bytes"],
        "workdir": workdir,
        "shell": shell,
        "returncode": returncode,
        "started_at": started_at,
        "duration_s": duration_s,
        "transport": transport,
        "stdin_bytes": stdin_bytes,
        "timeout_s": timeout_s,
        **bounded_output(output, maximum_output_bytes),
    }


def output_before_marker(output: bytes, marker: "str | None") -> bytes:
    """*output* up to the last *marker*, which the caller's wrapper script appends after the
    command's own output; all of it when there is no marker or none is found."""
    if not marker:
        return output
    position = output.rfind(marker.encode("utf-8", errors="replace"))
    return output if position < 0 else output[:position]


def exec_environment(base: Mapping[str, str]) -> "dict[str, str]":
    """*base* (the daemon's environment) with PATH and PYTHONPATH as they were before the daemon's
    launch changed them, and the launch's own bookkeeping variables removed."""
    environment = {
        key: value
        for key, value in base.items()
        if key not in (ORIGINAL_PATH_VARIABLE, ORIGINAL_PYTHONPATH_VARIABLE)
    }
    if ORIGINAL_PATH_VARIABLE in base:
        environment["PATH"] = base[ORIGINAL_PATH_VARIABLE]
    if ORIGINAL_PYTHONPATH_VARIABLE in base:
        environment["PYTHONPATH"] = base[ORIGINAL_PYTHONPATH_VARIABLE]
    elif ORIGINAL_PATH_VARIABLE in base:
        environment.pop("PYTHONPATH", None)
    return environment


@dataclass
class CommandOutcome:
    output: bytes
    returncode: int
    process_group: "int | None"


def run_command(
    command: str,
    workdir: str,
    shell: str,
    timeout_s: "float | int",
    stdin: "bytes | None",
    environment: Mapping[str, str],
) -> CommandOutcome:
    """Run ``shell -c command`` in *workdir* and return its stdout followed by its stderr, as the
    container runtime's exec returns them. A command over *timeout_s* has its process group
    killed and reports the same timeout message and status -1 as the other transports."""
    try:
        process = subprocess.Popen(
            [shell, "-c", command],
            cwd=workdir,
            env=dict(environment),
            stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
    except OSError as error:
        message = f"cannot start {shell!r} in {workdir!r}: {error}"
        return CommandOutcome(message.encode(), COMMAND_START_FAILURE_RETURN_CODE, None)
    group = process.pid
    try:
        stdout, stderr = process.communicate(input=stdin, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            process.communicate(timeout=_AFTER_KILL_COLLECTION_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            for stream in (process.stdout, process.stderr, process.stdin):
                if stream is not None:
                    stream.close()
        return CommandOutcome(f"Command timed out after {timeout_s}s".encode(), -1, group)
    return CommandOutcome(stdout + stderr, process.returncode, group)


class ExecService:
    """Runs commands for the host on worker threads of its own and reports each one.

    *report* receives the record of every command after it ran, on a separate thread; a report
    that fails is retried a few times and then dropped, and never reaches the command's result.
    """

    def __init__(
        self,
        token: str,
        report: "Callable[[dict], None] | None",
        *,
        maximum_output_bytes: int,
        environment: "Callable[[], Mapping[str, str]]" = lambda: os.environ,
    ) -> None:
        self._token = token
        self._report = report
        self._maximum_output_bytes = maximum_output_bytes
        self._environment = environment
        self.workers = concurrent.futures.ThreadPoolExecutor(
            max_workers=MAXIMUM_CONCURRENT_COMMANDS, thread_name_prefix="sandbox-exec"
        )
        self._report_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=_REPORT_THREADS, thread_name_prefix="sandbox-exec-report"
        )

    def token_matches(self, candidate: "str | None") -> bool:
        if not isinstance(candidate, str) or not candidate:
            return False
        try:
            return hmac.compare_digest(self._token.encode(), candidate.encode())
        except UnicodeEncodeError:
            return False

    def run(self, request: dict) -> dict:
        """Run the command *request* names and return the response body. Runs on a worker thread."""
        command = request["command"]
        workdir = request["workdir"]
        shell = request["shell"]
        timeout_s = request["timeout_s"]
        stdin = (
            base64.b64decode(request["stdin_b64"]) if request.get("stdin_b64") is not None else None
        )
        started_at = time.time()
        started = time.monotonic()
        outcome = run_command(
            command, workdir, shell, timeout_s, stdin, exec_environment(self._environment())
        )
        duration_s = time.monotonic() - started
        reported_output = output_before_marker(
            outcome.output, request.get("report_output_end_marker")
        )
        self._submit_report(
            build_exec_record(
                exec_id=request.get("exec_id") or uuid.uuid4().hex,
                command=request.get("report_command", command),
                workdir=request.get("report_workdir", workdir),
                shell=shell,
                returncode=outcome.returncode,
                started_at=started_at,
                duration_s=duration_s,
                transport=TRANSPORT_HARNESS_DAEMON,
                output=reported_output,
                maximum_output_bytes=self._maximum_output_bytes,
                stdin_bytes=len(stdin) if stdin is not None else 0,
                timeout_s=timeout_s,
            )
        )
        return {
            "output_b64": base64.b64encode(outcome.output).decode("ascii"),
            "returncode": outcome.returncode,
            "process_group": outcome.process_group,
        }

    def _submit_report(self, record: dict) -> None:
        if self._report is None:
            return
        try:
            self._report_pool.submit(self._deliver_report, record)
        except RuntimeError:
            return  # the pool is shut down with the daemon

    def _deliver_report(self, record: dict) -> None:
        for attempt in range(_REPORT_ATTEMPTS):
            try:
                self._report(record)
                return
            except Exception as error:  # noqa: BLE001 - a lost report never changes a result
                if attempt == _REPORT_ATTEMPTS - 1:
                    print(
                        f"[harness_daemon] WARNING: dropping the report of exec "
                        f"{record.get('exec_id')}: {type(error).__name__}: {error}",
                        file=sys.stderr,
                    )

    def stop(self) -> None:
        self.workers.shutdown(wait=False, cancel_futures=True)
        self._report_pool.shutdown(wait=False)


class ProtectedUnixSockets:
    """The sockets a traced process may not connect to, matched by file identity so that a
    relative path, a symbolic link, a hard link or a bind-mounted copy of the socket is matched
    too."""

    def __init__(self, paths: "list[str]") -> None:
        self._paths = [os.path.normpath(path) for path in paths]

    def covers(self, pid: int, path: "str | None") -> bool:
        if not path or path.startswith("@"):
            return False
        if os.path.normpath(path) in self._paths:
            return True
        candidate = path if os.path.isabs(path) else f"/proc/{pid}/cwd/{path}"
        try:
            target = os.stat(candidate)
        except OSError:
            return False
        for protected in self._paths:
            try:
                identity = os.stat(protected)
            except OSError:
                continue
            if (identity.st_dev, identity.st_ino) == (target.st_dev, target.st_ino):
                return True
        return False


__all__ = [
    "COMMAND_START_FAILURE_RETURN_CODE",
    "CommandOutcome",
    "EXEC_TOKEN_HEADER",
    "ExecService",
    "MAXIMUM_CONCURRENT_COMMANDS",
    "ORIGINAL_PATH_VARIABLE",
    "ORIGINAL_PYTHONPATH_VARIABLE",
    "ProtectedUnixSockets",
    "SANDBOX_EXEC_EVENT_TYPE",
    "TRANSPORT_HARNESS_DAEMON",
    "bounded_output",
    "build_exec_record",
    "exec_environment",
    "output_before_marker",
    "run_command",
]

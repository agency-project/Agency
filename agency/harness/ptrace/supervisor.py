"""Syscall-level supervisor for harness-driven agents.

`agProxyPtrace.launch()` starts a target process the same way a debugger
does -- fork(), the child calls `PTRACE_TRACEME`, installs a seccomp filter
that traps a small set of syscalls (`SECCOMP_RET_TRACE`, not a full deny-by-
default sandbox), then execve()s the real binary. The parent becomes that
process's tracer and, transitively, tracer of everything it forks/execs
(`PTRACE_O_TRACEFORK`/`_VFORK`/`_CLONE`), observing every trapped syscall
before it runs.

This requires no cooperation from the traced binary -- unlike each coding
harness's own hook system (Claude Code's `PreToolUse`, opencode's
`tool.execute.before`, ...), which only fires for calls the harness's own
tool-dispatch code chooses to report.

Linux x86-64 and arm64 (see ptrace/_ctypes_defs.py). The Linux seccomp
stop is required for syscall mediation.
"""

from __future__ import annotations

import ctypes
import errno
import importlib.util
import logging
import os
import platform
import re
import signal
import threading
import time
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from ...configs.agconfig import agconfig as agconfig_cls
from .._syscall_event import agsyscallevent

if TYPE_CHECKING:
    from ...agent import agent
    from ...agpolicy import agpolicy


_ptrace_available_cache: "bool | None" = None
_ptrace_available_lock = threading.Lock()


def _load_tracer_loop(*args, **kwargs):
    """Import the architecture-specific tracer only when a launch begins."""
    from ._tracer_loop import TracerLoop as tracer_loop

    return tracer_loop(*args, **kwargs)


# Kept as a replaceable factory so unit tests can exercise orchestration on
# non-x86 hosts without importing the architecture-specific ctypes module.
TracerLoop = _load_tracer_loop


@dataclass
class _TraceDecision:
    kind: str
    # Duck-typed against _tracer_loop.py's StopDecision, which reads these
    # fields off whatever syscall_hook returns.
    env_overrides: "dict[str, str] | None" = None
    call_id: "str | None" = None
    gpu_state: "str | None" = None
    hidden_devices: "list[str] | None" = None


def _host_supports_ptrace_prereqs() -> bool:
    import sys

    return (
        sys.platform.startswith("linux")
        and platform.machine().lower() in ("x86_64", "amd64", "arm64", "aarch64")
        and importlib.util.find_spec("pyseccomp") is not None
    )


def ptrace_available() -> bool:
    """Return True if this host can actually fork a child, PTRACE_TRACEME
    it, and receive its stops -- cached for the process lifetime, mirroring
    sandbox/chroot.py's `chroot_available()` convention: a
    sysctl/arch check alone can false-positive (e.g. a stricter LSM policy
    than Yama's ptrace_scope denying it in practice), so the authoritative
    answer is a live smoke test, not just reading a config file."""
    if not _host_supports_ptrace_prereqs():
        return False
    global _ptrace_available_cache
    if _ptrace_available_cache is not None:
        return _ptrace_available_cache
    with _ptrace_available_lock:
        if _ptrace_available_cache is None:
            _ptrace_available_cache = _probe_ptrace_available()
        return _ptrace_available_cache


def _probe_ptrace_available() -> bool:
    if not _host_supports_ptrace_prereqs():
        return False
    try:
        from . import _ctypes_defs as pt
        from ._seccomp_filter import install_trace_filter

        pid = os.fork()
    except (OSError, ImportError, RuntimeError, AttributeError):
        return False
    if pid == 0:
        try:
            pt.ptrace(pt.PTRACE_TRACEME, 0, 0, 0)
            os.kill(os.getpid(), signal.SIGSTOP)
            install_trace_filter(("getpid",))
            pt.libc.syscall(ctypes.c_long(pt.SYSCALL_NUMBERS["getpid"]))
        except BaseException:
            os._exit(1)
        os._exit(0)
    reaped = False
    try:
        _, status = os.waitpid(pid, 0)
        if not os.WIFSTOPPED(status):
            reaped = True
            return False
        pt.ptrace(pt.PTRACE_SETOPTIONS, pid, 0, pt.PTRACE_O_TRACESECCOMP)
        pt.ptrace(pt.PTRACE_CONT, pid, 0, 0)
        _, status = os.waitpid(pid, 0)
        if not os.WIFSTOPPED(status) or status >> 16 != pt.PTRACE_EVENT_SECCOMP:
            reaped = not os.WIFSTOPPED(status)
            return False
        pt.get_regs(pid)
        pt.ptrace(pt.PTRACE_CONT, pid, 0, 0)
        _, status = os.waitpid(pid, 0)
        reaped = os.WIFEXITED(status) or os.WIFSIGNALED(status)
        return os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0
    except OSError:
        return False
    finally:
        if not reaped:
            with suppress(OSError):
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)


@dataclass
class _ProcessSpanStart:
    """Host-clock timestamps retained until a traced process exits."""

    perf_ns: int
    wall_ns: int
    executable: str
    external_span: object | None
    identity: dict = field(default_factory=dict)


_SAFE_EXECUTABLE_CHARACTERS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._+-"
)
_CREDENTIAL_SHAPED_EXECUTABLE = re.compile(
    r"(?:[0-9a-fA-F]{24,64}|"
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[1-5][0-9a-fA-F]{3}-"
    r"[89abAB][0-9a-fA-F]{3}-[0-9a-fA-F]{12}|"
    r"(?:sk|ghp|github_pat|xox[baprs])[-_][A-Za-z0-9._+-]{8,})"
)
_SENSITIVE_ENV_KEY_PARTS = (
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "AUTH",
    "CREDENTIAL",
    "KEY",
)


def _executable_display_name(
    executable_path: "str | None", *, sensitive_values: "frozenset[str]" = frozenset()
) -> str:
    """Return a bounded, argument-free executable name for a trace span.

    Harness argv frequently contains both the full user prompt and bearer
    credentials (for example in an inline MCP configuration), and ``argv[0]``
    itself is attacker-controlled via facilities such as ``exec -a``. Process
    identity therefore comes only from the kernel-confirmed executable path
    delivered at ``PTRACE_EVENT_EXEC``. Only its basename is retained so a
    credential-bearing parent directory cannot reach a profiler artifact.
    """
    if not isinstance(executable_path, str):
        return "<unknown>"
    # procfs marks an unlinked image as ``/path/name (deleted)``. The suffix is
    # kernel metadata rather than part of the executable identity.
    if executable_path.endswith(" (deleted)"):
        executable_path = executable_path[: -len(" (deleted)")]
    basename = os.path.basename(executable_path.rstrip("/"))
    if not basename:
        return "<unknown>"
    # Span names are exported to JSON. Refuse rather than partially echo a
    # pathological filename: control/bidi characters, URI punctuation, query
    # strings, or overlong credential-shaped basenames must not be copied into
    # an artifact. Normal Unix command names fit this conservative alphabet.
    if len(basename) > 64 or any(
        character not in _SAFE_EXECUTABLE_CHARACTERS for character in basename
    ):
        return "<redacted>"
    if any(secret in basename for secret in sensitive_values) or (
        _CREDENTIAL_SHAPED_EXECUTABLE.fullmatch(basename)
    ):
        return "<redacted>"
    return basename


def _sensitive_environment_values(envp: "dict[str, str]") -> "frozenset[str]":
    """Extract exact launch credentials that must never become span names."""
    return frozenset(
        value
        for key, value in envp.items()
        if isinstance(value, str)
        and value
        and any(marker in key.upper() for marker in _SENSITIVE_ENV_KEY_PARTS)
    )


def _resolve_program_name(pid: int, sensitive_values: "frozenset[str]") -> "str | None":
    """Best-effort executable currently loaded in *pid* for syscall
    admission logging -- same redaction as `_executable_display_name()`,
    but read live via /proc since a traced pid can exec multiple times.
    None on any failure; purely observational."""
    try:
        exe = os.readlink(f"/proc/{pid}/exe")
    except OSError:
        return None
    return _executable_display_name(exe, sensitive_values=sensitive_values)


class _ProcessLifecycleProfiler:
    """Translate ptrace spawn/exec/exit observations into agprof records.

    A lifecycle is measured from the synchronous spawn callback through the
    synchronous exit callback. A successful PTRACE_EVENT_EXEC supplies a safe
    executable display name; raw argv/envp are intentionally never retained.
    """

    def __init__(
        self,
        *,
        parent_context,
        span_attributes: dict,
        sensitive_values: "frozenset[str]" = frozenset(),
        timing: str = "exact",
    ) -> None:
        self._parent_context = parent_context
        self._span_attributes = dict(span_attributes)
        self._sensitive_values = sensitive_values
        self._timing = timing
        self._processes: "dict[int, _ProcessSpanStart]" = {}
        self._finalized = False
        self._lock = threading.Lock()

    @classmethod
    def for_active_session(
        cls, ag: "agent | None", envp: "dict[str, str]", *, timing: str = "exact"
    ) -> "_ProcessLifecycleProfiler | None":
        from ...observability.profiler import agprof

        if not agprof.enabled():
            return None
        attributes = agprof.current_span_attributes()
        if ag is not None:
            attributes.setdefault("agency.agent_id", str(ag.agname))
            parent_agent_id = getattr(ag, "_parent_agent_id", None)
            if parent_agent_id is not None:
                attributes.setdefault("agency.parent_agent_id", str(parent_agent_id))
        return cls(
            parent_context=agprof.current_span_context(),
            span_attributes=attributes,
            sensitive_values=_sensitive_environment_values(envp),
            timing=timing,
        )

    def on_spawn(self, pid: int) -> None:
        from ...observability.profiler import agprof

        start_perf_ns = time.perf_counter_ns()
        start_wall_ns = time.time_ns()
        with self._lock:
            if self._finalized:
                return
            if pid in self._processes:
                return
            # Never derive process identity from launch argv: argv[0] is
            # attacker-controlled. PTRACE_EVENT_EXEC will update this only
            # after the kernel has successfully installed the image.
            executable = "<unknown>"
            metadata = {
                **self._span_attributes,
                "timing": self._timing,
                "provenance": "ptrace",
                "pid": pid,
                "executable": executable,
            }
            try:
                process_dir = Path("/proc") / str(pid)
                stat = (process_dir / "stat").read_text()
                fields = stat[stat.rfind(") ") + 2 :].split()
                start_ticks, parent_pid = int(fields[19]), int(fields[1])
                status = (process_dir / "status").read_text()
                namespace_pid = int(
                    next(line for line in status.splitlines() if line.startswith("NSpid:")).split()[
                        -1
                    ]
                )
                metadata.update(
                    {
                        "agency.namespace_pid": namespace_pid,
                        "agency.process_start_ticks": start_ticks,
                        "agency.pid_namespace": os.readlink(process_dir / "ns/pid"),
                        "agency.process_identity": f"{pid}-{start_ticks}",
                        "ppid": parent_pid,
                    }
                )
                parent = self._processes.get(parent_pid)
                if parent is not None:
                    # A live, kernel-observed parent span is stronger evidence
                    # than an unqualified parent PID in a historical trace.
                    metadata["parent_process_identity"] = parent.identity.get(
                        "agency.process_identity"
                    )
                else:
                    parent_stat = (Path("/proc") / str(parent_pid) / "stat").read_text()
                    parent_ticks = int(parent_stat[parent_stat.rfind(") ") + 2 :].split()[19])
                    if parent_ticks <= start_ticks:
                        metadata["parent_process_identity"] = f"{parent_pid}-{parent_ticks}"
            except (OSError, ValueError, IndexError, StopIteration):
                # Kernel identity may be unavailable during late callback
                # replay. Retain the observed interval without guessing it.
                pass
            self._processes[pid] = _ProcessSpanStart(
                start_perf_ns,
                start_wall_ns,
                executable,
                agprof.start_external_span(
                    f"process:{executable}",
                    start_perf_ns=start_perf_ns,
                    start_wall_ns=start_wall_ns,
                    metadata=metadata,
                    parent_context=self._parent_context,
                ),
                metadata,
            )

    def on_exec(self, pid: int, executable_path: "str | None") -> None:
        """Commit a kernel-confirmed executable identity for a live process."""
        executable = _executable_display_name(
            executable_path, sensitive_values=self._sensitive_values
        )
        with self._lock:
            if self._finalized:
                return
            process = self._processes.get(pid)
            if process is None:
                return
            process.executable = executable
            if process.external_span is not None:
                process.external_span.update(f"process:{executable}", executable=executable)

    def on_exit(self, pid: int, exit_code: int) -> None:
        end_perf_ns = time.perf_counter_ns()
        end_wall_ns = time.time_ns()
        with self._lock:
            process = self._processes.pop(pid, None)
        if process is None:
            return

        metadata = {
            "executable": process.executable,
            "exit_code": exit_code,
            "outcome": "success" if exit_code == 0 else "failure",
        }
        if process.external_span is not None:
            process.external_span.end(
                end_perf_ns=max(process.perf_ns, end_perf_ns),
                end_wall_ns=max(process.wall_ns, end_wall_ns),
                metadata=metadata,
            )

    def finalize(self) -> None:
        """Preserve every still-live process as an interrupted agprof span."""
        from ...observability.profiler import agprof

        with self._lock:
            if self._finalized:
                return
            self._finalized = True
            processes = list(self._processes.values())
            self._processes.clear()
        ended_perf_ns = time.perf_counter_ns()
        for process in processes:
            # Profiling is observational. A broken exporter must not mask the
            # launch failure whose cleanup called finalize().
            with suppress(Exception):
                agprof.interrupt_external_span(
                    process.external_span,
                    ended_perf_ns=max(process.perf_ns, ended_perf_ns),
                )


def _isolated_profiler_callback(callback: Callable) -> Callable:
    """Keep automatic telemetry failures off the ptrace supervision thread."""

    def invoke(*args) -> None:
        try:
            callback(*args)
        except Exception:
            # These callbacks run synchronously while a tracee is stopped. If
            # optional agprof/OTel code escapes, the tracer thread dies and the
            # child remains stopped forever. User callbacks are intentionally
            # not wrapped; this isolation is only for built-in telemetry.
            return

    return invoke


def _thread_group_of(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as status:
            for line in status:
                if line.startswith("Tgid:"):
                    return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return pid


class _ConnectionsInProgress:
    """Follows non-blocking connects to the result the program itself reads.

    A connect that returns EINPROGRESS says only that the attempt started. The program learns
    the outcome by reading the socket's error (SO_ERROR) once the socket is writable; that
    read, seen by the tracer, is the connect's outcome."""

    _LIMIT = 1024
    _SOL_SOCKET, _SO_ERROR = 1, 4

    def __init__(self) -> None:
        self._started: "dict[tuple[int, int], tuple]" = {}

    def outcome(self, stop, call_id, return_value) -> "dict | None":
        key_pid = _thread_group_of(stop.pid)
        if stop.syscall == "connect":
            if return_value == -errno.EINPROGRESS and stop.socket_fd is not None:
                if len(self._started) >= self._LIMIT:
                    self._started.pop(next(iter(self._started)))
                self._started[(key_pid, stop.socket_fd)] = (stop, call_id)
            return None
        if (
            stop.syscall != "getsockopt"
            or stop.socket_option is None
            or stop.socket_option[:2] != (self._SOL_SOCKET, self._SO_ERROR)
            or stop.socket_option_value is None
            or stop.socket_option_value in (errno.EINPROGRESS, errno.EALREADY)
        ):
            return None
        started = self._started.pop((key_pid, stop.socket_fd), None)
        if started is None:
            return None
        connect, connect_call_id = started
        value = stop.socket_option_value
        return {
            "call_id": connect_call_id,
            "syscall": "connect",
            "address": connect.address,
            "port": connect.port,
            "path": connect.path,
            "outcome": "connected" if value == 0 else errno.errorcode.get(value, f"errno {value}"),
            "seconds_to_outcome": round(stop.timestamp - connect.timestamp, 3),
        }


class agProxyPtraceHandle:
    """A single launched, traced process tree. Returned by
    `agProxyPtrace.launch()`; not constructed directly."""

    def __init__(
        self,
        loop: TracerLoop,
        process_profiler: "_ProcessLifecycleProfiler | None" = None,
    ) -> None:
        self._loop = loop
        self._process_profiler = process_profiler

    def wait(self, timeout: "float | None" = None) -> "tuple[str, str, int]":
        """Block until the root process exits (or *timeout* elapses).
        Returns `(stdout, stderr, returncode)`, mirroring `agSandbox.exec()`'s
        shape with stderr broken out separately.

        When the tracer thread itself died from an unhandled exception, the
        traced tree was killed by the tracer's crash handler and the real
        cause is appended to *stderr* -- without it, the tree's death would
        masquerade as a kill with no explanation (and had the tracer not
        killed it, every seccomp-trapped syscall would have returned ENOSYS
        instead)."""
        returncode = self._loop.join(timeout=timeout)
        stdout, stderr = self._loop.read_output()
        tracer_error = getattr(self._loop, "_tracer_error", None)
        if tracer_error is not None:
            stderr = (
                f"{stderr}\n" if stderr else ""
            ) + f"[agproxy_ptrace] tracer thread died: {tracer_error!r}"
        return stdout, stderr, (returncode if returncode is not None else -1)

    def wait_for_root_exit(self, timeout: "float | None" = None) -> "int | None":
        """Block until the root process has exited, even if processes it started
        are still running (`wait()` also waits for those). Returns its exit code,
        or None if *timeout* elapsed first."""
        return self._loop.wait_for_root_exit(timeout)

    def write_terminal(self, data: bytes) -> None:
        self._loop.write_terminal(data)

    def resize_terminal(self, columns: int, rows: int) -> None:
        self._loop.resize_terminal(columns, rows)

    def terminal_screen(self):
        return self._loop.terminal_screen()

    def terminal_output(self) -> str:
        return self._loop.read_output()[0]

    @property
    def root_pid(self) -> int:
        return self._loop.root_pid

    @property
    def returncode(self) -> int | None:
        return self._loop._returncode

    def is_paused(self) -> bool:
        with self._loop._lock:
            return bool(self._loop._held_pids & self._loop._known_pids)

    def _control_snapshot(self) -> dict:
        return self._loop._control_snapshot()

    def close(self) -> None:
        self.kill()
        try:
            if self._loop.join(timeout=10) is None:
                raise RuntimeError("traced process tree did not exit")
        finally:
            self._loop.close_terminal()

    def pids(self) -> "set[int]":
        return self._loop.live_pids()

    def on_spawn(self, callback: "Callable[[int], None]") -> None:
        self._loop.on_spawn(callback)

    def on_exec(self, callback: "Callable[[int, str | None], None]") -> None:
        """Register a replay-safe successful-exec callback, delivered
        only after ``PTRACE_EVENT_EXEC`` confirms success."""
        self._loop.on_exec(callback)

    def on_exit(
        self,
        callback: "Callable[[int], None] | Callable[[int, int], None]",
        *,
        include_exit_code: bool = False,
    ) -> None:
        """Register a replay-safe process-exit callback.

        Existing one-argument callbacks continue to receive ``pid``.  Pass
        ``include_exit_code=True`` for ``callback(pid, exit_code)``; the code
        is the process's real exit status, or the negative signal number when
        it was killed.  Keeping this opt-in preserves the original public
        callback shape while making the ptrace-observed status available to
        lifecycle consumers such as agprof.
        """
        if include_exit_code:
            self._loop.on_exit(callback)
        else:
            self._loop.on_exit(lambda pid, _code: callback(pid))

    def terminate(self) -> None:
        """Request graceful shutdown of this launch's tracked process tree."""
        self._loop.terminate()

    def kill(self) -> None:
        self._loop.kill()

    def pause(self) -> None:
        self._loop.pause()

    def wait_paused(self, timeout: "float | None" = None) -> bool:
        """Block until every process in the tree is actually stopped after
        pause(); False if that did not happen within *timeout*."""
        return self._loop.wait_paused(timeout)

    def resume(self) -> None:
        self._loop.resume()

    def suspend_terminal(self) -> None:
        """Main-thread shell job control for an inherited terminal launch."""
        self._loop.suspend_terminal()


class agProxyPtrace:
    """Entry point for launching a process under syscall-level supervision.
    One instance is reusable across multiple `launch()` calls -- it only
    holds config, not per-launch state (that lives on the returned
    `agProxyPtraceHandle`/`TracerLoop`)."""

    def __init__(
        self,
        agconfig: "agconfig_cls | None" = None,
        *,
        allow_initial_exec: bool = False,
        protect_daemon: bool = False,
    ) -> None:
        self._agconfig = agconfig
        self._allow_initial_exec = allow_initial_exec
        self._protect_daemon = protect_daemon

    def change_config(self, agconfig: "agconfig_cls | None") -> None:
        """Replace this instance's agconfig. No child object holds its own
        agconfig here -- launch() reads self._agconfig fresh every call."""
        self._agconfig = agconfig

    def launch(
        self,
        argv: "list[str]",
        envp: "dict[str, str]",
        *,
        cwd: str = "",
        stdin_data: "bytes | None" = None,
        pty_size: "tuple[int, int] | None" = None,
        inherit_stdio: bool = False,
        on_spawn: "Callable[[int], None] | None" = None,
        on_job_stop: "Callable[[int], None] | None" = None,
        policy: "agpolicy",
        ag: "agent | None" = None,
    ) -> agProxyPtraceHandle:
        """Launch one process tree under the daemon's local tracer.

        The Harness Manager daemon already runs inside the sandbox, so the
        traced child is forked in the correct PID and mount namespaces. There
        is deliberately no host-to-container relay path here. ``stdin_data``
        is written through a dedicated pipe-writer thread; when omitted, the
        child receives ``/dev/null`` on fd 0 unless ``inherit_stdio`` explicitly
        selects its caller's terminal. ``on_spawn`` runs before the initial
        exec, allowing a host session to assign its child to a workload scope.
        """
        if inherit_stdio and (stdin_data is not None or pty_size is not None):
            raise ValueError("inherited stdio cannot be combined with PTY or piped input")
        syscalls = (
            self._agconfig.ptrace.syscalls
            if self._agconfig is not None
            else agconfig_cls().ptrace.syscalls
        )
        original_syscalls = tuple(syscalls)
        track_access = self._agconfig is not None and self._agconfig.ptrace.file_access
        if track_access:
            from ._ctypes_defs import SYSCALL_NUMBERS
            from .file_access import ACCESS_SYSCALLS, access_result

            syscalls = tuple(
                dict.fromkeys(
                    (*syscalls, *(name for name in ACCESS_SYSCALLS if name in SYSCALL_NUMBERS))
                )
            )
        connection_outcome_reporter = getattr(policy, "record_connection_outcome", None)
        if connection_outcome_reporter is not None:
            # Observed only: the program's own check of a connection's result.
            syscalls = tuple(dict.fromkeys((*syscalls, "getsockopt")))
        observed_only_syscalls = frozenset(syscalls) - frozenset(original_syscalls)
        process_profiler = _ProcessLifecycleProfiler.for_active_session(
            ag,
            envp,
            timing="exact",
        )
        sensitive_values = _sensitive_environment_values(envp)
        initial_exec_pending = self._allow_initial_exec

        def syscall_hook(stop) -> _TraceDecision:
            nonlocal initial_exec_pending
            # Observer-only traps must not introduce new policy decisions.
            if stop.syscall in observed_only_syscalls:
                return _TraceDecision(kind="allow")
            # Agency selected this exact root executable and argv.  Consume a
            # one-shot authorization for that launch without granting the
            # harness or its descendants a general exec-policy bypass.
            if (
                initial_exec_pending
                and stop.syscall == "execve"
                and stop.pid == loop.root_pid
                and stop.path == argv[0]
                and stop.argv == argv
            ):
                initial_exec_pending = False
                return _TraceDecision(kind="allow")

            event = agsyscallevent(
                syscall=stop.syscall,
                pid=stop.pid,
                tid=stop.pid,
                argv=stop.argv,
                envp=stop.envp,
                path=stop.path,
                timestamp=stop.timestamp,
                program=_resolve_program_name(stop.pid, sensitive_values),
                address=stop.address,
                port=stop.port,
            )
            decision = policy.check(ag, event)
            allowed = decision[0] if isinstance(decision, tuple) else decision
            call_id = decision[2] if isinstance(decision, tuple) and len(decision) > 2 else None
            env_overrides = (
                decision[3] if isinstance(decision, tuple) and len(decision) > 3 else None
            )
            gpu_state = decision[4] if isinstance(decision, tuple) and len(decision) > 4 else None
            hidden_devices = (
                decision[5] if isinstance(decision, tuple) and len(decision) > 5 else None
            )
            if allowed and env_overrides:
                # The tracer sets these in the new image once the kernel
                # reports the exec; the rest of the environment is untouched.
                return _TraceDecision(
                    kind="rewrite",
                    call_id=call_id,
                    env_overrides=dict(env_overrides),
                    gpu_state=gpu_state,
                    hidden_devices=hidden_devices,
                )
            return _TraceDecision(
                kind="allow" if allowed else "deny",
                call_id=call_id,
                gpu_state=gpu_state,
                hidden_devices=hidden_devices,
            )

        check_completion = getattr(policy, "check_completion", None)
        access_failures = 0
        connections_in_progress = _ConnectionsInProgress()

        def report_connection_outcome(stop, call_id, return_value) -> None:
            outcome = connections_in_progress.outcome(stop, call_id, return_value)
            if outcome is None:
                return
            try:
                connection_outcome_reporter(outcome)
            except Exception as exc:  # noqa: BLE001 - recording must never disturb the tracer
                logging.getLogger(__name__).warning(
                    "recording a connection outcome failed: %r", exc
                )

        def syscall_exit_hook(stop, call_id, return_value) -> None:
            nonlocal access_failures
            if connection_outcome_reporter is not None and return_value is not None:
                report_connection_outcome(stop, call_id, return_value)
            if track_access and return_value is not None and stop.syscall in ACCESS_SYSCALLS:
                payload = access_result(stop, return_value)
                reporter = getattr(policy, "record_file_access", None)
                if payload is not None and reporter is not None:
                    try:
                        reporter(payload)
                    except Exception as exc:
                        # Missing telemetry is never evidence of no reuse.
                        # Consumers always report this observer as partial.
                        access_failures += 1
                        if access_failures == 1:
                            logging.getLogger(__name__).warning(
                                "File access observations dropped: %s; coverage is partial",
                                type(exc).__name__,
                            )
            if check_completion is None or call_id is None:
                return
            check_completion(ag, call_id, return_value)

        loop_args = dict(
            syscalls=syscalls, syscall_hook=syscall_hook, syscall_exit_hook=syscall_exit_hook
        )
        from ..supervision import time_control_enabled

        if self._agconfig is not None and time_control_enabled(self._agconfig):
            loop_args["time_control"] = True
            loop_args["time_realtime"] = self._agconfig.ptrace.time_realtime
            time_control_reporter = getattr(policy, "record_time_control_event", None)
            if time_control_reporter is not None:
                loop_args["time_control_event_hook"] = time_control_reporter
        if self._agconfig is not None and self._agconfig.ptrace.cpu_pinning:
            loop_args["cpu_pinning"] = True
        wait_for_gpus = getattr(policy, "wait_for_gpus", None)
        if wait_for_gpus is not None:
            loop_args["gpu_wait_hook"] = lambda stop: wait_for_gpus(stop.pid)
        if hasattr(policy, "gpu_holder_exited"):
            loop_args["gpu_exit_hook"] = policy.gpu_holder_exited
        if track_access:
            loop_args["file_access"] = True
        if self._protect_daemon:
            loop_args["protect_daemon"] = True
        loop = TracerLoop(**loop_args)
        handle = agProxyPtraceHandle(loop, process_profiler)
        if process_profiler is not None:
            handle.on_spawn(_isolated_profiler_callback(process_profiler.on_spawn))
            handle.on_exec(_isolated_profiler_callback(process_profiler.on_exec))
            handle.on_exit(
                _isolated_profiler_callback(process_profiler.on_exit),
                include_exit_code=True,
            )
        if on_spawn is not None:
            handle.on_spawn(on_spawn)
        if on_job_stop is not None:
            if not inherit_stdio:
                raise ValueError("job control callbacks require inherited stdio")
            loop.on_job_stop(on_job_stop)
        try:
            kwargs = {"stdin_data": stdin_data}
            if pty_size is not None:
                kwargs["pty_size"] = pty_size
            if inherit_stdio:
                kwargs["inherit_stdio"] = True
            loop.start(argv, envp, cwd, **kwargs)
        except BaseException:
            if process_profiler is not None:
                process_profiler.finalize()
            raise
        return handle


__all__ = [
    "agsyscallevent",
    "agProxyPtrace",
    "agProxyPtraceHandle",
    "ptrace_available",
]

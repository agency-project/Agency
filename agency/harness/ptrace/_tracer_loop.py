"""The waitpid()/ptrace-stop dispatch loop -- the core supervisor mechanism.

Runs entirely on ONE dedicated thread (the same thread that calls os.fork()):
ptrace's tracer identity is per-THREAD, not per-process -- only the thread
that attaches (via TRACEME/ATTACH/SEIZE) may subsequently ptrace()/waitpid()
that tracee, so the fork() and the whole dispatch loop must stay on one
thread for the lifetime of a launch.

Uses `waitpid(pid, WNOHANG)` polled per known pid, NOT `waitpid(-1, ...)`.
`waitpid(-1, ...)` reaps exit status for ANY child of the calling process,
not just ones this loop is tracing -- in a process that also spawns
subprocesses elsewhere (`docker`/`podman` via subprocess.run, harnesses, ...),
that would race with and could steal the exit status
those other call sites are waiting on. Polling WNOHANG per known pid avoids
this at the cost of a small, bounded poll latency -- verified during
development against a concurrent unrelated `subprocess.Popen` child (it gets
reaped correctly through subprocess's own machinery, untouched by this loop).

Decoupled from `agpolicy`/`agsyscallevent` on purpose: this
module takes a plain `syscall_hook` callback trading in the lightweight
`SeccompStop`/`StopDecision` shapes below, so `supervisor.py` is the only
place that adapts to the public `agpolicy` interface -- avoids a circular import and keeps this
package's only job "run the ptrace mechanics correctly."
"""

from __future__ import annotations

import ctypes
import errno
import fcntl
import logging
import struct
import termios
import os
import select
import signal
import threading
import time
from dataclasses import dataclass
from typing import Callable

from ...observability.profiler import agprof
from . import _ctypes_defs as pt
from . import _seccomp_filter
from ..terminal import InheritedTerminal
from ._exec_environment import apply_environment_overrides
from ._gpu_scope import drop_sys_admin_in_task, hide_devices_in_task, holds_ambient_sys_admin
from .cpu_affinity import cpu_affinity_cap
from . import memory_cap as memory_cap_module
from .memory_cap import MemoryCapError, memory_cap
from .time_ctrl import ScratchMappingError, TimeController


@dataclass
class SeccompStop:
    pid: int
    syscall: str
    syscall_nr: int
    argv: "list[str] | None"
    envp: "dict[str, str] | None"
    path: "str | None"
    timestamp: float
    address: "str | None" = None
    port: "int | None" = None
    file_access: "dict | None" = None
    # The socket a connect or getsockopt acts on.
    socket_fd: "int | None" = None
    # For a getsockopt: (level, option name, address of the value it fills in), and the
    # 32-bit value it returned, read before the program resumes.
    socket_option: "tuple[int, int, int] | None" = None
    socket_option_value: "int | None" = None


@dataclass
class StopDecision:
    kind: str  # "allow" | "deny" | "rewrite"
    # Variables an exec-family "rewrite" sets in the new image, replacing any
    # entry of the same name. They are applied when the kernel reports the
    # exec, to the new image's own stack.
    env_overrides: "dict[str, str] | None" = None
    # Correlates this admission with its later completion report (see
    # syscall_exit_hook below) -- opaque to this module, just threaded
    # through from whatever syscall_hook's own policy.check() returned.
    call_id: "str | None" = None
    # "granted": the exec holds a GPU lease; "pending": it must wait for one (see TracerLoop).
    gpu_state: "str | None" = None
    # Device nodes the exec's new image must not see. Hidden when the kernel reports the exec,
    # in the new image's own mount namespace (see _gpu_scope.py).
    hidden_devices: "list[str] | None" = None


_EPERM = 1
# Empty polls after an event before the loop sleeps: a trapped clock read re-traps within microseconds.
_BUSY_POLLS_AFTER_EVENT = 1000
_TIME_TRAP_SYSCALLS = frozenset(
    pt.SYSCALL_NUMBERS[name]
    for name in (
        "clock_gettime",
        "gettimeofday",
        "time",
        "clock_nanosleep",
        "futex",
        "timerfd_settime",
    )
)


def _terminal_screen(columns: int, lines: int):
    """A pyte screen that tolerates private-mode status queries.

    pyte 0.8.2 dispatches `CSI ? <n> n` into `report_device_status(n,
    private=True)`, which its own Screen does not accept -- feeding one raises
    and would kill the reader thread mid-attempt. Kimi Code emits `CSI ? 996 n`
    (color-scheme query) at startup. Answering queries is this module's job
    anyway, not the screen's, so the private form is simply not modelled.
    """
    import pyte

    class _Screen(pyte.Screen):
        def report_device_status(self, mode, private=False):
            if private:
                return
            super().report_device_status(mode)

    return _Screen(columns, lines)


def _ptrace_ignoring_esrch(request: int, pid: int, addr: int = 0, data: int = 0) -> bool:
    """A fire-and-forget ptrace() restart/setoptions call: *pid* may have
    already exited and been reaped between being observed and acted on here
    -- an ordinary race in a multi-process tree, not a bug, so it's
    swallowed here instead of killing the whole tracer thread (our own
    ptrace() wrapper raises PtraceError, not ProcessLookupError, for this)."""
    try:
        pt.ptrace(request, pid, addr, data)
        return True
    except ProcessLookupError:
        return False
    except pt.PtraceError as exc:
        if exc.errno != errno.ESRCH:
            raise
        return False


def _is_thread_group_leader(pid: int) -> bool:
    """Return whether *pid* names a process rather than a non-leader thread.

    ``PTRACE_EVENT_CLONE`` covers both ``clone(CLONE_THREAD)`` and
    clone-created processes.  At the clone child's mandatory initial ptrace
    stop, ``/proc/<tid>/status`` is present and its ``Tgid`` distinguishes the
    two exactly.  If procfs is unexpectedly unavailable, retain the tracee as
    a process rather than silently losing a genuine subprocess.
    """
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as status_file:
            for line in status_file:
                if line.startswith("Tgid:"):
                    return int(line.split(":", 1)[1].strip()) == pid
    except (OSError, ValueError):
        return True
    return True


def _is_traced_by_current_thread(task: int) -> bool:
    """Whether *task* is currently ptrace-attached to the calling thread."""
    try:
        with open(f"/proc/{task}/status", encoding="utf-8") as status_file:
            for line in status_file:
                if line.startswith("TracerPid:"):
                    return int(line.split(":", 1)[1]) == threading.get_native_id()
    except (OSError, ValueError):
        pass
    return False


def _stop_task(pid: int) -> None:
    """Deliver a distinct stop to this TID, rather than the process signal queue.

    kill(tid, SIGSTOP) is process-directed even when tid names a worker thread;
    those signals coalesce and can stop only a few threads under ptrace.
    """
    with open(f"/proc/{pid}/status", encoding="utf-8") as status_file:
        tgid = next(int(line.split(":", 1)[1]) for line in status_file if line.startswith("Tgid:"))
    if pt.libc.tgkill(tgid, pid, signal.SIGSTOP) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def _kernel_executable_path(pid: int) -> "str | None":
    """Read the executable image the kernel installed for stopped *pid*
    (only valid at ``PTRACE_EVENT_EXEC``). Unlike ``argv[0]``, this cannot
    be changed by ``exec -a``."""
    try:
        return os.readlink(f"/proc/{pid}/exe")
    except OSError:
        return None


def _resolve_syscall_args(
    pid: int, regs: "pt.UserRegsStruct", syscall_nr: int
) -> "tuple[list[str] | None, dict[str, str] | None, str | None, str | None, int | None]":
    """Resolve the fields agsyscallevent cares about (argv/envp/path/
    address/port) for whichever syscall was intercepted. Returns all-None
    for any syscall number not in this table -- the event still gets
    delivered to the policy with just `syscall`/`pid`/`tid`/`timestamp`
    populated, it's just that this module doesn't yet know how to decode
    that syscall's specific argument registers."""
    if syscall_nr == pt.SYSCALL_NUMBERS["execve"]:
        # int execve(const char *pathname, char *const argv[], char *const envp[])
        path_ptr, argv_ptr, envp_ptr = regs.rdi, regs.rsi, regs.rdx
        path = pt.read_cstring(pid, path_ptr)
        output = pt.resolve_argv(pid, argv_ptr), pt.resolve_envp(pid, envp_ptr), path, None, None
    elif syscall_nr == pt.SYSCALL_NUMBERS["execveat"]:
        # int execveat(int dirfd, const char *pathname, char *const argv[],
        #              char *const envp[], int flags) -- args shift by one
        # register relative to execve() because of the leading dirfd.
        path_ptr, argv_ptr, envp_ptr = regs.rsi, regs.rdx, regs.r10
        path = pt.read_cstring(pid, path_ptr)
        output = pt.resolve_argv(pid, argv_ptr), pt.resolve_envp(pid, envp_ptr), path, None, None
    elif syscall_nr == pt.SYSCALL_NUMBERS["open"]:
        # int open(const char *pathname, int flags, mode_t mode)
        output = None, None, pt.read_cstring(pid, regs.rdi), None, None
    elif syscall_nr == pt.SYSCALL_NUMBERS["openat"]:
        # int openat(int dirfd, const char *pathname, int flags, mode_t mode)
        # -- resolved as the raw pathname only; a relative path's real target
        # depends on dirfd, which this module does not resolve (that would
        # require reading the tracee's /proc/<pid>/fd/<dirfd> symlink) --
        # policies matching on relative paths should be aware of this.
        output = None, None, pt.read_cstring(pid, regs.rsi), None, None
    elif syscall_nr in (pt.SYSCALL_NUMBERS["connect"], pt.SYSCALL_NUMBERS["bind"]):
        # int connect/bind(int sockfd, const struct sockaddr *addr, socklen_t addrlen)
        address, port = pt.read_sockaddr(pid, regs.rsi, regs.rdx)
        path = pt.read_unix_socket_path(pid, regs.rsi, regs.rdx) if address is None else None
        output = None, None, path, address, port
    elif syscall_nr == pt.SYSCALL_NUMBERS["sendto"]:
        # ssize_t sendto(int sockfd, const void *buf, size_t len, int flags,
        #                const struct sockaddr *dest_addr, socklen_t addrlen)
        # -- buf/len (rsi/rdx) are deliberately never read: only the
        # destination address is policy-relevant here, never the payload.
        address, port = pt.read_sockaddr(pid, regs.r8, regs.r9)
        output = None, None, None, address, port
    else:
        output = None, None, None, None, None
    return output


class TracerLoop:
    """Owns one traced process tree, from fork() through exit. Construct a
    fresh instance per launch -- not reusable."""

    def __init__(
        self,
        syscalls: "list[str] | tuple[str, ...]",
        syscall_hook: "Callable[[SeccompStop], StopDecision]",
        poll_interval_s: float = 0.002,
        syscall_exit_hook: "Callable[[SeccompStop, str | None, int | None], None] | None" = None,
        file_access: bool = False,
        time_control: bool = False,
        time_realtime: bool = False,
        gpu_wait_hook: "Callable[[SeccompStop], list[str] | None] | None" = None,
        gpu_exit_hook: "Callable[[int], None] | None" = None,
        time_control_event_hook: "Callable[[dict], None] | None" = None,
        cpu_pinning: bool = False,
    ) -> None:
        self._syscalls = tuple(syscalls)
        self._syscall_hook = syscall_hook
        self._poll_interval_s = poll_interval_s
        # Called (stop, call_id, return_value) after an admitted syscall's
        # matching exit-stop -- None (the default) skips exit-tracing
        # entirely, resuming every admitted syscall with PTRACE_CONT exactly
        # as before this existed.
        self._syscall_exit_hook = syscall_exit_hook
        self._file_access = file_access
        # Called with a description of each task time control could not serve.
        self._time_control_event_hook = time_control_event_hook
        self._time = (
            TimeController(time_realtime, report=self._report_time_control)
            if time_control
            else None
        )
        # Tasks are kept on the CPUs the shared cap allows (cpu_affinity.py).
        self._cpu_pinning = cpu_pinning
        self._cpu_cap = cpu_affinity_cap
        self._unrestricted_cpus = frozenset(os.sched_getaffinity(0)) if cpu_pinning else frozenset()
        self._cpu_pin_ever_applied = False
        self._cpu_pin_failure_logged = False
        if cpu_pinning:
            self._cpu_cap.register(self)
        # Each task's address space is capped at its exec event (memory_cap.py):
        # without a cgroup memory controller this is the only enforcement channel
        # a chroot jail has, and exec is the documented-safe injection point.
        self._mem_cap = memory_cap
        self._mem_cap_failure_logged = False
        self._mem_cap.register(self)
        # An exec that needs GPUs waits parked while a worker thread asks the host, with the tree frozen.
        self._gpu_wait_hook = gpu_wait_hook
        self._gpu_exit_hook = gpu_exit_hook
        self._gpu_waiting: "dict[int, tuple[SeccompStop, pt.UserRegsStruct, StopDecision]]" = {}
        self._gpu_grants: "list[tuple[int, list[str] | None]]" = []
        # Device nodes hidden from each task's mount namespace (inherited by what it spawns).
        self._hidden_devices_of_task: "dict[int, frozenset[str]]" = {}
        self._gpu_holders: "set[int]" = set()
        self._paused_by_gpu_wait = False
        # vfork child -> parent: the parent sleeps in the kernel until the child execs or exits.
        self._vfork_blocked_parents: "dict[int, int]" = {}
        # True for inherited-terminal launches: PTRACE_SEIZE attach instead of
        # TRACEME, so group stops stay distinguishable (see start()).
        self._seize_mode = False

        self.root_pid: "int | None" = None
        self.stdout_r: "int | None" = None
        self.stderr_r: "int | None" = None

        self._known_pids: "set[int]" = set()
        # pause()/resume(): held tasks must not be restarted at any stop;
        # parked tasks have reached one and await a deferred restart.
        self._held_pids: "set[int]" = set()
        self._parked_pids: "set[int]" = set()
        self._parked_restarts: "dict[int, tuple[int, int]]" = {}
        self._pause_stop_pids: "set[int]" = set()
        # Pids resume() wants continued -- drained and actually PTRACE_CONT'd
        # by _run() on the dedicated tracer thread (see resume()'s docstring).
        self._resume_requests: "list[tuple[int, int, int]]" = []
        self._resume_in_progress: "set[int]" = set()
        self._resume_unobserved: "set[int]" = set()
        self._exit_observation_lost = False
        self._process_pids: "set[int]" = set()
        self._pending_clone_pids: "set[int]" = set()
        # A child's own stops can be reaped before its parent's
        # fork/vfork/clone event stop is dispatched. The child is then adopted
        # from waitpid() as _unannounced_pids; if it also exits before that
        # event arrives it moves to _exited_unannounced, so the late event
        # does not re-add an already-gone pid to _known_pids (which would
        # leave wait_paused() waiting on it forever).
        self._unannounced_pids: "set[int]" = set()
        self._exited_unannounced: "set[int]" = set()
        self._pending_exec_paths: "dict[int, str | None]" = {}
        # pid -> variables to set in the image its pending exec creates.
        self._pending_exec_environment: "dict[int, dict[str, str]]" = {}
        self._pending_hidden_devices: "dict[int, list[str]]" = {}
        # pid -> (SeccompStop, call_id) for an admitted syscall resumed with
        # PTRACE_SYSCALL instead of PTRACE_CONT, awaiting its matching
        # syscall-exit-stop. Only populated when _syscall_exit_hook is set.
        self._pending_syscall_exit: "dict[int, tuple]" = {}
        self._options_applied: "set[int]" = set()
        self._returncode: "int | None" = None
        self._finished = threading.Event()
        # Consecutive waitpid iterations with nothing to dispatch; the loop
        # busy-polls a bounded number of them before sleeping between polls.
        self._idle_polls = 0
        # Set when the tracer thread died from an unhandled exception instead
        # of observing the tree's exit. wait() reports it to the caller: a
        # dead tracer leaves the traced tree filtered-but-untraced, where every
        # seccomp-trapped syscall (clock_gettime under time_control) returns
        # ENOSYS -- a downstream error that hides the real cause.
        self._tracer_error: "BaseException | None" = None
        # ``launch()`` must not return while the root process is still only
        # the forked Python image.  In particular, an immediately-ending
        # profiler session needs the kernel-confirmed executable name before
        # it interrupts the live lifecycle span.  This event is set after
        # the first root exec callback (or after the root exits without a
        # successful exec).
        self._root_image_ready = threading.Event()
        self._thread: "threading.Thread | None" = None
        self._lock = threading.Lock()
        self._state_changed = threading.Condition(self._lock)
        self._pause_requested = False

        self.pty_master: int | None = None
        self._pty_size: tuple[int, int] | None = None
        self._inherit_stdio = False
        self._inherited_terminal = None
        self._terminal_write_lock = threading.Lock()
        self._output_limit = 1024 * 1024
        self._terminal_tail = b""
        self._terminal_screen = None
        self._terminal_stream = None
        self._terminal_generation = 0
        self._stdout_buf = bytearray()
        self._stderr_buf = bytearray()
        self._stdout_reader: "threading.Thread | None" = None
        self._stderr_reader: "threading.Thread | None" = None
        self._stdin_writer: "threading.Thread | None" = None

        self._spawn_callbacks: "list[Callable[[int], None]]" = []
        self._exec_callbacks: "list[Callable[[int, str | None], None]]" = []
        self._exit_callbacks: "list[Callable[[int, int], None]]" = []
        self._job_stop_callback = None
        self._spawn_log: "list[int]" = []
        self._exec_log: "list[tuple[int, str | None]]" = []
        self._exit_log: "list[tuple[int, int]]" = []

    def _report_time_control(self, event: dict) -> None:
        """Pass a time-control event to its hook; reporting must never disturb the tracer."""
        if self._time_control_event_hook is None:
            return
        try:
            self._time_control_event_hook(event)
        except Exception:
            logging.getLogger(__name__).exception("recording a time-control event failed")

    def _cpus_for_tasks(self) -> "frozenset[int] | None":
        """The CPUs tasks must be on now, or None when nothing was ever capped."""
        allowed = self._cpu_cap.allowed()
        if allowed is None:
            return self._unrestricted_cpus if self._cpu_pin_ever_applied else None
        # A cap naming no CPU this daemon may use would fail every call; leave tasks as they are.
        return (allowed & self._unrestricted_cpus) or None

    def _pin_task(self, pid: int) -> None:
        """Move one task onto the allowed CPUs; a task that is gone or refuses is left alone."""
        if not self._cpu_pinning:
            return
        cpus = self._cpus_for_tasks()
        if cpus is None:
            return
        try:
            os.sched_setaffinity(pid, cpus)
            self._cpu_pin_ever_applied = True
        except ProcessLookupError:
            pass
        except OSError as exc:
            if not self._cpu_pin_failure_logged:
                self._cpu_pin_failure_logged = True
                logging.getLogger(__name__).warning(
                    "could not pin pid %d to CPUs %s: %r", pid, sorted(cpus), exc
                )

    def apply_cpu_affinity(self) -> None:
        """Apply the shared cap's current value to every task in the tree."""
        with self._lock:
            pids = list(self._known_pids)
        for pid in pids:
            self._pin_task(pid)

    def apply_memory_cap(self) -> None:
        """Called when the cap arrives or changes. No per-task action is taken here:
        injecting into a task parked at an arbitrary stop (a group stop from pause(),
        for instance) is riskier than waiting -- every task in the tree is capped
        deterministically at its next exec event, which is the one stop where the
        injector is documented-safe (no user instruction has run yet). The exec hook
        (_apply_memory_cap) picks the new value up with no further coordination."""
        return

    def _log_mem_cap_failure(self, pid: int, exc: Exception) -> None:
        if self._mem_cap_failure_logged:
            return
        self._mem_cap_failure_logged = True
        logging.getLogger(__name__).warning(
            "could not set RLIMIT_AS on pid %d: %r (will retry at its next exec)", pid, exc
        )

    def _apply_memory_cap(self, pid: int) -> None:
        """Cap one fresh image's address space at its exec event; never raises.

        A failed injection is logged once and left to the next wake-up of the cap
        (apply_memory_cap, or the task's own next exec): the alternative -- killing
        the task like a failed GPU scope does -- would turn a monitoring limitation
        into a fleet-wide crash, the opposite of what the cap is for."""
        limit = self._mem_cap.limit_bytes()
        if limit is None:
            return
        try:
            memory_cap_module.apply_to_task(pid, limit)
        except (OSError, MemoryCapError) as exc:
            self._log_mem_cap_failure(pid, exc)

    def _keep_affinity_request_inside_cap(self, pid: int, regs: "pt.UserRegsStruct") -> None:
        """Rewrite a task's own sched_setaffinity mask, in its memory, to the allowed CPUs.

        A request naming none of them gets the allowed set itself; requests for tasks
        outside this tree are left alone."""
        allowed = self._cpu_cap.allowed()
        target, length, mask_address = ctypes.c_int(regs.rdi).value, regs.rsi, regs.rdx
        with self._lock:
            ours = target == 0 or target in self._known_pids
        if allowed is None or not ours or mask_address == 0 or not 0 < length <= 1024:
            return
        try:
            requested = int.from_bytes(pt.read_bytes(pid, mask_address, length), "little")
            wanted = {cpu for cpu in range(length * 8) if requested >> cpu & 1}
            kept = (wanted & allowed) or set(allowed)
            if kept == wanted:
                return
            clamped = sum(1 << cpu for cpu in kept if cpu < length * 8)
            pt.write_bytes(pid, mask_address, clamped.to_bytes(length, "little"))
        except OSError:
            pass  # a bad user pointer: the kernel will fail the call itself

    def _kill_task_without_scratch_mapping(self, pid: int, error: ScratchMappingError) -> None:
        """Kill a task whose image would run with timers that are not virtualized."""
        logging.getLogger(__name__).error("killing pid %d: %s", pid, error)
        self._report_time_control(
            {
                "operation": "scratch_mapping",
                "pid": pid,
                "executable": _kernel_executable_path(pid),
                "reason": str(error),
                "action": "the process was killed",
            }
        )
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    # -- registration: replay-safe, a callback registered after some events
    #    have already happened still gets to see all of them -------------

    def on_spawn(self, callback: "Callable[[int], None]") -> None:
        with self._lock:
            backlog = list(self._spawn_log)
            self._spawn_callbacks.append(callback)
        for pid in backlog:
            callback(pid)

    def on_exec(self, callback: "Callable[[int, str | None], None]") -> None:
        with self._lock:
            backlog = list(self._exec_log)
            self._exec_callbacks.append(callback)
        for pid, executable_path in backlog:
            callback(pid, executable_path)

    def on_exit(self, callback: "Callable[[int, int], None]") -> None:
        with self._lock:
            backlog = list(self._exit_log)
            self._exit_callbacks.append(callback)
        for pid, code in backlog:
            callback(pid, code)

    def live_pids(self) -> "set[int]":
        with self._lock:
            return set(self._known_pids)

    def on_job_stop(self, callback: "Callable[[int], None]") -> None:
        """Observe actual root job stops, separately from supervisor pause."""
        self._job_stop_callback = callback

    def suspend_terminal(self) -> None:
        if self._inherited_terminal is not None:
            self._inherited_terminal.suspend(self.root_pid)

    # -- lifecycle ----------------------------------------------------------

    def start(
        self,
        argv: "list[str]",
        envp: "dict[str, str]",
        cwd: str,
        *,
        stdin_data: "bytes | None" = None,
        pty_size: "tuple[int, int] | None" = None,
        inherit_stdio: bool = False,
    ) -> None:
        """Starts the fork + trace loop on ONE dedicated thread and blocks
        until the child exists and its first executable image is confirmed
        (or forking/the initial stop/exec failed). The fork itself MUST happen on the same
        thread that subsequently calls waitpid()/ptrace() on the child --
        ptrace's tracer identity is per-thread (only the thread that
        attaches, here via the child's PTRACE_TRACEME, may later
        ptrace()/waitpid() it) -- so os.fork() cannot happen on the
        caller's thread with the trace loop running on a different one:
        the resulting PTRACE_SETOPTIONS/waitpid calls would target a pid
        this thread was never the tracer of and fail with ESRCH."""
        if pty_size is not None and stdin_data is not None:
            raise ValueError("PTY input must use write_terminal")
        if inherit_stdio and (stdin_data is not None or pty_size is not None):
            raise ValueError("inherited stdio cannot be combined with PTY or piped input")
        self._pty_size = pty_size
        self._inherit_stdio = inherit_stdio
        if inherit_stdio:
            # SEIZE provides distinguishable group-stop notifications and
            # LISTEN preserves kernel SIGCONT behavior for native job control.
            self._seize_mode = True
        if pty_size is not None:
            self._terminal_screen = _terminal_screen(*pty_size)
            import pyte

            self._terminal_stream = pyte.ByteStream(self._terminal_screen)
        started = threading.Event()
        start_error: "list[BaseException]" = []

        def run_with_fork() -> None:
            try:
                if self._pty_size is not None:
                    self._fork_pty(argv, envp, cwd)
                else:
                    self._fork_and_exec(argv, envp, cwd, stdin_data)
            except BaseException as exc:  # noqa: BLE001 -- surfaced to start()'s caller below
                start_error.append(exc)
                started.set()
                return
            started.set()
            try:
                self._run()
            finally:  # callers poll returncode and join(), so a dead tracer must set both
                with self._lock:
                    if self._returncode is None:
                        self._returncode = -1
                    self._state_changed.notify_all()
                self._finished.set()

        self._thread = threading.Thread(target=run_with_fork, name="agproxy_ptrace", daemon=True)
        self._thread.start()
        if not started.wait(timeout=30):
            raise RuntimeError("ptrace child did not reach its initial stop within 30s")
        if start_error:
            raise start_error[0]
        if not self._root_image_ready.wait(timeout=30):
            self.kill()
            raise RuntimeError("ptrace child did not exec or exit within 30s")

    def _fork_and_exec(
        self,
        argv: "list[str]",
        envp: "dict[str, str]",
        cwd: str,
        stdin_data: "bytes | None",
    ) -> None:
        """Runs on the dedicated tracer thread, before `_run()`. Forks,
        starts the output-reader threads, and blocks for the child's
        initial post-TRACEME stop + PTRACE_SETOPTIONS -- all on this
        thread, so `_run()`'s subsequent waitpid()/ptrace() calls are
        always issued by the same thread that attached."""
        if self._inherit_stdio:
            self._fork_inherited(argv, envp, cwd)
            return
        stdout_r, stdout_w = os.pipe()
        stderr_r, stderr_w = os.pipe()
        stdin_r, stdin_w = os.pipe() if stdin_data is not None else (None, None)
        self.stdout_r, self.stderr_r = stdout_r, stderr_r

        try:
            pid = os.fork()
        except BaseException:
            for fd in (stdout_r, stdout_w, stderr_r, stderr_w, stdin_r, stdin_w):
                if fd is not None:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            raise
        if pid == 0:
            self._child_exec(
                argv,
                envp,
                cwd,
                stdout_r,
                stdout_w,
                stderr_r,
                stderr_w,
                stdin_r,
                stdin_w,
            )
            os._exit(127)  # unreachable: _child_exec always execve()s or _exit()s

        os.close(stdout_w)
        os.close(stderr_w)
        if stdin_r is not None:
            os.close(stdin_r)
        self.root_pid = pid
        # Goes through _remember_spawn (not a bare _known_pids.add) so the
        # root pid reaches on_spawn callbacks too, not just its forked
        # descendants -- on_spawn's replay-log design means a caller that
        # registers a callback later (start()/launch() has already
        # returned by the time _run() and any real forking happens) still
        # sees this via the backlog, same as any other spawn event.
        self._remember_spawn(pid)

        self._stdout_reader = threading.Thread(
            target=self._drain_pipe,
            args=(stdout_r, self._stdout_buf),
            name=f"agproxy_ptrace-{pid}-stdout",
            daemon=True,
        )
        self._stderr_reader = threading.Thread(
            target=self._drain_pipe,
            args=(stderr_r, self._stderr_buf),
            name=f"agproxy_ptrace-{pid}-stderr",
            daemon=True,
        )
        self._stdout_reader.start()
        self._stderr_reader.start()

        try:
            _, status = os.waitpid(pid, os.WUNTRACED if self._seize_mode else 0)
            assert os.WIFSTOPPED(status), f"expected initial stop, got status={status:#x}"
            self._attach_initial(pid)
            with self._lock:
                self._options_applied.add(pid)
            pt.ptrace(pt.PTRACE_CONT, pid, 0, 0)
        except BaseException:
            if stdin_w is not None:
                os.close(stdin_w)
            raise

        if stdin_w is not None:
            writer = threading.Thread(
                target=self._write_stdin,
                args=(stdin_w, stdin_data),
                name=f"agproxy_ptrace-{pid}-stdin",
                daemon=True,
            )
            try:
                writer.start()
            except BaseException:
                os.close(stdin_w)
                raise
            self._stdin_writer = writer

    def _fork_inherited(self, argv, envp, cwd) -> None:
        self._inherited_terminal = InheritedTerminal()
        try:
            pid = os.fork()
        except BaseException:
            self._inherited_terminal.restore()
            raise
        if pid == 0:
            try:
                # Keep the existing session/controlling terminal, but route
                # terminal-generated signals to the CLI rather than Agency.
                os.setpgid(0, 0)
                self._exec_traced(argv, envp, cwd)
            finally:
                os._exit(127)
        self.root_pid = pid
        try:
            self._remember_spawn(pid)
            _, status = os.waitpid(pid, os.WUNTRACED if self._seize_mode else 0)
            if not os.WIFSTOPPED(status):
                raise RuntimeError("inherited child failed before trace setup")
            self._attach_initial(pid)
            with self._lock:
                self._options_applied.add(pid)
            self._inherited_terminal.claim(pid)
            pt.ptrace(pt.PTRACE_CONT, pid, 0, 0)
        except BaseException:
            self.kill()
            self._run()
            self._inherited_terminal.restore()
            raise

    def _fork_pty(self, argv, envp, cwd) -> None:
        master, slave = os.openpty()
        self.pty_master = master
        self.resize_terminal(*self._pty_size)
        os.set_blocking(master, False)
        try:
            pid = os.fork()
        except BaseException:
            os.close(master)
            os.close(slave)
            self.pty_master = None
            raise
        if pid == 0:
            try:
                os.close(master)
                os.setsid()
                fcntl.ioctl(slave, termios.TIOCSCTTY, 0)
                for target in (0, 1, 2):
                    os.dup2(slave, target)
                if slave > 2:
                    os.close(slave)
                self._exec_traced(argv, envp, cwd)
            finally:
                os._exit(127)
        os.close(slave)
        self.root_pid = pid
        self._remember_spawn(pid)
        _, status = os.waitpid(pid, os.WUNTRACED if self._seize_mode else 0)
        if not os.WIFSTOPPED(status):
            os.close(master)
            self.pty_master = None
            raise RuntimeError("PTY child failed before trace setup")
        self._attach_initial(pid)
        with self._lock:
            self._options_applied.add(pid)
        # Keep the master alive for writes; the reader owns a duplicate.
        self._stdout_reader = threading.Thread(
            target=self._drain_pipe,
            args=(os.dup(master), self._stdout_buf),
            name=f"agproxy_ptrace-{pid}-terminal",
            daemon=True,
        )
        self._stdout_reader.start()
        pt.ptrace(pt.PTRACE_CONT, pid, 0, 0)

    def write_terminal(self, data: bytes) -> None:
        with self._terminal_write_lock:
            if self.pty_master is None:
                raise RuntimeError("terminal is closed")
            remaining = memoryview(data)
            deadline = time.monotonic() + 15
            while remaining:
                try:
                    written = os.write(self.pty_master, remaining)
                    if written <= 0:
                        raise RuntimeError("terminal input closed")
                    remaining = remaining[written:]
                except BlockingIOError:
                    timeout = deadline - time.monotonic()
                    if timeout <= 0 or not select.select([], [self.pty_master], [], timeout)[1]:
                        raise RuntimeError("terminal input timed out") from None

    def resize_terminal(self, columns: int, rows: int) -> None:
        if not (1 <= columns <= 4096 and 1 <= rows <= 4096):
            raise ValueError("invalid terminal dimensions")
        with self._terminal_write_lock:
            if self.pty_master is None:
                raise RuntimeError("terminal is closed")
            fcntl.ioctl(
                self.pty_master, termios.TIOCSWINSZ, struct.pack("HHHH", rows, columns, 0, 0)
            )
        with self._lock:
            if self._terminal_screen is not None:
                self._terminal_screen.resize(lines=rows, columns=columns)

    def close_terminal(self) -> None:
        with self._terminal_write_lock:
            if self.pty_master is not None:
                os.close(self.pty_master)
                self.pty_master = None

    @staticmethod
    def _write_stdin(fd: int, data: bytes) -> None:
        """Write all of *data* off the tracer thread, then deliver EOF."""
        try:
            remaining = memoryview(data)
            while remaining:
                try:
                    written = os.write(fd, remaining)
                except InterruptedError:
                    continue
                except BrokenPipeError:
                    break
                if written <= 0:
                    break
                remaining = remaining[written:]
        finally:
            try:
                os.close(fd)
            except OSError:
                pass

    def _drain_pipe(self, fd: int, buf: bytearray) -> None:
        """Runs on a dedicated reader thread for the lifetime of the launch
        -- reads until the write end closes (the traced process, and every
        process that inherited the fd, has exited), appending under
        `self._lock` so `read_output()` can snapshot safely from any
        thread. Continuously draining (rather than reading only in
        `wait()`) avoids the traced process blocking on a full pipe buffer
        if it writes more output than one read() call would drain."""
        while True:
            try:
                chunk = os.read(fd, 65536)
            except BlockingIOError:
                select.select([fd], [], [], 0.1)
                continue
            except OSError:
                break
            if not chunk:
                break
            with self._lock:
                buf += chunk
                if self._pty_size is not None:
                    del buf[: -self._output_limit]
                    self._terminal_stream.feed(chunk)
                    self._terminal_generation += 1
            if self._pty_size is not None:
                # Answer cursor-position queries even with no attached viewer.
                combined = self._terminal_tail + chunk
                count = combined.count(b"\x1b[6n")
                self._terminal_tail = combined[-3:]
                for _ in range(count):
                    try:
                        self.write_terminal(b"\x1b[1;1R")
                    except (OSError, RuntimeError):
                        break
        try:
            os.close(fd)
        except OSError:
            pass

    def terminal_screen(self):
        with self._lock:
            screen = self._terminal_screen
            if screen is None:
                raise RuntimeError("process does not have a terminal")
            return (
                list(screen.display),
                screen.cursor.x,
                screen.cursor.y,
                self._terminal_generation,
            )

    def read_output(self) -> "tuple[str, str]":
        with self._lock:
            stdout = bytes(self._stdout_buf)
            stderr = bytes(self._stderr_buf)
        return stdout.decode(errors="replace"), stderr.decode(errors="replace")

    def _child_exec(
        self,
        argv,
        envp,
        cwd,
        stdout_r,
        stdout_w,
        stderr_r,
        stderr_w,
        stdin_r,
        stdin_w,
    ) -> None:
        """Runs ONLY in the forked child, right up until execve replaces it
        (or it _exit()s on failure). No agency machinery is safe to touch
        here -- this is the traced target's process image until exec."""
        os.close(stdout_r)
        os.close(stderr_r)
        os.dup2(stdout_w, 1)
        os.dup2(stderr_w, 2)
        os.close(stdout_w)
        os.close(stderr_w)
        if stdin_r is None:
            # Never inherit the daemon's stdin. Without this, an open,
            # unfed non-tty pipe can make CLIs wait for input that will
            # never arrive.
            devnull_fd = os.open(os.devnull, os.O_RDONLY)
            os.dup2(devnull_fd, 0)
            if devnull_fd != 0:
                os.close(devnull_fd)
            else:
                os.set_inheritable(0, True)
        else:
            assert stdin_w is not None
            os.close(stdin_w)
            os.dup2(stdin_r, 0)
            if stdin_r != 0:
                os.close(stdin_r)
            else:
                os.set_inheritable(0, True)
        self._exec_traced(argv, envp, cwd)

    def _exec_traced(self, argv, envp, cwd) -> None:
        if cwd:
            os.chdir(cwd)
        if not self._seize_mode:
            pt.ptrace(pt.PTRACE_TRACEME, 0, 0, 0)
        # Sync with parent: it must set PTRACE_O_TRACESECCOMP before we
        # install the filter and exec, or the syscall traps ENOSYS instead.
        os.kill(os.getpid(), signal.SIGSTOP)
        _seccomp_filter.install_trace_filter(
            self._syscalls,
            self._time is not None,
            self._time is not None and self._time.virtualize_realtime,
            self._cpu_pinning,
        )
        try:
            os.execve(argv[0], argv, dict(envp))
        except BaseException as exc:
            # Raw fd 2, not sys.stderr: a forked child under pytest inherits
            # a monkeypatched stderr that never reaches the real fd.
            os.write(2, f"agproxy_ptrace: execve({argv[0]!r}) failed: {exc!r}\n".encode())
            os._exit(126)

    def _run(self) -> None:
        """Runs on the same dedicated tracer thread as `_fork_and_exec()`
        (which has already handled the root process's initial stop and
        PTRACE_SETOPTIONS by the time this is called -- see `start()`)."""
        assert self.root_pid is not None
        self._idle_polls = 0
        while True:
            try:
                self._run_loop_body()
            except ChildProcessError:
                # No traceable process remains: the tree's natural end.
                self._forget_every_known_pid(observation_lost=True)
                break
            except BaseException as exc:
                # A dead tracer must never leave the tree running: its seccomp
                # filter survives the tracer, and with no tracer attached every
                # SECCOMP_RET_TRACE syscall returns ENOSYS (clock_gettime under
                # time_control, execve, ...). Kill the tree, record the cause,
                # and surface it through wait() so the attempt fails with the
                # tracer's real error instead of a downstream ENOSYS.
                self._tracer_error = exc
                logging.getLogger(__name__).exception(
                    "agproxy_ptrace tracer thread died; killing traced tree"
                )
                self._kill_tree_from_tracer()
                self._forget_every_known_pid()
                break

    def _spawned_task(self, pid: int) -> "int | None":
        """The task created by the fork, vfork or clone whose event stop *pid* is
        in, or None when the stop can no longer be read reliably.

        A SIGKILL landing after the stop was reported lets the tracee run on to its
        exit stop, whose event message is the exit code rather than a pid, or removes
        the tracee altogether. Only a task this thread traces, or one already seen
        through its own stops, is adopted; the real child is otherwise found later
        from its first stop.
        """
        try:
            task = pt.get_eventmsg(pid)
        except pt.PtraceError as exc:
            if exc.errno != errno.ESRCH:
                raise
            return None
        with self._lock:
            already_seen = (
                task in self._known_pids
                or task in self._unannounced_pids
                or task in self._exited_unannounced
            )
        return task if already_seen or _is_traced_by_current_thread(task) else None

    def _forget_every_known_pid(self, *, observation_lost: bool = False) -> None:
        """Drop every tracked pid with an unknown exit status. `_forget` takes
        `_lock` itself, so it must be called with the lock released."""
        with self._lock:
            pending = list(self._known_pids)
            if pending and observation_lost:
                self._exit_observation_lost = True
        for pid in pending:
            self._forget(pid, -1)

    def _run_loop_body(self) -> None:
        """One turn of the trace loop's wait/dispatch cycle. Runs on the
        dedicated tracer thread; returns to _run() between iterations."""
        with self._lock:
            pending = list(self._known_pids)
            to_resume = list(self._resume_requests)
            self._resume_requests.clear()
            self._resume_in_progress.update(pid for pid, _, _ in to_resume)
            everything_parked = (
                bool(pending)
                and self._pause_requested
                and self._known_pids <= self._stopped_tasks()
            )
            # Tasks parked inside a syscall stop cannot run injected syscalls.
            injectable_pids = [
                pid
                for pid in self._parked_pids
                if pid not in self._parked_restarts and pid not in self._gpu_waiting
            ]
            gpu_grants, self._gpu_grants = self._gpu_grants, []
        if self._time is not None:
            if to_resume and self._time.frozen:
                self._time.thaw()
            elif everything_parked and not self._time.frozen:
                self._time.freeze(injectable_pids)
        for pid, hidden_devices in gpu_grants:
            if pid not in self._gpu_waiting:
                continue  # the task died while it waited
            with self._lock:
                stop, regs, decision = self._gpu_waiting.pop(pid)
                self._parked_pids.discard(pid)
            if hidden_devices is None:
                decision = StopDecision(kind="deny")
            else:
                decision = StopDecision(
                    "rewrite" if decision.env_overrides else "allow",
                    env_overrides=decision.env_overrides,
                    call_id=decision.call_id,
                    hidden_devices=list(hidden_devices),
                )
                self._gpu_holders.add(pid)
            self._finish_seccomp_stop(pid, stop, regs, decision)
            if self._paused_by_gpu_wait and not self._gpu_waiting:
                self._paused_by_gpu_wait = False
                self.resume()
        # resume()'s PTRACE_CONT must be issued from this dedicated
        # tracer thread -- ptrace's tracer identity is per-thread, so a
        # call from resume()'s own (arbitrary) caller thread would fail.
        # resume() only queues the pids here; this loop is what actually
        # restarts them, on its very next iteration.
        for pid, request, data in to_resume:
            restarted = self._restart(pid, request, data)
            with self._lock:
                if restarted is False:
                    self._resume_unobserved.add(pid)
                self._resume_in_progress.discard(pid)
        # A kill can overtake a clone notification. Its auto-attached child
        # still needs its exit-stop resumed, even though it never entered
        # _known_pids. Waiting only on known PIDs strands that child and
        # leaves the group leader a zombie. Scope -1 to THIS tracer thread
        # so concurrent harnesses and host subprocesses keep their own waits.
        got_pid, status = os.waitpid(-1, os.WNOHANG | pt.WAIT_ALL | pt.WAIT_NOTHREAD)
        if got_pid == 0:
            self._idle_polls += 1
            if self._idle_polls > _BUSY_POLLS_AFTER_EVENT:
                time.sleep(self._poll_interval_s)
            return  # nothing to dispatch this iteration
        self._idle_polls = 0
        with self._lock:
            unknown = got_pid not in self._known_pids
        if unknown:
            self._remember_spawn(got_pid, is_process=None, unannounced=True)
        self._dispatch(got_pid, status)

    def _dispatch(self, pid: int, status: int) -> None:
        if os.WIFEXITED(status):
            self._forget(pid, os.WEXITSTATUS(status))
        elif os.WIFSIGNALED(status):
            self._forget(pid, -os.WTERMSIG(status))
        else:
            assert os.WIFSTOPPED(status), (pid, status)
            sig = os.WSTOPSIG(status)
            event = (status >> 16) & 0xFF

            if event == pt.PTRACE_EVENT_STOP:
                newborn = pid not in self._options_applied
                if newborn:
                    self._classify_pending_clone(pid)
                    pt.ptrace(pt.PTRACE_SETOPTIONS, pid, 0, pt.ALL_TRACE_OPTIONS)
                    self._options_applied.add(pid)
                with self._lock:
                    parked = pid in self._held_pids
                    if parked:
                        self._parked_pids.add(pid)
                        self._state_changed.notify_all()
                if parked:
                    pass
                elif (
                    self._inherit_stdio
                    and not newborn
                    and sig
                    in (
                        signal.SIGSTOP,
                        signal.SIGTSTP,
                        signal.SIGTTIN,
                        signal.SIGTTOU,
                    )
                ):
                    # Unlike a signal-delivery or debugger stop, this means the
                    # kernel has actually stopped the job. LISTEN keeps it stopped
                    # until SIGCONT, without swallowing native shell job control.
                    _ptrace_ignoring_esrch(pt.PTRACE_LISTEN, pid)
                    if pid == self.root_pid and self._job_stop_callback is not None:
                        self._job_stop_callback(sig)
                else:
                    self._restart(pid)
            else:
                with self._lock:
                    needs_options = pid not in self._options_applied
                if needs_options:
                    # First-ever stop for this pid -- either the root process's
                    # post-TRACEME/SIGSTOP stop (handled separately in _run() for
                    # the root, so in practice this branch only fires for a newly
                    # auto-attached fork/vfork/clone child) or, defensively, any
                    # other pid we somehow see before applying options to it.
                    self._classify_pending_clone(pid)
                    _ptrace_ignoring_esrch(pt.PTRACE_SETOPTIONS, pid, 0, pt.ALL_TRACE_OPTIONS)
                    with self._lock:
                        self._options_applied.add(pid)
                    self._restart(pid)
                elif sig == signal.SIGTRAP and event == pt.PTRACE_EVENT_SECCOMP:
                    self._handle_seccomp_stop(pid)
                else:
                    pending_exit = None
                    if sig == signal.SIGTRAP and event == 0:
                        with self._lock:
                            pending_exit = self._pending_syscall_exit.pop(pid, None)
                    if pending_exit is not None:
                        self._handle_syscall_exit_stop(pid, pending_exit)
                    elif sig == signal.SIGTRAP and event in (
                        pt.PTRACE_EVENT_FORK,
                        pt.PTRACE_EVENT_VFORK,
                        pt.PTRACE_EVENT_CLONE,
                    ):
                        new_pid = self._spawned_task(pid)
                        if new_pid is not None:
                            if pid in self._gpu_holders:
                                self._gpu_holders.add(new_pid)
                            if pid in self._hidden_devices_of_task:
                                self._hidden_devices_of_task[new_pid] = (
                                    self._hidden_devices_of_task[pid]
                                )
                            if event == pt.PTRACE_EVENT_VFORK:
                                self._vfork_blocked_parents[new_pid] = pid
                            if self._time is not None:
                                self._time.on_spawn(pid, new_pid)
                            self._remember_spawn(
                                new_pid,
                                is_process=None if event == pt.PTRACE_EVENT_CLONE else True,
                            )
                        self._restart(pid)
                    elif sig == signal.SIGTRAP and event == pt.PTRACE_EVENT_EXEC:
                        self._commit_exec(pid)
                        self._vfork_blocked_parents.pop(pid, None)
                        self._apply_memory_cap(pid)
                        if (
                            self._apply_exec_environment(pid)
                            and self._apply_gpu_scope(pid)
                            and self._time is not None
                        ):
                            try:
                                self._time.on_exec(pid)
                            except ScratchMappingError as error:
                                self._kill_task_without_scratch_mapping(pid, error)
                            except OSError:
                                pass  # an unreadable stack just leaves this image on the real clock
                        self._restart(pid)
                    elif sig == signal.SIGTRAP and event == pt.PTRACE_EVENT_EXIT:
                        # Process disappearance itself is handled via WIFEXITED or
                        # WIFSIGNALED above; the pre-exit notification just resumes.
                        _ptrace_ignoring_esrch(pt.PTRACE_CONT, pid, 0, 0)
                    else:
                        # A real signal being delivered to the tracee -- forward it
                        # untouched, except don't forward a bare SIGTRAP (which shouldn't
                        # occur here with the options above, but must never be forwarded
                        # as a real signal if it somehow does).
                        forward = 0 if sig == signal.SIGTRAP else sig
                        parked = False
                        if sig == signal.SIGSTOP:
                            # Re-injecting SIGSTOP via PTRACE_CONT does not actually suspend
                            # a tracee -- restarting it always resumes it regardless of
                            # which signal is passed in the restart. The only way to truly
                            # hold it stopped is to withhold the restart call entirely once
                            # pause() has asked for this pid to stop -- see pause()/resume().
                            with self._lock:
                                if pid in self._pause_stop_pids:
                                    self._pause_stop_pids.discard(pid)
                                    forward = 0
                                if pid in self._held_pids:
                                    self._parked_pids.add(pid)
                                    self._state_changed.notify_all()
                                    parked = True
                        if not parked:
                            self._restart(pid, data=forward)

    def _restart(self, pid, request=None, data=0):
        # Every stop is a safe pause boundary, including syscall and clone
        # stops that can overtake a pending SIGSTOP. Retain the restart mode
        # so resume still observes an admitted syscall's matching exit.
        with self._lock:
            if request is None:
                request = pt.PTRACE_SYSCALL if pid in self._pending_syscall_exit else pt.PTRACE_CONT
            if pid in self._held_pids:
                self._parked_pids.add(pid)
                self._parked_restarts[pid] = (request, data)
                self._state_changed.notify_all()
                return None
        return _ptrace_ignoring_esrch(request, pid, 0, data)

    def pause(self) -> None:
        """Request a stop for every known task, holding it at its next stop.

        Each thread needs its own signal. Any intervening syscall/clone/exec
        stop also parks the task before it can execute further userspace.

        Returns once the stops have been requested; wait_paused() blocks
        until they have taken hold. A task spawned while the pause is
        pending is held from its first stop (see _remember_spawn()).
        """
        with self._lock:
            pids = list(self._known_pids)
            self._pause_requested = True
            self._held_pids |= set(pids)
            for pid in pids:
                try:
                    _stop_task(pid)
                    self._pause_stop_pids.add(pid)
                except (ProcessLookupError, FileNotFoundError):
                    # The task exited between its last wait status and pause.
                    pass

    def _stopped_tasks(self) -> "set[int]":
        """Tasks that cannot run anything: those parked, and each vfork parent asleep in
        the kernel until its child execs or exits. Call with the lock held.

        A pause that reaches the child before its exec leaves the parent unable to park,
        since the signal it holds is only delivered once the child lets it wake.
        """
        return self._parked_pids | set(self._vfork_blocked_parents.values())

    def _control_snapshot(self) -> dict:
        """Observe tracer-owned tasks, never infer application from sent signals."""
        with self._lock:
            known = set(self._known_pids)
            parked = known & self._parked_pids
            if self._exit_observation_lost:
                local = "unknown"
            elif self._finished.is_set() and not known:
                local = "exited"
            elif not known or self._pending_clone_pids:
                local = "pending"
            elif known <= self._held_pids and known <= self._stopped_tasks():
                local = "suspended"
            elif (
                not (known & self._held_pids)
                and not parked
                and not self._resume_requests
                and not self._resume_in_progress
                and not (known & self._resume_unobserved)
            ):
                local = "continued"
            else:
                local = "pending"
            return {
                "local_state": local,
                "task_count": len(known),
                "parked_count": len(parked),
                "returncode": self._returncode,
            }

    def wait_paused(self, timeout: "float | None" = None) -> bool:
        """Block until every live pid is parked after pause(). False on
        timeout, or if resume() cancelled the pause while waiting."""
        with self._state_changed:
            self._state_changed.wait_for(
                lambda: not self._pause_requested or self._known_pids <= self._stopped_tasks(),
                timeout,
            )
            return self._pause_requested and self._known_pids <= self._stopped_tasks()

    def _attach_initial(self, pid):
        if not self._seize_mode:
            pt.ptrace(pt.PTRACE_SETOPTIONS, pid, 0, pt.ALL_TRACE_OPTIONS)
            return
        pt.ptrace(pt.PTRACE_SEIZE, pid, 0, pt.ALL_TRACE_OPTIONS)
        pt.ptrace(pt.PTRACE_INTERRUPT, pid, 0, 0)
        _, status = os.waitpid(pid, pt.WAIT_ALL)
        if not os.WIFSTOPPED(status):
            raise RuntimeError("Initial SEIZE attachment did not stop the child")
        os.kill(pid, signal.SIGCONT)

    def resume(self) -> None:
        """Queue the deferred PTRACE_CONT for every pid pause() withheld --
        actually issued by _run() on the dedicated tracer thread, since
        ptrace() calls are only valid from the thread that attached (this
        method itself may be called from any thread, e.g. a control-route
        handler)."""
        with self._lock:
            parked = [pid for pid in self._parked_pids if pid not in self._gpu_waiting]
            self._parked_pids.difference_update(parked)
            self._held_pids.clear()
            for pid in parked:
                request = pt.PTRACE_SYSCALL if pid in self._pending_syscall_exit else pt.PTRACE_CONT
                request, data = self._parked_restarts.pop(pid, (request, 0))
                self._resume_requests.append((pid, request, data))
            self._pause_requested = False
            self._state_changed.notify_all()

    def _handle_seccomp_stop(self, pid: int) -> None:
        try:
            regs = pt.get_regs(pid)
        except pt.PtraceError as exc:
            if exc.errno != errno.ESRCH:
                raise
            return  # the task died; waitpid reports its exit
        nr = regs.orig_rax
        if self._cpu_pinning and nr == pt.SYSCALL_NUMBERS["sched_setaffinity"]:
            self._keep_affinity_request_inside_cap(pid, regs)
            self._restart(pid)
            return
        if self._time is not None and nr in _TIME_TRAP_SYSCALLS:
            try:
                self._time.on_trap(pid, regs)
            except OSError:
                pass  # a bad user pointer: the kernel will fail the call itself
            self._restart(pid)
            return
        name = pt.SYSCALL_NAMES_BY_NUMBER.get(nr, f"nr:{nr}")
        try:
            argv, envp, path, address, port = _resolve_syscall_args(pid, regs, nr)
        except (OSError, ValueError, struct.error):
            # The tracee died or scribbled its arg pointers between the trap
            # and this read (process_vm_readv/PEEKDATA failures are OSError/
            # PtraceError; a short word read raises struct.error; a bad UTF-8
            # tail in read_cstring raises UnicodeDecodeError, a ValueError).
            # Deliver the event with unresolved args -- the same shape an
            # unknown syscall number produces -- rather than killing the
            # tracer over an unreadable argument.
            argv, envp, path, address, port = None, None, None, None, None
        stop = SeccompStop(
            pid=pid,
            syscall=name,
            syscall_nr=nr,
            argv=argv,
            envp=envp,
            path=path,
            timestamp=time.time(),
            address=address,
            port=port,
        )
        if name in ("connect", "getsockopt"):
            stop.socket_fd = ctypes.c_int(regs.rdi).value
        if name == "getsockopt":
            stop.socket_option = (
                ctypes.c_int(regs.rsi).value,
                ctypes.c_int(regs.rdx).value,
                regs.r10,
            )
        if self._file_access and name in ("read", "pread64", "readv"):
            from .file_access import fd_metadata

            stop.file_access = fd_metadata(pid, regs.rdi)
        decision = self._syscall_hook(stop)
        if decision.gpu_state == "granted":
            self._gpu_holders.add(pid)
        elif decision.gpu_state == "pending" and self._gpu_wait_hook is not None:
            with self._lock:
                self._gpu_waiting[pid] = (stop, regs, decision)
                self._parked_pids.add(pid)
                self._state_changed.notify_all()
            if not self._pause_requested:
                self._paused_by_gpu_wait = True
                self.pause()

            def wait_for_gpus() -> None:
                try:
                    hidden_devices = self._gpu_wait_hook(stop)
                except Exception:  # noqa: BLE001 - a failed wait denies this exec, not the tracer
                    hidden_devices = None
                with self._lock:
                    self._gpu_grants.append((pid, hidden_devices))

            agprof.spawn_traced(wait_for_gpus).start()
            return
        self._finish_seccomp_stop(pid, stop, regs, decision)

    def _finish_seccomp_stop(
        self, pid: int, stop: SeccompStop, regs: "pt.UserRegsStruct", decision: StopDecision
    ) -> None:
        nr = stop.syscall_nr
        is_exec = nr in (pt.SYSCALL_NUMBERS["execve"], pt.SYSCALL_NUMBERS["execveat"])
        if decision.kind == "deny":
            # Skip the syscall (orig_rax=-1) and make it appear to have
            # returned -EPERM, in two separate GETREGS/SETREGS round-trips
            # -- validated this way during development; combining both
            # register writes into a single SETREGS call is unverified and
            # deliberately not attempted here.
            regs.orig_rax = ctypes.c_ulonglong(-1).value
            pt.set_regs(pid, regs)
            regs2 = pt.get_regs(pid)
            regs2.rax = ctypes.c_ulonglong((-_EPERM) & 0xFFFFFFFFFFFFFFFF).value
            pt.set_regs(pid, regs2)
        if is_exec:
            # The syscall entry is only a candidate: exec can still fail
            # (ENOENT, EACCES, malformed image, ...). Commit it only if the
            # kernel later reports PTRACE_EVENT_EXEC.
            with self._lock:
                if decision.kind == "deny":
                    self._pending_exec_paths.pop(pid, None)
                else:
                    self._pending_exec_paths[pid] = stop.path
                if decision.kind == "rewrite" and decision.env_overrides:
                    self._pending_exec_environment[pid] = dict(decision.env_overrides)
                else:
                    self._pending_exec_environment.pop(pid, None)
                if decision.kind != "deny" and decision.hidden_devices:
                    self._pending_hidden_devices[pid] = list(decision.hidden_devices)
                else:
                    self._pending_hidden_devices.pop(pid, None)
        if decision.kind != "deny" and self._syscall_exit_hook is not None:
            # Request the matching syscall-exit-stop instead of resuming
            # freely, so the return value and duration can be reported. A
            # successful exec never reaches it (PTRACE_EVENT_EXEC fires
            # instead, see _commit_exec/_forget's own cleanup of this same
            # entry); a failed exec still returns normally and is handled
            # like any other syscall's exit.
            with self._lock:
                self._pending_syscall_exit[pid] = (stop, decision.call_id)
            self._restart(pid, pt.PTRACE_SYSCALL)
        else:
            self._restart(pid)

    def _apply_exec_environment(self, pid: int) -> bool:
        """Apply the variables staged for *pid*'s exec to its new image; False if it was killed.

        The image has not run yet, so a failed edit is fatal for it rather than letting
        it start with an unscoped environment."""
        with self._lock:
            overrides = self._pending_exec_environment.pop(pid, None)
            others_staged = bool(self._pending_exec_environment)
        if overrides is None and others_staged:
            # A non-leader thread that execs takes over the leader's pid at this stop.
            try:
                former_pid = pt.get_eventmsg(pid)
            except pt.PtraceError:
                former_pid = None
            if former_pid not in (None, pid):
                with self._lock:
                    overrides = self._pending_exec_environment.pop(former_pid, None)
        if not overrides:
            return True
        try:
            apply_environment_overrides(pid, overrides)
        except (OSError, ValueError, struct.error) as exc:
            logging.getLogger(__name__).warning(
                "killing pid %d: could not apply environment overrides to its new image: %r",
                pid,
                exc,
            )
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            return False
        return True

    def _apply_gpu_scope(self, pid: int) -> bool:
        """Hide the device nodes staged for *pid*'s exec from its new image; False if it was killed.

        A task already scoped to hide these nodes (it, or an ancestor, was scoped by an
        earlier exec) is left as it is: it has given up the privilege scoping needs, and
        its mount namespace already hides them. The image has not run yet, so a failed
        scope is fatal for it rather than letting it start able to see them."""
        with self._lock:
            hidden = self._pending_hidden_devices.pop(pid, None)
            others_staged = bool(self._pending_hidden_devices)
        if hidden is None and others_staged:
            # A non-leader thread that execs takes over the leader's pid at this stop.
            try:
                former_pid = pt.get_eventmsg(pid)
            except pt.PtraceError:
                former_pid = None
            if former_pid not in (None, pid):
                with self._lock:
                    hidden = self._pending_hidden_devices.pop(former_pid, None)
        if not hidden:
            # the harness itself keeps the capability, to scope the commands it starts
            if pid != self.root_pid and holds_ambient_sys_admin(pid):
                return self._scope_or_kill(pid, lambda: drop_sys_admin_in_task(pid))
            return True
        already_hidden = self._hidden_devices_of_task.get(pid, frozenset())
        if already_hidden >= frozenset(hidden):
            return True
        if not self._scope_or_kill(pid, lambda: hide_devices_in_task(pid, hidden)):
            return False
        self._hidden_devices_of_task[pid] = already_hidden | frozenset(hidden)
        return True

    def _scope_or_kill(self, pid: int, scope: "Callable[[], None]") -> bool:
        """Run *scope* on *pid*'s new image; False if it failed and the task was killed."""
        try:
            scope()
        except (OSError, pt.PtraceError, struct.error) as exc:
            if getattr(exc, "errno", None) == errno.ESRCH:
                return False  # the task is already gone
            logging.getLogger(__name__).warning(
                "killing pid %d: could not scope the GPUs of its new image: %r", pid, exc
            )
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            return False
        return True

    def _handle_syscall_exit_stop(self, pid: int, pending: tuple) -> None:
        stop, call_id = pending
        if stop.syscall_nr in (pt.SYSCALL_NUMBERS["execve"], pt.SYSCALL_NUMBERS["execveat"]):
            # Only a failed exec reaches this exit stop; its staged variables are void.
            with self._lock:
                self._pending_exec_environment.pop(pid, None)
                self._pending_hidden_devices.pop(pid, None)
        try:
            regs = pt.get_regs(pid)
            return_value = ctypes.c_longlong(regs.rax).value
            if return_value == 0 and stop.socket_option is not None:
                # Read before the restart: the program may overwrite the value at once.
                try:
                    stop.socket_option_value = struct.unpack(
                        "<i", pt.read_bytes(pid, stop.socket_option[2], 4)
                    )[0]
                except (OSError, struct.error):
                    pass
        except OSError:
            # Tracee may have raced ahead to exit between the exit-stop
            # notification and this GETREGS -- best-effort, skip reporting
            # rather than crash the whole tracer loop over one lost value.
            return_value = None
        finally:
            self._restart(pid)
        if self._syscall_exit_hook is not None and return_value is not None:
            self._syscall_exit_hook(stop, call_id, return_value)

    def _remember_spawn(
        self, pid: int, *, is_process: "bool | None" = True, unannounced: bool = False
    ) -> None:
        with self._lock:
            if pid in self._known_pids:
                self._unannounced_pids.discard(pid)
                return
            if pid in self._exited_unannounced:
                self._exited_unannounced.discard(pid)
                return
            if unannounced:
                self._unannounced_pids.add(pid)
            self._known_pids.add(pid)
            if self._pause_requested or self._held_pids:
                # Threads/children born just before pause must inherit it.
                self._held_pids.add(pid)
            self._state_changed.notify_all()
            if is_process is None:
                self._pending_clone_pids.add(pid)
            elif is_process:
                self._process_pids.add(pid)
                self._spawn_log.append(pid)
            callbacks = list(self._spawn_callbacks) if is_process else []
        self._pin_task(pid)
        for cb in callbacks:
            cb(pid)

    def _classify_pending_clone(self, pid: int) -> None:
        with self._lock:
            if pid not in self._pending_clone_pids:
                return
            self._pending_clone_pids.discard(pid)
        if not _is_thread_group_leader(pid):
            return
        with self._lock:
            self._process_pids.add(pid)
            self._spawn_log.append(pid)
            callbacks = list(self._spawn_callbacks)
        for cb in callbacks:
            cb(pid)

    def _commit_exec(self, pid: int) -> None:
        # The staged syscall pathname is the user-facing command identity and
        # PTRACE_EVENT_EXEC confirms that exact attempt succeeded. This keeps
        # script launchers named for the requested script (for example
        # ``claude``) instead of procfs' shebang interpreter (``node``).
        # procfs remains the fallback when exec syscalls were not trapped or
        # execveat used an empty pathname.
        procfs_path = _kernel_executable_path(pid)
        with self._lock:
            staged_path = self._pending_exec_paths.pop(pid, None)
            # A successful exec never produces the syscall-exit-stop this
            # entry was waiting for -- PTRACE_EVENT_EXEC preempts it. Retain
            # the admission so the exec event can complete it below.
            pending_exit = self._pending_syscall_exit.pop(pid, None)
            executable_path = staged_path or procfs_path
            is_process = pid in self._process_pids
            if is_process:
                self._exec_log.append((pid, executable_path))
                callbacks = list(self._exec_callbacks)
            else:
                callbacks = []
        if pending_exit is not None and self._syscall_exit_hook is not None:
            stop, call_id = pending_exit
            # execve has no userspace return on success. The kernel exec event
            # is the authoritative successful completion boundary.
            self._syscall_exit_hook(stop, call_id, 0)
        for callback in callbacks:
            callback(pid, executable_path)
        if is_process and pid == self.root_pid:
            # Callbacks are synchronous while the tracee is stopped. Publish
            # readiness only after lifecycle consumers have applied the
            # kernel-confirmed executable name.
            self._root_image_ready.set()

    def _forget(self, pid: int, exit_code: int) -> None:
        if pid == self.root_pid and self._inherited_terminal is not None:
            self._inherited_terminal.restore()
        with self._lock:
            self._known_pids.discard(pid)
            if pid in self._unannounced_pids:
                self._unannounced_pids.discard(pid)
                self._exited_unannounced.add(pid)
            self._parked_pids.discard(pid)
            self._held_pids.discard(pid)
            self._state_changed.notify_all()
            self._pending_clone_pids.discard(pid)
            self._pending_exec_paths.pop(pid, None)
            self._pending_exec_environment.pop(pid, None)
            self._pending_hidden_devices.pop(pid, None)
            self._hidden_devices_of_task.pop(pid, None)
            unreported_syscall = self._pending_syscall_exit.pop(pid, None)
            self._gpu_waiting.pop(pid, None)
            self._vfork_blocked_parents.pop(pid, None)
            self._options_applied.discard(pid)
            self._parked_pids.discard(pid)
            self._resume_unobserved.discard(pid)
            self._parked_restarts.pop(pid, None)
            self._pause_stop_pids.discard(pid)
            if self._time is not None:
                self._time.on_exit(pid)
            if pid == self.root_pid:
                self._returncode = exit_code
            was_process = pid in self._process_pids
            self._process_pids.discard(pid)
            if was_process:
                self._exit_log.append((pid, exit_code))
            callbacks = list(self._exit_callbacks) if was_process else []
        for cb in callbacks:
            cb(pid, exit_code)
        if unreported_syscall is not None and self._syscall_exit_hook is not None:
            # The task ended inside an admitted syscall, so its result is unknown.
            stop, call_id = unreported_syscall
            try:
                self._syscall_exit_hook(stop, call_id, None)
            except Exception:  # noqa: BLE001 - telemetry about a dead task never stops the tracer
                logging.getLogger(__name__).warning(
                    "could not report the unfinished %s of pid %d", stop.syscall, pid, exc_info=True
                )
        if pid in self._gpu_holders:
            self._gpu_holders.discard(pid)
            if self._gpu_exit_hook is not None:
                self._gpu_exit_hook(pid)
        if pid == self.root_pid:
            # Failed/denied execs never produce PTRACE_EVENT_EXEC. Unblock
            # launch after their exit callbacks preserve the failed
            # lifecycle under its honest ``<unknown>`` identity.
            self._root_image_ready.set()

    def join(self, timeout: "float | None" = None) -> "int | None":
        """Block until the root process (and everything it spawned) has
        exited, or *timeout* elapses. Returns the root process's exit code,
        or None if the timeout elapsed first. Also waits for the
        stdout/stderr reader threads to observe EOF, so `read_output()`
        is guaranteed complete once this returns non-None -- the pipe
        write ends only close once every process holding them (the root
        and everything it forked) has exited, which _finished already
        waits for, but the reader threads still need a moment to drain
        the last chunk and notice the resulting EOF themselves."""
        if not self._finished.wait(timeout):
            return None
        if self._thread is not None:
            self._thread.join()
        if self._stdout_reader is not None:
            self._stdout_reader.join()
        if self._stderr_reader is not None:
            self._stderr_reader.join()
        if self._stdin_writer is not None:
            self._stdin_writer.join()
        return self._returncode

    def wait_for_root_exit(self, timeout: "float | None" = None) -> "int | None":
        """Block until the root process has exited, whatever its descendants
        are still doing, or *timeout* elapses. Returns the root's exit code, or
        None if the timeout elapsed first."""
        with self._lock:
            if not self._state_changed.wait_for(lambda: self._returncode is not None, timeout):
                return None
            return self._returncode

    def terminate(self) -> None:
        """Deliver SIGTERM and release paused tasks so their handlers can run."""
        with self._lock:
            pids = list(self._known_pids)
            for pid in pids:
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        self.resume()

    def kill(self) -> None:
        with self._lock:
            pids = list(self._known_pids)
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def _kill_tree_from_tracer(self) -> None:
        """Crash-path kill, runnable only on the tracer thread itself: SIGKILL
        every known pid, then PTRACE_CONT it so the pending kill is processed
        -- a tracee sitting in a ptrace stop stays alive (and stopped, holding
        every pipe fd open) until it next runs, and after this handler returns
        the tracer thread exits, leaving no one to resume it."""
        with self._lock:
            pids = list(self._known_pids)
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for pid in pids:
            _ptrace_ignoring_esrch(pt.PTRACE_CONT, pid, 0, 0)
        # Reap what the kill just felled, so the pids don't linger as zombies
        # under this soon-to-exit tracer thread. (_forget takes the lock
        # itself; the loop here must not hold it across the call.)
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            try:
                got_pid, _ = os.waitpid(-1, os.WNOHANG | pt.WAIT_ALL | pt.WAIT_NOTHREAD)
            except ChildProcessError:
                break
            if got_pid == 0:
                time.sleep(0.01)
                continue
            self._forget(got_pid, -1)

"""POSIX harness launch, terminal I/O and best-effort descendant supervision."""

from __future__ import annotations

import errno
import fcntl
import os
import select
import selectors
import signal
import struct
import subprocess
import sys
import termios
import threading
import time
from contextlib import ExitStack, suppress

from .process_info import ProcessInfo, process_info, related_processes
from .terminal import InheritedTerminal, terminal_screen

# Start a fresh interpreter instead of running Python after fork in a threaded
# daemon. Hold exec until the parent has recorded the root and claimed the TTY.
_EXEC_CHILD = """
import fcntl, os, signal, sys, termios
gate, report, pty = map(int, sys.argv[1:4])
try:
    if pty:
        fcntl.ioctl(0, termios.TIOCSCTTY, 0)
    if os.read(gate, 1) != b"x":
        os._exit(126)
    os.close(gate)
    os.set_inheritable(report, False)
    for sig in (signal.SIGPIPE, signal.SIGXFSZ):
        signal.signal(sig, signal.SIG_DFL)
    os.execvpe(sys.argv[4], sys.argv[4:], os.environ)
except BaseException as exc:
    os.write(report, str(exc).encode(errors="replace")[:2048])
    os._exit(127)
"""


class PosixProcess:
    """Control and observe a group of processes owned by one harness launch."""

    def __init__(self, proc, terminal, on_job_stop, master, pty_size):
        self._proc = proc
        self._terminal = terminal
        self._on_job_stop = on_job_stop
        self._master = master
        self._changed = threading.Condition()
        self._close_lock = threading.Lock()
        self._root_done = False
        self._returncode = None
        self._pause_requested = False
        self._closed = False
        self._failure = None
        self._coverage_uncertain = False
        self._stdout = bytearray()
        self._stderr = bytearray()
        self._screen = None
        self._generation = 0
        self._tail = b""
        self._known: dict[int, ProcessInfo] = {}
        self._not_permitted: set[int] = set()
        self._group: int | None = proc.pid
        self._events = None
        if hasattr(select, "kqueue"):
            self._events = select.kqueue()
        if pty_size is not None:
            import pyte

            self._screen = terminal_screen(*pty_size)
            self._screen_stream = pyte.ByteStream(self._screen)
        root = process_info(self.root_pid)
        self._coverage_uncertain = root is None
        self._remember(root)

    @classmethod
    def launch(
        cls,
        argv,
        env,
        *,
        cwd="",
        inherit_stdio=False,
        policy=None,
        ag=None,
        on_job_stop=None,
        stdin_data=None,
        pty_size=None,
    ) -> PosixProcess:
        if inherit_stdio and (stdin_data is not None or pty_size is not None):
            raise ValueError("inherited stdio cannot be combined with captured pipes or a PTY")
        if pty_size is not None and stdin_data is not None:
            raise ValueError("PTY input must be sent through the terminal")
        if on_job_stop is not None and not inherit_stdio:
            raise ValueError("job control requires inherited stdio")
        terminal = InheritedTerminal() if inherit_stdio else None
        proc = handle = master = slave = None
        try:
            with ExitStack() as fds, ExitStack() as child_fds:
                gate, release = os.pipe()
                child_fds.callback(os.close, gate)
                fds.callback(os.close, release)
                report, error_fd = os.pipe()
                fds.callback(os.close, report)
                child_fds.callback(os.close, error_fd)
                if pty_size is not None:
                    master, slave = os.openpty()
                    child_fds.callback(os.close, slave)
                    _resize(master, *pty_size)
                    os.set_blocking(master, False)
                    io = {"stdin": slave, "stdout": slave, "stderr": slave}
                elif inherit_stdio:
                    io = {}
                else:
                    io = {
                        "stdin": subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
                        "stdout": subprocess.PIPE,
                        "stderr": subprocess.PIPE,
                    }
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-I",
                        "-S",
                        "-c",
                        _EXEC_CHILD,
                        str(gate),
                        str(error_fd),
                        str(int(master is not None)),
                        *argv,
                    ],
                    env=env,
                    cwd=cwd or None,
                    pass_fds=(gate, error_fd),
                    start_new_session=master is not None,
                    process_group=-1 if master is not None else 0,
                    **io,
                )
                child_fds.close()
                handle = cls(proc, terminal, on_job_stop, master, pty_size)
                if terminal is not None:
                    terminal.claim(proc.pid)
                os.write(release, b"x")
                if not select.select([report], [], [], 10)[0]:
                    raise TimeoutError("The harness did not exec within 10 seconds")
                if error := os.read(report, 2048):
                    raise OSError(f"Could not launch {argv[0]!r}: {error.decode(errors='replace')}")
            handle._start_monitor(stdin_data)
            return handle
        except BaseException:
            if proc is not None:
                with suppress(ProcessLookupError):
                    proc.kill()
                proc.wait(timeout=5)
            if handle is not None and handle._events is not None:
                handle._events.close()
            if master is not None:
                os.close(master)
            if terminal is not None:
                terminal.restore()
            raise

    @property
    def root_pid(self) -> int:
        return self._proc.pid

    @property
    def returncode(self) -> int | None:
        with self._changed:
            return self._returncode

    def _remember(self, info: ProcessInfo | None) -> None:
        if info is None or info.zombie or info.pid in self._known:
            return
        self._known[info.pid] = info
        if self._events is not None:
            flags = select.KQ_NOTE_FORK | select.KQ_NOTE_EXEC | select.KQ_NOTE_EXIT
            with suppress(ProcessLookupError):
                self._events.control(
                    [select.kevent(info.pid, select.KQ_FILTER_PROC, select.KQ_EV_ADD, flags)], 0
                )

    def _refresh(self) -> None:
        for pid, original in list(self._known.items()):
            info = process_info(pid)
            if info is None or info.started != original.started or info.zombie:
                self._known.pop(pid)
                if info is None:
                    try:
                        os.getpgid(pid)
                    except ProcessLookupError:
                        pass
                    else:
                        self._coverage_uncertain = True
            else:
                self._known[pid] = info
        parents = set(self._known)
        seen = set(parents)
        while True:
            for info in related_processes(self._group, parents):
                self._remember(info)
            parents = set(self._known) - seen
            if not parents:
                break
            seen.update(parents)
        if self._root_done and not any(i.group == self._group for i in self._known.values()):
            self._group = None

    def _signal(self, sig, *, unstopped_only=False) -> None:
        for pid, prior in self._known.items():
            info = process_info(pid)
            if info is None or info.started != prior.started or info.zombie:
                continue
            if not (unstopped_only and info.stopped):
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    pass
                except PermissionError:
                    # Visible but not ours to control, such as a command run by sudo.
                    self._not_permitted.add(pid)

    def _start_monitor(self, stdin_data) -> None:
        self._thread = threading.Thread(
            target=self._monitor,
            args=(stdin_data,),
            name=f"harness-process-{self.root_pid}",
            daemon=True,
        )
        self._thread.start()

    def _monitor(self, stdin_data) -> None:
        streams = {self._master: self._stdout} if self._master is not None else {}
        for pipe, target in ((self._proc.stdout, self._stdout), (self._proc.stderr, self._stderr)):
            if pipe is not None:
                streams[pipe.fileno()] = target
        stdin = self._proc.stdin
        pending_input = memoryview(stdin_data or b"")
        try:
            with selectors.DefaultSelector() as reader:
                for fd in streams:
                    os.set_blocking(fd, False)
                    reader.register(fd, selectors.EVENT_READ)
                if stdin is not None:
                    os.set_blocking(stdin.fileno(), False)
                while True:
                    with self._changed:
                        if self._closed:
                            return
                        self._refresh()
                        job_stop = self._read_root_status()
                        if self._pause_requested:
                            self._signal(signal.SIGSTOP, unstopped_only=True)
                        self._changed.notify_all()
                    if job_stop is not None and self._on_job_stop is not None:
                        self._on_job_stop(job_stop)
                    if stdin is not None:
                        try:
                            if pending_input:
                                pending_input = pending_input[
                                    os.write(stdin.fileno(), pending_input) :
                                ]
                        except BlockingIOError:
                            pass
                        except BrokenPipeError:
                            pending_input = pending_input[len(pending_input) :]
                        if not pending_input:
                            stdin.close()
                            stdin = None
                    self._read_output(reader, streams)
                    with self._changed:
                        if self._root_done and not self._known and not streams:
                            return
                    if self._events is None:
                        time.sleep(0.015)
                    else:
                        self._events.control([], 64, 0.015)
        except Exception as error:
            with self._changed:
                self._failure = error
                self._coverage_uncertain = True
        finally:
            for pipe in (stdin, self._proc.stdout, self._proc.stderr):
                if pipe is not None:
                    pipe.close()
            with self._changed:
                self._changed.notify_all()

    def _read_root_status(self) -> int | None:
        if self._root_done:
            return None
        pid, status = os.waitpid(self.root_pid, os.WNOHANG | os.WUNTRACED)
        if not pid:
            return None
        if os.WIFSTOPPED(status):
            sig = os.WSTOPSIG(status)
            return sig if sig in (signal.SIGTSTP, signal.SIGTTIN, signal.SIGTTOU) else None
        self._returncode = os.waitstatus_to_exitcode(status)
        self._proc.returncode = self._returncode
        self._root_done = True
        return None

    def _read_output(self, reader, streams) -> None:
        for key, _ in reader.select(0):
            fd = key.fd
            try:
                data = os.read(fd, 65536)
            except BlockingIOError:
                continue
            except OSError as exc:
                if fd != self._master or exc.errno != errno.EIO:
                    raise
                data = b""
            if not data:
                reader.unregister(fd)
                streams.pop(fd)
                continue
            with self._changed:
                buffer = streams[fd]
                buffer.extend(data)
                if self._screen is not None:
                    del buffer[:-1_048_576]
                    self._screen_stream.feed(data)
                    self._generation += 1
                    combined = self._tail + data
                    self._tail = combined[-3:]
                    for _ in range(combined.count(b"\x1b[6n")):
                        with suppress(BlockingIOError, OSError):
                            os.write(fd, b"\x1b[1;1R")

    def wait_for_root_exit(self, timeout=None) -> int | None:
        with self._changed:
            self._changed.wait_for(lambda: self._root_done or self._failure is not None, timeout)
            if self._failure is not None:
                raise RuntimeError("Process observation failed") from self._failure
            return self._returncode

    def wait(self, timeout=None) -> tuple[str, str, int]:
        self._thread.join(timeout)
        with self._changed:
            if self._failure is not None:
                raise RuntimeError("Process observation failed") from self._failure
            code = self._returncode if not self._thread.is_alive() else None
            return (
                self._stdout.decode(errors="replace"),
                self._stderr.decode(errors="replace"),
                (code if code is not None else -1),
            )

    def pids(self) -> set[int]:
        with self._changed:
            self._refresh()
            return set(self._known)

    def pause(self) -> None:
        with self._changed:
            self._refresh()
            self._signal(signal.SIGSTOP, unstopped_only=True)
            self._pause_requested = True

    def is_paused(self) -> bool:
        with self._changed:
            return self._pause_requested

    def wait_paused(self, timeout=None) -> bool:
        with self._changed:

            def settled():
                return (
                    self._failure is not None
                    or not self._pause_requested
                    or all(info.stopped for info in self._known.values())
                )

            return (
                self._changed.wait_for(settled, timeout)
                and self._pause_requested
                and not self._coverage_uncertain
                and self._failure is None
            )

    def resume(self) -> None:
        with self._changed:
            self._refresh()
            self._signal(signal.SIGCONT)
            self._pause_requested = False
            self._changed.notify_all()

    def suspend_terminal(self) -> None:
        if self._terminal is not None:
            self._terminal.suspend(self.root_pid, continue_child=lambda: not self.is_paused())

    def terminate(self) -> None:
        with self._changed:
            self._refresh()
            self._signal(signal.SIGTERM)
            self._signal(signal.SIGCONT)
            self._pause_requested = False
            self._changed.notify_all()

    def kill(self) -> None:
        with self._changed:
            self._refresh()
            self._signal(signal.SIGKILL)
            if not self._root_done and self.root_pid not in self._known:
                # An unreaped direct child is still ours even if libproc omitted it.
                with suppress(ProcessLookupError):
                    os.kill(self.root_pid, signal.SIGKILL)
            self._pause_requested = False
            self._changed.notify_all()

    def _control_snapshot(self) -> dict:
        with self._changed:
            self._refresh()
            parked = sum(info.stopped for info in self._known.values())
            count = len(self._known)
            if self._coverage_uncertain or self._failure is not None:
                state = "unknown"
            elif self._root_done and not count:
                state = "exited"
            elif self._pause_requested:
                state = "suspended" if count and parked == count else "pending"
            else:
                state = "pending" if parked else "continued"
            return {
                "local_state": state,
                "returncode": self._returncode,
                "task_count": count,
                "parked_count": parked,
                "coverage": "observed_processes",
            }

    def write_terminal(self, data: bytes) -> None:
        if self._master is None:
            raise RuntimeError("terminal is closed")
        pending = memoryview(data)
        deadline = time.monotonic() + 10
        while pending:
            try:
                pending = pending[os.write(self._master, pending) :]
            except BlockingIOError:
                if not select.select([], [self._master], [], max(0, deadline - time.monotonic()))[
                    1
                ]:
                    raise TimeoutError("terminal input blocked") from None

    def resize_terminal(self, columns: int, rows: int) -> None:
        with self._changed:
            if self._master is None:
                raise RuntimeError("terminal is closed")
            _resize(self._master, columns, rows)
            self._screen.resize(lines=rows, columns=columns)

    def terminal_screen(self):
        with self._changed:
            if self._screen is None:
                raise RuntimeError("process does not have a terminal")
            return (
                list(self._screen.display),
                self._screen.cursor.x,
                self._screen.cursor.y,
                self._generation,
            )

    def terminal_output(self) -> str:
        with self._changed:
            return self._stdout.decode(errors="replace")

    def close(self) -> None:
        with self._close_lock:
            if not self._closed:
                try:
                    deadline = time.monotonic() + 2
                    while True:
                        self.kill()
                        self._thread.join(0.05)
                        if not self._thread.is_alive() or time.monotonic() >= deadline:
                            break
                    if self.pids() - self._not_permitted:
                        raise RuntimeError("Observed harness descendants did not exit")
                finally:
                    with self._changed:
                        self._closed = True
                        self._changed.notify_all()
                    self._thread.join(1)
                    if self._events is not None:
                        self._events.close()
                    if self._master is not None:
                        os.close(self._master)
                        self._master = None
                    if self._terminal is not None:
                        self._terminal.restore()
                    if self._proc.returncode is None:
                        self._proc.wait(timeout=2)


def _resize(fd: int, columns: int, rows: int) -> None:
    if not (1 <= columns <= 4096 and 1 <= rows <= 4096):
        raise ValueError("invalid terminal dimensions")
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, columns, 0, 0))

"""Interactive external-harness attempts, never a headless/pipe fallback.

The daemon still owns process control and policy. Drivers own CLI dialects;
this runner serializes submission, redirection, completion, and retirement.
Native deliberately does not use this module.
"""

from __future__ import annotations

import base64
import json
import threading
import time
from contextlib import nullcontext
from pathlib import PurePosixPath

from ..base import AttemptResult


MAX_SESSION_BYTES = 64 * 1024 * 1024
# A CLI's own log is recorded in parts of at most this many bytes.
CLI_LOG_PART_BYTES = 1024 * 1024
# What a recorded CLI log shows in place of the attempt token.
CLI_LOG_TOKEN_PLACEHOLDER = "[attempt token]"


def restore_session(root, harness, session_id, blob):
    if (session_id is None) != (blob is None):
        raise ValueError("native resume requires both session id and session data")
    if blob is None:
        return
    if len(blob) > MAX_SESSION_BYTES:
        raise ValueError("native session exceeds size limit")
    bundle = json.loads(blob)
    if not isinstance(bundle, dict):
        raise ValueError("invalid native session bundle")
    if (bundle.get("version"), bundle.get("harness"), bundle.get("session_id")) != (
        1,
        harness,
        session_id,
    ):
        raise ValueError("native session bundle identity mismatch")
    files = bundle.get("files")
    if not isinstance(files, dict) or not files or len(files) > 10000:
        raise ValueError("invalid native session file inventory")
    size = 0
    decoded = []
    for name, encoded in files.items():
        path = PurePosixPath(name)
        if str(path) != name or not session_file_allowed(harness, path):
            raise ValueError(f"invalid native session path: {name}")
        data = base64.b64decode(encoded, validate=True)
        size += len(data)
        if size > MAX_SESSION_BYTES:
            raise ValueError("native session exceeds size limit")
        target = root / path
        if not target.resolve().is_relative_to(root.resolve()) or target.is_symlink():
            raise ValueError("unsafe native session destination")
        decoded.append((target, data))
    # Validate the entire envelope before writing any files.
    for target, data in decoded:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def session_file_allowed(harness, path):
    if path.is_absolute() or ".." in path.parts or not path.parts:
        return False
    if harness in _SESSION_FILE_RULES:
        return _SESSION_FILE_RULES[harness](path)
    if harness == "kimi":
        # Kimi 0.42.0 loses the restored model binding if its trust prompt is
        # accepted after resume. Carry forward the decision Agency already
        # approved on the first attempt so later attempts skip that prompt.
        if (
            len(path.parts) == 2
            and path.parts[0] == "workspace-trust"
            and path.name.startswith("wd_")
        ):
            return True
        # The index names each session directory; both are needed to resume.
        if str(path) == "session_index.jsonl":
            return True
        return path.parts[0] == "sessions" and path.suffix in {".jsonl", ".json"}
    return harness == "opencode" and str(path) == "data/opencode/opencode.db"


def _jsonl_sessions(path):
    return path.parts[0] == "sessions" and path.suffix in {".jsonl", ".json"}


def _antigravity_session_file(path):
    # ~/.gemini/antigravity-cli/conversations/<id>.db holds the conversation
    # (SQLite in WAL mode: entries not yet checkpointed are in <id>.db-wal);
    # brain/<id>/ holds the transcripts and tool outputs it refers to.
    if path.parts[:2] != (".gemini", "antigravity-cli") or len(path.parts) < 4:
        return False
    if path.parts[2] == "conversations":
        return path.suffix in {".db", ".db-wal"}
    return path.parts[2] == "brain" and path.suffix in {".jsonl", ".json", ".md", ".txt"}


_SESSION_FILE_RULES = {
    "codex": _jsonl_sessions,
    "grok": _jsonl_sessions,
    "antigravity": _antigravity_session_file,
}


def snapshot_session(root, harness, session_id):
    files = {}
    size = 0
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if not session_file_allowed(harness, PurePosixPath(relative.as_posix())):
            continue
        if (
            path.is_symlink()
            or not path.is_file()
            or not path.resolve().is_relative_to(root.resolve())
        ):
            raise ValueError("unsafe native session file")
        if path.stat().st_size > MAX_SESSION_BYTES - size:
            raise ValueError("native session exceeds size limit")
        data = path.read_bytes()
        size += len(data)
        if size > MAX_SESSION_BYTES:
            raise ValueError("native session exceeds size limit")
        files[relative.as_posix()] = base64.b64encode(data).decode()
    if not files:
        raise RuntimeError(f"{harness} did not persist a native session")
    blob = json.dumps(
        {"version": 1, "harness": harness, "session_id": session_id, "files": files}
    ).encode()
    if len(blob) > MAX_SESSION_BYTES:
        raise ValueError("native session exceeds size limit")
    return blob


class PtyExecution:
    INPUT_TIMEOUT = 60.0
    START_TIMEOUT = 60.0
    ATTEMPT_TIMEOUT = 300.0
    POLL_INTERVAL_S = 0.2

    def __init__(self, driver, runtime, *, cleanup_callbacks=()):
        self.driver = driver
        self.runtime = runtime
        self.handle = None
        self._lock = threading.RLock()
        self._active = False
        self._expected_prompt = None
        self._submission_id = None
        self._submission_started = False
        self._acknowledged = False
        self._stop = None
        self._interrupted = False
        self._failure = None
        self._deadline = 0
        self._cleanup_callbacks = tuple(cleanup_callbacks)
        self._closed = False
        self._launched = False
        # Bytes of each CLI log file already recorded, by path.
        self._cli_log_recorded_bytes = {}
        self.INPUT_TIMEOUT = driver.INPUT_TIMEOUT
        self.START_TIMEOUT = driver.START_TIMEOUT
        self.ATTEMPT_TIMEOUT = driver.ATTEMPT_TIMEOUT

    @staticmethod
    def validate_prompt(prompt):
        if not prompt.strip():
            raise ValueError("native prompt must not be empty")
        if any((ord(c) < 32 and c not in "\n\t") or ord(c) == 127 for c in prompt):
            raise ValueError("native prompt contains terminal control characters")

    def _poll(self):
        """Returns True if the harness showed any sign of life this cycle."""
        events = list(self.driver.events())
        for event in events:
            if event.get("kind") == "submit" and self.driver.prompt_matches(
                event.get("prompt"), self._expected_prompt
            ):
                # A CLI that owns its submission identity reports it here; a driver
                # that mints its own has already set it in _submit.
                if event.get("submission_id"):
                    self._submission_id = event["submission_id"]
                self._acknowledged = True
            if self._submission_id is None:
                # Nothing can complete or be interrupted before a submission exists,
                # but a CLI that fails during startup must not be waited out to
                # the deadline. Once any submission has run, a submission-less event is
                # stale and cannot fail its replacement.
                if not self._submission_started and event.get("kind") == "error":
                    self._failure = event.get("error", "native submission failed")
                continue
            if event.get("submission_id") != self._submission_id:
                continue
            if event["kind"] == "stop":
                self._stop = event
            elif event["kind"] == "interrupt":
                self._interrupted = True
            elif event["kind"] == "error":
                self._failure = event.get("error", "native submission failed")
        return bool(events)

    def _check_alive(self):
        if self._failure:
            raise RuntimeError(self._failure)
        if self.handle.returncode is not None:
            lines, _, _, _ = self.handle.terminal_screen()
            detail = "\n".join(line.rstrip() for line in lines if line.strip())[-2000:]
            message = f"{self.driver.name} process exited ({self.handle.returncode})"
            raise RuntimeError(f"{message}\n{detail}" if detail else message)

    def _wait_until(self, predicate, description, timeout=None):
        deadline = time.monotonic() + (self.INPUT_TIMEOUT if timeout is None else timeout)
        last_poll = time.monotonic()
        while True:
            now = time.monotonic()
            if self.handle.is_paused():
                deadline += now - last_poll
            last_poll = now
            self._poll()
            if predicate():
                return
            self._check_alive()
            if now >= deadline:
                lines, _, _, _ = self.handle.terminal_screen()
                detail = "\n".join(line.rstrip() for line in lines if line.strip())[-2000:]
                if callable(description):
                    description = description()
                message = f"{self.driver.name} timed out waiting for {description}"
                raise RuntimeError(f"{message}\n{detail}" if detail else message)
            time.sleep(self.POLL_INTERVAL_S)

    def _submit(self, text, label):
        self.validate_prompt(text)
        self._submission_started = True
        self._expected_prompt = f"{self.driver.submission_marker(label)}\n{text}"
        # A driver that fences submissions itself returns the identity it just
        # committed; the rest learn it from the CLI's own acknowledgment.
        self._submission_id = self.driver.begin_submission(self._expected_prompt)
        self._acknowledged = False
        self._stop = None
        self._interrupted = False
        generation = self.handle.terminal_screen()[3]
        self.handle.write_terminal(b"\x1b[200~" + self._expected_prompt.encode() + b"\x1b[201~")
        self.driver.pasted(self.handle, self._wait_until, generation)
        self.handle.write_terminal(b"\r")
        self._wait_until(lambda: self._acknowledged, "native prompt acknowledgment")
        self._deadline = time.monotonic() + self.ATTEMPT_TIMEOUT

    def redirect(self, text):
        with self._lock:
            output = False
            if self._active and not self.handle.is_paused():
                self._poll()
                if self._stop is None:
                    try:
                        self.validate_prompt(text)
                    except ValueError:
                        output = False
                    else:
                        try:
                            self._check_alive()
                            self._interrupted = False
                            self.driver.begin_interrupt(self.handle)
                            self.handle.write_terminal(self.driver.interrupt_key)
                            proceed = True
                            if self.driver.confirm_interrupt:
                                self._wait_until(
                                    lambda: (
                                        self.driver.interrupt_pending(self.handle)
                                        or self._stop is not None
                                    ),
                                    "native interrupt confirmation",
                                )
                                if self._stop is not None:
                                    proceed = False
                                else:
                                    self.handle.write_terminal(self.driver.interrupt_key)
                            if proceed:
                                self._wait_until(
                                    lambda: (
                                        self._interrupted
                                        or self._stop is not None
                                        or self.driver.interrupted(self.handle)
                                    ),
                                    "native interruption",
                                )
                                if self._stop is None:
                                    self.driver.clear_input(self.handle, self._wait_until)
                                    self._wait_until(
                                        lambda: self.driver.ready(self.handle),
                                        "empty native input",
                                    )
                                    self._submit(text, "redirect")
                                    output = True
                        except (OSError, RuntimeError) as exc:
                            self._failure = str(exc)
                            self._active = False
                            # Reap before reporting failure: a queued fallback must not race
                            # a partially accepted redirect in a still-running CLI.
                            self.driver.reap(self.handle)
                            output = False
        return output

    def _record_cli_log(self):
        """Record what the CLI added to its own logs since the last attempt; best effort."""
        record = getattr(self.runtime, "record_cli_log", None)
        files = getattr(self.driver, "cli_log_files", None)
        if record is None or files is None:
            return
        try:
            for path in files():
                self._record_cli_log_file(path, record)
        except Exception as exc:  # noqa: BLE001 - the log is evidence, never the attempt's outcome
            print(f"[{self.driver.name}] WARNING: recording the CLI's own log failed: {exc!r}")

    def _record_cli_log_file(self, path, record):
        start = self._cli_log_recorded_bytes.get(path, 0)
        try:
            with open(path, "rb") as log:
                log.seek(start)
                data = log.read()
        except FileNotFoundError:
            return
        # A debug log can echo the attempt token; it is replaced, never recorded.
        token = getattr(self.runtime, "token", None)
        token_bytes = token.encode() if token else b""
        token_starts = []
        if token_bytes:
            found = data.find(token_bytes)
            while found != -1:
                token_starts.append(found)
                found = data.find(token_bytes, found + 1)
        begin = 0
        while begin < len(data):
            end = min(begin + CLI_LOG_PART_BYTES, len(data))
            # A part never ends inside the token, so every copy of it is replaced.
            for token_start in token_starts:
                if token_start < end < token_start + len(token_bytes):
                    end = token_start + len(token_bytes)
            text = data[begin:end].decode("utf-8", errors="replace")
            if token:
                text = text.replace(token, CLI_LOG_TOKEN_PLACEHOLDER)
            record(
                {
                    "harness": self.driver.name,
                    "log_file": str(path.relative_to(self.driver.root)),
                    "offset": start + begin,
                    "text": text,
                }
            )
            self._cli_log_recorded_bytes[path] = start + end
            begin = end

    def close(self):
        from ...agharness import cleanup_config_home

        with self._lock:
            if not self._closed:
                self._closed = True
                self._active = False
                try:
                    if self.handle is not None:
                        self.handle.close()
                finally:
                    for callback in reversed(self._cleanup_callbacks):
                        callback()
                    cleanup_config_home(self.driver.root)

    def prepare_fast_checkpoint(self):
        with self._lock:
            if self._active:
                raise RuntimeError("cannot checkpoint an active PTY attempt")
            if self.handle is not None:
                self.handle.checkpoint_detach()

    def seize_fast_restore(self):
        with self._lock:
            if self.handle is not None:
                self.handle.checkpoint_seize_frozen()

    def complete_fast_restore(self):
        with self._lock:
            if self.handle is not None:
                self.handle.checkpoint_reattach()

    def run(self, prompt, *, keep_alive=False):
        from ...ptrace.supervisor import agProxyPtrace

        phase = getattr(self.driver, "profile_span", lambda name: nullcontext())
        completed = False
        try:
            self.validate_prompt(prompt)
            if not self._launched:
                self.driver.prepare_launch()
                with phase("harness:launch"):
                    self.handle = agProxyPtrace(
                        self.runtime.agconfig, allow_initial_exec=True
                    ).launch(
                        self.driver.argv,
                        self.driver.env,
                        cwd=self.driver.cwd,
                        pty_size=(120, 36),
                        policy=self.runtime.syscall_policy,
                        ag=None,
                    )
                self._launched = True
            self.runtime.register_control_handle(self.handle)
            with phase("harness:startup_ready"):
                self._wait_until(
                    lambda: self.driver.ready(self.handle),
                    lambda: self.driver.startup_wait_description(self.handle),
                    self.START_TIMEOUT,
                )
            with phase("harness:submit"):
                self._submit(prompt, "run")
            with self._lock:
                self._active = True
            # Registered only once a redirect can actually be delivered, so the
            # daemon can make an early redirect wait for this instead of failing.
            self.runtime.register_redirect(self.redirect)
            last_poll = time.monotonic()
            last_generation = self.handle.terminal_screen()[3]
            # Explicit envelope, not a claim of idle CPU: the CLI may be
            # working while this controller awaits its terminal event.
            with phase("harness:await_cli"):
                while True:
                    with self._lock:
                        now = time.monotonic()
                        if self.handle.is_paused():
                            self._deadline += now - last_poll
                        last_poll = now
                        had_events = self._poll()
                        generation = self.handle.terminal_screen()[3]
                        screen_changed = generation != last_generation
                        last_generation = generation
                        if had_events or screen_changed:
                            self._deadline = now + self.ATTEMPT_TIMEOUT
                        self._check_alive()
                        if self._stop is not None and self.driver.completed(self._stop):
                            self._active = False
                            with phase("harness:snapshot"):
                                blob = self.driver.snapshot()
                            completed = True
                            return AttemptResult(
                                ok=True,
                                final_text=self._stop["text"],
                                session_id=self.driver.session_id,
                                session_blob=blob,
                                input_tokens=self._stop.get("input_tokens", 0),
                                output_tokens=self._stop.get("output_tokens", 0),
                            )
                        if now > self._deadline:
                            if getattr(self.driver, "require_completion_signal", False):
                                raise TimeoutError(
                                    f"{self.driver.name} idled for {self.ATTEMPT_TIMEOUT}s "
                                    "without a native completion signal"
                                )
                            # Driver-level completion detection (matching a CLI's
                            # own Stop hook against its local transcript) has
                            # proven unreliable across some model/CLI
                            # combinations -- a submission can finish correctly and
                            # still never satisfy driver.completed(). Idling out
                            # is itself strong evidence the CLI is done (it kept
                            # resetting the deadline while genuinely working),
                            # so treat the timeout as completion instead of
                            # failing an attempt that actually succeeded.
                            print(
                                f"[{self.driver.name}] WARNING: attempt idled for "
                                f"{self.ATTEMPT_TIMEOUT}s with no completion signal -- "
                                "treating the timeout as completion with whatever "
                                "output was captured"
                            )
                            self._active = False
                            with phase("harness:snapshot"):
                                blob = self.driver.snapshot()
                            completed = True
                            stop = self._stop or {}
                            return AttemptResult(
                                ok=True,
                                final_text=stop.get("text", ""),
                                session_id=self.driver.session_id,
                                session_blob=blob,
                                input_tokens=stop.get("input_tokens", 0),
                                output_tokens=stop.get("output_tokens", 0),
                            )
                    time.sleep(self.POLL_INTERVAL_S)
        finally:
            with self._lock:
                self._active = False
            self._record_cli_log()
            if not (keep_alive and completed):
                with phase("harness:retire"):
                    self.close()

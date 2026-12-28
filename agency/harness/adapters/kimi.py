"""Kimi Code interactive PTY adapter.

Verified against Kimi Code CLI 0.42.0. Its lifecycle hooks report a submission
identity on `TurnStarted` but not on `Stop`, so completion is reconciled
against the session's own `wire.jsonl` rather than trusted from the event.

Kimi's provider `type = "openai"` means its model traffic is plain Chat
Completions, served by the shared `ChatCompletionsProtocol` seam.
"""

from __future__ import annotations

import hashlib
import json
import os
import posixpath
import re
import shlex
import time
from pathlib import Path, PurePosixPath

from .base import AdapterRuntime, AttemptResult, HarnessAdapter, fetch_context_limit
from .. import agharness
from ..pins import managed_binary
from .openai_chat_completions import ChatCompletionsProtocol
from .pty.driver import PtyDriver, run_pty_attempt
from .pty.execution import MAX_SESSION_BYTES, restore_session, snapshot_session


def kimi_available() -> bool:
    return managed_binary("kimi") is not None


_PROVIDER = "agency-proxy"
# Kimi's own session ids; also the guard that keeps one out of a path join.
_SESSION_ID_RE = re.compile(r"session_[A-Za-z0-9_-]{1,128}")
_LIFECYCLE_EVENTS = (
    "SessionStart",
    "UserPromptSubmit",
    "TurnStarted",
    "Stop",
    "StopFailure",
    "Interrupt",
    "SessionEnd",
)


class KimiDriver(PtyDriver):
    """Kimi Code: CLI-assigned submission IDs, transcript-reconciled completion.

    `TurnStarted` carries `turn_id` and the submitted prompt; `Stop` carries
    neither, so it is stamped with the submission last started and only counts once
    `wire.jsonl` records a matching `turn.ended`. Submission IDs arrive as integers
    from the hooks and as strings inside the transcript, so every one of them
    is normalized to `str` before comparison.
    """

    name = "kimi"

    def __init__(self, adapter, runtime, root, session_id, blob, max_turns):
        self.started = False
        self._trusted_directory = False
        self._last_submission_id = None
        self._prior_blob = blob
        super().__init__(adapter, runtime, root, session_id, blob, max_turns)

    def _restore(self, session_id, blob):
        restore_session(self.root, self.name, session_id, blob)
        (self.root / "events").mkdir(exist_ok=True)
        self._relocate_session_index()

    def _relocate_session_index(self):
        """Repoint a restored session at this attempt's own root.

        Kimi stores absolute paths in two places -- `sessionDir` in
        `session_index.jsonl` and `agents.<name>.homedir` in each session's
        `state.json` -- both naming the config home that produced them. A
        bundle restored into a fresh home therefore points at directories that
        no longer exist. Only the `sessions/<workDirKey>/<sessionId>` tail is
        portable.
        """
        index = self.root / "session_index.jsonl"
        if not index.exists():
            return
        records, previous_roots = [], set()
        for line in index.read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            parts = PurePosixPath(record.get("sessionDir", "")).parts
            if "sessions" in parts:
                cut = len(parts) - 1 - parts[::-1].index("sessions")
                previous_roots.add(str(PurePosixPath(*parts[:cut])))
                record["sessionDir"] = str(self.root.joinpath(*parts[cut:]))
            records.append(json.dumps(record))
        index.write_text("".join(line + "\n" for line in records))

        current = str(self.root)
        for previous in previous_roots:
            if not previous or previous == current:
                continue
            for path in (self.root / "sessions").rglob("*.json"):
                text = path.read_text()
                if previous in text:
                    path.write_text(text.replace(previous, current))

    def _configure(self, adapter, runtime, max_turns):
        self.context_limit = fetch_context_limit(runtime.harness_base_url, runtime.token)
        adapter._write_kimi_config(
            self.root,
            runtime.harness_base_url,
            runtime.token,
            runtime.model or "default",
            max_turns,
            self._hook_commands(),
            context_limit=self.context_limit,
            approval_mode="default" if runtime.host_execution else "auto",
        )
        self._installed_mcp_servers = agharness.mcp_config_for(
            runtime.harness_base_url,
            runtime.token,
            has_sandbox_mcp_tools=runtime.has_sandbox_mcp_tools,
        )["mcpServers"]
        # Kimi's user-level MCP file lives directly under its config home
        # (resolveKimiHome/mcp.json with KIMI_CODE_HOME set), in its own
        # {"mcpServers": {name: {transport, url, headers}}} dialect.
        mcp_json = {
            "mcpServers": {
                name: {"transport": "http", **{k: v for k, v in server.items() if k != "type"}}
                for name, server in self._installed_mcp_servers.items()
            }
        }
        (self.root / "mcp.json").write_text(json.dumps(mcp_json, indent=2) + "\n")
        # KIMI_CODE_HOME relocates config, sessions, and credentials together,
        # so the attempt's whole footprint stays inside its isolated root.
        self.env.update(KIMI_CODE_HOME=str(self.root))
        self.argv += ["--model", runtime.model or "default"]
        if runtime.host_execution:
            self.env["AGPOLICY_NATIVE_APPROVALS"] = "1"
        else:
            self.argv.append("--auto")
        if self.session_id:
            self.argv += ["--session", self.session_id]

    def _hook_commands(self):
        hook_dir = Path(__file__).parent
        lifecycle = self.root / "lifecycle_hook.py"
        lifecycle.write_bytes((hook_dir / "pty" / "_lifecycle_hook.py").read_bytes())
        permission = self.root / "agpolicy_hook.py"
        permission.write_bytes((hook_dir.parent / "_harness_permission_hook.py").read_bytes())
        run = "python3 " + shlex.quote(str(lifecycle))
        policy = "python3 " + shlex.quote(str(permission))
        commands = [(event, run) for event in _LIFECYCLE_EVENTS]
        commands += [
            (event, policy) for event in ("PreToolUse", "PostToolUse", "PostToolUseFailure")
        ]
        return commands

    def prepare_launch(self):
        """Pre-approve the workspace before Kimi binds its initial model.

        Agency always accepts Kimi's trust prompt. Kimi can lose the
        active model when that prompt is accepted during TUI startup, so write
        the exact record its trust service would have written before launch.
        This runs after callers finalize ``cwd`` and also covers cold starts;
        resumed attempts normally already carry the record in their blob.
        """
        # The sandbox workspace can be a symlink (e.g. /workspace -> /testbed),
        # and Kimi trusts the resolved real path, not the launch directory.
        paths = {posixpath.abspath(self.cwd.replace("\\", "/"))}
        paths.add(posixpath.abspath(os.path.realpath(self.cwd)))
        for root in sorted(paths):
            self._write_trust_marker(root)

    def _write_trust_marker(self, root):
        normalized = root.rstrip("/")
        base = normalized.rsplit("/", 1)[-1]
        slug = re.sub(r"[^a-z0-9._-]+", "-", base.lower()).strip("-")[:40].strip("-")
        if slug in {"", ".", ".."}:
            slug = "workspace"
        digest = hashlib.sha256(normalized.encode()).hexdigest()[:12]
        marker = self.root / "workspace-trust" / f"wd_{slug}_{digest}"
        if marker.exists():
            return
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(
            json.dumps(
                {"root": root, "trustedAt": int(time.time() * 1000)},
                separators=(",", ":"),
            )
        )

    def ready(self, handle):
        lines, _x, y, _generation = handle.terminal_screen()
        if any("Trust this folder?" in line for line in lines):
            # The default row is already selected, so Enter accepts and the
            # composer follows. Answer it once -- readiness is polled every
            # 25ms, and the surplus Enters would land in the composer as
            # empty submissions.
            if not self._trusted_directory and any(
                ("Trust and continue" in line or ("Trust this folder" in line and "❯" in line))
                for line in lines
            ):
                self._trusted_directory = True
                handle.write_terminal(b"\r")
            return False
        # Require the real composer, never silence or scrollback.
        current = lines[y].strip()
        return current.startswith("│ >") and not current.removeprefix("│ >").rstrip("│ ").strip()

    @property
    def _transcript_path(self):
        # Located by layout rather than by session_index.jsonl, whose
        # sessionDir is absolute and belongs to whichever config home first
        # wrote it: sessions/<workDirKey>/<sessionId>/agents/main/wire.jsonl.
        if self.session_id is None or not _SESSION_ID_RE.fullmatch(self.session_id):
            return None
        sessions = self.root / "sessions"
        if not sessions.is_dir():
            return None
        for bucket in sorted(sessions.iterdir()):
            candidate = bucket / self.session_id / "agents" / "main" / "wire.jsonl"
            if candidate.is_file() and candidate.resolve().is_relative_to(self.root.resolve()):
                return candidate
        return None

    def _rows(self):
        path = self._transcript_path
        if path is None or not path.exists():
            return
        if path.stat().st_size > MAX_SESSION_BYTES:
            raise ValueError("native transcript exceeds size limit")
        with path.open("rb") as transcript:
            for line in transcript:
                if line.endswith(b"\n"):
                    yield json.loads(line)

    @staticmethod
    def _submission_id(value):
        return None if value is None else str(value)

    def _event_from_payload(self, payload):
        output = None
        if not (payload.get("agent_id") or payload.get("subagent_name")):
            kind = payload.get("hook_event_name")
            session = payload.get("session_id")
            if kind == "SessionStart":
                if self.session_id is None:
                    self.session_id = session
                self.started = True
            elif session != self.session_id:
                output = None
            elif kind == "TurnStarted":
                # The only event carrying both the identity and the prompt.
                self._last_submission_id = self._submission_id(payload.get("turn_id"))
                output = {
                    "kind": "submit",
                    "submission_id": self._last_submission_id,
                    "prompt": payload.get("prompt"),
                }
            elif kind == "Stop":
                # Stop reports no submission of its own; completed() refuses to honour
                # this until the transcript shows that submission actually ended. A
                # submission the user cancelled also runs it, but that is an
                # interrupt, not an answer.
                kind = (
                    "interrupt"
                    if self._submission_end_reason(self._last_submission_id) == "cancelled"
                    else "stop"
                )
                output = {"kind": kind, "submission_id": self._last_submission_id, "text": ""}
            elif kind == "Interrupt":
                output = {
                    "kind": "interrupt",
                    "submission_id": self._submission_id(payload.get("turn_id")),
                }
            elif kind in {"StopFailure", "SessionEnd"}:
                reason = payload.get("reason") or payload.get("error") or "session ended"
                output = {
                    "kind": "error",
                    "submission_id": self._submission_id(payload.get("turn_id"))
                    or self._last_submission_id,
                    "error": f"Kimi {kind}: {reason}",
                }
        return output

    def _transcript_events(self):
        """Recover completion when Kimi omits its best-effort Stop hook.

        Kimi writes ``turn.ended`` to the durable wire transcript before it
        invokes the Stop hook. The hook can occasionally be absent on a
        resumed session, so use that authoritative record to wake the runner.
        ``completed()`` still validates the submission identity and end reason and
        reconstructs the answer from the transcript.
        """
        events = []
        for row in self._rows():
            if row.get("type") == "turn.ended":
                kind = "interrupt" if row.get("reason") == "cancelled" else "stop"
                events.append(
                    {
                        "kind": kind,
                        "submission_id": self._submission_id(row.get("turnId")),
                        "text": "",
                    }
                )
        return events

    def _submission_end_reason(self, submission_id):
        """Why *submission_id* ended according to the transcript, or None if it has not."""
        reason = None
        for row in self._rows():
            if (
                row.get("type") == "turn.ended"
                and self._submission_id(row.get("turnId")) == submission_id
            ):
                reason = row.get("reason")
        return reason

    def completed(self, event):
        super().completed(event)
        submission_id = event["submission_id"]
        if submission_id is None:
            return False
        text, usage = [], {"input_tokens": 0, "output_tokens": 0}
        ended = False
        for row in self._rows():
            kind = row.get("type")
            if kind == "context.append_loop_event":
                loop = row.get("event", {})
                if self._submission_id(loop.get("turnId")) != submission_id:
                    continue
                if loop.get("type") == "content.part":
                    part = loop.get("part", {})
                    if part.get("type") == "text":
                        text.append(part.get("text", ""))
                elif loop.get("type") == "step.end":
                    counts = loop.get("usage", {}) or {}
                    # Sum every field under its own name too, not just the blend below.
                    for key, value in counts.items():
                        if isinstance(value, (int, float)):
                            usage[key] = usage.get(key, 0) + value
                    usage["input_tokens"] += (
                        counts.get("inputOther", 0)
                        + counts.get("inputCacheRead", 0)
                        + counts.get("inputCacheCreation", 0)
                    )
                    usage["output_tokens"] += counts.get("output", 0)
                    usage["cache_read_tokens"] = usage.get("cache_read_tokens", 0) + counts.get(
                        "inputCacheRead", 0
                    )
                    usage["cache_write_tokens"] = usage.get("cache_write_tokens", 0) + counts.get(
                        "inputCacheCreation", 0
                    )
            elif kind == "turn.ended" and self._submission_id(row.get("turnId")) == submission_id:
                if row.get("reason") != "completed":
                    raise RuntimeError(f"Kimi submission ended: {row.get('reason')}")
                ended = True
        if not ended:
            return False
        event["text"] = "".join(text)
        event.update(usage)
        return True

    def snapshot(self):
        return snapshot_session(self.root, self.name, self.session_id)


# DEFAULT_COMPACTION_CONFIG.reservedContextSize in Kimi Code 0.42.0.
_KIMI_DEFAULT_RESERVE = 50_000
_KIMI_TRIGGER_RATIO = 0.85


class KimiAdapter(ChatCompletionsProtocol, HarnessAdapter):
    _WIRE_DIALECT = "C"
    _DEFAULT_BINARY = "kimi"
    _HARNESS = "kimi"
    _PTY_DRIVER = KimiDriver
    _PROVIDER_NAME = _PROVIDER

    def run_daemon_attempt(
        self,
        runtime: AdapterRuntime,
        *,
        prompt: str,
        resume_session_id: "str | None",
        prior_session_blob: "bytes | None",
        max_turns: "int | None",
    ) -> AttemptResult:
        return run_pty_attempt(
            self,
            runtime,
            prompt=prompt,
            resume_session_id=resume_session_id,
            prior_session_blob=prior_session_blob,
            max_turns=max_turns,
        )

    def cli_mode_overlay(self, runtime, state_dir, binary, context_limit):
        """Kimi in the caller's own project and terminal.

        Kimi takes its model from environment variables, so that part layers
        over the caller's config. Tool hooks exist only in config.toml, so
        Kimi runs from Agency's own home that links the caller's entries and
        holds their config.toml with the hooks added.
        """
        from .pty.cli_mode import (
            CliModeOverlay,
            cli_home,
            home_with_replaced_files,
            merged_toml_text,
            permission_hook_command,
        )

        command = permission_hook_command()
        hooks = [
            {"event": event, "command": command, "timeout": 30}
            for event in ("PreToolUse", "PostToolUse", "PostToolUseFailure")
        ]
        real_home = Path(os.environ.get("KIMI_CODE_HOME") or Path.home() / ".kimi-code")
        config_file = real_home / "config.toml"
        existing = config_file.read_text() if config_file.is_file() else ""
        text = merged_toml_text(existing, {"hooks": hooks})
        overlay = CliModeOverlay()
        home = home_with_replaced_files(
            real_home,
            cli_home("kimi", state_dir, overlay.cleanups),
            {"config.toml": text},
        )
        env = {
            "KIMI_CODE_HOME": str(home),
            "KIMI_CODE_NO_AUTO_UPDATE": "1",
            "KIMI_MODEL_NAME": runtime.model or "default",
            "KIMI_MODEL_API_KEY": runtime.token,
            "KIMI_MODEL_BASE_URL": f"{runtime.harness_base_url.rstrip('/')}/v1",
            "KIMI_MODEL_PROVIDER_TYPE": "openai",
            "KIMI_MODEL_CAPABILITIES": "tool_use",
        }
        if context_limit is not None:
            env["KIMI_MODEL_MAX_CONTEXT_SIZE"] = str(int(context_limit))
        overlay.env.update(env)
        return overlay

    def _write_kimi_config(
        self,
        config_home,
        base_url,
        token,
        model,
        max_turns,
        hooks,
        *,
        context_limit=None,
        approval_mode="auto",
    ):
        # type = "openai" is Kimi's OpenAI Chat Completions protocol, which
        # agproxy_llm already serves unchanged -- the same passthrough route
        # grok and opencode use, with no translation layer.
        # The alias has to BE the model name: a resumed session restores the
        # model it was bound to by name, and an alias the fresh config does not
        # define leaves Kimi with no LLM ("send /login to login") and silently
        # refuses every prompt.
        alias = json.dumps(model)
        lines = [
            f"default_model = {alias}",
            f"default_permission_mode = {json.dumps(approval_mode)}",
            "default_plan_mode = false",
            "telemetry = false",
            "",
            f"[providers.{_PROVIDER}]",
            'type = "openai"',
            f'base_url = "{base_url.rstrip("/")}/v1"',
            f"api_key = {json.dumps(token)}",
            "",
            f"[models.{alias}]",
            f'provider = "{_PROVIDER}"',
            f"model = {alias}",
            # A real, per-model value when the host can supply one -- unlike
            # codex/grok/opencode this field already existed here, but it was
            # a static guess, wrong in either direction for whatever model is
            # actually proxied behind agency.
            f"max_context_size = {int(context_limit) if context_limit is not None else 200000}",
            'capabilities = ["tool_use"]',
        ]
        loop_control = []
        if max_turns is not None:
            loop_control.append(f"max_steps_per_turn = {int(max_turns)}")
        if loop_control:
            lines += ["", "[loop_control]", *loop_control]
        for event, command in hooks:
            lines += [
                "",
                "[[hooks]]",
                f'event = "{event}"',
                f"command = {json.dumps(command)}",
                "timeout = 30",
            ]
        (config_home / "config.toml").write_text("\n".join(lines) + "\n")


__all__ = ["KimiAdapter", "KimiDriver", "kimi_available"]

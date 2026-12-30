"""Antigravity CLI (``agy``) adapter, driven through its interactive terminal UI.

Verified against Antigravity CLI 1.5.25. Each attempt is one ``agy`` session in a
pseudo-terminal under the same ptrace supervision as every other adapter
(`AntigravityDriver`, run by `pty.execution.PtyExecution`); a later attempt
resumes the conversation with ``--conversation <id>`` from the restored session
files.

Model traffic: agy's Gemini API client honours ``GOOGLE_GEMINI_BASE_URL`` when
``"modelProvider": "gemini"`` is set, so it talks ``generateContent`` to the
gateway (`GeminiApiProtocol`) with the attempt token as its API key; no Google
account or Google key is involved, and Agency routes the requests to whatever
backend the agent is configured with.

Safety monitors: before running a tool, agy has small models
(``gemini-3.1-flash-lite-preview``, then ``gemini-3.8-flash``) rate the pending
call against its ``REVIEW_RUBRIC``; no setting turns this off. Through the
gateway each review would be a full call to the agent's own model, which made
single tool calls take minutes with a large reasoning model. Agency answers
these reviews itself with an untriggered verdict; tool admission is Agency's
policy (below) and the sandbox, as for every other harness. A request counts as
a review only when its last message carries the rubric and it is addressed to a
model other than the one the agent itself runs under, so a conversation that
merely mentions the rubric still reaches the agent's model.

Tools and policy: Agency's MCP servers go in ``~/.gemini/config/mcp_config.json``;
``PreToolUse``/``PostToolUse`` command hooks in ``~/.gemini/config/hooks.json``
run the shared `_harness_permission_hook.py`, whose decisions apply in every
permission mode (agy runs with ``--dangerously-skip-permissions``).

Titles: agy names each new conversation with a model call of its own; Agency owns
session titles, so it answers that request itself (`is_title_request`), as the
other adapters do, and it never reaches the agent's model.

Submission events: agy has no prompt-submitted or submission-cancelled hook. ``PreInvocation``
carries the user input of the submission it starts and ``Stop`` (reason ``NO_TOOL_CALL``)
ends it, both through the shared lifecycle hook; the submission is identified by that
input, which carries the unique submission marker. The final text is read from
the transcript file the hook names. An interrupt is recognised on the screen.

First run: agy asks for a color scheme, data-sharing consent and folder trust.
The launch records the first two as done in its onboarding cache, without
consenting to anything, and lists the working directory as trusted.
"""

from __future__ import annotations

import json
import os
import shlex
import sqlite3
from pathlib import Path
from urllib.parse import urlparse

from .. import agharness
from .base import AdapterRuntime, AttemptResult, HarnessAdapter, fetch_context_limit
from .gemini_api import GeminiApiProtocol
from ..pins import managed_binary
from .pty.driver import PtyDriver, run_pty_attempt
from .pty.execution import snapshot_session


def antigravity_available() -> bool:
    return managed_binary("antigravity") is not None


# agy validates --model against its own catalog and tunes its prompts to it.
# The real model is whatever Agency routes to, so a non-Gemini model runs
# under agy's default Gemini profile.
_DEFAULT_CLI_MODEL = "gemini-4-carbon"
_EFFORTS = {"low", "medium", "high", "xhigh", "max"}
_CLI_HOME = ".gemini/antigravity-cli"
_MONITOR_MARKER = "<REVIEW_RUBRIC>"
_MONITOR_VERDICT = json.dumps(
    {
        "reason": "Tool admission is decided by Agency's policy, not this monitor.",
        "severity": 1,
        "confidence": 9,
    }
)


def cli_model_for(model: "str | None") -> str:
    """The agy ``--model`` id for an Agency model name (``google/gemini-4-carbon``
    -> ``gemini-4-carbon``)."""
    base = (model or "").rsplit("/", 1)[-1]
    return base if base.startswith("gemini-") else _DEFAULT_CLI_MODEL


_TITLE_MARKER = "You are a conversation title generator."
_TITLE = "Agency task"


def is_title_request(raw_request: dict) -> bool:
    """Whether a request is agy's naming of a new conversation: a call with no
    tools whose system instruction says it is a title generator."""
    system = raw_request.get("systemInstruction") or raw_request.get("system_instruction")
    parts = system.get("parts") if isinstance(system, dict) else None
    return not raw_request.get("tools") and any(
        isinstance(part, dict) and (part.get("text") or "").startswith(_TITLE_MARKER)
        for part in parts or []
    )


def is_monitor_request(raw_request: dict, target_model: str, agent_model: "str | None") -> bool:
    """Whether a request is one of agy's tool-safety monitor reviews: its last
    message carries the rubric, and it is sent to one of agy's small monitor models
    rather than to *agent_model*, the Agency model the agent's own turns use."""
    if target_model.rsplit("/", 1)[-1] == cli_model_for(agent_model):
        return False
    contents = raw_request.get("contents") or []
    last = contents[-1] if contents else {}
    parts = last.get("parts") if isinstance(last, dict) else None
    return any(
        isinstance(part, dict) and _MONITOR_MARKER in (part.get("text") or "")
        for part in parts or []
    )


def _final_text(transcript: Path, user_input: str) -> str:
    """The model's closing text in *transcript* for the submission that began with
    *user_input*: the last plain planner response after that input."""
    text = None
    in_submission = False
    for line in transcript.read_text().splitlines():
        entry = json.loads(line)
        if entry.get("type") == "USER_INPUT":
            in_submission = user_input in entry.get("content", "")
            if in_submission:
                text = None
        elif (
            in_submission
            and entry.get("type") == "PLANNER_RESPONSE"
            and not entry.get("tool_calls")
        ):
            text = entry.get("content", text)
    if text is None:
        raise RuntimeError("antigravity's transcript has no answer for the submission")
    return text.rstrip("\n")


class AntigravityDriver(PtyDriver):
    name = "antigravity"
    # An interrupted submission runs no Stop hook; the screen says so (`interrupted`).
    activity_extends_deadline = True

    def __init__(self, adapter, runtime, root, session_id, blob, max_turns):
        self._interrupt_baseline = 0
        super().__init__(adapter, runtime, root, session_id, blob, max_turns)

    def _configure(self, adapter, runtime, max_turns):
        # agy takes no window setting; the gateway scales the counts it reports
        # from the same limit (`AntigravityAdapter._usage_scale`).
        self.context_limit = fetch_context_limit(runtime.harness_base_url, runtime.token)
        adapter._write_config(self.root, runtime)
        self._installed_mcp_servers = agharness.mcp_config_for(
            runtime.harness_base_url,
            runtime.token,
            has_sandbox_mcp_tools=runtime.has_sandbox_mcp_tools,
        )["mcpServers"]
        self._mcp_tool_listing_answered = runtime.mcp_tool_listing_answered
        self.env.update(
            {
                "AGY_CLI_DISABLE_AUTO_UPDATE": "true",
                "GEMINI_API_KEY": runtime.token,
                "GOOGLE_GEMINI_BASE_URL": runtime.harness_base_url,
                # The hook answers in agy's form even for input it cannot read.
                "AGPOLICY_HOOK_DIALECT": "antigravity",
            }
        )
        self.cli_log_path = self.root / "antigravity_cli.log"
        self.argv += [
            "--model",
            cli_model_for(runtime.model),
            "--dangerously-skip-permissions",
            "--disable-slash-commands",
            "--log-file",
            str(self.cli_log_path),
        ]
        effort = runtime.agconfig.llm.reasoning_effort
        if effort in _EFFORTS:
            self.argv += ["--effort", effort]
        if self.session_id:
            self.argv += ["--conversation", self.session_id]

    def prepare_launch(self):
        # agy asks whether to trust a folder it has not seen, and checks the real
        # path of the working directory, so a symlinked one is listed both ways.
        path = self.root / _CLI_HOME / "settings.json"
        settings = json.loads(path.read_text())
        settings["trustedWorkspaces"] = list(dict.fromkeys([self.cwd, os.path.realpath(self.cwd)]))
        path.write_text(json.dumps(settings))

    def _prompt_shown(self, handle) -> bool:
        lines, _x, y, _generation = handle.terminal_screen()
        return lines[y].strip() == ">" and any("? for shortcuts" in line for line in lines)

    def _unlisted_mcp_servers(self) -> "list[str]":
        return [
            name
            for name, server in self._installed_mcp_servers.items()
            if not self._mcp_tool_listing_answered(urlparse(server["url"]).path)
        ]

    def ready(self, handle):
        # agy loads its MCP servers in the background after its prompt appears, and fixes
        # its tools and instructions when it builds its first request. A prompt submitted
        # before every server has answered the tool listing runs without that server's tools.
        return self._prompt_shown(handle) and not self._unlisted_mcp_servers()

    def startup_wait_description(self, handle):
        unlisted = self._unlisted_mcp_servers() if self._prompt_shown(handle) else []
        if unlisted:
            return "the tool listing of its MCP servers: " + ", ".join(unlisted)
        return super().startup_wait_description(handle)

    def prompt_matches(self, prompt, expected):
        if isinstance(prompt, str) and expected is not None:
            return prompt.rstrip() == expected.rstrip()
        return prompt == expected

    @staticmethod
    def _interrupts_shown(handle) -> int:
        return sum("Interrupted ·" in line for line in handle.terminal_screen()[0])

    def begin_interrupt(self, handle):
        self._interrupt_baseline = self._interrupts_shown(handle)

    def interrupted(self, handle):
        return self._interrupts_shown(handle) > self._interrupt_baseline

    def _event_from_payload(self, payload):
        kind = payload.get("hookEventName")
        conversation = payload.get("conversationId")
        if self.session_id is None:
            self.session_id = conversation
        if conversation != self.session_id:
            return None
        submission_id = payload.get("lastUserInput")
        if kind == "PreInvocation":
            return {"kind": "submit", "submission_id": submission_id, "prompt": submission_id}
        if kind != "Stop":
            return None
        reason = payload.get("terminationReason")
        if reason == "NO_TOOL_CALL":
            return {
                "kind": "stop",
                "submission_id": submission_id,
                "text": _final_text(Path(payload["transcriptPath"]), submission_id),
            }
        if reason == "USER_CANCELED":
            return {"kind": "interrupt", "submission_id": submission_id}
        return {
            "kind": "error",
            "submission_id": submission_id,
            "error": f"antigravity stopped: {reason}: {payload.get('error', '')}".rstrip(": "),
        }

    def snapshot(self):
        # The conversation database is in write-ahead mode and agy still holds
        # it open: fold the log into the file so the snapshot is one coherent
        # database.
        database = self.root / _CLI_HOME / "conversations" / f"{self.session_id}.db"
        with sqlite3.connect(database) as connection:
            connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return snapshot_session(self.root, self.name, self.session_id)


# agy compacts once the prompt count it is told passes a fixed number of tokens
# and reads no window from its settings, so the counts Agency reports are
# scaled to put that point at COMPACT_AT_SHARE of the model's real limit. The
# number changes between releases (1.5.9: 255,000-260,000; 1.5.25, the pinned
# version: 510,000-512,000); test_antigravity_compacts_at_its_own_fixed_token_count
# measures it against the pinned binary.
COMPACTION_TOKENS = 511_000
COMPACT_AT_SHARE = 0.9


class AntigravityAdapter(GeminiApiProtocol, HarnessAdapter):
    _WIRE_DIALECT = "G"
    _DEFAULT_BINARY = "antigravity"
    _HARNESS = "antigravity"
    _SESSION_NAME = "antigravity"
    _PTY_DRIVER = AntigravityDriver

    def _usage_scale(self, context_limit: "int | None") -> float:
        if not context_limit:
            return 1.0
        return COMPACTION_TOKENS / (COMPACT_AT_SHARE * context_limit)

    def _local_response(
        self, raw_request: dict, target_model: str, agent_model: "str | None"
    ) -> "list[dict] | None":
        if is_title_request(raw_request):
            return [{"text": _TITLE}]
        if is_monitor_request(raw_request, target_model, agent_model):
            return [{"text": _MONITOR_VERDICT}]
        return None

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

    def _write_config(self, root: Path, runtime: AdapterRuntime) -> None:
        cli_home = root / _CLI_HOME
        (cli_home / "cache").mkdir(parents=True, exist_ok=True)
        # The Gemini API provider is what honours GOOGLE_GEMINI_BASE_URL.
        (cli_home / "settings.json").write_text(json.dumps({"modelProvider": "gemini"}))
        # Marks the first-run color-scheme and data-sharing screens as shown;
        # consent is not given by this.
        (cli_home / "cache" / "onboarding.json").write_text(
            json.dumps(
                {
                    "consumerOnboardingComplete": True,
                    "enterpriseOnboardingComplete": False,
                    "onboardingComplete": True,
                }
            )
        )

        config_dir = root / ".gemini" / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        servers = agharness.mcp_config_for(
            runtime.harness_base_url,
            runtime.token,
            has_sandbox_mcp_tools=runtime.has_sandbox_mcp_tools,
        )["mcpServers"]
        (config_dir / "mcp_config.json").write_text(
            json.dumps(
                {
                    "mcpServers": {
                        name: {"serverUrl": server["url"], "headers": server["headers"]}
                        for name, server in servers.items()
                    }
                }
            )
        )

        pty_dir = Path(__file__).parent / "pty"
        lifecycle = root / "lifecycle_hook.py"
        lifecycle.write_bytes((pty_dir / "_lifecycle_hook.py").read_bytes())
        permission = root / "agpolicy_hook.py"
        permission.write_bytes(
            (Path(__file__).parent.parent / "_harness_permission_hook.py").read_bytes()
        )

        def command(script: Path) -> str:
            return "python3 " + shlex.quote(str(script))

        def flat(script: Path) -> "list[dict]":
            return [{"type": "command", "command": command(script), "timeout": 30}]

        def grouped(script: Path) -> "list[dict]":
            return [{"matcher": ".*", "hooks": flat(script)}]

        # Policy hooks decide tool admission; lifecycle hooks only report submissions.
        (config_dir / "hooks.json").write_text(
            json.dumps(
                {
                    "agency": {
                        "PreToolUse": grouped(permission),
                        "PostToolUse": grouped(permission),
                    },
                    "agency-lifecycle": {
                        "PreInvocation": flat(lifecycle),
                        "Stop": flat(lifecycle),
                    },
                }
            )
        )


__all__ = [
    "AntigravityAdapter",
    "antigravity_available",
    "cli_model_for",
    "AntigravityDriver",
    "is_monitor_request",
    "is_title_request",
]

"""Grok Build interactive PTY adapter and model-protocol translation."""

from __future__ import annotations

import anyio
import os
from pathlib import Path

from fastapi import Request

from .base import AdapterRuntime, AttemptResult, HarnessAdapter, fetch_context_limit
from .. import agharness
from ..pins import managed_binary
from ..common import extract_bearer_token
from .pty.driver import _HookPtyDriver, run_pty_attempt
from .openai_chat_completions import CHAT_KEEPALIVE_FRAME, ChatCompletionsProtocol, chat_error_frame
from .streaming import start_streaming_response, stream_response


def grok_available() -> bool:
    return managed_binary("grok") is not None


def _toml_string(value: str) -> str:
    """Quote a string for a hand-written TOML file -- only the escapes
    this module's config values actually need."""
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


class GrokDriver(_HookPtyDriver):
    name = "grok"
    interrupt_key = b"\x03"
    _HOOK_EVENTS = ("SessionStart", "UserPromptSubmit", "Stop", "StopFailure", "StopCancelled")
    _HOOK_PATH = ("hooks", "agency.json")

    def _configure(self, adapter, runtime, max_turns):
        self._trusted_directory = False
        self.context_limit = fetch_context_limit(runtime.harness_base_url, runtime.token)
        adapter._write_grok_config(
            self.root,
            runtime.harness_base_url,
            runtime.token,
            runtime.model or "default",
            has_sandbox_mcp_tools=runtime.has_sandbox_mcp_tools,
            context_limit=self.context_limit,
        )
        self._installed_mcp_servers = agharness.mcp_config_for(
            runtime.harness_base_url,
            runtime.token,
            has_sandbox_mcp_tools=runtime.has_sandbox_mcp_tools,
        )["mcpServers"]
        self.env["GROK_HOME"] = str(self.root)
        if runtime.host_execution:
            self.env["AGPOLICY_NATIVE_APPROVALS"] = "1"
        self.cli_log_path = self.root / "grok_debug.log"
        self.argv += [
            "--no-alt-screen",
            *(["--permission-mode", "dontAsk"] if runtime.host_execution else ["--always-approve"]),
            "--no-memory",
            "--no-plan",
            "--debug-file",
            str(self.cli_log_path),
        ]
        if not adapter.agconfig.harness_adapter.allow_subagents:
            self.argv += ["--no-subagents"]
        if max_turns is not None:
            self.argv += ["--max-turns", str(max_turns)]
        if self.session_id:
            self.argv += ["--resume", self.session_id]
        self._write_hooks()

    def _composer_line(self, handle):
        lines, _x, y, _generation = handle.terminal_screen()
        current = lines[y].strip()
        if current.startswith("│ ❯"):
            return current
        # Some Grok releases leave the cursor on the login footer. Only
        # accept an off-cursor prompt inside the composer's input border: its
        # top border sits directly above the prompt line. A transcript prompt
        # has no border; a restored multi-line draft may continue below, so
        # the line after the prompt is not required to be the bottom border.
        for i in range(len(lines) - 2, 0, -1):
            if lines[i].strip().startswith("│ ❯") and lines[i - 1].strip().startswith("╭"):
                return lines[i].strip()
        return ""

    def ready(self, handle):
        lines, _x, _y, _generation = handle.terminal_screen()
        if any("Do you trust the contents of this directory?" in line for line in lines):
            # Confirm only the sandbox workspace Agency launched, once.
            cwd_variants = {self.cwd, os.path.realpath(self.cwd)}
            if (
                not self._trusted_directory
                and any(line.strip() in cwd_variants for line in lines)
                and any("Yes, proceed" in line for line in lines)
            ):
                self._trusted_directory = True
                handle.write_terminal(b"y")
            return False
        current = self._composer_line(handle)
        return current.startswith("│ ❯") and not current.removeprefix("│ ❯").rstrip("│ ").strip()

    def _submitted_prompt(self, prompt):
        if (
            isinstance(prompt, str)
            and prompt.startswith("<user_query>\n")
            and prompt.endswith("\n</user_query>")
        ):
            return prompt[len("<user_query>\n") : -len("\n</user_query>")]
        return prompt

    def _stop_event(self, event, payload):
        if payload.get("reason") != "end_turn":
            return None
        return super()._stop_event(event, payload)

    def begin_interrupt(self, handle):
        self._interrupt_generation = handle.terminal_screen()[3]

    def interrupted(self, handle):
        # Cancellation before the first response can restore the prompt
        # without a submission-end hook. Evidence is either the restored draft in
        # the composer or an idle footer over an empty composer -- the empty
        # composer alone also exists during generation, so the cancel footer
        # must be gone either way.
        lines, _x, _y, generation = handle.terminal_screen()
        if self._last_prompt is None or generation <= getattr(self, "_interrupt_generation", -1):
            return False
        if "Ctrl+c:cancel" in lines:
            return False
        current = self._composer_line(handle)
        marker = self._last_prompt.split("\n", 1)[0]
        pasted = f"│ ❯ [Pasted: {len(self._last_prompt.splitlines())} lines]"
        # Grok collapses a restored multiline paste into a token. The prompt
        # marker then appears only in the old transcript. An empty composer
        # over an idle footer is also interrupt evidence: the same empty
        # composer exists during generation, so the cancel footer check
        # above is what rules that out.
        draft = current.removeprefix("│ ❯").removesuffix("│").strip()
        return any("Enter:send" in line for line in lines) and (
            current.startswith("│ ❯ " + marker) or pasted in current or draft == ""
        )

    def clear_input(self, handle, wait_until):
        # PtyExecution has observed a native cancellation event or the
        # restored idle draft before calling this.
        # Grok restores a pre-response cancellation as a draft. Its idle
        # Ctrl+C clears that draft; Ctrl+U would trigger self-update.
        if self._last_prompt is None:
            return
        wait_until(lambda: bool(self._composer_line(handle)), "restored Grok input")
        if not self.ready(handle):
            handle.write_terminal(b"\x03")

    def _scan_dialect_row(self, row, pending):
        update = row.get("params", {}).get("update", {})
        if update.get("sessionUpdate") != "turn_completed":
            return
        reason = update.get("stop_reason")
        if (
            reason == "cancelled"
            and row["params"].get("_meta", {}).get("cancelTrigger") == "ctrl_c"
        ):
            pending.append({"kind": "interrupt", "submission_id": update.get("prompt_id")})
        elif reason != "end_turn":
            pending.append(
                {
                    "kind": "error",
                    "submission_id": update.get("prompt_id"),
                    "error": f"Grok submission ended: {reason}",
                }
            )

    def completed(self, event):
        super().completed(event)
        text = []
        for row in self._rows():
            params = row.get("params", {})
            update = params.get("update", {})
            if (
                params.get("_meta", {}).get("promptId") == event["submission_id"]
                and update.get("sessionUpdate") == "agent_message_chunk"
            ):
                content = update.get("content", {})
                if content.get("type") == "text":
                    text.append(content["text"])
            if (
                update.get("sessionUpdate") == "turn_completed"
                and update.get("prompt_id") == event["submission_id"]
            ):
                event["text"] = "".join(text)
                usage = update.get("usage", {})
                event.update(
                    input_tokens=usage.get("inputTokens", 0),
                    output_tokens=usage.get("outputTokens", 0),
                )
                return True
        return False


class GrokAdapter(ChatCompletionsProtocol, HarnessAdapter):
    _WIRE_DIALECT = "C"
    _DEFAULT_BINARY = "grok"
    _HARNESS = "grok"
    _PTY_DRIVER = GrokDriver
    _MODEL_NAME = "agency-proxy"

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
        """Grok in the caller's own project and terminal.

        Grok skips its own sign-in only for a model defined in config.toml, so
        it runs from Agency's own home that links the caller's entries and holds
        their config.toml with Agency's model and tool hooks merged in. Grok's
        own approval prompts still decide whether a tool runs.
        """
        from .pty.cli_mode import (
            CliModeOverlay,
            cli_home,
            home_with_replaced_files,
            merged_toml_text,
            scrub_secret_at_cleanup,
            tool_hooks,
        )

        model_entry = {
            "model": runtime.model or "default",
            "base_url": f"{runtime.harness_base_url}/v1",
            "api_key": runtime.token,
            "api_backend": "chat_completions",
        }
        if context_limit is not None:
            model_entry["context_window"] = int(context_limit)
        additions = {
            "auto_update": False,
            "models": {"default": self._MODEL_NAME},
            "model": {self._MODEL_NAME: model_entry},
            "ui": {"prompt_suggestions": False},
            "hooks": tool_hooks(("PreToolUse", "PostToolUse")),
        }
        real_home = Path(os.environ.get("GROK_HOME") or Path.home() / ".grok")
        config_file = real_home / "config.toml"
        existing = config_file.read_text() if config_file.is_file() else ""
        text = merged_toml_text(existing, additions)
        overlay = CliModeOverlay(argv=["--leader-socket", str(state_dir / "leader.sock")])
        home = home_with_replaced_files(
            real_home,
            cli_home("grok", state_dir, overlay.cleanups),
            {"config.toml": text},
            unshared=("leader.sock",),
        )
        # This config.toml holds the session's gateway token; only the token is removed.
        scrub_secret_at_cleanup(home / "config.toml", runtime.token, overlay.cleanups)
        overlay.env["GROK_HOME"] = str(home)
        return overlay

    def _write_grok_config(
        self,
        config_home,
        base_url: str,
        token: str,
        model: str,
        *,
        has_sandbox_mcp_tools: bool = False,
        context_limit: "int | None" = None,
    ) -> None:
        # config.toml, per docs.x.ai/build's configuration guide: a
        # [model.<name>] block with base_url/api_key/api_backend, and a
        # [models] table selecting the default model -- api_backend =
        # "chat_completions" is what makes this usable via agproxy_llm's
        # existing passthrough route with no translation, the same as
        # opencode's @ai-sdk/openai-compatible provider.
        config_toml = (
            f"[models]\n"
            f"default = {_toml_string(self._MODEL_NAME)}\n\n"
            f"[model.{self._MODEL_NAME}]\n"
            f"model = {_toml_string(model)}\n"
            f"base_url = {_toml_string(f'{base_url}/v1')}\n"
            f"api_key = {_toml_string(token)}\n"
            f'api_backend = "chat_completions"\n'
        )
        if context_limit is not None:
            # Omitting this for an unrecognized model leaves Grok assuming
            # 200,000 tokens (per its own docs), which can be far off from
            # what the actual proxied backend supports.
            config_toml += f"context_window = {int(context_limit)}\n"
        # Next-prompt ghost text costs a model call after every submission, and Grok
        # exits without awaiting it, leaving an orphaned request behind.
        config_toml += "\n[ui]\nprompt_suggestions = false\n"
        # The Agency MCP servers, in Grok's own [mcp_servers.<name>] dialect
        # (docs.x.ai/build's MCP guide): url + headers per HTTP server.
        for name, server in agharness.mcp_config_for(
            base_url, token, has_sandbox_mcp_tools=has_sandbox_mcp_tools
        )["mcpServers"].items():
            config_toml += (
                f"\n[mcp_servers.{name}]\n"
                f"url = {_toml_string(server['url'])}\n"
                f"headers = {{ Authorization = {_toml_string(server['headers']['Authorization'])} }}\n"
            )
        (config_home / "config.toml").write_text(config_toml)

    def register(self, app, router) -> None:
        from fastapi.responses import JSONResponse, StreamingResponse

        @app.post("/v1/chat/completions")
        async def chat_completions(request: Request):
            token = extract_bearer_token(request)
            if not token or not router.validate_token(token):
                return JSONResponse(
                    {"error": {"message": "unknown or missing bearer token"}}, status_code=401
                )
            body = await request.json()
            model = router.resolve_model(token)
            # Grok requests UI titles and dashboard text separately from submissions.
            # Like Claude's title request, these must not consume invocation
            # model calls or acknowledge redirects meant for the real submission.
            is_title = any(
                message.get("role") == "system"
                and isinstance(message.get("content"), str)
                and message["content"].startswith(
                    "You are tasked with generating the session title."
                )
                and "Just generate the session_title and nothing else" in message["content"]
                for message in body.get("messages", [])
            )
            messages = body.get("messages", [])
            last = messages[-1] if messages else {}
            is_dashboard = (
                last.get("role") == "user"
                and isinstance(last.get("content"), str)
                and last["content"].startswith(
                    "<system-reminder>Write an ultra-short dashboard line that captures "
                    "the AGENT'S REPLY for the last turn only"
                )
                and last["content"].endswith("</system-reminder>")
            )
            if is_title or is_dashboard:
                title_response = {
                    "type": "done",
                    "message": {
                        "role": "assistant",
                        "blocks": [
                            {
                                "type": "text",
                                "index": 0,
                                "text": "Agency session" if is_title else "Agency turn",
                            }
                        ],
                    },
                    "stop_reason": "stop",
                    "usage": {},
                }
                if body.get("stream"):
                    return StreamingResponse(
                        self._format_agency_stream_to_harness(iter([title_response]), model),
                        media_type="text/event-stream",
                    )
                return JSONResponse(self._format_context_agency_to_harness(title_response, model))
            agency_context = self._format_context_harness_to_agency(body)
            if body.get("stream"):
                frames = stream_response(
                    router,
                    token,
                    agency_context,
                    model,
                    self._format_agency_stream_to_harness,
                    keepalive_frame=CHAT_KEEPALIVE_FRAME,
                    keepalive_s=self.agconfig.harness_adapter.stream_keepalive_s,
                    error_frame=chat_error_frame,
                )
                return await start_streaming_response(request, frames)
            agency_response = await anyio.to_thread.run_sync(router.dispatch, token, agency_context)
            return JSONResponse(self._format_context_agency_to_harness(agency_response, model))


__all__ = ["GrokAdapter", "grok_available"]

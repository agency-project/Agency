"""opencode interactive PTY adapter; the model protocol is shared."""

from __future__ import annotations

import json
import os
import base64
import sqlite3
from pathlib import Path
from .pty.execution import MAX_SESSION_BYTES

from .base import AdapterRuntime, AttemptResult, HarnessAdapter, fetch_context_limit
from .. import agharness
from ..pins import managed_binary
from .openai_chat_completions import ChatCompletionsProtocol
from .pty.driver import PtyDriver, run_pty_attempt


def opencode_available() -> bool:
    return managed_binary("opencode") is not None


class OpencodeDriver(PtyDriver):
    name = "opencode"
    confirm_interrupt = True

    def _configure(self, adapter, runtime, max_steps):
        self.context_limit = fetch_context_limit(runtime.harness_base_url, runtime.token)
        plugin = adapter._write_agpolicy_plugin(self.root)
        adapter._seed_config_dependencies(Path(self.env["XDG_CONFIG_HOME"]) / "opencode")
        adapter._write_opencode_config(
            self.root,
            runtime.harness_base_url,
            runtime.token,
            runtime.model or "default",
            plugin,
            max_steps,
            has_sandbox_mcp_tools=runtime.has_sandbox_mcp_tools,
            context_limit=self.context_limit,
        )
        self._installed_mcp_servers = agharness.mcp_config_for(
            runtime.harness_base_url,
            runtime.token,
            has_sandbox_mcp_tools=runtime.has_sandbox_mcp_tools,
        )["mcpServers"]
        self.env.update(
            OPENCODE_CONFIG=str(self.root / "opencode.json"),
            OPENCODE_DISABLE_AUTOUPDATE="true",
            OPENCODE_DISABLE_DEFAULT_PLUGINS="true",
        )
        self.argv += ["--auto"]
        if self.session_id:
            self.argv += ["--session", self.session_id]

    def cli_log_files(self):
        # OpenCode writes its own log files into its data directory.
        return sorted((self.root / "data" / "opencode" / "log").glob("*.log"))

    def ready(self, handle):
        lines, _x, y, _generation = handle.terminal_screen()
        current = lines[y].strip()
        empty_composer = current == "┃" or current.startswith(
            ("┃  Ask anything...", "┃  Ask anything…")
        )
        return empty_composer and any(
            "Build" in line and "Agency Proxy" in line for line in lines[max(0, y - 1) : y + 4]
        )

    def prompt_matches(self, prompt, expected):
        # OpenCode can append a newline when persisting bracketed paste.
        if isinstance(prompt, str) and expected is not None:
            return prompt.rstrip() == expected.rstrip()
        return prompt == expected

    def interrupt_pending(self, handle):
        return any("esc again to interrupt" in line for line in handle.terminal_screen()[0])

    def _event_from_payload(self, payload):
        # The plugin emits already-normalized events; only session-scope them.
        if self.session_id is None:
            self.session_id = payload.get("session_id")
        if payload.get("session_id") != self.session_id:
            return None
        return payload

    def snapshot(self):
        database = self.root / "data" / "opencode" / "opencode.db"
        if database.is_symlink() or not database.resolve().is_relative_to(self.root.resolve()):
            raise ValueError("unsafe native session database")
        # A raw copy can omit WAL pages. SQLite's backup API takes a coherent
        # committed snapshot while the TUI still owns its connection.
        temporary = database.with_suffix(".snapshot")
        with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as source:
            with sqlite3.connect(temporary) as destination:
                source.backup(destination)
        try:
            # Package the backup without changing the live database.
            data = temporary.read_bytes()
            bundle = json.dumps(
                {
                    "version": 1,
                    "harness": self.name,
                    "session_id": self.session_id,
                    "files": {"data/opencode/opencode.db": base64.b64encode(data).decode()},
                }
            ).encode()
            if len(bundle) > MAX_SESSION_BYTES:
                raise ValueError("native session exceeds size limit")
            return bundle
        finally:
            temporary.unlink()


# OpenCode's OUTPUT_TOKEN_MAX (provider/transform.ts): the most of limit.output
# it keeps free.
OPENCODE_MAX_RESERVE = 32_000


class OpenCodeAdapter(ChatCompletionsProtocol, HarnessAdapter):
    _WIRE_DIALECT = "C"
    _DEFAULT_BINARY = "opencode"
    _HARNESS = "opencode"
    _PTY_DRIVER = OpencodeDriver
    _PROVIDER_NAME = "agency-proxy"

    def run_daemon_attempt(
        self,
        runtime: AdapterRuntime,
        *,
        prompt: str,
        resume_session_id: "str | None",
        prior_session_blob: "bytes | None",
        max_steps: "int | None",
    ) -> AttemptResult:
        return run_pty_attempt(
            self,
            runtime,
            prompt=prompt,
            resume_session_id=resume_session_id,
            prior_session_blob=prior_session_blob,
            max_steps=max_steps,
        )

    def attached_overlay(self, runtime, state_dir, binary, context_limit):
        """OpenCode in the caller's own project and terminal.

        Agency's provider is passed as inline config that OpenCode merges over
        the caller's own, and its tool plugin lives in a private config
        directory that links the caller's own config directory entries, since
        OpenCode reads its global instructions and settings from wherever
        OPENCODE_CONFIG_DIR points.
        """
        from .pty.attached import AttachedOverlay

        model = runtime.model or "default"
        config_directory = state_dir / "config"
        # A plugin in the config directory's own plugin folder is found there,
        # so its package install stays out of the caller's config directory.
        self._write_agpolicy_plugin(config_directory)
        self._seed_config_dependencies(config_directory)
        self._link_caller_config(config_directory)
        config = self._opencode_provider_config(
            runtime.harness_base_url, runtime.token, model, context_limit
        )
        return AttachedOverlay(
            env={
                "OPENCODE_CONFIG_CONTENT": json.dumps(config),
                "OPENCODE_CONFIG_DIR": str(config_directory),
                "OPENCODE_DISABLE_AUTOUPDATE": "true",
                "AGENCY_PTY_STATE": str(state_dir),
            }
        )

    def _opencode_provider_config(
        self, base_url: str, token: str, model: str, context_limit: "int | None"
    ) -> dict:
        model_entry = {"name": model}
        if context_limit is not None:
            # OpenCode compacts at limit.context - min(limit.output, 32_000), so
            # these two values put that point at 90% of the real context limit.
            reserve = max(1, min(int(context_limit * 0.1), OPENCODE_MAX_RESERVE))
            model_entry["limit"] = {
                "context": int(context_limit * 0.9) + reserve,
                "output": reserve,
            }
        return {
            "provider": {
                self._PROVIDER_NAME: {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Agency Proxy",
                    "options": {"baseURL": f"{base_url}/v1", "apiKey": token},
                    "models": {model: model_entry},
                }
            },
            "model": f"{self._PROVIDER_NAME}/{model}",
        }

    def _write_opencode_config(
        self,
        config_home,
        base_url: str,
        token: str,
        model: str,
        plugin_path,
        max_steps: "int | None",
        *,
        has_sandbox_mcp_tools: bool = False,
        context_limit: "int | None" = None,
    ) -> None:
        config = self._opencode_provider_config(base_url, token, model, context_limit)
        config.update(
            {
                # Agency owns session titles. Keep
                # that auxiliary generation out of the invocation's model channel
                # and final-answer checkpoints (OpenCode's built-in title agent).
                "agent": {"title": {"disable": True}},
                # Per opencode.ai/docs/config's `plugin` array: local plugins are
                # referenced by file:// URL alongside npm-package version specs.
                "plugin": [f"file://{plugin_path}"],
            }
        )
        if max_steps is not None:
            config["agent"]["build"] = {"steps": max_steps}
        # The Agency MCP servers, in OpenCode's own dialect (1.19.x maps
        # server names directly under `mcp`, each discriminated on `type`).
        # oauth: false keeps its OAuth auto-detection off the bearer header.
        config["mcp"] = {
            name: {
                "type": "remote",
                "url": server["url"],
                "headers": server["headers"],
                "oauth": False,
            }
            for name, server in agharness.mcp_config_for(
                base_url, token, has_sandbox_mcp_tools=has_sandbox_mcp_tools
            )["mcpServers"].items()
        }
        (config_home / "opencode.json").write_text(json.dumps(config))

    def _write_agpolicy_plugin(self, config_home):
        """Install the native lifecycle and policy observer."""
        plugin_dir = config_home / "plugin"
        plugin_dir.mkdir(parents=True, exist_ok=True)
        plugin_path = plugin_dir / "agpolicy_plugin.js"
        plugin_path.write_bytes(
            (Path(__file__).parent / "pty" / "_opencode_pty_plugin.js").read_bytes()
        )
        return plugin_path

    # What OpenCode generates inside a config directory, or Agency provides
    # itself there, and so is never taken from the caller's.
    _OWN_CONFIG_ENTRIES = (
        "plugin",
        "package.json",
        "package-lock.json",
        "node_modules",
        ".gitignore",
    )

    def _link_caller_config(self, private_directory: Path) -> None:
        """Link the caller's own OpenCode config directory into
        *private_directory*, leaving Agency's plugin and dependency seed in
        place. The caller's plugins are linked beside Agency's."""
        configured = os.environ.get("OPENCODE_CONFIG_DIR")
        real = (
            Path(configured)
            if configured
            else Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "opencode"
        )
        if not real.is_dir():
            return
        for entry in real.iterdir():
            if entry.name not in self._OWN_CONFIG_ENTRIES:
                (private_directory / entry.name).symlink_to(entry)
        if (real / "plugin").is_dir():
            for entry in (real / "plugin").iterdir():
                target = private_directory / "plugin" / entry.name
                if not os.path.lexists(target):
                    target.symlink_to(entry)

    def _seed_config_dependencies(self, directory) -> None:
        """Mark opencode's config-dir plugin SDK install as already done.

        With any plugin configured, opencode npm-installs @opencode-ai/plugin
        into its config directory before the TUI first paints, and every
        launch here gets a fresh config directory -- so every launch paid a
        full registry install (minutes on a loaded host). The agpolicy plugin
        imports only Node built-ins and never needs the SDK. opencode skips
        the install when node_modules exists and package-lock.json already
        lists every package.json dependency."""
        from ..pins import harness_pins

        dependencies = {"@opencode-ai/plugin": harness_pins()["opencode"]}
        directory = Path(directory)
        (directory / "node_modules").mkdir(parents=True, exist_ok=True)
        (directory / "package.json").write_text(json.dumps({"dependencies": dependencies}))
        (directory / "package-lock.json").write_text(
            json.dumps({"packages": {"": {"dependencies": dependencies}}})
        )


__all__ = ["OpenCodeAdapter", "opencode_available"]

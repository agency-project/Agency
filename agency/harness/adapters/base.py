"""Harness adapter base class, runtime dependencies, and adapter selection.

Concrete adapters subclass `HarnessAdapter`. Its `for_config()` selector
imports them lazily to avoid circular imports.

Selection dispatches on the `harness` string itself (e.g. `ag.harness ==
"claude_code"`, set via `agent(harness=...)`) rather than a separate
`provider` config field: `ag.harness` is already the authoritative "which
harness" signal, so there is no second place a user
would need to keep in sync with it.

Every concrete adapter implements the sandbox-daemon
`run_daemon_attempt(AdapterRuntime, ...)` seam.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, ClassVar, Protocol

if TYPE_CHECKING:
    from ...configs.agconfig import agconfig as agconfig_cls


def _discard_control_handle(_handle: object) -> None:
    """Default register_control_handle -- a caller that doesn't care about
    pause/resume/kill control (e.g. a test) needn't pass one."""
    return


def _discard_cli_log(_payload: dict) -> None:
    return


def fetch_context_limit(
    harness_base_url: str, token: str, *, timeout_s: float = 10.0
) -> "int | None":
    import httpx

    try:
        resp = httpx.post(
            f"{harness_base_url}/internal/context_limit",
            json={"token": token},
            timeout=timeout_s,
        )
        if resp.status_code != 200:
            return None
        return resp.json().get("context_limit")
    except Exception:
        return None


@dataclass
class AttemptResult:
    """Normalized result of one harness CLI invocation."""

    ok: bool
    final_text: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    session_id: "str | None" = None
    session_blob: "bytes | None" = None
    error_message: str = ""
    # Only a CLI mode session reports one: the CLI's own exit status.
    exit_code: "int | None" = None
    # CLI mode only: processes the CLI left running that were killed, and whether
    # the files made for the launch were removed.
    leftover_processes_killed: "int | None" = None
    launch_files_removed: "bool | None" = None


class AdapterSandbox(Protocol):
    """Filesystem/command surface available to an adapter inside the daemon."""

    def exec(self, cmd: str, workdir: str = "/workspace", timeout: int = 600): ...

    def read_file(self, path: str) -> str: ...

    def read_file_bytes(self, path: str) -> bytes: ...

    def write_file_bytes(self, path: str, data: bytes) -> None: ...


@dataclass(frozen=True)
class AdapterRuntime:
    """Explicit sandbox-daemon dependencies for one harness attempt.

    This deliberately is not an ``agent``. Host-owned agent, skill, manager,
    logging, and UI state must not leak across the host/sandbox boundary.
    """

    agconfig: "agconfig_cls"
    model: str
    engine_name: str
    harness_base_url: str
    token: str
    syscall_policy: object
    sandbox: "AdapterSandbox | None" = None
    has_sandbox_mcp_tools: bool = False
    # Whether the MCP server at a URL path has answered the CLI's tool listing in this
    # attempt. Direct callers with no daemon in front of the CLI never wait on it.
    mcp_tool_listing_answered: "Callable[[str], bool]" = lambda server_path: True
    # Called with this attempt's process handle immediately after it starts, before the
    # adapter blocks on its own .wait() -- lets the daemon apply pause/
    # resume/kill uniformly, with no harness-specific control mechanism.
    register_control_handle: "Callable[[object], None]" = _discard_control_handle
    # Register an attempt-local delivery function. False means the caller must
    # queue the message; True requires native prompt acceptance, not a buffer write.
    register_redirect: "Callable[[Callable[[str], bool]], None]" = _discard_control_handle
    # Records a part of the log the harness CLI wrote itself in the per-agent data log.
    record_cli_log: "Callable[[dict], None]" = _discard_cli_log
    # In CLI mode the CLI owns the caller's terminal and the attempt ends when
    # it exits. ``on_job_stop`` is called (from the tracer) when the CLI's
    # process group is stopped from the keyboard.
    on_job_stop: "Callable[[int], None]" = _discard_control_handle
    process_launcher: Callable | None = None

    @property
    def host_execution(self) -> bool:
        return self.agconfig.sandbox.backend == "host"

    @property
    def workspace(self) -> str:
        return (
            (self.agconfig.sandbox.host_workspace or os.getcwd())
            if self.host_execution
            else "/workspace"
        )

    def executable_path(self, isolated_path: str) -> str:
        if not self.host_execution:
            return isolated_path
        import sys

        return os.pathsep.join(
            (str(Path(sys.executable).parent), os.environ.get("PATH", isolated_path))
        )

    def launch_process(self, argv, env, **options):
        launcher = self.process_launcher
        if launcher is None:
            from ..supervision import process_launcher

            launcher = process_launcher(self.agconfig)
        return launcher(argv, env, policy=self.syscall_policy, ag=None, **options)


class HarnessAdapter:
    """One adapter instance per agconfig -- drives one off-the-shelf
    harness CLI in place of agskill's native ReAct loop. Use
    `HarnessAdapter.for_config(engine, agconfig)` to get the right
    subclass; don't instantiate a subclass directly."""

    _DEFAULT_BINARY: ClassVar[str | None] = None
    # The agent.harness name (the key in the harness pins) of an external CLI.
    _HARNESS: ClassVar[str | None] = None
    # The wire dialect the harness speaks to the gateway: "A" Anthropic Messages,
    # "R" OpenAI Responses, "C" OpenAI Chat Completions, "G" Gemini generateContent.
    _WIRE_DIALECT: ClassVar[str | None] = None

    # Fields with no viable fallback for a given agconfig.agent.harness --
    # checked eagerly by _validate_config() on every construction/
    # change_config() call. Empty today: every concrete adapter's
    # binary_path falls back to the harness's managed install when unset
    # (see executable.external_binary()), so nothing about
    # agconfig.harness_adapter is strictly required from agconfig alone. Kept
    # as a real, populated mechanism -- not a stub -- for the day a harness-specific field with no safe default is added.
    _REQUIRED_FIELDS_BY_HARNESS: "ClassVar[dict[str, tuple[str, ...]]]" = {}

    def __init__(self, agconfig: "agconfig_cls") -> None:
        self.change_config(agconfig)

    def binary(self) -> "str | None":
        """The external CLI to run: ``binary_path``, else the managed install.
        Raises HarnessNotInstalled when neither exists; never consults PATH."""
        from ..executable import external_binary

        return external_binary(self._HARNESS, self.agconfig) if self._HARNESS else None

    def change_config(self, agconfig: "agconfig_cls") -> None:
        self.agconfig = agconfig.clone() if agconfig is not None else agconfig_cls()
        self._validate_config()

    def _validate_config(self) -> None:
        harness = self.agconfig.agent.harness
        required = self._REQUIRED_FIELDS_BY_HARNESS.get(harness, ())
        missing = [name for name in required if not getattr(self.agconfig.harness_adapter, name)]
        if missing:
            raise ValueError(
                f"agconfig.harness_adapter with harness={harness!r} is missing "
                f"required field(s): {', '.join(missing)}"
            )

    def get_config_copy(self) -> "agconfig_cls":
        return self.agconfig.clone()

    def run_daemon_attempt(
        self,
        runtime: AdapterRuntime,
        *,
        prompt: str,
        resume_session_id: "str | None",
        prior_session_blob: "bytes | None",
        max_turns: "int | None",
    ) -> AttemptResult:
        """Run one CLI attempt through the narrow sandbox-daemon seam."""
        raise NotImplementedError

    def prepare_cli_mode(self, runtime: AdapterRuntime):
        """The command that runs this harness's real CLI in the caller's own
        project and terminal, with the caller's CLI settings still in effect.

        The caller's environment is kept. Each harness contributes only its
        ``cli_mode_overlay``: how its model traffic and tool hook reach Agency.
        """
        from .pty.cli_mode import CliModeCommand, new_state_dir, policy_environment

        binary = self.binary()
        state_dir = new_state_dir(f"agency-{self._HARNESS}-cli-mode-")
        try:
            overlay = self.cli_mode_overlay(
                runtime,
                state_dir,
                binary,
                fetch_context_limit(runtime.harness_base_url, runtime.token),
            )
            env = dict(os.environ)
            for name in overlay.removed_env:
                env.pop(name, None)
            env.update(policy_environment(runtime, state_dir))
            env.update(overlay.env)
            argv = [binary, *overlay.argv, *runtime.agconfig.agent.cli_arguments]
            return CliModeCommand(argv, env, os.getcwd(), state_dir, overlay.cleanups)
        except BaseException:
            shutil.rmtree(state_dir, ignore_errors=True)
            raise

    def cli_mode_overlay(
        self,
        runtime: AdapterRuntime,
        state_dir: Path,
        binary: str,
        context_limit: "int | None",
    ):
        raise NotImplementedError(f"{self._HARNESS} has no CLI mode launch")

    def register(self, app, router) -> None:
        raise NotImplementedError

    def _format_context_harness_to_agency(self, raw_request: dict) -> dict:
        raise NotImplementedError

    def _format_context_agency_to_harness(self, agency_response: dict) -> dict:
        raise NotImplementedError

    def _format_agency_stream_to_harness(self, agency_stream):
        raise NotImplementedError

    def launch_mcp_servers(self, runtime: "AdapterRuntime") -> dict:
        """The Agency MCP servers this adapter's launch installs, in the
        neutral {name: {"type", "url", "headers"}} form. Identical for every
        harness -- only the dialect translation differs -- so it lives once
        here as the shared contract shared harness tests assert against."""
        from .. import agharness

        return agharness.mcp_config_for(
            runtime.harness_base_url,
            runtime.token,
            has_sandbox_mcp_tools=runtime.has_sandbox_mcp_tools,
        )["mcpServers"]

    @staticmethod
    def registered_adapters() -> "dict[str, type[HarnessAdapter]]":
        """Every harness Agency supports, by its ``agent(harness=...)`` name.
        The one place a new harness is registered: the shared tests enumerate
        this dict, so a harness added here is covered by all of them."""
        from .antigravity import AntigravityAdapter
        from .claude_code import ClaudeCodeAdapter
        from .codex import CodexAdapter
        from .grok import GrokAdapter
        from .kimi import KimiAdapter
        from .native import NativeAdapter
        from .opencode import OpenCodeAdapter

        return {
            "native": NativeAdapter,
            "opencode": OpenCodeAdapter,
            "claude_code": ClaudeCodeAdapter,
            "codex": CodexAdapter,
            "grok": GrokAdapter,
            "kimi": KimiAdapter,
            "antigravity": AntigravityAdapter,
        }

    @staticmethod
    def for_config(harness: str, agconfig: "agconfig_cls") -> "HarnessAdapter":
        adapters = HarnessAdapter.registered_adapters()
        if harness not in adapters:
            raise ValueError(
                f"Unknown harness {harness!r} -- set agent(harness=...) to one of "
                + ", ".join(repr(name) for name in adapters)
            )
        return adapters[harness](agconfig)

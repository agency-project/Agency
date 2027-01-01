from __future__ import annotations
import io
import json
import os
import tarfile
import threading
import contextvars
import uuid as _uuid_mod
import weakref
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from .utils.agutil import _DEFAULT_LOG_DIR, agency_runs_dir

# Global weak registry of all live agent instances.
_live_agents: "weakref.WeakSet[agent]" = weakref.WeakSet()

# Whitelisted LLM fields that round-trip through checkpoints/creation-event
# logging -- NOT the whole agconfig (sandbox/orchestrator/etc. namespaces
# were never meant to be part of a checkpoint). Built on
# agconfig.llm.safe_snapshot() so this is the same one canonical redaction
# path the webui's config editor uses, rather than a second,
# independently-hand-maintained secret filter -- that's exactly how AWS
# credentials used to leak into checkpoints while only api_key was stripped
# by hand here.
_LLM_CHECKPOINT_FIELDS = (
    "provider", "model", "base_url", "region", "context_limit",
    "temperature", "reasoning_effort", "max_completion_tokens", "max_tokens",
    "top_p", "frequency_penalty", "presence_penalty", "n", "stop", "logprobs",
    "seed", "extra_body", "top_k", "repetition_penalty", "min_p", "min_tokens",
    "guided_json", "guided_regex", "workspace_id", "aws_profile", "aws_region",
)  # fmt: skip


def _llm_config_snapshot(agconfig: "agconfig_cls") -> dict:
    """Backend config fields for logging/checkpointing, with secrets
    redacted via agconfig.llm.safe_snapshot() -- a fresh, cheap (no network
    I/O) read each call, not a persisted instance."""
    safe = agconfig.llm.safe_snapshot()
    return {k: safe[k] for k in _LLM_CHECKPOINT_FIELDS if safe.get(k) is not None}


from .agdata import agdata
from .agcontext import agcontext
from .observability.agdatalogger import agDataLogger, _ts
from .orchestrator import get_orchestrator
from .sandbox.agsandbox import agSandbox
from .llm.usage_tracker import LlmUsageTracker
from .configs.agconfig import agconfig as agconfig_cls
from .utils.provenance import provenance

from .agname import agname as _agname
from .observability.profiler import agprof

_queue_receipt_capture = contextvars.ContextVar("agency_queue_receipt_capture", default=None)

if TYPE_CHECKING:
    from .engine import AgentEngine
    from .llm.message_store import MessageBlock


def _resolve_agent_directory(agconfig: "agconfig_cls | None", field: str, classvar_default):
    """Resolve an agent directory setting (log_dir or output_dir):"""
    if agconfig is None:
        return classvar_default
    value = getattr(agconfig.agent, field)
    return value if value is not None else classvar_default


class agent:
    """Orchestrator that maintains shared history and delegates to named agskills.

    An agent holds all runtime state (LLM config, conversation context, sandbox,
    logging infrastructure) and delegates execution to agskill objects.

    agent.run(skill, input)
        Always non-blocking.  Returns a bare, pending ``agdata`` immediately.
        Calls on the same agent are serialized through the context chain.
        Calls on different agents (forks) run concurrently.

    agent.fork(existing_agent)
        Blocks until the source agent's in-flight task completes, then
        deep-copies the resolved history and snapshots the parent's container.

    Class-level configuration (set once before creating agents)::

        agent.log_dir        = Path("runs/logs")

    The GPU/CPU/memory pool is no longer a class-level override on ``agent``
    -- it's owned by the process-wide orchestrator, created lazily when the
    orchestrator is first requested. Override it via ``get_orchestrator().agresource_pool = ...``
    instead.
    """

    log_dir: ClassVar[Path | None] = None
    output_dir: ClassVar[Path | None] = None

    # Fallback: agent(agconfig=...) not given -> use this if set. Same "set
    # once before creating agents" convention as log_dir/output_dir above, so
    # scripts that construct agents directly (agent(name=...), with no
    # agconfig= kwarg) still pick up a run-wide agconfig.
    default_agconfig: "ClassVar[agconfig_cls | None]" = None

    # ------------------------------------------------------------------
    # Agent Initialization
    # ------------------------------------------------------------------

    def __init__(
        self,
        name: str | None = None,
        *,
        sandbox: "agSandbox | None" = None,
        agconfig: "agconfig_cls | None" = None,
        harness: "str | None" = None,
    ):
        with agprof.span("agent:create"):
            # Resolve agconfig
            def _has_configured_llm(cfg: "agconfig_cls | None") -> bool:
                """Whether a config selects an LLM provider or model."""
                return cfg is not None and bool(cfg.llm.provider or cfg.llm.model)

            # An explicit config takes precedence over the process-wide default.
            source_config = agconfig if agconfig is not None else agent.default_agconfig

            if not _has_configured_llm(source_config):
                from .agteam import _active_team as _at

                active_team = _at.get(None)
                if active_team is not None and _has_configured_llm(active_team.agconfig):
                    # A team supplies all of its configuration, not only its
                    # LLM settings, so its agents share the same runtime setup.
                    source_config = active_team.agconfig
                else:
                    raise TypeError(
                        "agent() requires an agconfig with LLM fields set "
                        "(e.g. agconfig(llmconfig(model=..., provider=...))) when called "
                        "outside an agteam context"
                    )

            # Cloned so this agent's own agconfig is independent of whatever
            # source it was built from (an explicit agconfig=, agent.default_agconfig,
            # or the active agteam's agconfig) -- mutating that source afterward
            # must not silently change an already-constructed agent. Use
            # ag.change_config(new_cfg) to change it live -- see that method.
            self.agconfig: "agconfig_cls" = source_config.clone()

            # Init moving parts of an Agent
            self.agname: _agname = _agname.allocate_agname(name, prefix="agent")
            agprof.annotate(**{"agency.agent_id": str(self.agname)})
            self._parent_agent_id: "str | None" = None

            self.harness: str = harness if harness is not None else self.agconfig.agent.harness
            self.agconfig.agent.harness = self.harness  # keep config snapshot consistent
            from .harness.native_auth import validate_llm_auth_config

            validate_llm_auth_config(self.agconfig)
            if self.agconfig.agent.annotation_arm != "baseline" and self.harness != "native":
                raise ValueError("Tool annotation treatments support only the native harness")
            self.context: agcontext = agcontext()
            # Sandbox is created lazily on first skill run; container provisioning
            # is expensive and agents may be constructed without ever running a skill.
            self.sandbox: "agSandbox | None" = sandbox
            self.engine: "AgentEngine | None" = None

            from .agteam import _active_team

            _team = _active_team.get(None)
            if _team is not None:
                _team._agents.add(self)

            team_name = _team.name if _team is not None else None

            _llm_config = _llm_config_snapshot(self.agconfig)
            team_tag = f"  team={team_name}" if team_name else ""

            self._finish_construction(
                event_type="agent_created",
                event_payload={
                    "agname": self.agname,
                    "team": team_name,
                    "llm_config": _llm_config,
                    "provenance": provenance(
                        self.harness, self.agconfig.harness_adapter.binary_path
                    ),
                },
                term_message=(
                    f"[{self.agname}] CREATED  model={_llm_config.get('model') or '?'}{team_tag}"
                ),
                reuse_data_logger_configs=True,
            )

    def _finish_construction(
        self,
        *,
        event_type: str,
        event_payload: dict,
        term_message: str,
        reuse_data_logger_configs: bool = False,
    ) -> None:
        """Shared tail of __init__()/fork()/load()"""

        # Start Data Logger
        _log_dir_val = _resolve_agent_directory(self.agconfig, "log_dir", agent.log_dir)
        log_dir = Path(_log_dir_val) if _log_dir_val is not None else _DEFAULT_LOG_DIR

        if not (reuse_data_logger_configs and self.agconfig.data_logger.db_path):
            self.agconfig.data_logger.db_path = str(log_dir / f"{self.agname}_data.sqlite3")

        self.data_logger = agDataLogger(
            self.agconfig, default_name=str(self.agname), default_object="agent"
        )
        self.data_logger.start()
        self.llm_usage_tracker = LlmUsageTracker()
        from .observability.agdatalogger import resolve_global_db_path

        self._orchestrator = get_orchestrator(
            self.agconfig,
            default_db_path=resolve_global_db_path(log_dir),
        )

        # Concurrency + Context setup
        self._submission_lock = threading.RLock()
        self._control_lock = threading.RLock()
        self._message_sequence = max(
            (
                int(entry.get("sequence", 0))
                for entry in self.context.retained_messages
                if isinstance(entry, dict)
            ),
            default=0,
        )
        self._paused = False
        self._current_state = "agent_idle"
        _live_agents.add(self)

        # Record agent creation
        self.data_logger.record_event(
            type=event_type, payload=event_payload, term_message=term_message
        )
        self._register_private_db_with_global_catalog(event_payload.get("team"))
        self.record_state("agent_idle")
        self.change_config(self.agconfig)

    def _register_private_db_with_global_catalog(self, team_name: "str | None") -> None:
        """Record agname -> this agent's own db_path as an 'agent_registered'
        row in the *global* logger's latest_values table"""
        try:
            agent_db_path = Path(self.data_logger.db_path)
            self._orchestrator.data_logger.record_event(
                "agent_registered",
                {"db_path": str(agent_db_path.resolve()), "team": team_name},
                name=str(self.agname),
                object="agent",
                update_latest_snapshot=True,
            )
        except Exception as exc:
            print(f"[agent] WARNING: global catalog registration failed for {self.agname}: {exc}")

    def _next_sequence(self) -> int:
        with self._submission_lock:
            self._message_sequence += 1
            return self._message_sequence

    def _ensure_sequence_at_least(self, value: int) -> None:
        with self._submission_lock:
            self._message_sequence = max(self._message_sequence, int(value))

    # ------------------------------------------------------------------
    # Misc Public APIs
    # ------------------------------------------------------------------
    def change_config(self, agconfig: "agconfig_cls") -> None:
        """Reconfigure this agent live"""
        self.agconfig = agconfig.clone() if agconfig is not None else agconfig_cls()
        self.data_logger.change_config(self.agconfig)
        if self.sandbox is not None:
            self.sandbox.change_config(self.agconfig)
        if self.engine is not None:
            self.engine.change_config(self.agconfig)
        self._sync_plugin_server()
        self.data_logger.record_event(
            type="agent_config",
            payload=self.agconfig.safe_snapshot(),
            update_latest_snapshot=True,
        )

    def get_config_copy(self) -> "agconfig_cls":
        """Return an independent clone of this agent's current agconfig"""
        return self.agconfig.clone()

    # ------------------------------------------------------------------
    # Plugins
    # ------------------------------------------------------------------
    @property
    def plugins(self):
        """Add, remove, replace and list this agent's plugins, including during a run
        (``PluginController``; see docs/architecture/plugin_infra.md)."""
        controller = getattr(self, "_plugin_controller", None)
        if controller is None:
            from .engine.plugin_server import PluginController

            controller = PluginController(self)
            self._plugin_controller = controller
        return controller

    @property
    def plugin_server(self):
        """The running plugin control server (``HostPluginServer``), or None. Its
        ``uds_path`` and ``token`` are what a client needs."""
        return getattr(self, "_plugin_server", None)

    def _sync_plugin_server(self) -> None:
        """Start, restart or stop the plugin control server to match ``agconfig.plugin``."""
        settings = self.agconfig.plugin
        server = getattr(self, "_plugin_server", None)
        if server is not None:
            changed = (
                not server.running
                or (settings.server_uds_path and settings.server_uds_path != server.uds_path)
                or (settings.server_token and settings.server_token != server.token)
            )
            if settings.server_enabled and not changed:
                return
            server.stop()
            self._plugin_server = None
        if not settings.server_enabled:
            return
        from .engine.plugin_server import HostPluginServer

        server = HostPluginServer(
            self.plugins,
            uds_path=settings.server_uds_path,
            token=settings.server_token,
            startup_timeout_s=settings.server_startup_timeout_s,
            shutdown_timeout_s=settings.server_shutdown_timeout_s,
        )
        uds_path = server.start()
        self._plugin_server = server
        self.data_logger.record_event(
            type="plugin_server_started",
            payload={"uds_path": uds_path, "token_file": f"{uds_path}.token"},
            flush=True,
        )

    def record_state(
        self, state: str, skill: "str | None" = None, tool: "str | None" = None
    ) -> None:
        """Mark what this agent is doing right now."""
        self._current_state = state
        self.data_logger.record_event(
            type="agent_state",
            payload={"state": state, "skill": skill, "tool": tool},
            update_latest_snapshot=True,
            flush=True,
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def output_path(self) -> Path | None:
        out_dir = _resolve_agent_directory(self.agconfig, "output_dir", agent.output_dir)
        if out_dir is None:
            return None
        return Path(out_dir) / self.agname

    @property
    def container_output_path(self) -> str | None:
        from .sandbox.base import uses_host_workspace

        path = self.output_path
        if path is None:
            return None
        return str(path.resolve()) if uses_host_workspace(self.agconfig) else "/agent_output"

    @property
    def history(self) -> agdata:
        """Return the committed transcript after this agent becomes idle."""
        return agdata(messages=self.context.get_resolved_transcript())

    @history.setter
    def history(self, value: agdata) -> None:
        messages = value.to_dict().get("messages", [])
        while True:
            with self._orchestrator._event_cond:
                with self._submission_lock:
                    current = self.context
            current.resolve_prev_dependencies()
            with self._orchestrator._event_cond:
                with self._submission_lock:
                    if self.context is current:
                        current.set_transcript(messages)
                        return

    # ------------------------------------------------------------------
    # Pause / Resume
    # ------------------------------------------------------------------

    def _record_context_notice(self, context: agcontext) -> int:
        """Append the typed rollback notice retained after an ordinary failure."""
        last_retained_sequence = max(
            (
                int(entry.get("sequence", 0))
                for entry in context.retained_messages
                if isinstance(entry, dict)
            ),
            default=0,
        )
        self._ensure_sequence_at_least(last_retained_sequence)
        sequence = self._next_sequence()
        context.append_retained_message(
            {
                "sequence": sequence,
                "type": "message",
                "role": "user",
                "content": "<system>\nNote: the previous skill call failed. Its sandbox workspace "
                "changes have been discarded and the workspace has been reverted "
                "to the last successful checkpoint.</system>",
                "source": "context_notice",
            }
        )
        return sequence

    def _daemon_handle(self):
        """This agent's already-persistent daemon handle, if one exists"""
        engine = self.engine
        if engine is None or getattr(engine, "_services_closed", True):
            return None
        if self.sandbox is None:
            return None
        handle = getattr(self.sandbox, "_agency_harness_daemon_handles", {}).get(str(self.agname))
        if handle is None:
            return None

        # The sandbox caches daemon handles.  Between sequential runs the old
        # daemon may already have exited while the next engine is starting, so
        # a cache hit alone does not mean its socket is live.  Avoid issuing a
        # noisy control request to that stale socket; the engine synchronizes
        # ``self._paused`` after the replacement daemon becomes ready.
        from .engine.harness_daemon_launcher import _is_ready

        return handle if _is_ready(handle) else None

    def pause(self, timeout_s: float = 10.0, *, async_: bool = False) -> None:
        """Pause this agent's harness at the OS-process level.

        Synchronous by default: returns only once the harness is actually
        stopped, not merely signalled. Raises ``TimeoutError`` if it is not
        stopped within ``timeout_s``; the pause then stays requested, so
        ``resume()`` still undoes it. With no harness process running, it
        returns at once and the next one starts stopped.

        ``async_=True`` only requests the stop and returns immediately,
        without waiting to find out whether the harness actually parked (so
        it never raises ``TimeoutError``, and ``timeout_s`` is unused)."""
        failure = None
        not_parked = False
        parked: "bool | None" = True
        with self._control_lock:
            previous = self._paused
            self._paused = True
            handle = self._daemon_handle()
            receipt = {
                "requested": "pause",
                "rpc_acknowledged": False,
                "scope": "agent_pause_intent",
            }
            if handle is not None:
                try:
                    if async_:
                        with handle.client(timeout_s=10) as client:
                            client.pause_harness()
                            observation = getattr(client, "_last_control_observation", None)
                        parked = None  # requested only; not waited on
                    else:
                        with handle.client(timeout_s=timeout_s + 10) as client:
                            ack = client.pause_harness(wait_timeout_s=timeout_s)
                            observation = getattr(client, "_last_control_observation", None)
                        observed = ack.get("parked") if isinstance(ack, dict) else None
                        if observed is None:
                            raise RuntimeError("The harness daemon did not confirm suspension")
                        if observed is False:
                            not_parked = True
                            parked = False
                    if isinstance(observation, dict):
                        receipt["observations"] = [observation]
                    receipt["rpc_acknowledged"] = True
                except Exception as exc:
                    parked = None
                    failure = exc
                    receipt["error"] = str(exc)
                    if isinstance(exc, (NotImplementedError, PermissionError)):
                        self._paused = previous
            self._last_control_receipt = receipt
        self.data_logger.record_event(
            type="agent_paused",
            payload={
                "agname": self.agname,
                "parked": parked,
                **{key: value for key, value in receipt.items() if key != "observations"},
            },
            term_message=f"[{self.agname}] PAUSE ▶  requested",
        )
        if failure is not None:
            raise failure
        if not_parked:
            raise TimeoutError(
                f"{self.agname}: harness was not stopped within {timeout_s}s "
                "(still pause-requested; call resume() to undo)"
            )

    def resume(self) -> None:
        failure = None
        with self._control_lock:
            previous = self._paused
            self._paused = False
            handle = self._daemon_handle()
            receipt = {
                "requested": "resume",
                "rpc_acknowledged": False,
                "scope": "agent_pause_intent",
            }
            if handle is not None:
                try:
                    with handle.client(timeout_s=10) as client:
                        client.resume_harness()
                        observation = getattr(client, "_last_control_observation", None)
                        if isinstance(observation, dict):
                            receipt["observations"] = [observation]
                    receipt["rpc_acknowledged"] = True
                except Exception as exc:
                    receipt["error"] = str(exc)
                    failure = exc
                    if isinstance(exc, (NotImplementedError, PermissionError)):
                        self._paused = previous
            self._last_control_receipt = receipt
        self.data_logger.record_event(
            type="agent_resumed",
            payload={
                "agname": self.agname,
                **{key: value for key, value in receipt.items() if key != "observations"},
            },
            term_message=f"[{self.agname}] PAUSE resume requested",
        )
        if failure is not None:
            raise failure

    def is_paused(self) -> bool:
        return self._paused

    def redirect(self, handle: agdata, message: str) -> None:
        """Redirect the execution that produced *handle*, or queue future context.

        This never waits for a pending result and never targets another run.
        Unsupported harnesses also use queue_message().
        """
        self._redirect_receipt(handle, message)

    def _redirect_receipt(self, handle: agdata, message: str) -> dict:
        """Private acknowledgement; public redirect still returns None."""
        if not isinstance(message, str):
            raise TypeError("message must be a string")
        if not message.strip():
            raise ValueError("message must be a non-empty string")
        try:
            owner = object.__getattribute__(handle, "_execution_agent")
            request_id = object.__getattribute__(handle, "_execution_id")
        except AttributeError:
            raise ValueError("handle must be a skill result from this agent") from None
        if owner is not self:
            raise ValueError("handle must be a skill result from this agent")
        try:
            if self._orchestrator.redirect_request(self, request_id, message):
                return {
                    "state": "delivered",
                    "invocation": request_id,
                    "scope": "native_prompt_acknowledgement",
                }
        except Exception as exc:
            print(f"[agent] WARNING: redirect delivery failed for {self.agname}: {exc}")
        return {"invocation": request_id, **self._invoke_queue_message_receipt(message)}

    def cancel(self, handle: agdata) -> None:
        """Cancel whichever run() produced *handle*."""
        future = object.__getattribute__(handle, "_future")
        engine = self._orchestrator.cancel_request(self, future)
        if engine is not None:
            try:
                engine.cancel()
            except Exception as exc:
                print(f"[agent] WARNING: cancel_harness() failed for {self.agname}: {exc}")

    def stop(self, *, force: bool = False) -> None:
        """Cancel this agent's outstanding work; SIGTERM by default, SIGKILL on force."""
        engines = self._orchestrator.cancel_agent(self)
        with self._control_lock:
            self._paused = False
        receipt = {
            "requested": "kill" if force else "stop",
            "observations": [],
            "observation_expected": len(engines),
        }
        self._last_control_receipt = receipt
        for engine in engines:
            engine.cancel(force=force)
            observation = getattr(engine, "_last_control_receipt", None)
            if isinstance(observation, dict):
                receipt["observations"].append(observation)
        self.data_logger.record_event(
            type="agent_stop_requested",
            payload={"agname": self.agname, "force": force},
            term_message=f"[{self.agname}] STOP ■  {'SIGKILL' if force else 'SIGTERM'} requested",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Execution — delegates to agskill
    # ------------------------------------------------------------------

    def _ensure_sandbox(self) -> agSandbox:
        """Create the sandbox lazily on the admitted engine thread."""
        if self.sandbox is not None:
            return self.sandbox
        sandbox_config = self.agconfig.clone()
        # The explicit Agent(harness=...) choice can override agentconfig.
        # Installation mounts must follow the actual engine before creation.
        sandbox_config.agent.harness = self.harness
        from .sandbox.base import uses_host_workspace

        agent_output_dir = self.output_path
        if agent_output_dir is not None:
            if uses_host_workspace(sandbox_config):
                agent_output_dir.mkdir(parents=True, exist_ok=True)
            else:
                sandbox_config.sandbox.add_mount("agent_output", agent_output_dir, "/agent_output")
        self.sandbox = agSandbox(self.agname, agconfig=sandbox_config)
        return self.sandbox

    def queue_message(self, message: str) -> None:
        """Append one ordered retained message without starting infrastructure"""
        receipt = self._queue_message_receipt(message)
        capture = _queue_receipt_capture.get()
        if capture is not None and capture[0] is self:
            capture[1].append(receipt)

    def _invoke_queue_message_receipt(self, message: str) -> dict:
        """Observe this public call only; preserve overrides without borrowing old receipts."""
        receipts = []
        token = _queue_receipt_capture.set((self, receipts))
        try:
            self.queue_message(message)
        finally:
            _queue_receipt_capture.reset(token)
        if len(receipts) == 1:
            return {**receipts[0], "state": "queued", "scope": "future_retained_context"}
        return {
            "state": "accepted",
            "scope": "sdk_dispatch_without_queue_receipt",
            "detail": "Custom queue_message returned without a unique retained-context receipt; delivery is unverified.",
        }

    def _queue_message_receipt(self, message: str) -> dict:
        """Private ordered-publication receipt; no engine or model work."""
        if not isinstance(message, str):
            raise TypeError("message must be a string")
        if not message.strip():
            raise ValueError("message must be a non-empty string")
        return self._orchestrator._submit_context_message_receipt(self, message)

    def patch_history(self, old_block: "MessageBlock", new_blocks: "list[MessageBlock]") -> str:
        """Persistently replace one message block in everything this agent sends.

        Every block equal to *old_block* (a ``MessageBlock``: the block as the
        harness sends it, with the role of its message) is replaced by
        *new_blocks* -- none removes it. The replacement is applied to each LLM
        request just before it is sent and again whenever ``history`` is rebuilt,
        in every later skill run, however often the harness resends the original.
        Like ``queue_message`` it is ordered after submissions already made. If a
        skill run of this agent is active it is also applied to that skill run at
        once, so it lands at the next LLM call (call ``pause()`` first and
        ``resume()`` after to choose which one). Returns the key, which is
        ``old_block.hash``, for ``remove_history_patch``.
        See docs/Message_Patches.md."""
        from .llm.message_store import MessageBlock

        if not isinstance(old_block, MessageBlock):
            raise TypeError("old_block must be a MessageBlock")
        if not isinstance(new_blocks, list) or not all(
            isinstance(block, MessageBlock) for block in new_blocks
        ):
            raise TypeError("new_blocks must be a list of MessageBlock")
        for block in new_blocks:
            if block.type == "tool_result" and {"text", "raw_content"} <= set(block.to_dict()):
                raise ValueError(
                    "a tool_result holds either text or raw_content, never both: drop the one "
                    "the edit replaces, or the original would still be sent"
                )
        self._orchestrator.submit_context_patch(
            self,
            {"op": "add", "old": old_block, "new": list(new_blocks)},
        )
        return old_block.hash

    def remove_history_patch(self, key: str) -> None:
        """Withdraw a patch made with ``patch_history``."""
        self._orchestrator.submit_context_patch(self, {"op": "remove", "key": key})

    def clear_history_patches(self) -> None:
        """Withdraw every patch."""
        self._orchestrator.submit_context_patch(self, {"op": "clear"})

    def run(self, skill, skill_input: agdata, max_turns: "int | None" = None) -> agdata:
        """Submit ready work and immediately return its bare result agdata."""
        if max_turns is None:
            return skill.run(self, skill_input)
        return skill.run(self, skill_input, max_turns=max_turns)

    async def asyncio_run(
        self,
        skill,
        skill_input: "agdata",
        max_turns: "int | None" = None,
    ) -> "agdata":
        """Async wrapper returning the resolved invocation output."""
        return await self.run(skill, skill_input, max_turns)

    # ------------------------------------------------------------------
    # Destructor
    # ------------------------------------------------------------------

    def __del__(self) -> None:
        """Best-effort: log destruction. The sandbox (if any) cleans itself up
        via agSandbox.__del__ once this agent's reference to it is gone."""
        _live_agents.discard(self)
        server = getattr(self, "_plugin_server", None)
        if server is not None:
            try:
                server.stop()
            except Exception as _e:
                print(f"[agent] WARNING: plugin server stop failed: {_e}")
        try:
            self.data_logger.record_event(
                type="agent_state",
                payload={"state": "agent_exit"},
                update_latest_snapshot=True,
                flush=True,
            )
            self.data_logger.record_event(
                type="agent_destroyed",
                payload={"agname": self.agname},
                term_message=f"[{self.agname}] DESTROYED",
                flush=True,
            )
        except Exception as _e:
            print(f"[agent] WARNING: __del__ log failed for {getattr(self, 'agname', '?')}: {_e}")

    @contextmanager
    def _resolved_snapshot(self):
        """Hold a matching committed context and sandbox checkpoint for export.

        Resolve futures before taking the sandbox lock. Once locked, retry if
        a submission changed the context head while we waited. The lock order
        matches engine commit: sandbox, then orchestrator, then submission.
        """
        while True:
            with self._orchestrator._event_cond:
                context = self.context
            context.resolve_prev_dependencies()
            sandbox = self.sandbox
            with sandbox._lock if sandbox is not None else nullcontext():
                with self._orchestrator._event_cond:
                    with self._submission_lock:
                        if self.context is not context or self.sandbox is not sandbox:
                            continue
                        snapshot = context.copy()
                yield snapshot, sandbox
                return

    # ------------------------------------------------------------------
    # Fork
    # ------------------------------------------------------------------
    @classmethod
    def fork(cls, src: "agent", name: str | None = None) -> "agent":
        """Return an independent agent forked from *src*."""
        ag: agent = cls.__new__(cls)
        ag.agname = _agname.allocate_agname(name, prefix="agent")
        ag._parent_agent_id = str(src.agname)
        # Cloned so the fork's own agconfig is independent of src's -- see
        # the matching comment in __init__.
        ag.agconfig = src.agconfig.clone()
        # The fork serves its own plugin socket under its own token, not src's.
        ag.agconfig.plugin.server_uds_path = None
        ag.agconfig.plugin.server_token = None
        ag.harness = src.harness
        ag.engine = None
        with src._resolved_snapshot() as (source_context, source_sandbox):
            ag.context = source_context
            _out_dir = _resolve_agent_directory(ag.agconfig, "output_dir", cls.output_dir)
            _out = Path(_out_dir) / ag.agname if _out_dir else None
            sb_cfg = ag.agconfig.clone()
            sb_cfg.agent.harness = ag.harness
            from .sandbox.base import uses_host_workspace

            if _out is not None and not uses_host_workspace(sb_cfg):
                sb_cfg = sb_cfg.clone()
                sb_cfg.sandbox.add_mount("agent_output", _out, "/agent_output")
            ag.sandbox = (
                source_sandbox.fork(ag.agname, agconfig=sb_cfg)
                if source_sandbox is not None
                else None
            )

        from .agteam import _active_team

        _team = _active_team.get(None)
        if _team is not None:
            _team._agents.add(ag)
        team_name = _team.name if _team is not None else None

        ag._finish_construction(
            event_type="agent_forked",
            event_payload={
                "agname": ag.agname,
                "parent_agname": src.agname,
                "team": team_name,
                "llm_config": _llm_config_snapshot(ag.agconfig),
                "provenance": provenance(ag.harness, ag.agconfig.harness_adapter.binary_path),
            },
            term_message=f"[{ag.agname}] FORKED   from {src.agname}",
        )
        return ag

    # ------------------------------------------------------------------
    # Live agent registry
    # ------------------------------------------------------------------

    @classmethod
    def all(cls) -> "list[agent]":
        return list(_live_agents)

    @classmethod
    def save_all(cls, directory: "Path | str | None" = None) -> "list[Path]":
        directory = Path(directory) if directory is not None else agency_runs_dir() / "saves"
        directory.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        for ag in cls.all():
            path = directory / f"{ag.agname}.ckpt"
            ag.save(path)
            paths.append(path)
        return paths

    @classmethod
    def load_all(
        cls,
        directory: "Path | str | None" = None,
        agconfig: "agconfig_cls | None" = None,
    ) -> "list[agent]":
        directory = Path(directory) if directory is not None else agency_runs_dir() / "saves"
        live_names = {ag.agname: ag for ag in cls.all()}
        restored: list[agent] = []

        for ckpt in sorted(directory.glob("*.ckpt")):
            with tarfile.open(ckpt, "r:gz") as tar:
                state = json.loads(tar.extractfile("state.json").read())
            agname = state["agname"]

            if agname in live_names:
                existing = live_names[agname]
                existing.data_logger.record_event(
                    type="agent_load_skipped",
                    payload={"agname": agname, "ckpt": ckpt.name},
                    term_message=(
                        f"[{agname}] CKPT     load_all: already live, skipping {ckpt.name}"
                    ),
                )
                restored.append(existing)
            else:
                ag = cls.load(ckpt, agconfig=agconfig)
                restored.append(ag)

        return restored

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save(self, path: "Path | str | None" = None) -> None:
        """Checkpoint this agent to a single .ckpt file. Defaults to
        `agency_runs/saves/{agname}.ckpt` when *path* is omitted."""
        path = (
            Path(path) if path is not None else agency_runs_dir() / "saves" / f"{self.agname}.ckpt"
        )
        image_tag = f"agency/ckpt-{self.agname}"

        with self._resolved_snapshot() as (checkpoint_context, sandbox):
            state = {
                "agname": self.agname,
                "parent_agent_id": self._parent_agent_id,
                "harness": self.harness,
                "llm_config": _llm_config_snapshot(self.agconfig),
                **checkpoint_context.message_state(),
                "ts": _ts(),
            }
            if sandbox is not None and sandbox._checkpoint_image is not None:
                # Recorded so load() knows which backend's image format
                # container.tar is in -- a chroot snapshot directory and a
                # docker/podman image tag are unrelated formats.
                state["sandbox_image_kind"] = sandbox.image_kind
                # docker and podman share the "container" kind but their image
                # stores are separate: record which one produced this
                # checkpoint so load() restores through the same runtime.
                _runtime = getattr(type(sandbox._backend), "_runtime", "")
                if _runtime:
                    state["sandbox_runtime"] = _runtime
            if checkpoint_context.harness_sessions:
                # Session continuity travels with the agent's own checkpoint, not
                # with container.tar, so it remains available regardless of which
                # sandbox this checkpoint is later restored onto.
                state["harness_sessions"] = checkpoint_context.harness_sessions
            if checkpoint_context.retained_messages:
                state["retained_messages"] = checkpoint_context.retained_messages
            if checkpoint_context.harness_message_cursors:
                state["harness_message_cursors"] = checkpoint_context.harness_message_cursors
            state_bytes = json.dumps(state, indent=2).encode()

            path.parent.mkdir(parents=True, exist_ok=True)

            if sandbox is not None and sandbox._checkpoint_image is not None:
                backend_cls = type(sandbox._backend)
                backend_cls.tag_image(sandbox._checkpoint_image, image_tag)
                try:
                    _save_timeout = self.agconfig.agent.checkpoint_save_timeout_s
                    # Scrub the owning process's PID before embedding -- it's
                    # meaningless (and, since a .ckpt file can be restored by
                    # an unrelated process on a different host entirely,
                    # potentially misleading) once outside this process's own
                    # lifetime. load() re-stamps the actually-current
                    # restoring process's PID after import. See
                    # relabel_owner_pid()'s docstring.
                    backend_cls.relabel_owner_pid(image_tag, None, _save_timeout)
                    image_bytes = backend_cls.export_image(image_tag, _save_timeout)
                    with tarfile.open(path, "w:gz") as tar:
                        for name, data in [
                            ("state.json", state_bytes),
                            ("container.tar", image_bytes),
                        ]:
                            info = tarfile.TarInfo(name=name)
                            info.size = len(data)
                            tar.addfile(info, io.BytesIO(data))
                finally:
                    backend_cls.delete_image(image_tag, force=True)
            else:
                with tarfile.open(path, "w:gz") as tar:
                    info = tarfile.TarInfo(name="state.json")
                    info.size = len(state_bytes)
                    tar.addfile(info, io.BytesIO(state_bytes))

        size_kb = path.stat().st_size // 1024
        self.data_logger.record_event(
            type="agent_saved",
            payload={"agname": self.agname, "path": str(path), "size_kb": size_kb},
            term_message=f"[{self.agname}] CKPT ✓   saved → {path}  ({size_kb} KB)",
        )

    @classmethod
    def load(
        cls,
        path: "Path | str",
        agconfig: "agconfig_cls | None" = None,
    ) -> "agent":
        """Restore an agent from a checkpoint file created by agent.save()."""
        path = Path(path)
        image_tag = f"agency/ckpt-restore-{_uuid_mod.uuid4().hex[:8]}"

        with tarfile.open(path, "r:gz") as tar:
            state = json.loads(tar.extractfile("state.json").read())
            container_member = next(
                (m for m in tar.getmembers() if m.name == "container.tar"), None
            )
            image_bytes = tar.extractfile(container_member).read() if container_member else None

        checkpoint: str | None = None
        image_kind = state.get("sandbox_image_kind", "container")
        image_runtime = state.get("sandbox_runtime") or None
        if image_bytes is not None:
            _load_timeout = (agconfig or agconfig_cls()).agent.checkpoint_load_timeout_s
            backend_cls = agSandbox.backend_for_image_kind(image_kind, image_runtime)
            backend_cls.import_image(image_bytes, _load_timeout)
            original_tag = f"agency/ckpt-{state['agname']}"
            backend_cls.tag_image(original_tag, image_tag)
            backend_cls.delete_image(original_tag)
            # Stamp the actually-current restoring process's own PID --
            # save() scrubbed whatever PID this image carried before
            # embedding it (see relabel_owner_pid()'s docstring), so
            # without this the restored image would carry no owner
            # evidence at all, same as a never-labelled image.
            backend_cls.relabel_owner_pid(image_tag, os.getpid(), _load_timeout)
            checkpoint = image_tag

        ag: agent = cls.__new__(cls)
        ag.agname = _agname.claim_unique_agname(state["agname"])
        ag._parent_agent_id = state.get("parent_agent_id")
        _base_agconfig = agconfig if agconfig is not None else agent.default_agconfig
        ag.agconfig = _base_agconfig.clone() if _base_agconfig is not None else agconfig_cls()

        _defaults = agconfig_cls()
        for k, v in state.get("llm_config", {}).items():
            if getattr(ag.agconfig.llm, k) == getattr(_defaults.llm, k):
                setattr(ag.agconfig.llm, k, v)
        # Accept the old checkpoint key so existing snapshots remain loadable.
        ag.harness = state.get("harness", state.get("engine", "native"))
        ag.agconfig.agent.harness = ag.harness  # keep config snapshot consistent
        ag.engine = None
        ag.context = agcontext(
            **agcontext.message_state_fields(state),
            harness_sessions=state.get("harness_sessions", {}),
            retained_messages=state.get("retained_messages", []),
            harness_message_cursors=state.get("harness_message_cursors", {}),
        )
        outdated = ag.context.message_store.outdated_patch_keys()
        if outdated:
            print(
                f"[agent] WARNING: {len(outdated)} saved history patch(es) of {ag.agname} no longer "
                "apply, and the ORIGINAL content will be sent to the model: they edit tool results "
                "in a format this version does not use. Make them again with patch_history(). "
                f"Patch keys: {', '.join(outdated)}"
            )
        _out_dir = _resolve_agent_directory(ag.agconfig, "output_dir", cls.output_dir)
        _out = Path(_out_dir) / ag.agname if _out_dir else None
        sb_cfg = ag.agconfig.clone()
        sb_cfg.agent.harness = ag.harness
        from .sandbox.base import uses_host_workspace

        if _out is not None and not uses_host_workspace(sb_cfg):
            sb_cfg = sb_cfg.clone()
            sb_cfg.sandbox.add_mount("agent_output", _out, "/agent_output")
        if checkpoint and image_kind == "chroot":
            # Force the matching backend -- auto-detection (podman/docker
            # preferred when usable) would otherwise reconstruct this
            # sandbox with a backend that can't make sense of a chroot
            # snapshot tag. Container-kind checkpoints don't need this: auto
            # picking podman vs. docker for them was already safe before
            # chroot existed.
            sb_cfg = sb_cfg.clone()
            sb_cfg.sandbox.backend = "chroot"
        elif checkpoint and image_runtime in ("docker", "podman"):
            # Same for a docker/podman checkpoint: the image lives in the
            # recorded runtime's store, not necessarily the auto-detected one.
            sb_cfg = sb_cfg.clone()
            sb_cfg.sandbox.backend = image_runtime
        ag.sandbox = (
            agSandbox(ag.agname, checkpoint_image=checkpoint, agconfig=sb_cfg)
            if checkpoint
            else None
        )

        ag._finish_construction(
            event_type="agent_loaded",
            event_payload={
                "agname": ag.agname,
                "source": str(path),
                "checkpoint_ts": state.get("ts"),
            },
            term_message=f"[{ag.agname}] LOADED   from {path}",
        )

        return ag

    def __repr__(self) -> str:
        return f"agent(name={self.agname!r})"

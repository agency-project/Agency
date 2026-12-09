"""Parent-owned runtime and transaction for an isolated host engine."""

from __future__ import annotations

import base64
import os
import socket
import subprocess
import sys
import threading
from contextlib import nullcontext
from dataclasses import asdict, fields
from types import SimpleNamespace

import cloudpickle

from ..agdata import agcanceled, agdata, agerror
from ..agskill import _DEFAULT_HOST_MCP_TOOLS
from ..harness._syscall_event import agsyscallevent
from ..llm.message_store import MessageStore
from ..observability.profiler import agprof
from ..orchestrator.agresources import GpuWaitCancelled
from ..sandbox.pid_diagnostics import decision_snapshot
from ..utils.agutil import agency_package_dir, format_exception
from .harness_daemon_launcher import DaemonHandle, _register_daemon
from .process_protocol import (
    MAX_CONTROL_BYTES,
    MAX_DATA_BYTES,
    PROTOCOL_VERSION,
    EngineChannel,
    EngineDisconnected,
    apply_history_update,
)

_STARTUP_TIMEOUT = 30
_CONTROL_TIMEOUT = 45
_SHUTDOWN_TIMEOUT = 15
_CANCEL_SHUTDOWN_TIMEOUT = 30
_ENGINE_CONFIG_NAMES = (
    "llm",
    "harness_adapter",
    "ptrace",
    "agent",
    "skill",
    "host_server",
)


class ParentContextView:
    def __init__(self, data):
        self._data = data

    def entries(self, **kwargs):
        return [
            SimpleNamespace(**entry)
            for entry in self._data.call("context_view", "entries", (), kwargs)
        ]

    def find(self, *args, **kwargs):
        return SimpleNamespace(**self._data.call("context_view", "find", args, kwargs))

    def stale_edits(self):
        return self._data.call("context_view", "stale_edits", (), {})

    def edit(self, *args, **kwargs):
        return SimpleNamespace(**self._data.call("context_view", "edit", args, kwargs))

    def revert(self, *args, **kwargs):
        return SimpleNamespace(**self._data.call("context_view", "revert", args, kwargs))


class ProcessEngine:
    def __init__(self, agent):
        self._agent = agent
        self._state_lock = threading.RLock()
        self._persistent_lock = threading.Lock()
        self._control = None
        self._data = None
        self._child = None
        self._host_engine_pid = None
        self._daemon = None
        self._last_control_receipt = None
        self._finished = threading.Event()
        self._closing = threading.Event()
        self._redirect_condition = threading.Condition()
        self._redirects_in_flight = 0
        self._cancelled = threading.Event()
        self._history_sequence = 0
        self._history_updates = []
        self._config_generation = 0
        self._config_callbacks = {}
        self._configuration = agent.agconfig.clone()
        self._persistent = {}
        self._paths = set()
        self._telemetry_error = None
        self._cancel_deadline_started = threading.Event()
        self._cancel_lock = threading.Lock()
        self._control_ready = threading.Event()
        self._pending_cancel_force = False
        self._execution_result_received = False
        self._parent_operation_context = nullcontext

    def control_daemon(self):
        return self._daemon

    @property
    def host_engine_pid(self):
        return self._host_engine_pid

    def change_config(self, configuration):
        with self._state_lock:
            self._configuration = configuration.clone()
            if self._control is not None and not self._closing.is_set():
                try:
                    self._control.call(
                        "change_config",
                        *self._configuration_payload(),
                        reply_timeout=_CONTROL_TIMEOUT,
                    )
                except EngineDisconnected:
                    if not self._closing.is_set():
                        raise

    def _configuration_payload(self):
        self._config_generation += 1
        configuration = {
            name: {
                field.name: getattr(getattr(self._configuration, name), field.name)
                for field in fields(namespace)
            }
            for namespace, name in self._configuration._FIELD_BY_NAMESPACE_TYPE.items()
            if name in _ENGINE_CONFIG_NAMES
        }
        configuration["sandbox"] = {
            name: getattr(self._configuration.sandbox, name)
            for name in ("env_vars", "harness_api_ports", "harness_python_path")
        }
        callbacks = {
            name: configuration["llm"].pop(name, None)
            for name in ("timing_fn", "replay_dispatch_hook")
        }
        self._config_callbacks[self._config_generation] = callbacks
        return configuration, {
            "generation": self._config_generation,
            **{name: value is not None for name, value in callbacks.items()},
        }

    def cancel(self, *, force=True):
        self._cancelled.set()
        self._last_control_receipt = None
        with self._cancel_lock:
            self._pending_cancel_force |= force
            if not self._cancel_deadline_started.is_set() and not self._finished.is_set():
                self._cancel_deadline_started.set()
                self._start_cancel_deadline()
        control = self._control
        if control is not None and self._control_ready.is_set() and not self._closing.is_set():
            try:
                self._last_control_receipt = control.call(
                    "cancel", self._pending_cancel_force, reply_timeout=_CONTROL_TIMEOUT
                )
            except (TimeoutError, EngineDisconnected):
                pass  # The process may have exited before it could acknowledge cancellation.

    def _start_cancel_deadline(self):
        def enforce():
            if not self._finished.wait(_CANCEL_SHUTDOWN_TIMEOUT):
                child = self._child
                if child is not None and not self._execution_result_received:
                    try:
                        child.kill()
                    except ProcessLookupError:
                        pass  # The child exited at the deadline.

        threading.Thread(target=enforce, name="engine-cancel-deadline", daemon=True).start()

    def redirect(self, message):
        with self._redirect_condition:
            control = self._control
            if control is None or not self._control_ready.is_set() or self._closing.is_set():
                return False
            self._redirects_in_flight += 1
        try:
            return control.call("redirect", message, reply_timeout=_CONTROL_TIMEOUT)
        finally:
            with self._redirect_condition:
                self._redirects_in_flight -= 1
                self._redirect_condition.notify_all()

    def history_update(self, context, patch):
        with self._state_lock:
            self._history_sequence += 1
            payload = {"op": patch["op"]}
            if patch["op"] == "add":
                payload.update(
                    key=patch["old"].hash, blocks=[block.payload for block in patch["new"]]
                )
            elif patch["op"] == "remove":
                payload["key"] = patch["key"]
            apply_history_update(context, payload)
            self._history_updates.append((self._history_sequence, payload))
            if self._control is not None and not self._closing.is_set():
                try:
                    self._control.call(
                        "history_update",
                        self._history_sequence,
                        payload,
                        reply_timeout=_CONTROL_TIMEOUT,
                    )
                except EngineDisconnected:
                    if not self._closing.is_set():
                        raise

    def _attributed(self, handler):
        def execute(*args, **kwargs):
            with (
                self._parent_operation_context(),
                agprof.execution_context(self._attribution, parent_context=self._parent_span),
            ):
                return handler(*args, **kwargs)

        return execute

    def _is_cancelled(self):
        return self._closing.is_set() or self._cancelled.is_set() or self._request_cancelled()

    def _sandbox_call(self, name, *args):
        sandbox = self._sandbox
        operations = {
            "detached_exit_code": lambda: sandbox._backend.detached_exit_code(),
            "launch_daemon": lambda command, workdir: sandbox.exec_detached(
                command, workdir=workdir
            ),
            "daemon_log": lambda command, timeout: sandbox.exec(command, timeout=timeout),
            "remove_files": lambda paths: sandbox.remove_files(paths),
            "gpu_reservation": lambda: sandbox._virtual_gpu_count_requested,
            "current_gpus": sandbox.current_real_gpu_ids,
            "acquire_gpus": self._acquire_gpus,
            "release_gpu_holder": sandbox.release_real_gpu_holder,
        }
        if name not in operations:
            raise ValueError("Unrecognized sandbox operation")
        if name == "launch_daemon" and self._is_cancelled():
            raise RuntimeError("Invocation cancelled before daemon launch")
        return operations[name](*args)

    def _acquire_gpus(self, holder, block):
        try:
            devices = self._sandbox.acquire_real_gpus_for(
                holder, block=block, is_cancelled=self._is_cancelled
            )
        except GpuWaitCancelled:
            return True, None
        return False, devices

    def _daemon_ready(self, descriptor):
        handle = DaemonHandle(**descriptor)
        sandbox = self._sandbox
        if handle.engine_name != str(self._agent.agname):
            raise ValueError("Daemon readiness belongs to another agent")
        with self._agent._control_lock:
            handles = getattr(sandbox, "_agency_harness_daemon_handles", None)
            if handles is None:
                handles = sandbox._agency_harness_daemon_handles = {}
                sandbox._backend._agency_harness_daemon_handles = handles
            handles[handle.engine_name] = handle
            _register_daemon(sandbox, handle)
            if self._is_cancelled():
                raise RuntimeError("Invocation cancelled before daemon became ready")
            try:
                with handle.client(timeout_s=10) as client:
                    if self._agent.is_paused():
                        client.pause_harness(wait_timeout_s=10)
                    else:
                        client.resume_harness()
            except Exception as error:
                self._agent.data_logger.record_event(
                    "daemon_pause_sync_failed", {"error": str(error)}
                )
                if self._agent.is_paused():
                    raise
            self._daemon = handle

    def _tool(self, identifier, values):
        if self._is_cancelled():
            return {"error": "agent invocation stopped"}
        tool = self._host_callbacks[identifier]
        with self._persistent_lock:
            for name, factory in tool.persistent_vars.items():
                if name not in self._persistent:
                    self._persistent[name] = factory()
            persistent = {name: self._persistent[name] for name in tool.persistent_vars}
        return tool(
            agdata(**values),
            sandbox=self._sandbox,
            resource_pool=self._pool,
            output_schema=self._skill.output_schema,
            context_view=ParentContextView(self._data),
            **persistent,
        ).to_dict()

    def _policy(self, kind, name, values):
        if self._is_cancelled():
            return False, "agent invocation stopped"
        if kind == "syscall":
            return self._skill.policy.syscall_hooks[name](agsyscallevent(**values))
        return self._skill.policy.tool_hooks[name](values)

    def _schema(self, operation, *args):
        schema = self._skill.output_schema
        match operation, args:
            case "check_field", (field, value):
                return schema.check_field(field, value)
            case "recover_text", (text, timeout):
                result, paths = schema.validate_and_recover(
                    text, self._sandbox, exec_timeout=timeout
                )
                self._paths.update(paths)
                return not isinstance(result, agerror), result._data, paths
            case "validate", (values, timeout):
                return schema.validate_outputs(
                    agdata(**values), self._sandbox, exec_timeout=timeout
                )
            case "recover", (values,):
                result = agdata(**values)
                paths = schema.recover_outputs(result, self._sandbox)
                self._paths.update(paths)
                return result._data, paths
            case _:
                raise ValueError("Unrecognized engine schema operation")

    def _config_callback(self, name, generation, *args):
        result = self._config_callbacks[generation][name](*args)
        return list(result) if name == "timing_fn" else None

    def _collect(self, operation, payload):
        try:
            if operation == "profile_samples":
                agprof.ingest_engine_samples(self._profile_session, payload)
                return
            if operation == "profile_health":
                if self._profile_session == agprof.session_identity():
                    for key, count in payload.items():
                        agprof.telemetry_error(key, count)
                return
            if operation != "log_batch":
                raise ValueError("Unrecognized engine event")
            profile, items = payload
            logger = agprof._profile_data_logger if profile else self._agent.data_logger
            if logger is None or (profile and self._profile_session != agprof.session_identity()):
                return
            methods = {
                name: getattr(logger, name)
                for name in (
                    "record_event",
                    "record_span",
                    "record_stream_delta",
                    "record_llm_exchange",
                )
            }
            for name, args, kwargs in items:
                try:
                    if name == "record_llm_exchange":
                        kwargs["message_store"] = MessageStore(*kwargs["message_store"])
                    methods[name](*args, **kwargs)
                except Exception as error:
                    self._telemetry_error = str(error)
        except Exception as error:
            self._telemetry_error = str(error)

    def _describe(self, context, input_data, request_id, max_turns, configuration):
        skill, sandbox = self._skill, self._sandbox
        schema = skill.output_schema
        descriptions = []
        for identifier, tool in enumerate(skill.host_mcp_tools):
            spec = {
                "name": tool.name,
                "description": tool.description,
                "params": tool.params,
                "id": identifier,
                "kind": "callback",
            }
            if tool in _DEFAULT_HOST_MCP_TOOLS and tool.name in {
                "submit_output",
                "submitted_output",
            }:
                spec["kind"] = "output"
            elif getattr(tool, "_context_tool_settings", None) is not None and tool._log_fn is None:
                spec.update(kind="context", settings=tool._context_tool_settings)
            else:
                self._host_callbacks[identifier] = tool
            descriptions.append(spec)
        try:
            tools = (
                base64.b64encode(cloudpickle.dumps(skill.sandbox_mcp_tools)).decode("ascii")
                if skill.sandbox_mcp_tools
                else None
            )
        except Exception as error:
            raise RuntimeError(
                f"Sandbox MCP setup failed during serialization ({type(error).__name__})"
            ) from None
        wire_configuration, callbacks = self._configuration_payload()
        profile_settings = agprof.engine_relay_settings(self._parent_span)
        if profile_settings is not None:
            agprof.register_engine(self._agent.harness)
        backend = sandbox._backend
        existing = getattr(sandbox, "_agency_harness_daemon_handles", {}).get(
            str(self._agent.agname)
        )
        return {
            "request": request_id,
            "agent": str(self._agent.agname),
            "harness": self._agent.harness,
            "max_turns": max_turns,
            "history_sequence": self._history_sequence,
            "attribution": self._attribution,
            "profile": profile_settings,
            "configuration": wire_configuration,
            "config_callbacks": callbacks,
            "context": {
                **context.message_state(),
                "harness_sessions": context.harness_sessions,
                "harness_message_cursors": context.harness_message_cursors,
                "retained_messages": context.retained_messages,
                "session_affinity_key": context.resolved_session_affinity_key(),
            },
            "sandbox": {
                "id": sandbox._agname,
                "gateway": os.fspath(sandbox._gateway_directory),
                "kind": sandbox.image_kind,
                "on_host": getattr(backend, "HOST_PATHS_ARE_SANDBOX_PATHS", False),
                "pins_cpus": bool(getattr(backend, "cpu_pinning_is_fallback", lambda: False)()),
                "db_path": sandbox.agconfig.data_logger.db_path,
                "daemon_handle": asdict(existing) if existing is not None else None,
            },
            "skill": {
                "name": skill.name,
                "system_prompt": "" if configuration.agent.cli_mode else skill._build_prompt(),
                "user_content": ""
                if configuration.agent.cli_mode
                else skill.build_user_content(input_data),
                "retries": skill.max_output_schema_retries,
                "sandbox_tools": tools,
                "host_tools": descriptions,
                "default_to_deny": skill.policy.default_to_deny,
                "tool_hooks": list(skill.policy.tool_hooks or {}),
                "syscall_hooks": list(skill.policy.syscall_hooks or {}),
                "output_schema": {
                    "raw_key": schema.raw_key(),
                    "fields": {
                        key: hint.__name__ if hint in (bool, int, float) else None
                        for key, hint in schema._data.items()
                    },
                }
                if schema is not None
                else None,
            },
        }

    def _start(self, spec):
        parent_control, child_control = socket.socketpair()
        parent_data, child_data = socket.socketpair()
        env = os.environ.copy()
        env["AGENCY_PROFILE"] = "0"
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, (str(agency_package_dir()), env.get("PYTHONPATH")))
        )
        try:
            self._child = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "agency.engine.process_worker",
                    str(child_control.fileno()),
                    str(child_data.fileno()),
                ],
                env=env,
                pass_fds=(child_control.fileno(), child_data.fileno()),
                stdin=subprocess.DEVNULL,
            )
            self._host_engine_pid = self._child.pid
        except BaseException:
            parent_control.close()
            parent_data.close()
            raise
        finally:
            child_control.close()
            child_data.close()
        self._control = EngineChannel(
            parent_control,
            max_bytes=MAX_CONTROL_BYTES,
            operations={
                "sandbox": self._attributed(self._sandbox_call),
                "daemon_ready": self._attributed(self._daemon_ready),
                "tool_policy": self._attributed(
                    lambda name, values: self._policy("tool", name, values)
                ),
                "syscall_policy": self._attributed(
                    lambda name, values: self._policy("syscall", name, values)
                ),
            },
        )
        self._data = EngineChannel(
            parent_data,
            max_bytes=MAX_DATA_BYTES,
            event=self._collect,
            operations={
                "host_tool": self._attributed(self._tool),
                "schema": self._attributed(self._schema),
                "usage": self._agent.llm_usage_tracker.resolve_new_prompt_tokens,
                "config_callback": self._attributed(self._config_callback),
            },
        )
        self._control.on_close = self._data.close
        self._data.on_close = self._control.close
        self._data.start()
        self._control.start()
        hello = self._control.call("hello", PROTOCOL_VERSION, reply_timeout=_STARTUP_TIMEOUT)
        if hello != {"version": PROTOCOL_VERSION, "pid": self._child.pid}:
            raise RuntimeError("Unexpected host engine handshake")
        self._data.call("initialize", spec, reply_timeout=_STARTUP_TIMEOUT)
        self._control_ready.set()
        self._agent.data_logger.record_event(
            "host_engine_started", {"request_id": spec["request"], "pid": self._child.pid}
        )

    def _close(self):
        with self._redirect_condition:
            self._closing.set()
            if self._execution_result_received:
                self._redirect_condition.wait_for(
                    lambda: self._redirects_in_flight == 0, timeout=_CONTROL_TIMEOUT
                )
        self._daemon = None
        if self._control is not None:
            self._control.close()
        if self._data is not None:
            self._data.close()
        if self._child is not None:
            try:
                self._child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._child.kill()
                try:
                    self._child.wait(timeout=_SHUTDOWN_TIMEOUT)
                except subprocess.TimeoutExpired:
                    self._sandbox._execution_cleanup_error = (
                        "host engine did not exit after termination"
                    )
        for channel in (self._control, self._data):
            if channel is not None:
                channel.join_reader(_SHUTDOWN_TIMEOUT)
                if not channel.drain_operations(_SHUTDOWN_TIMEOUT):
                    self._sandbox._execution_cleanup_error = (
                        "a parent callback did not stop after engine exit"
                    )
        if getattr(self._sandbox, "_execution_cleanup_error", None):
            self._defer_discard()
        if self._telemetry_error:
            try:
                self._agent.data_logger.record_event(
                    "engine_telemetry_error", {"error": self._telemetry_error}
                )
            except Exception as error:
                print(f"[engine] WARNING: could not record telemetry failure: {error}")
        if self._child is not None and self._child.returncode not in (None, 0):
            try:
                self._agent.data_logger.record_event(
                    "host_engine_exited",
                    {"pid": self._child.pid, "exit_status": self._child.returncode},
                )
            except Exception as error:
                print(f"[engine] WARNING: could not record host engine exit: {error}")

    def _defer_discard(self):
        sandbox = self._sandbox
        sandbox._execution_drained.clear()

        def discard_when_idle():
            if self._child is not None and self._child.returncode is None:
                self._child.wait()
            for channel in (self._control, self._data):
                if channel is not None:
                    channel.drain_operations(None)
            with sandbox._execution_lock:
                sandbox._execution_drained.set()
                if getattr(sandbox, "_destroyed", False):
                    return
                try:
                    self._discard()
                except Exception as error:
                    sandbox._execution_cleanup_error = str(error)
                else:
                    sandbox._execution_cleanup_error = None

        threading.Thread(
            target=discard_when_idle, name="engine-deferred-cleanup", daemon=True
        ).start()

    def _apply_proposal(self, context, proposal):
        changes = proposal["context_changes"]
        store = context.message_store
        with store:
            store.message_block_lookup.update(changes["message_block_lookup"])
            store.message_structure_lookup.update(changes["message_structure_lookup"])
            store.message_patch_lookup = changes["message_patch_lookup"]
            store.message_patch_origin = changes["message_patch_origin"]
            for sequence, update in self._history_updates:
                if sequence > proposal["history_sequence"]:
                    apply_history_update(context, update)
        if proposal["message_hashes"] is not None:
            context.message_hash_list = proposal["message_hashes"]
        if proposal["session_update"] is not None:
            harness, session, blob, sequence = proposal["session_update"]
            context.harness_sessions[harness] = {"session_id": session, "blob_b64": blob}
            if sequence is not None:
                context.advance_retained_cursor(harness, sequence)

    def execute(
        self,
        context,
        skill,
        skill_input,
        resource_pool,
        sandbox,
        max_turns=None,
        is_cancelled=lambda: False,
        request_id=None,
        claim_completion=lambda: True,
        parent_operation_context=nullcontext,
    ):
        self._sandbox, self._skill, self._pool = sandbox, skill, resource_pool
        self._host_callbacks = {}
        self._request_cancelled = is_cancelled
        self._parent_operation_context = parent_operation_context
        self._parent_span = agprof.current_span_context()
        self._profile_session = agprof.session_identity()
        self._attribution = {
            **agprof.current_execution_attributes(),
            "agency.run_id": request_id,
            "agency.agent_id": str(self._agent.agname),
            "agency.sandbox_id": agprof.sandbox_identity(sandbox),
            "agency.execution_side": "host",
        }
        try:
            with getattr(sandbox, "_execution_lock", None) or nullcontext():
                if self._is_cancelled():
                    return agcanceled()
                if getattr(sandbox, "_execution_cleanup_error", None):
                    return agerror(f"Sandbox cannot be reused: {sandbox._execution_cleanup_error}")
                return self._execute_reserved(
                    context, skill_input, request_id, max_turns, claim_completion
                )
        finally:
            self._closing.set()
            self._finished.set()
            if not getattr(sandbox, "_execution_cleanup_error", None):
                self._config_callbacks.clear()
                self._persistent.clear()
                self._request_cancelled = self._cancelled.is_set
                self._parent_operation_context = nullcontext

    def _execute_reserved(self, context, skill_input, request_id, max_turns, claim_completion):
        sandbox = self._sandbox
        committed = False
        try:
            proposal = self._run_worker(context, skill_input, request_id, max_turns)
            if getattr(sandbox, "_execution_cleanup_error", None):
                raise RuntimeError(sandbox._execution_cleanup_error)
            if self._paths:
                sandbox.remove_files(sorted(self._paths))
                self._paths.clear()
            if proposal is None or self._cancelled.is_set() or self._request_cancelled():
                return agcanceled()
            if not proposal["success"]:
                return agerror(proposal["output"]["error"])
            with self._state_lock, sandbox._lock:
                prepared = context.copy()
                self._apply_proposal(prepared, proposal)
                result = agdata(**proposal["output"])
                prepared.get_resolved_transcript()
                if not claim_completion():
                    return agcanceled()
                with agprof.span("teardown:commit"):
                    if sandbox.commit() is False:
                        raise RuntimeError("Sandbox checkpoint was not created")
                    context.message_store = prepared.message_store
                    context.message_hash_list = prepared.message_hash_list
                    context.harness_sessions = prepared.harness_sessions
                    context.harness_message_cursors = prepared.harness_message_cursors
                    committed = True
                    self._hibernate(request_id)
            return result
        except Exception as error:
            if isinstance(error, EngineDisconnected):
                status = self._child.returncode if self._child is not None else None
                message = f"Host engine process disconnected (exit status {status}): {error}"
            else:
                message = format_exception(error)
            return agerror(message)
        finally:
            if not committed and not getattr(sandbox, "_execution_cleanup_error", None):
                try:
                    self._discard()
                except Exception as error:
                    sandbox._execution_cleanup_error = str(error)
                    raise

    def _run_worker(self, context, skill_input, request_id, max_turns):
        try:
            configuration = self._configuration
            if self._skill.input_schema is not None and not configuration.agent.cli_mode:
                paths, _ = self._skill.input_schema.prepare_inputs_in_sandbox(
                    skill_input,
                    self._sandbox,
                    self._skill.name,
                    context_limit=configuration.llm.context_limit,
                    agconfig=configuration,
                )
                self._paths.update(paths)
            with self._state_lock:
                if not self._is_cancelled():
                    self._start(
                        self._describe(context, skill_input, request_id, max_turns, configuration)
                    )
            proposal = None if self._is_cancelled() else self._data.call("execute")
            self._execution_result_received = proposal is not None
            if proposal is not None and proposal["telemetry_error"]:
                self._telemetry_error = proposal["telemetry_error"]
            return proposal
        finally:
            self._close()

    def _discard(self):
        try:
            if self._paths:
                self._sandbox.remove_files(sorted(self._paths))
                self._paths.clear()
        finally:
            self._sandbox.rm_container()
            if (
                self._sandbox._virtual_gpu_count_requested
                or self._sandbox._real_gpu_ids
                or self._sandbox._cpu_acquired
                or self._sandbox._memory_acquired_mb
            ):
                self._sandbox.release_virtual_and_real_resources(self._pool)

    def _hibernate(self, request_id):
        sandbox = self._sandbox
        diagnostic = None
        try:
            pending = sandbox._has_pending_background_work()
            if self._configuration.sandbox.hibernation_diagnostics:
                diagnostic = {
                    **decision_snapshot(sandbox._backend, pending),
                    "request_id": request_id,
                }
                self._agent.data_logger.record_event("hibernation_decision", diagnostic, flush=True)
            if not pending:
                sandbox.stop()
            outcome = "skipped_pending_work" if pending else "performed"
        except Exception as error:
            outcome = "failed"
            print(
                f"[engine] WARNING: post-commit hibernate failed for {self._agent.agname}: {error}"
            )
        if diagnostic is not None:
            try:
                self._agent.data_logger.record_event(
                    "hibernation_outcome",
                    {"request_id": request_id, "outcome": outcome},
                    flush=True,
                )
            except Exception as error:
                print(f"[engine] WARNING: could not record post-commit hibernation: {error}")

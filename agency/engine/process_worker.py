"""Worker entry point for one admitted skill execution."""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

from ..agcontext import agcontext
from ..agdata import agdata, agerror
from ..agpolicy import agpolicy
from ..agtool import agtool
from ..agskill import _DEFAULT_HOST_MCP_TOOLS
from ..configs.agconfig import agconfig
from ..observability.profiler import agprof
from ..orchestrator.agresources import GpuWaitCancelled
from ..tools.context_tools import context_tools
from .engine import AgentEngine
from .harness_daemon_launcher import DaemonHandle
from .process_protocol import (
    MAX_CONTROL_BYTES,
    MAX_DATA_BYTES,
    PROTOCOL_VERSION,
    EngineChannel,
    EngineOperationError,
    apply_history_update,
)


class EngineLogRelay:
    def __init__(self, channel, *, profile=False):
        self._channel = channel
        self._profile = profile
        self._lock = threading.Lock()
        self._pending = []
        self._timer = None
        self._last_error = None

    def _flush_locked(self):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._pending:
            pending, self._pending = self._pending, []
            try:
                self._channel.notify("log_batch", [self._profile, pending])
            except (TypeError, ValueError, EngineOperationError) as error:
                self._last_error = str(error)

    def flush(self):
        with self._lock:
            self._flush_locked()

    def _record(self, operation, args, kwargs, *, immediate=False):
        with self._lock:
            self._pending.append([operation, args, kwargs])
            if immediate or len(self._pending) >= 16:
                self._flush_locked()
            elif self._timer is None:
                self._timer = threading.Timer(0.1, self._flush_timer)
                self._timer.daemon = True
                self._timer.start()

    def _flush_timer(self):
        try:
            self.flush()
        except OSError as error:
            print(f"[engine] WARNING: telemetry relay failed: {error}", file=sys.stderr)
            self._channel.close()

    def record_event(self, *args, **kwargs):
        kwargs.setdefault("timestamp", time.time())
        self._record("record_event", args, kwargs, immediate=kwargs.get("flush", False))

    def record_span(self, *args, **kwargs):
        self._record("record_span", args, kwargs)

    def record_stream_delta(self, *args, **kwargs):
        kwargs.setdefault("timestamp", time.time())
        self._record("record_stream_delta", args, kwargs, immediate=kwargs.get("flush", False))

    def record_llm_exchange(self, call_label, *, message_store, **kwargs):
        kwargs.setdefault("timestamp", time.time())
        with message_store:
            hashes = set().union(
                *(
                    kwargs[key]
                    for key in (
                        "harness_message_hashes",
                        "patched_message_hashes",
                        "response_message_hashes",
                    )
                )
            )
            structures = {
                digest: message_store.message_structure_lookup[digest] for digest in hashes
            }
            blocks = {block for record in structures.values() for block in record.get("blocks", ())}
            keys = set(message_store.patch_keys_for(blocks).values())
            patches = {key: message_store.message_patch_lookup[key] for key in keys}
            blocks.update(block for replacements in patches.values() for block in replacements)
            blocks.update(key for key in keys if key in message_store.message_block_lookup)
            kwargs["message_store"] = [
                {key: message_store.message_block_lookup[key] for key in blocks},
                structures,
                patches,
                {key: message_store.patch_origin(key) for key in keys},
            ]
        self._record("record_llm_exchange", (call_label,), kwargs, immediate=True)


class WorkerSandbox:
    def __init__(self, control, spec, configuration):
        self._control = control
        self._agname = spec["id"]
        self._gateway_directory = Path(spec["gateway"]) if spec["gateway"] else None
        self.agconfig = configuration.clone()
        self.agconfig.data_logger.db_path = spec["db_path"]
        self._backend = type(
            "SandboxRuntime",
            (),
            {
                "IMAGE_KIND": spec["kind"],
                "HOST_PATHS_ARE_SANDBOX_PATHS": spec["on_host"],
            },
        )()
        self._backend.cpu_pinning_is_fallback = lambda: spec["pins_cpus"]
        self._backend.detached_exit_code = lambda: control.call("sandbox", "detached_exit_code")
        self._agency_harness_daemon_handles = {}
        if spec["daemon_handle"] is not None:
            handle = DaemonHandle(**spec["daemon_handle"])
            self._agency_harness_daemon_handles[handle.engine_name] = handle

    @property
    def _virtual_gpu_count_requested(self):
        return self._control.call("sandbox", "gpu_reservation")

    def current_real_gpu_ids(self):
        return self._control.call("sandbox", "current_gpus")

    def acquire_real_gpus_for(self, holder, *, block, is_cancelled=None):
        cancelled, devices = self._control.call("sandbox", "acquire_gpus", holder, block)
        if cancelled:
            raise GpuWaitCancelled("Host engine invocation stopped while waiting for GPUs")
        return devices

    def release_real_gpu_holder(self, holder):
        self._control.call("sandbox", "release_gpu_holder", holder)

    def exec_detached(self, command, *, workdir):
        self._control.call("sandbox", "launch_daemon", command, workdir)

    def exec(self, command, *, timeout):
        return self._control.call("sandbox", "daemon_log", command, timeout)

    def remove_files(self, paths):
        self._control.call("sandbox", "remove_files", paths)


class WorkerOutputSchema:
    def __init__(self, data, spec):
        self._channel = data
        primitive = {"bool": bool, "int": int, "float": float}
        self._data = {name: primitive.get(kind) for name, kind in spec["fields"].items()}
        self._raw_key = spec["raw_key"]

    def raw_key(self):
        return self._raw_key

    def check_field(self, field, value):
        return self._channel.call("schema", "check_field", field, value)

    def validate_and_recover(self, text, sandbox, exec_timeout):
        succeeded, fields, paths = self._channel.call("schema", "recover_text", text, exec_timeout)
        return (agdata(**fields) if succeeded else agerror(fields["error"])), paths

    def validate_outputs(self, output, sandbox, exec_timeout):
        return self._channel.call("schema", "validate", output._data, exec_timeout)

    def recover_outputs(self, output, sandbox):
        fields, paths = self._channel.call("schema", "recover", output._data)
        output._data = fields
        return paths


class WorkerEngine(AgentEngine):
    def __init__(self, agent, control, cancelled):
        super().__init__(agent)
        self._control = control
        self._cancelled = cancelled
        self.cancel_force = False

    def _on_daemon_ready(self, handle):
        self._control.call("daemon_ready", asdict(handle))

        def cancel_if_requested(request_id):
            if request_id == self._request_id and self._cancelled.is_set():
                try:
                    with handle.client(timeout_s=2) as client:
                        client.cancel_harness(request_id, force=self.cancel_force)
                except Exception as error:
                    print(f"[engine] WARNING: could not cancel at daemon dispatch: {error}")

        self.host_server_manager.interaction_server.on_attempt_dispatch = cancel_if_requested


class EngineWorker:
    def __init__(self, control_socket, data_socket):
        self._history_lock = threading.Lock()
        self._history_sequence = 0
        self._running = False
        self._compatible = False
        self._cancelled = threading.Event()
        self._engine = None
        self._context = None
        self._profile = None
        self.control = EngineChannel(
            control_socket,
            max_bytes=MAX_CONTROL_BYTES,
            operations={
                "hello": self.hello,
                "change_config": self.change_config,
                "history_update": self.history_update,
                "cancel": self.cancel,
                "redirect": self.redirect,
            },
        )
        self.data = EngineChannel(
            data_socket,
            max_bytes=MAX_DATA_BYTES,
            operations={
                "initialize": self.initialize,
                "execute": self.execute,
                "context_view": self.context_view,
            },
        )
        self.control.on_close = self.data.close
        self.data.on_close = self.control.close

    def hello(self, version):
        if version != PROTOCOL_VERSION:
            raise ValueError("Incompatible host engine protocol")
        self._compatible = True
        return {"version": PROTOCOL_VERSION, "pid": os.getpid()}

    def _configuration(self, values, callbacks):
        config = agconfig(
            *(
                namespace(**values[name])
                for namespace, name in agconfig._FIELD_BY_NAMESPACE_TYPE.items()
                if name in values
            )
        )
        if callbacks.get("replay_dispatch_hook"):
            config.llm.replay_dispatch_hook = lambda request: self.data.call(
                "config_callback", "replay_dispatch_hook", callbacks["generation"], request
            )
        if callbacks.get("timing_fn"):
            config.llm.timing_fn = lambda exchange, counts: iter(
                self.data.call(
                    "config_callback", "timing_fn", callbacks["generation"], exchange, counts
                )
            )
        return config

    def change_config(self, configuration, callbacks):
        config = self._configuration(configuration, callbacks)
        with self._engine._services_lock:
            self._engine._agent.agconfig = config
            self._engine.change_config(config)

    def initialize(self, specification):
        if not self._compatible or self._engine is not None:
            raise RuntimeError(
                "Host engine requires one compatible handshake before initialization"
            )
        self._specification = specification
        self._profile = specification["profile"]
        self._history_sequence = specification["history_sequence"]
        configuration = self._configuration(
            specification["configuration"], specification["config_callbacks"]
        )
        blob = specification["context"]
        self._context = agcontext(
            **agcontext.message_state_fields(blob),
            harness_sessions=blob["harness_sessions"],
            retained_messages=blob["retained_messages"],
            harness_message_cursors=blob["harness_message_cursors"],
            session_affinity_key=blob["session_affinity_key"],
        )
        self._logger = EngineLogRelay(self.data)
        self._sandbox = WorkerSandbox(self.control, specification["sandbox"], configuration)
        owner = SimpleNamespace(
            agconfig=configuration,
            agname=specification["agent"],
            harness=specification["harness"],
            data_logger=self._logger,
            llm_usage_tracker=SimpleNamespace(
                resolve_new_prompt_tokens=lambda *args: self.data.call("usage", *args)
            ),
        )
        self._engine = WorkerEngine(owner, self.control, self._cancelled)
        self._initial_message_blocks = set(blob["message_block_lookup"])
        self._initial_message_structures = set(blob["message_structure_lookup"])

    def history_update(self, sequence, patch):
        with self._history_lock:
            if sequence != self._history_sequence + 1:
                raise ValueError("Out-of-order engine history update")
            apply_history_update(self._context, patch)
            self._history_sequence = sequence

    def cancel(self, force):
        self._engine.cancel_force |= force
        self._cancelled.set()
        self._engine.cancel(force=self._engine.cancel_force)
        return self._engine._last_control_receipt

    def redirect(self, message):
        return not self._cancelled.is_set() and self._engine.redirect(message)

    def context_view(self, operation, args, kwargs):
        view = self._engine.host_server_manager._context_view
        method = {
            name: getattr(view, name)
            for name in ("entries", "find", "stale_edits", "edit", "revert")
        }
        if operation not in method:
            raise ValueError("Unrecognized engine context operation")
        result = method[operation](*args, **kwargs)
        if operation == "stale_edits":
            return result
        return (
            [self._context_entry(item) for item in result]
            if operation == "entries"
            else self._context_entry(result)
        )

    @staticmethod
    def _context_entry(item):
        return {field: getattr(item, field) for field in item.__slots__}

    def _tools(self, descriptions):
        default = {tool.name: tool for tool in _DEFAULT_HOST_MCP_TOOLS}
        tools = []
        for spec in descriptions:
            kind = spec["kind"]
            if kind == "output":
                tool = default[spec["name"]]
            elif kind == "context":
                tool = next(
                    tool for tool in context_tools(**spec["settings"]) if tool.name == spec["name"]
                )
            else:

                def callback(args, identifier=spec["id"]):
                    return agdata(**self.data.call("host_tool", identifier, args.to_dict()))

                tool = agtool(spec["name"], spec["description"], callback, params=spec["params"])
            tools.append(tool)
        return tools

    def _skill(self, spec):
        output_schema = (
            WorkerOutputSchema(self.data, spec["output_schema"])
            if spec["output_schema"] is not None
            else None
        )
        return SimpleNamespace(
            name=spec["name"],
            output_schema=output_schema,
            max_output_schema_retries=spec["retries"],
            sandbox_mcp_tools=spec["sandbox_tools"],
            host_mcp_tools=self._tools(spec["host_tools"]),
            _build_prompt=lambda: spec["system_prompt"],
            build_user_content=lambda _data: spec["user_content"],
            policy=agpolicy(
                default_to_deny=spec["default_to_deny"],
                tool_hooks={
                    name: lambda args, name=name: self.control.call("tool_policy", name, args)
                    for name in spec["tool_hooks"]
                },
                syscall_hooks={
                    name: lambda event, name=name: self.control.call(
                        "syscall_policy", name, asdict(event)
                    )
                    for name in spec["syscall_hooks"]
                },
            ),
        )

    def execute(self):
        if self._running or self._engine is None:
            raise RuntimeError("Host engine has no fresh request")
        self._running = True
        spec = self._specification
        try:
            with agprof.relay_session(
                self._profile,
                EngineLogRelay(self.data, profile=True),
                self._profile_samples,
                lambda health: self.data.notify("profile_health", health),
            ) as parent_context:
                with agprof.execution_context(spec["attribution"], parent_context=parent_context):
                    with agprof.span("engine:worker_execute"):
                        result = self._engine._execute_harness(
                            self._context,
                            self._skill(spec["skill"]),
                            agdata(),
                            None,
                            self._sandbox,
                            max_turns=spec["max_turns"],
                            request_id=spec["request"],
                            is_cancelled=self._cancelled.is_set,
                        )
        finally:
            self._logger.flush()
        with self._history_lock:
            store = self._context.message_store
            with store:
                context_changes = {
                    "message_block_lookup": {
                        key: value
                        for key, value in store.message_block_lookup.items()
                        if key not in self._initial_message_blocks
                    },
                    "message_structure_lookup": {
                        key: value
                        for key, value in store.message_structure_lookup.items()
                        if key not in self._initial_message_structures
                    },
                    "message_patch_lookup": dict(store.message_patch_lookup),
                    "message_patch_origin": dict(store.message_patch_origin),
                }
            return {
                "success": not isinstance(result, agerror),
                "output": result._data,
                "context_changes": context_changes,
                "message_hashes": self._engine._pending_message_hash_list,
                "session_update": (
                    self._engine._pending_session_update[1:]
                    if self._engine._pending_session_update is not None
                    else None
                ),
                "history_sequence": self._history_sequence,
                "telemetry_error": self._logger._last_error,
            }

    def _profile_samples(self, records):
        self.data.notify("profile_samples", records)


def main():
    worker = EngineWorker(
        socket.socket(fileno=int(sys.argv[1])), socket.socket(fileno=int(sys.argv[2]))
    )
    worker.data.start()
    worker.control.start()
    worker.control.closed.wait()
    worker.data.close()


if __name__ == "__main__":
    main()

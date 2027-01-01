"""The runtime of one skill run: it owns the run's plugins, orders and gates their hooks,
publishes events and calls handlers.

The host code calls the ``apply_*``, ``begin_turn`` / ``end_turn``, ``step_*`` and
``agent_*`` methods at the matching places of the run. With no plugins attached every one of
them returns at once, so a run without plugins pays one list lookup per call.
"""

from __future__ import annotations

import copy
import json
import threading
import time
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Any, Sequence

from ..harness.supervision import UnsupportedFeatureError, require_syscall_policy
from ..native_harness.usage import prompt_tokens
from .contexts import (
    EventObserverContext,
    LlmEgressContext,
    LlmIngressContext,
    LlmRequestView,
    RunHandle,
    SandboxEngineStartContext,
    SandboxExecContext,
    SyscallAdmissionContext,
    ToolInputAdmissionContext,
    ToolInputRewriteContext,
    ToolOutputContext,
)
from .errors import (
    PluginHostToolsLockedError,
    PluginNameConflictError,
    PluginReferenceError,
    UnknownPluginError,
)
from .events import (
    AGENT_END,
    AGENT_START,
    METRICS_SAMPLE,
    PLUGIN_ADDED,
    PLUGIN_APPLIED,
    PLUGIN_ERROR,
    PLUGIN_REMOVED,
    PLUGIN_REPLACED,
    STEP_END,
    STEP_START,
    SYSCALL_CALL_ADMITTED,
    SYSCALL_CALL_COMPLETED,
    TOOL_CALL_ADMITTED,
    TOOL_CALL_COMPLETED,
    TURN_END,
    TURN_START,
    RunEvent,
)
from .plugin import ErrorPolicy, Hook, Plugin, PluginSpec
from .points import HookPoint
from .references import normalize_reference, with_instance_name
from .registry import PluginRegistry, default_registry
from .state import AgentLifetimeState, RunState
from .tools import tool_as_agtool

if TYPE_CHECKING:
    from ..agtool import agtool
    from ..llm.message_store import MessageStore

_MAX_OBSERVER_DEPTH = 8
_MAX_PATCHES_PER_EVENT = 50
_EXEC_SYSCALLS = frozenset({"execve", "execveat"})


class PluginRuntime:
    def __init__(
        self,
        plugins: "Sequence[Plugin | PluginSpec | dict]" = (),
        *,
        registry: "PluginRegistry | None" = None,
        agent_name: str = "",
        request_id: "str | None" = None,
        harness: str = "",
        model: str = "",
        skill_name: str = "",
        agent_state: "AgentLifetimeState | None" = None,
        agent: Any = None,
        engine: Any = None,
        sandbox: Any = None,
        skill: Any = None,
        agconfig: Any = None,
        llm_handler_server: Any = None,
        interaction_server: Any = None,
        data_logger: Any = None,
    ) -> None:
        self.registry = registry if registry is not None else default_registry()
        self.plugins: "list[Plugin]" = [self.registry.create(spec) for spec in plugins]
        names = [plugin.instance_name for plugin in self.plugins]
        if len(set(names)) != len(names):
            raise ValueError(f"plugin instance names must be unique, got {names}")
        self.state = RunState(
            self.registry,
            agent_name=agent_name,
            request_id=request_id,
            harness=harness,
            model=model,
            skill_name=skill_name,
            agent_state=agent_state,
        )
        self.handle = RunHandle(
            runtime=self,
            state=self.state,
            agent=agent,
            engine=engine,
            sandbox=sandbox,
            skill=skill,
            agconfig=agconfig,
            llm_handler_server=llm_handler_server,
            interaction_server=interaction_server,
            data_logger=data_logger,
        )
        self._sequence = 0
        self._sequence_lock = threading.Lock()
        self._observer_depth = threading.local()
        self._egress_lock = threading.RLock()
        self._dispatch_lock = threading.Lock()
        self._handled_requests: "set[tuple]" = set()
        self._handled_outputs: "set[tuple]" = set()
        self._first_seen_turn: "dict[str, int]" = {}
        self._turns_in_flight: "dict[str, tuple[float, RunEvent]]" = {}
        self._turns_lock = threading.Lock()
        self._attached = False
        self._active_syscall_hooks: tuple[dict, frozenset[str]] | None = None
        # Set once the host MCP server has taken the plugins' host tools: later plugins cannot add any.
        self._host_tools_frozen = False
        # Origins of patches left in the message store by plugins removed during the run.
        self._orphan_origins: "set[str]" = set()
        self._hooks: "dict[HookPoint, list[Hook]]" = {}
        self._collect_hooks()

    # -- hooks ----------------------------------------------------------------------

    def _build_hooks(self, plugins: "list[Plugin]") -> "dict[HookPoint, list[Hook]]":
        """The ordered hooks of *plugins*, checked against the registries. Raises on a hook that
        names an unknown plugin, counter, metric or event, and on a cycle in the ordering."""
        position = {plugin.instance_name: i for i, plugin in enumerate(plugins)}
        every: "list[Hook]" = []
        for plugin in plugins:
            with plugin._working_for(self.handle):
                every += plugin.hooks()
        for hook in every:
            unknown = [name for name in hook.after if name not in position]
            if unknown:
                raise ValueError(f"{hook.label} runs after unknown plugin(s) {unknown}")
            if hook.when is not None:
                self._check_trigger(hook)
            if hook.point is HookPoint.EVENT:
                self.registry.events.get(hook.event_name)
        return {
            point: _ordered([hook for hook in every if hook.point is point], position)
            for point in HookPoint
        }

    def _collect_hooks(self) -> None:
        self._hooks = self._build_hooks(self.plugins)

    def _check_trigger(self, hook: Hook) -> None:
        refs = hook.when.references()
        for name in refs["counters"]:
            self.registry.counters.get(name)
        for name in refs["metrics"]:
            self.registry.metrics.get(name)
        for name in refs["events"]:
            self.registry.events.get(name)

    def hooks_at(self, point: HookPoint) -> "list[Hook]":
        """The hooks at *point*, in the order they run."""
        return list(self._hooks[point])

    def has_hooks(self, point: HookPoint) -> bool:
        return bool(self._hooks[point])

    # -- host tools -----------------------------------------------------------------

    def collect_host_tools(self) -> "list[agtool]":
        """The host tools of the attached plugins, as the ``agtool`` list the host MCP server
        registers. Called when that server is built; from then on a plugin that would add a
        tool cannot join the run. Two tools of one name are an error."""
        tools: "list[agtool]" = []
        owners: "dict[str, str]" = {}
        for plugin in self.plugins:
            for tool in plugin.host_tools():
                if tool.name in owners:
                    raise PluginNameConflictError(
                        f"the plugins {owners[tool.name]!r} and {plugin.instance_name!r} both "
                        f"provide a host tool named {tool.name!r}"
                    )
                owners[tool.name] = plugin.instance_name
                tools.append(tool_as_agtool(self, tool))
        self._host_tools_frozen = True
        return tools

    def _check_host_tools_allowed(self, plugin: Plugin, replacing: "Plugin | None" = None) -> None:
        """Refuse a plugin joining a run whose harness has launched when it brings a host tool
        the harness was not told of. A replacement may bring the tools of the plugin it replaces."""
        if not self._host_tools_frozen:
            return
        known = {tool.name for tool in replacing.host_tools()} if replacing is not None else set()
        new = sorted({tool.name for tool in plugin.host_tools()} - known)
        if new:
            raise PluginHostToolsLockedError(
                f"the plugin {plugin.instance_name!r} provides the host tool(s) {new}, which can "
                "only be added when a run starts: the harness has already launched"
            )

    # -- lifecycle ------------------------------------------------------------------

    def attach(self) -> None:
        """Call every plugin's ``attach`` once, in plugin order. A plugin that raises aborts
        the run's start."""
        if self._attached:
            return
        self._attached = True
        for plugin in self.plugins:
            plugin._join_run(self.handle)
        for plugin in self.plugins:
            with plugin._working_for(self.handle):
                plugin.attach(self.handle)
        # Hooks a plugin bound from attach() join the ordering now.
        self._collect_hooks()

    def detach(self) -> None:
        """Call every plugin's ``detach`` in reverse order and withdraw the message patches
        the plugins made. Errors are recorded and do not stop the others."""
        if not self._attached:
            return
        self._attached = False
        for plugin in reversed(self.plugins):
            self._detach_one(plugin)
        self.withdraw_patches()

    def _detach_one(self, plugin: Plugin) -> None:
        try:
            with plugin._working_for(self.handle):
                plugin.detach(self.handle)
        except Exception as exc:  # noqa: BLE001 - one plugin must not keep the rest attached
            self._record_error(plugin.instance_name, "detach", exc)
        # The hooks it bound for this run go with it, so a later run does not bind them twice.
        plugin._leave_run(self.handle)

    def withdraw_patches(self, origins: "set[str] | None" = None) -> int:
        """Remove the patches in the message store tagged with *origins*: by default the origins
        of this run's plugins, including plugins removed during the run that left patches."""
        server = self.handle.llm_handler_server
        store = getattr(server, "message_store", None)
        if store is None:
            return 0
        if origins is None:
            origins = {plugin.origin for plugin in self.plugins} | self._orphan_origins
            self._orphan_origins = set()
        else:
            self._orphan_origins -= origins
        removed = 0
        with store:
            for key in list(store.message_patch_lookup):
                if store.patch_origin(key) in origins:
                    store.remove_patch(key)
                    removed += 1
        return removed

    # -- changing the plugins of a run in progress ----------------------------------

    def plugin_names(self) -> "list[str]":
        """The instance names of the attached plugins, in plugin order."""
        return [plugin.instance_name for plugin in self.plugins]

    def get_plugin(self, instance_name: str) -> Plugin:
        for plugin in self.plugins:
            if plugin.instance_name == instance_name:
                return plugin
        raise UnknownPluginError(
            f"no plugin {instance_name!r} is attached; attached: {self.plugin_names()}"
        )

    def _position_for(self, after: "str | None", position: "int | None") -> int:
        if after is not None and position is not None:
            raise ValueError("give either `after` or `position`, not both")
        if after is not None:
            return self.plugins.index(self.get_plugin(after)) + 1
        if position is None:
            return len(self.plugins)
        if not 0 <= position <= len(self.plugins):
            raise ValueError(f"position {position} is outside 0..{len(self.plugins)}")
        return position

    def _change_plugins(
        self,
        candidate: list[Plugin],
        instance_name: str,
        *,
        old: Plugin | None = None,
        new: Plugin | None = None,
    ) -> None:
        """Validate the change before making it visible. Caller holds the egress lock."""
        retiring = old._attachment_to(self.handle) if old is not None else None
        run_state = {}
        if retiring is not None and new is not None:
            # Copy from the current attachment. The caller may itself be an
            # older handler working with a different dictionary under this name.
            try:
                run_state = copy.deepcopy(retiring.run_state)
            except Exception as exc:
                raise PluginReferenceError(
                    f"cannot copy the run state of {instance_name!r} for replacement"
                ) from exc

        attaching = new is not None and self._attached
        if attaching:
            new._join_run(self.handle, run_state)
        try:
            if attaching:
                with new._working_for(self.handle):
                    new.attach(self.handle)
            hooks = self._build_hooks(candidate)
            self._check_live_syscall_hooks(hooks)
        except BaseException:
            if attaching:
                self._detach_one(new)
            raise

        with self._dispatch_lock:
            self.plugins, self._hooks = candidate, hooks
            if new is None:
                self.state.drop_plugin_run_state(instance_name)
            elif attaching or old is None:
                self.state._set_plugin_run_state(instance_name, run_state)
            detach_now = retiring is not None and not retiring.active
            if retiring is not None:
                retiring.retired = True

        self._handled_requests = {m for m in self._handled_requests if m[0] != instance_name}
        self._handled_outputs = {m for m in self._handled_outputs if m[0] != instance_name}
        if detach_now:
            self._detach_one(old)

    def add_plugin(
        self,
        reference: Any,
        *,
        instance_name: "str | None" = None,
        after: "str | None" = None,
        position: "int | None" = None,
    ) -> Plugin:
        """Add a plugin (a reference, see references.py) to the run, last in plugin order unless
        *after* names a plugin it goes behind or *position* is its index. It is attached at
        once when the run is attached, and its hooks apply from the next time each point runs.
        Nothing changes if the plugin cannot be added."""
        entry = with_instance_name(normalize_reference(reference), instance_name)
        with self._egress_lock:
            plugin = self.registry.create(entry)
            if plugin.instance_name in self.plugin_names():
                raise PluginNameConflictError(
                    f"a plugin named {plugin.instance_name!r} is already attached"
                )
            self._check_host_tools_allowed(plugin)
            index = self._position_for(after, position)
            candidate = [*self.plugins[:index], plugin, *self.plugins[index:]]
            self._change_plugins(candidate, plugin.instance_name, new=plugin)
        self.publish(
            PLUGIN_ADDED.name,
            {
                "plugin": plugin.instance_name,
                "plugin_type": type(plugin).__name__,
                "position": index,
            },
        )
        return plugin

    def remove_plugin(self, instance_name: str, *, withdraw_patches: bool = False) -> int:
        """Remove a plugin from the run: detach it and drop its hooks. Its message patches stay
        for the rest of the run, and are withdrawn when the run detaches, unless
        *withdraw_patches* removes them now. Returns the number of patches withdrawn now."""
        with self._egress_lock:
            plugin = self.get_plugin(instance_name)
            candidate = [other for other in self.plugins if other is not plugin]
            self._change_plugins(candidate, instance_name, old=plugin)
            self._orphan_origins.add(plugin.origin)
            withdrawn = self.withdraw_patches({plugin.origin}) if withdraw_patches else 0
        self.publish(PLUGIN_REMOVED.name, {"plugin": instance_name, "withdrawn_patches": withdrawn})
        return withdrawn

    def replace_plugin(
        self, instance_name: str, reference: Any, *, withdraw_patches: bool = False
    ) -> Plugin:
        """Replace a plugin by another that takes its instance name and its place in plugin
        order. The new plugin starts with the previous run state. The old plugin's message patches
        stay unless *withdraw_patches* removes them. Nothing changes if the new plugin cannot be
        attached or its hooks are rejected."""
        with self._egress_lock:
            old = self.get_plugin(instance_name)
            entry = with_instance_name(normalize_reference(reference), instance_name)
            new = self.registry.create(entry)
            if new.instance_name != instance_name:
                raise PluginReferenceError(
                    f"the replacement is named {new.instance_name!r}, not {instance_name!r}"
                )
            if new is old:
                raise PluginReferenceError("replacement must be a distinct plugin instance")
            self._check_host_tools_allowed(new, replacing=old)
            index = self.plugins.index(old)
            candidate = [*self.plugins[:index], new, *self.plugins[index + 1 :]]
            self._change_plugins(candidate, instance_name, old=old, new=new)
            self._orphan_origins.add(old.origin)
            withdrawn = self.withdraw_patches({old.origin}) if withdraw_patches else 0
        self.publish(
            PLUGIN_REPLACED.name,
            {
                "plugin": instance_name,
                "plugin_type": type(new).__name__,
                "withdrawn_patches": withdrawn,
            },
        )
        return new

    # -- events ---------------------------------------------------------------------

    def publish(
        self, name: str, payload: "dict | None" = None, *, indexes: "dict[str, str] | None" = None
    ) -> RunEvent:
        """Publish a registered event: move the counters, record it if its kind is recorded,
        and run the observers of that kind. *indexes* puts counter-derived indexes in the
        payload (see ``RunState.apply_event``)."""
        kind = self.registry.events.get(name)
        with self._sequence_lock:
            self._sequence += 1
            event = RunEvent(kind, dict(payload or {}), self._sequence)
            self.state.apply_event(event, indexes)
        if kind.recorded:
            self.handle.record_event(kind.name, event.payload)
        self._observe(event)
        return event

    @contextmanager
    def _dispatch(self, *points: HookPoint, tool_owner: str | None = None):
        """Keep the selected handlers attached, even if one removes itself.
        The lock protects selection and retirement only. Never call a plugin under it.
        """
        hooks = self._hooks
        if tool_owner is None and not any(hooks[point] for point in points):
            yield hooks
            return
        with self._dispatch_lock:
            hooks = self._hooks
            if tool_owner is None:
                owners = (hook.plugin for point in points for hook in hooks[point])
                selected = hooks
            else:
                selected = self.get_plugin(tool_owner)
                owners = (selected,)
            active = {}
            for plugin in owners:
                attachment = plugin._attachment_to(self.handle)
                if attachment is not None:
                    active[attachment] = plugin
            for attachment in active:
                attachment.active += 1
        try:
            yield selected
        finally:
            done = []
            with self._dispatch_lock:
                for attachment, plugin in active.items():
                    attachment.active -= 1
                    if attachment.retired and not attachment.active:
                        done.append(plugin)
            for plugin in done:
                self._detach_one(plugin)

    def _observe(self, event: RunEvent) -> None:
        with self._dispatch(HookPoint.EVENT) as selected:
            hooks = [h for h in selected[HookPoint.EVENT] if h.event_name == event.name]
            if not hooks:
                return
            depth = getattr(self._observer_depth, "value", 0)
            if depth >= _MAX_OBSERVER_DEPTH:
                return
            self._observer_depth.value = depth + 1
            try:
                for hook in hooks:
                    context = EventObserverContext(self.handle, hook.plugin, event)
                    self._invoke(hook, context, event=event)
            finally:
                self._observer_depth.value = depth

    # -- invoking a hook ------------------------------------------------------------

    def _invoke(self, hook: Hook, context, *, event: "RunEvent | None" = None) -> bool:
        """Evaluate the hook's trigger and, if it fires, call the handler. Returns whether the
        handler ran to completion. A handler that raises is recorded; the plugin's error
        policy decides whether the exception goes on."""
        if hook.when is not None:
            try:
                fires = hook.when.evaluate(self.state, event)
            except Exception as exc:  # noqa: BLE001 - a broken trigger must not break the run
                self._record_error(hook.label, hook.point.value, exc)
                return False
            if not fires:
                return False
        try:
            with hook.plugin._working_for(self.handle):
                hook.handler(context)
        except Exception as exc:  # noqa: BLE001 - the plugin's error policy decides
            if isinstance(context, ToolOutputContext):
                context.egress._rollback()
            elif isinstance(context, LlmEgressContext):
                context._rollback()
            self._record_error(hook.label, hook.point.value, exc)
            if hook.plugin.error_policy is ErrorPolicy.RAISE:
                raise
            return False
        return True

    def _record_applied(
        self,
        hook: Hook,
        context,
        started: float,
        patches: "list[tuple[str, tuple[str, ...]]] | None" = None,
        **details: Any,
    ) -> None:
        listed = [
            {"original_block_hash": original, "replacement_block_hashes": list(replacements)}
            for original, replacements in (patches or ())
            if replacements != (original,)
        ][:_MAX_PATCHES_PER_EVENT]
        total = sum(1 for original, replacements in patches or () if replacements != (original,))
        self.publish(
            PLUGIN_APPLIED.name,
            {
                "plugin": hook.plugin.instance_name,
                "handler": hook.label,
                "point": hook.point.value,
                "trigger": hook.when.describe() if hook.when is not None else "always",
                "duration_s": round(time.monotonic() - started, 6),
                "details": {**context.report, **details},
                "patches": listed,
                "patch_count": total,
                "identity_patch_count": len(patches or ()) - total,
            },
        )

    def _patch_snapshot(self, hook: Hook) -> "tuple[MessageStore, dict] | None":
        """The message store and the patches the hook's plugin has in it now, or None when the
        run has no message store."""
        store = getattr(self.handle.llm_handler_server, "message_store", None)
        if store is None:
            return None
        return store, _patches_of(store, hook.plugin.origin)

    @staticmethod
    def _patches_made(snapshot: "tuple[MessageStore, dict] | None", hook: Hook) -> list:
        """The patches of the hook's plugin that are new or different since *snapshot*, as
        ``(original block hash, replacement block hashes)`` pairs."""
        if snapshot is None:
            return []
        store, before = snapshot
        return [
            (key, replacements)
            for key, replacements in _patches_of(store, hook.plugin.origin).items()
            if before.get(key) != replacements
        ]

    def _record_error(self, who: str, point: str, exc: BaseException) -> None:
        text = f"{type(exc).__name__}: {exc}"
        # Reporting an error must never raise another.
        with suppress(Exception):
            self.publish(PLUGIN_ERROR.name, {"plugin": who, "point": point, "error": text})

    def _run(self, hook: Hook, context, *, event: "RunEvent | None" = None, **details) -> bool:
        """``_invoke`` plus the ``plugin_applied`` event when the handler changed something: it
        reported or marked a change, or left a patch in the message store."""
        started = time.monotonic()
        snapshot = self._patch_snapshot(hook)
        ran = self._invoke(hook, context, event=event)
        patches = self._patches_made(snapshot, hook) if ran else []
        if ran and (context.modified or context.report or patches):
            self._record_applied(hook, context, started, patches, **details)
        return ran

    # -- agent and step -------------------------------------------------------------

    def agent_start(self, payload: "dict | None" = None) -> RunEvent:
        return self.publish(
            AGENT_START.name,
            {
                "request_id": self.state.request_id,
                "harness": self.state.harness,
                "model": self.state.model,
                "skill": self.state.skill_name,
                **(payload or {}),
            },
        )

    def agent_end(self, outcome: str, payload: "dict | None" = None) -> RunEvent:
        return self.publish(
            AGENT_END.name,
            {"request_id": self.state.request_id, "outcome": outcome, **(payload or {})},
        )

    def step_start(self, *, max_turns: "int | None" = None, resumed: bool = False) -> int:
        """A harness invocation starts. Returns its index in this run, from 0."""
        event = self.publish(
            STEP_START.name,
            {"max_turns": max_turns, "resumed": resumed},
            indexes={"step_index": "steps"},
        )
        return event.payload["step_index"]

    def step_end(self, step_index: int, ok: bool) -> RunEvent:
        return self.publish(STEP_END.name, {"step_index": step_index, "ok": ok})

    # -- turns ----------------------------------------------------------------------

    def begin_turn(self, call_label: str, internal_kind: "str | None" = None) -> None:
        """A request the harness made arrived. Requests Agency makes itself are not turns."""
        if internal_kind is not None:
            return
        event = self.publish(
            TURN_START.name, {"call_label": call_label}, indexes={"turn_index": "turns"}
        )
        with self._turns_lock:
            self._turns_in_flight[call_label] = (time.monotonic(), event)

    def end_turn(
        self, call_label: str, outcome: str, response_message: "dict | None" = None
    ) -> None:
        """A turn ended. The usage in the response's metadata block moves the run's metrics."""
        with self._turns_lock:
            started = self._turns_in_flight.pop(call_label, None)
        if started is None:
            return
        began, turn_start = started
        index = turn_start.payload["turn_index"]
        if outcome == "ok":
            usage = _usage_of(response_message)
            if usage:
                tokens = prompt_tokens(usage)
                completion = usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0
                self.state.set_metric("context_tokens_estimate", tokens.total)
                self.state.add_to_metric("input_tokens_total", tokens.total)
                self.state.add_to_metric("output_tokens_total", completion)
                self.state.add_to_metric("cache_read_tokens_total", tokens.cache_read)
                self.state.add_to_metric("cache_write_tokens_total", tokens.cache_write)
        self.state.add_to_metric("llm_seconds_total", time.monotonic() - began)
        self.publish(
            TURN_END.name, {"turn_index": index, "call_label": call_label, "outcome": outcome}
        )
        self.publish(METRICS_SAMPLE.name, {"metrics": self.state.metrics_snapshot()})

    # -- LLM egress and tool output -------------------------------------------------

    def apply_llm_egress(
        self,
        store: "MessageStore",
        harness_messages: "list[dict]",
        harness_message_hashes: "Sequence[str]",
        call_label: str,
        internal_kind: "str | None" = None,
    ) -> None:
        """Run the tool output hooks and then the LLM egress hooks on a request, before the
        request is rebuilt through the message store's patches. Hooks of one run are
        serialized: they patch one shared store."""
        internal = internal_kind is not None
        key = tuple(harness_message_hashes)
        request = LlmRequestView(store, harness_messages, key, call_label, internal_kind)
        # Another request may start a turn or publish events while this one waits for its hooks,
        # so what they are told of the turn is this request's own.
        turn_start = self._turn_start_of(call_label)
        turns_now = (
            turn_start.payload["turn_index"] + 1
            if turn_start is not None
            else self.state.counter("turns")
        )
        if not internal:
            # Noted even when no hook wants results yet: a plugin added later must not take
            # the results of earlier turns for ones that just arrived.
            self._note_arrivals(request, turns_now)
        if not self.has_hooks(HookPoint.TOOL_OUTPUT) and not self.has_hooks(HookPoint.LLM_EGRESS):
            return
        with (
            self._egress_lock,
            self._dispatch(HookPoint.TOOL_OUTPUT, HookPoint.LLM_EGRESS) as selected,
        ):
            output_hooks = selected[HookPoint.TOOL_OUTPUT]
            if output_hooks and not internal:
                self._apply_tool_outputs(request, output_hooks, turns_now, turn_start)
            for hook in selected[HookPoint.LLM_EGRESS]:
                if (internal and not hook.include_internal) or not self._is_attached(hook.plugin):
                    continue
                memo = (*hook.key, key)
                if hook.plugin.replay_on_retry and memo in self._handled_requests:
                    continue
                context = LlmEgressContext(self.handle, hook.plugin, request)
                if self._run(hook, context, event=turn_start, call_label=call_label):
                    self._handled_requests.add(memo)

    def _turn_start_of(self, call_label: str) -> "RunEvent | None":
        with self._turns_lock:
            started = self._turns_in_flight.get(call_label)
        return started[1] if started is not None else None

    def _is_attached(self, plugin: Plugin) -> bool:
        """Whether *plugin* is still of the run: a handler may remove another plugin."""
        return any(other is plugin for other in self.plugins)

    def _note_arrivals(self, request: LlmRequestView, turns_now: int) -> None:
        for view in request.blocks():
            block = view.original
            if block.get("type") == "tool_result" and isinstance(block.get("text"), str):
                self._first_seen_turn.setdefault(view.block_hash, turns_now)

    def _apply_tool_outputs(
        self,
        request: LlmRequestView,
        hooks: "list[Hook]",
        turns_now: int,
        turn_start: "RunEvent | None",
    ) -> None:
        views = request.blocks()
        tool_uses: "dict[str, dict]" = {}
        for view in views:
            block = view.original
            if block.get("type") == "tool_use" and block.get("id") is not None:
                tool_uses[str(block["id"])] = block
        for view in views:
            block = view.original
            if block.get("type") != "tool_result" or not isinstance(block.get("text"), str):
                continue
            first = self._first_seen_turn.setdefault(view.block_hash, turns_now)
            # A request that started earlier may come after the one that was first to carry it.
            age = max(0, turns_now - first)
            current = view
            for hook in hooks:
                if not self._is_attached(hook.plugin):
                    continue
                handled = (*hook.key, view.block_hash)
                # An arrival-only hook is offered a result on the first request that carries
                # it, and once: a retry of that request or a later request skips it.
                if hook.arrival_only and (age > 0 or handled in self._handled_outputs):
                    continue
                egress = LlmEgressContext(self.handle, hook.plugin, request)
                context = ToolOutputContext(
                    egress, current, tool_uses.get(str(block.get("tool_call_id"))), age
                )
                ran = self._run(
                    hook,
                    context,
                    event=turn_start,
                    call_label=request.call_label,
                    tool_call_id=context.tool_call_id,
                )
                if ran and hook.arrival_only:
                    self._handled_outputs.add(handled)
                if ran and context.modified:
                    current = next(
                        (v for v in request.blocks() if v.block_hash == view.block_hash), current
                    )

    # -- LLM ingress and tool input rewrite -----------------------------------------

    def apply_llm_ingress(
        self, message: dict, *, call_label: "str | None" = None, internal_kind: "str | None" = None
    ) -> dict:
        """Run the LLM ingress hooks and then the tool input rewrite hooks on a response about
        to go to the harness. Returns *message* itself when nothing changed, otherwise a changed
        copy; the original is never modified."""
        with self._dispatch(HookPoint.LLM_INGRESS, HookPoint.TOOL_INPUT_REWRITE) as selected:
            ingress_hooks = selected[HookPoint.LLM_INGRESS]
            rewrite_hooks = selected[HookPoint.TOOL_INPUT_REWRITE]
            internal = internal_kind is not None
            ingress_hooks = [h for h in ingress_hooks if not internal or h.include_internal]
            if internal:
                rewrite_hooks = []
            if not ingress_hooks and not rewrite_hooks:
                return message
            delivered = copy.deepcopy(message)
            changed = False
            for hook in ingress_hooks:
                context = LlmIngressContext(self.handle, hook.plugin, delivered, call_label)
                before = copy.deepcopy(delivered)
                started = time.monotonic()
                ran = self._invoke(hook, context)
                delivered = context.message
                if not ran:
                    delivered = before
                    continue
                if context.modified or delivered != before:
                    changed = True
                    _renumber(delivered)
                    self._record_applied(hook, context, started, call_label=call_label)
                elif context.report:
                    self._record_applied(hook, context, started, call_label=call_label)
            for block in delivered.get("blocks") or []:
                if block.get("type") != "tool_use":
                    continue
                for hook in rewrite_hooks:
                    changed |= self._rewrite_tool_input(hook, block, call_label)
            return delivered if changed else message

    def _rewrite_tool_input(self, hook: Hook, block: dict, call_label: "str | None") -> bool:
        raw = block.get("arguments")
        try:
            parsed = json.loads(raw) if isinstance(raw, str) and raw else dict(raw or {})
        except (ValueError, TypeError):
            parsed = {}
        if not isinstance(parsed, dict):
            parsed = {}
        before = copy.deepcopy(parsed)
        context = ToolInputRewriteContext(self.handle, hook.plugin, block, parsed)
        started = time.monotonic()
        if not self._invoke(hook, context):
            return False
        if context.arguments == before:
            return False
        was_text = isinstance(raw, str) or raw is None
        block["arguments"] = json.dumps(context.arguments) if was_text else context.arguments
        self._record_applied(
            hook,
            context,
            started,
            call_label=call_label,
            tool_name=context.tool_name,
            tool_call_id=context.tool_call_id,
        )
        return True

    # -- tool admission and tool events ---------------------------------------------

    def check_tool_admission(
        self,
        tool_name: str,
        tool_input: dict,
        annotation: "dict | None" = None,
        model_tool_call_id: "str | None" = None,
    ) -> "tuple[bool, str | None]":
        """Whether the admission hooks let a tool call that the policy allowed run. The first
        denial wins. A hook that raises under ``ErrorPolicy.RAISE`` propagates."""
        with self._dispatch(HookPoint.TOOL_INPUT_ADMISSION) as selected:
            for hook in selected[HookPoint.TOOL_INPUT_ADMISSION]:
                context = ToolInputAdmissionContext(
                    self.handle, hook.plugin, tool_name, tool_input, annotation, model_tool_call_id
                )
                started = time.monotonic()
                if not self._invoke(hook, context):
                    continue
                if context.denied:
                    self._record_applied(
                        hook,
                        context,
                        started,
                        tool_name=tool_name,
                        denied=True,
                        reason=context.reason,
                    )
                    return False, context.reason or f"denied by plugin {hook.plugin.instance_name}"
            return True, None

    def tool_call_admitted(
        self, tool_name: str, call_id: str, model_tool_call_id: "str | None" = None
    ) -> RunEvent:
        return self.publish(
            TOOL_CALL_ADMITTED.name,
            {"tool_name": tool_name, "call_id": call_id, "model_tool_call_id": model_tool_call_id},
        )

    def tool_call_completed(
        self, tool_name: str, call_id: str, outcome: str, duration_s: "float | None" = None
    ) -> RunEvent:
        if duration_s is not None:
            self.state.add_to_metric("tool_seconds_total", duration_s)
        return self.publish(
            TOOL_CALL_COMPLETED.name,
            {"tool_name": tool_name, "call_id": call_id, "outcome": outcome},
        )

    # -- syscall admission and syscall events -----------------------------------------

    def pin_syscall_hooks(
        self, capabilities: dict, policy_names, default_to_deny: bool
    ) -> tuple[list[str], bool]:
        """Freeze the set of held calls for the duration of a launched attempt."""
        with self._egress_lock:
            names = sorted(set(policy_names) | set(self.admission_syscall_names()))
            needs_exec = self.has_hooks(HookPoint.SANDBOX_EXEC)
            require_syscall_policy(
                capabilities,
                names=names,
                default_to_deny=default_to_deny,
                exec_environment=needs_exec,
            )
            held = frozenset(names) | (
                _EXEC_SYSCALLS & set(capabilities.get("traced_syscalls", ()))
            )
            self._active_syscall_hooks = capabilities, held
            return names, needs_exec

    def unpin_syscall_hooks(self) -> None:
        with self._egress_lock:
            self._active_syscall_hooks = None

    def _check_live_syscall_hooks(self, hooks) -> None:
        if self._active_syscall_hooks is None:
            return
        capabilities, held = self._active_syscall_hooks
        names = {name for hook in hooks[HookPoint.SYSCALL_ADMISSION] for name in hook.syscalls}
        try:
            require_syscall_policy(
                capabilities, names=names, exec_environment=bool(hooks[HookPoint.SANDBOX_EXEC])
            )
            if missing := names - held:
                raise UnsupportedFeatureError(
                    f"The active attempt does not hold {', '.join(sorted(missing))}. "
                    "Change these syscall hooks before the next launch."
                )
        except UnsupportedFeatureError as exc:
            raise PluginReferenceError(str(exc)) from exc

    def admission_syscall_names(self) -> "list[str]":
        """The syscalls the syscall admission hooks of the attached plugins name, sorted. The
        engine has the harness daemon hold these syscalls until the host answers."""
        return sorted(
            {name for hook in self._hooks[HookPoint.SYSCALL_ADMISSION] for name in hook.syscalls}
        )

    def check_syscall_admission(self, syscall: Any) -> "tuple[bool, str | None]":
        """Whether the admission hooks that name this syscall let it run after the policy allowed
        it. The first denial wins. A hook that raises under ``ErrorPolicy.RAISE`` propagates."""
        name = getattr(syscall, "syscall", None)
        with self._dispatch(HookPoint.SYSCALL_ADMISSION) as selected:
            for hook in selected[HookPoint.SYSCALL_ADMISSION]:
                if name not in hook.syscalls:
                    continue
                context = SyscallAdmissionContext(self.handle, hook.plugin, syscall)
                started = time.monotonic()
                if not self._invoke(hook, context):
                    continue
                if context.denied:
                    self._record_applied(
                        hook, context, started, syscall=name, denied=True, reason=context.reason
                    )
                    return False, context.reason or f"denied by plugin {hook.plugin.instance_name}"
            return True, None

    def syscall_call_admitted(self, syscall: str, call_id: str, attributes: dict) -> RunEvent:
        return self.publish(
            SYSCALL_CALL_ADMITTED.name,
            {"syscall": syscall, "call_id": call_id, **_syscall_fields(attributes)},
        )

    def syscall_call_completed(
        self,
        syscall: str,
        call_id: str,
        outcome: str,
        attributes: dict,
        return_value: "int | None" = None,
        error: "str | None" = None,
    ) -> RunEvent:
        return self.publish(
            SYSCALL_CALL_COMPLETED.name,
            {
                "syscall": syscall,
                "call_id": call_id,
                "outcome": outcome,
                "return_value": return_value,
                "error": error,
                **_syscall_fields(attributes),
            },
        )

    # -- sandbox environment --------------------------------------------------------

    def apply_sandbox_engine_start(self, sandbox: Any, agconfig: Any, skill: Any) -> None:
        """Run the engine-start hooks, then apply the sandbox-wide variables they asked for."""
        with self._dispatch(HookPoint.SANDBOX_ENGINE_START) as selected:
            hooks = selected[HookPoint.SANDBOX_ENGINE_START]
            self.handle.sandbox = sandbox
            self.handle.agconfig = agconfig
            self.handle.skill = skill
            if not hooks:
                return
            pending: dict = {}
            for hook in hooks:
                context = SandboxEngineStartContext(
                    self.handle, hook.plugin, sandbox, agconfig, skill, pending
                )
                self._run(hook, context)

        if pending and sandbox is not None:
            updated = sandbox.get_config_copy()
            updated.sandbox.env_vars.update(pending)
            sandbox.change_config(updated)

    def apply_sandbox_exec(self, syscall: Any) -> "dict[str, str] | None":
        """The environment variables the exec hooks add to a process about to exec, or None."""
        with self._dispatch(HookPoint.SANDBOX_EXEC) as selected:
            hooks = selected[HookPoint.SANDBOX_EXEC]
            if not hooks or getattr(syscall, "syscall", None) not in _EXEC_SYSCALLS:
                return None
            overrides: "dict[str, str]" = {}
            for hook in hooks:
                context = SandboxExecContext(self.handle, hook.plugin, syscall, overrides)
                self._run(hook, context, program=getattr(syscall, "program", None))
            return dict(overrides) or None


def _syscall_fields(attributes: dict) -> dict:
    """The fields of a syscall's admission record that its events carry."""
    return {
        key: attributes.get(key) for key in ("pid", "path", "argv", "program", "address", "port")
    }


def _ordered(hooks: "list[Hook]", position: "dict[str, int]") -> "list[Hook]":
    """*hooks* by priority, then plugin order, then declaration order, with each hook after
    the plugins it names. A cycle among the ``after`` constraints raises."""
    remaining = sorted(
        hooks, key=lambda h: (h.priority, position[h.plugin.instance_name], h.declaration_order)
    )
    ordered: "list[Hook]" = []
    while remaining:
        for hook in remaining:
            blockers = [
                other
                for other in remaining
                if other is not hook and other.plugin.instance_name in hook.after
            ]
            if not blockers:
                ordered.append(hook)
                remaining.remove(hook)
                break
        else:
            raise ValueError(
                "the 'after' constraints of these hooks form a cycle: "
                + ", ".join(h.label for h in remaining)
            )
    return ordered


def _patches_of(store: "MessageStore", origin: str) -> "dict[str, tuple[str, ...]]":
    """Original block hash to replacement block hashes, for the patches tagged with *origin*."""
    with store:
        return {
            key: tuple(store.message_patch_lookup[key])
            for key, who in store.message_patch_origin.items()
            if who == origin and key in store.message_patch_lookup
        }


def _usage_of(response_message: "dict | None") -> "dict | None":
    for block in (response_message or {}).get("blocks") or []:
        if block.get("type") == "metadata" and isinstance(block.get("usage"), dict):
            return block["usage"]
    return None


def _renumber(message: dict) -> None:
    """Give the blocks that carry an ``index`` their position again after a change."""
    blocks = message.get("blocks") or []
    if any("index" in block for block in blocks):
        for position, block in enumerate(blocks):
            block["index"] = position

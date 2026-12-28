"""Control of an agent's plugins from outside a run: the one object the agent-level calls and
the HTTP server both go through.

A change has a scope. ``run`` changes the plugins of the run in progress only. ``agent`` changes
the run in progress, if there is one, and the agent's configured plugin list, so later runs
take the change too. With no run in progress an ``agent`` change takes effect at the next run.
Plugins a skill brought along are not in the configured list: removing one with ``agent`` scope
removes it from the run in progress and leaves the skill's list alone.
"""

from __future__ import annotations

import dataclasses
import json
import threading
import weakref
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ...plugin_infra import (
    PluginNameConflictError,
    PluginSpec,
    UnknownPluginError,
    default_registry,
    normalize_reference,
    plugin_instance_name,
    with_instance_name,
)

if TYPE_CHECKING:
    from ...agent import agent
    from ...plugin_infra import PluginRegistry, PluginRuntime

SCOPES = ("run", "agent")


class NoActiveRunError(RuntimeError):
    """The change needs a run in progress that takes plugin changes, and there is none."""


def _json_values(options: Any) -> dict:
    if dataclasses.is_dataclass(options) and not isinstance(options, type):
        options = {f.name: getattr(options, f.name) for f in dataclasses.fields(options)}
    values: dict = {}
    for key, value in dict(options or {}).items():
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            continue
        values[key] = value
    return values


class PluginController:
    def __init__(self, agent: "agent", registry: "PluginRegistry | None" = None) -> None:
        # Weak, so a server thread holding this controller does not keep the agent alive.
        self._agent_ref = weakref.ref(agent)
        self._registry = registry if registry is not None else default_registry()
        self._lock = threading.RLock()
        self._file_names: dict[tuple, str] = {}

    # -- what is there --------------------------------------------------------------

    def _agent(self) -> "agent":
        agent = self._agent_ref()
        if agent is None:
            raise RuntimeError("the agent this controller belongs to no longer exists")
        return agent

    def _live_runtime(self) -> "PluginRuntime | None":
        """The runtime of the run in progress. Each run has its own engine and the agent keeps
        the latest; a finished run's engine has no runtime."""
        engine = getattr(self._agent(), "engine", None)
        return getattr(engine, "_plugin_runtime", None) if engine is not None else None

    def _configured(self) -> list:
        return list(self._agent().agconfig.plugin.specs)

    def _configured_names(self) -> "list[str | None]":
        names: "list[str | None]" = []
        # Bare file references can also come directly from agconfig. Remember only
        # names of currently configured, unchanged files. Actual loads still reload.
        current = {}
        for raw in self._configured():
            try:
                entry = normalize_reference(raw)
                key = None
                if isinstance(entry, PluginSpec) and not entry.instance_name:
                    path = entry.name.rpartition(":")[0]
                    if (
                        path.endswith(".py") or "/" in path
                    ) and entry.name not in self._registry.plugin_type_names():
                        stat = Path(path).expanduser().stat()
                        key = (entry.name, stat.st_ino, stat.st_mtime_ns, stat.st_size)
                name = self._file_names.get(key) if key is not None else None
                if name is None:
                    name = plugin_instance_name(entry, self._registry)
                if key is not None:
                    current[key] = name
                names.append(name)
            except Exception:  # noqa: BLE001 - an entry that does not resolve has no name to list
                names.append(None)
        self._file_names = current
        return names

    def _options(self, runtime: "PluginRuntime | None") -> "dict[str, dict]":
        """Each plugin's option values that can be sent as JSON, by instance name: those of the
        run in progress, else those the agent's configuration gives."""
        found: "dict[str, Any]" = {}
        for name, entry in zip(self._configured_names(), self._configured()):
            if name is not None:
                found[name] = getattr(normalize_reference(entry), "options", None)
        for plugin in runtime.plugins if runtime is not None else []:
            found[plugin.instance_name] = plugin.options
        return {name: _json_values(options) for name, options in found.items()}

    def _state(self, *, applied_to_run: bool = False, persisted: bool = False) -> dict:
        runtime = self._live_runtime()
        return {
            "running": runtime is not None,
            "applied_to_run": applied_to_run,
            "persisted": persisted,
            "active": runtime.plugin_names() if runtime is not None else [],
            "configured": [name for name in self._configured_names() if name is not None],
            "options": self._options(runtime),
        }

    def names(self) -> dict:
        """The plugins of the run in progress (``active``) and of the agent's configuration
        (``configured``). ``running`` says whether a run that takes plugin changes is in
        progress, and ``options`` holds each one's option values."""
        with self._lock:
            return self._state()

    # -- changes ---------------------------------------------------------------------

    @staticmethod
    def _check_scope(scope: str) -> None:
        if scope not in SCOPES:
            raise ValueError(f"scope is one of {list(SCOPES)}, not {scope!r}")

    @contextmanager
    def _runtime_for(self, scope: str) -> Iterator[PluginRuntime | None]:
        # An egress hook can call names() or change plugins. Never wait for
        # egress while holding the controller lock that the hook needs.
        while True:
            runtime = self._live_runtime()
            with runtime._egress_lock if runtime is not None else nullcontext(), self._lock:
                if runtime is not self._live_runtime():
                    continue  # The agent changed runs while we waited.
                if scope == "run" and runtime is None:
                    raise NoActiveRunError(
                        "no run that takes plugin changes is in progress; enable plugin.dynamic_updates "
                        "to have every run take them, or use scope 'agent' to change the next run"
                    )
                yield runtime
                return

    def _write_configured(self, entries: list) -> None:
        # Replaced whole, so an engine cloning the configuration never sees a half-made list.
        self._agent().agconfig.plugin.specs = entries

    def _configured_index(self, instance_name: str) -> "int | None":
        names = self._configured_names()
        return names.index(instance_name) if instance_name in names else None

    def add(
        self,
        reference: Any,
        *,
        instance_name: "str | None" = None,
        after: "str | None" = None,
        scope: str = "agent",
    ) -> dict:
        """Add a plugin (a reference, see plugin_infra/references.py). It goes last in plugin
        order, or right behind the plugin *after* names."""
        self._check_scope(scope)
        entry = with_instance_name(normalize_reference(reference), instance_name)
        with self._runtime_for(scope) as runtime:
            # A file reference runs module code each time it resolves. Build it once,
            # then keep the name on the spec so status polls never load it again.
            plugin = self._registry.create(entry)
            name = plugin.instance_name
            entry = with_instance_name(entry, name)
            configured_names = self._configured_names()
            if scope == "agent" and name in configured_names:
                raise PluginNameConflictError(
                    f"a plugin named {name!r} is already in the agent's configuration"
                )
            applied = False
            if runtime is not None:
                runtime.add_plugin(plugin, after=after)
                applied = True
            persisted = False
            if scope == "agent":
                entries = self._configured()
                index = configured_names.index(after) + 1 if after in configured_names else None
                if index is None:
                    entries.append(entry)
                else:
                    entries.insert(index, entry)
                self._write_configured(entries)
                persisted = True
            return self._state(applied_to_run=applied, persisted=persisted)

    def remove(
        self, instance_name: str, *, scope: str = "agent", withdraw_patches: bool = False
    ) -> dict:
        """Remove a plugin by instance name."""
        self._check_scope(scope)
        with self._runtime_for(scope) as runtime:
            live = runtime is not None and instance_name in runtime.plugin_names()
            index = self._configured_index(instance_name) if scope == "agent" else None
            if not live and index is None:
                raise UnknownPluginError(self._unknown_message(instance_name, scope))
            if live:
                runtime.remove_plugin(instance_name, withdraw_patches=withdraw_patches)
            if index is not None:
                entries = self._configured()
                del entries[index]
                self._write_configured(entries)
            return self._state(applied_to_run=live, persisted=index is not None)

    def replace(
        self,
        instance_name: str,
        reference: Any,
        *,
        scope: str = "agent",
        withdraw_patches: bool = False,
    ) -> dict:
        """Replace a plugin by another that takes its instance name and its place."""
        self._check_scope(scope)
        entry = with_instance_name(normalize_reference(reference), instance_name)
        with self._runtime_for(scope) as runtime:
            live = runtime is not None and instance_name in runtime.plugin_names()
            index = self._configured_index(instance_name) if scope == "agent" else None
            if not live and index is None:
                raise UnknownPluginError(self._unknown_message(instance_name, scope))
            if not live:
                self._registry.create(entry)
            if live:
                runtime.replace_plugin(instance_name, entry, withdraw_patches=withdraw_patches)
            if index is not None:
                entries = self._configured()
                entries[index] = entry
                self._write_configured(entries)
            return self._state(applied_to_run=live, persisted=index is not None)

    def _unknown_message(self, instance_name: str, scope: str) -> str:
        state = self._state()
        where = state["active"] if scope == "run" else [*state["active"], *state["configured"]]
        return f"no plugin {instance_name!r}; known: {sorted(set(where))}"

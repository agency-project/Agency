"""The registry of plugin types, event kinds, counters and metrics.

One default registry serves a process. A runtime takes the registry it was given,
so tests and embedders can use their own.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from .counters import CounterRegistry, MetricRegistry
from .events import EventRegistry

if TYPE_CHECKING:
    from .plugin import Plugin, PluginSpec


class PluginRegistry:
    def __init__(self) -> None:
        self.events = EventRegistry()
        self.counters = CounterRegistry()
        self.metrics = MetricRegistry()
        self._lock = threading.RLock()
        self._plugin_types: "dict[str, type[Plugin]]" = {}

    def register_plugin_type(self, plugin_type: "type[Plugin]") -> "type[Plugin]":
        """Make *plugin_type* creatable by name from a ``PluginSpec``. Usable as a class
        decorator."""
        name = getattr(plugin_type, "name", "")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{plugin_type.__name__} must set a non-empty class attribute `name`")
        with self._lock:
            existing = self._plugin_types.get(name)
            if existing is not None and existing is not plugin_type:
                raise ValueError(f"plugin type {name!r} is already registered")
            self._plugin_types[name] = plugin_type
        return plugin_type

    def plugin_type(self, name: str) -> "type[Plugin]":
        """The plugin class for *name*: a registered type, an import reference
        (``package.module:ClassName`` or ``/path/file.py:ClassName``), or a type an installed
        package registered in the ``agency.plugins`` entry-point group."""
        from .references import entry_point_plugin_type, is_import_reference, load_plugin_type

        with self._lock:
            registered = self._plugin_types.get(name)
        if registered is not None:
            return registered
        if is_import_reference(name):
            return load_plugin_type(name)
        from_entry_point = entry_point_plugin_type(name)
        if from_entry_point is not None:
            return from_entry_point
        with self._lock:
            known = sorted(self._plugin_types)
        raise KeyError(f"no plugin type {name!r} is registered; known types: {known}")

    def plugin_type_names(self) -> "list[str]":
        with self._lock:
            return sorted(self._plugin_types)

    def create(self, spec: "PluginSpec | dict | str | Plugin") -> "Plugin":
        """A plugin instance for *spec* (a plugin reference, see references.py): an instance is
        returned as is, anything else is built from its plugin type."""
        from .errors import PluginReferenceError
        from .references import normalize_reference

        try:
            entry = normalize_reference(spec)
        except PluginReferenceError as exc:
            raise TypeError(str(exc)) from exc
        from .plugin import Plugin

        if isinstance(entry, Plugin):
            return entry
        return self.plugin_type(entry.name)(entry.options, instance_name=entry.instance_name)


_default_registry: "PluginRegistry | None" = None
_default_lock = threading.Lock()


def default_registry() -> PluginRegistry:
    """The process-wide registry."""
    global _default_registry
    with _default_lock:
        if _default_registry is None:
            _default_registry = PluginRegistry()
        return _default_registry

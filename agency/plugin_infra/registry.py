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
        with self._lock:
            try:
                return self._plugin_types[name]
            except KeyError:
                raise KeyError(
                    f"no plugin type {name!r} is registered; "
                    f"known types: {sorted(self._plugin_types)}"
                ) from None

    def plugin_type_names(self) -> "list[str]":
        with self._lock:
            return sorted(self._plugin_types)

    def create(self, spec: "PluginSpec | dict | Plugin") -> "Plugin":
        """A plugin instance for *spec*: an instance is returned as is, a dict or
        ``PluginSpec`` is built from its registered type."""
        from .plugin import Plugin, PluginSpec

        if isinstance(spec, Plugin):
            return spec
        if isinstance(spec, dict):
            spec = PluginSpec(**spec)
        if not isinstance(spec, PluginSpec):
            raise TypeError(
                f"a plugin is a Plugin, a PluginSpec or a dict, not {type(spec).__name__}"
            )
        return self.plugin_type(spec.name)(spec.options, instance_name=spec.instance_name)


_default_registry: "PluginRegistry | None" = None
_default_lock = threading.Lock()


def default_registry() -> PluginRegistry:
    """The process-wide registry."""
    global _default_registry
    with _default_lock:
        if _default_registry is None:
            _default_registry = PluginRegistry()
        return _default_registry

"""Counters, metrics and event history of one skill run, and what outlives it.

``RunState`` is what triggers read and what plugins may also read and write. It is
shared by every thread of the run (LLM requests, tool admissions and the engine), so
every method takes its lock.
"""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING, Callable

from .counters import CounterScope
from .plugin import _WORKING_FOR

if TYPE_CHECKING:
    from .events import RunEvent
    from .registry import PluginRegistry


class AgentLifetimeState:
    """What persists across the skill runs of one agent: the agent-scope counters and
    each plugin's own agent-scope dictionary."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.counters: "dict[str, int]" = {}
        self.plugin_state: "dict[str, dict]" = {}


class RunState:
    def __init__(
        self,
        registry: "PluginRegistry",
        *,
        agent_name: str = "",
        request_id: "str | None" = None,
        harness: str = "",
        model: str = "",
        skill_name: str = "",
        agent_state: "AgentLifetimeState | None" = None,
        clock: "Callable[[], float]" = time.monotonic,
    ) -> None:
        self.registry = registry
        self.agent_name = agent_name
        self.request_id = request_id
        self.harness = harness
        self.model = model
        self.skill_name = skill_name
        self.agent_state = agent_state if agent_state is not None else AgentLifetimeState()
        self._clock = clock
        self._started = clock()
        self._lock = threading.RLock()
        self._counters: "dict[str, int]" = {}
        self._metrics: "dict[str, float]" = {}
        self._event_counts: "dict[str, int]" = {}
        self._plugin_state: "dict[str, dict]" = {}
        self.last_event: "RunEvent | None" = None
        # Per-trigger memory (edge detection, cooldowns), keyed by trigger identity, so a
        # trigger object holds no state of its own and can be reused across runs.
        self.trigger_lock = threading.Lock()
        self.trigger_memory: "dict[object, dict]" = {}

    # -- counters -------------------------------------------------------------------

    def counter(self, name: str) -> int:
        spec = self.registry.counters.get(name)
        if spec.scope is CounterScope.AGENT:
            with self.agent_state.lock:
                return self.agent_state.counters.get(name, 0)
        with self._lock:
            return self._counters.get(name, 0)

    def increment_counter(self, name: str, by: int = 1) -> int:
        spec = self.registry.counters.get(name)
        if spec.scope is CounterScope.AGENT:
            with self.agent_state.lock:
                value = self.agent_state.counters.get(name, 0) + by
                self.agent_state.counters[name] = value
                return value
        with self._lock:
            value = self._counters.get(name, 0) + by
            self._counters[name] = value
            return value

    def reset_counter(self, name: str) -> None:
        spec = self.registry.counters.get(name)
        if spec.scope is CounterScope.AGENT:
            with self.agent_state.lock:
                self.agent_state.counters[name] = 0
            return
        with self._lock:
            self._counters[name] = 0

    @property
    def turn_index(self) -> int:
        """Index of the latest started turn in this run, from 0; -1 before the first."""
        return self.counter("turns") - 1

    @property
    def step_index(self) -> int:
        """Index of the latest started step in this run, from 0; -1 before the first."""
        return self.counter("steps") - 1

    # -- metrics --------------------------------------------------------------------

    def metric(self, name: str) -> float:
        self.registry.metrics.get(name)
        if name == "wall_seconds":
            return self._clock() - self._started
        with self._lock:
            return self._metrics.get(name, 0.0)

    def set_metric(self, name: str, value: float) -> None:
        self.registry.metrics.get(name)
        with self._lock:
            self._metrics[name] = float(value)

    def add_to_metric(self, name: str, delta: float) -> float:
        self.registry.metrics.get(name)
        with self._lock:
            value = self._metrics.get(name, 0.0) + float(delta)
            self._metrics[name] = value
            return value

    def metrics_snapshot(self) -> "dict[str, float]":
        with self._lock:
            snapshot = dict(self._metrics)
        snapshot["wall_seconds"] = self.metric("wall_seconds")
        return snapshot

    # -- events ---------------------------------------------------------------------

    def apply_event(self, event: "RunEvent", indexes: "dict[str, str] | None" = None) -> None:
        """Move the counters this event resets and increments, and record it as the
        latest. Resets happen before increments, so a counter that resets and
        increments on one event restarts at one. *indexes* maps a payload key to a run-scope
        counter: the key is set in the payload to that counter's value, minus one, read in the
        same locked step as the increment."""
        specs = self.registry.counters.specs()
        with self._lock:
            for spec in specs:
                if spec.reset_on == event.name:
                    self.reset_counter(spec.name)
            for spec in specs:
                if spec.increment_on == event.name:
                    self.increment_counter(spec.name)
            for key, counter in (indexes or {}).items():
                event.payload[key] = self.counter(counter) - 1
            self._event_counts[event.name] = self._event_counts.get(event.name, 0) + 1
            self.last_event = event

    def event_count(self, name: str) -> int:
        with self._lock:
            return self._event_counts.get(name, 0)

    # -- plugin-scoped dictionaries -------------------------------------------------

    def _set_plugin_run_state(self, plugin_name: str, state: dict) -> None:
        with self._lock:
            self._plugin_state[plugin_name] = state

    def drop_plugin_run_state(self, plugin_name: str) -> None:
        """Forget the run-scope dictionary of *plugin_name*."""
        with self._lock:
            self._plugin_state.pop(plugin_name, None)

    def plugin_run_state(self, plugin_name: str) -> dict:
        """A dictionary private to *plugin_name*, living as long as this run."""
        # A candidate attaching and a retiring handler can share a name.
        # Each must keep seeing its own dictionary until it finishes.
        current = _WORKING_FOR.get()
        if current is not None:
            plugin, handle = current
            if handle.state is self and plugin.instance_name == plugin_name:
                attachment = plugin._attachment_to(handle)
                if attachment is not None:
                    return attachment.run_state
        with self._lock:
            return self._plugin_state.setdefault(plugin_name, {})

    def plugin_agent_state(self, plugin_name: str) -> dict:
        """A dictionary private to *plugin_name*, living as long as the agent."""
        with self.agent_state.lock:
            return self.agent_state.plugin_state.setdefault(plugin_name, {})

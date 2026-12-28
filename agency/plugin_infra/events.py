"""Registered event kinds and the event record a run publishes.

An event kind is registered once, by name, with a description. Publishing an
unregistered name is an error, so every trigger, counter and observer refers to
a kind that exists and is documented in one place.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


@dataclass(frozen=True)
class EventKind:
    """A named kind of event. *payload_fields* documents the keys its payload
    carries; the payload is not validated against it. A *recorded* kind is also written
    to the agent's data log when it is published."""

    name: str
    description: str
    payload_fields: "tuple[str, ...]" = ()
    recorded: bool = False


AGENT_START = EventKind(
    "agent_start",
    "A skill run starts in the engine, before the engine-start sandbox hooks and the harness daemon.",
    ("request_id", "harness", "model", "skill"),
)
AGENT_END = EventKind(
    "agent_end",
    "A skill run ends in the engine. The outcome is ok, error or cancelled.",
    ("request_id", "outcome"),
)
STEP_START = EventKind(
    "step_start",
    "One harness invocation starts.",
    ("step_index", "max_turns", "resumed"),
)
STEP_END = EventKind(
    "step_end",
    "One harness invocation ends.",
    ("step_index", "ok"),
)
TURN_START = EventKind(
    "turn_start",
    "One LLM invocation (a request the harness made, not one Agency made itself) starts.",
    ("turn_index", "call_label"),
)
TURN_END = EventKind(
    "turn_end",
    "One LLM invocation ends. The outcome is ok, error or cancelled.",
    ("turn_index", "call_label", "outcome"),
)
TOOL_CALL_ADMITTED = EventKind(
    "tool_call_admitted",
    "A tool call passed admission and is about to run.",
    ("tool_name", "call_id", "model_tool_call_id"),
)
TOOL_CALL_COMPLETED = EventKind(
    "tool_call_completed",
    "An admitted tool call finished.",
    ("tool_name", "call_id", "outcome"),
)
SYSCALL_CALL_ADMITTED = EventKind(
    "syscall_call_admitted",
    "A syscall of a process in the sandbox passed admission.",
    ("syscall", "call_id", "pid", "path", "argv", "program", "address", "port"),
)
SYSCALL_CALL_COMPLETED = EventKind(
    "syscall_call_completed",
    "An admitted syscall finished. The outcome is success, failure or unknown, and unknown means "
    "the syscall's return value was not reported.",
    (
        "syscall",
        "call_id",
        "outcome",
        "return_value",
        "error",
        "pid",
        "path",
        "argv",
        "program",
        "address",
        "port",
    ),
)
METRICS_SAMPLE = EventKind(
    "metrics_sample",
    "The run's metrics were updated from the usage of a finished turn.",
    ("metrics",),
)
PLUGIN_APPLIED = EventKind(
    "plugin_applied",
    "A plugin hook ran and changed something.",
    (
        "plugin",
        "handler",
        "point",
        "trigger",
        "duration_s",
        "details",
        "patches",
        "patch_count",
        "identity_patch_count",
    ),
    recorded=True,
)
PLUGIN_ERROR = EventKind(
    "plugin_error",
    "A plugin hook raised.",
    ("plugin", "point", "error"),
    recorded=True,
)

PLUGIN_ADDED = EventKind(
    "plugin_added",
    "A plugin was added to the run while it was in progress.",
    ("plugin", "plugin_type", "position"),
    recorded=True,
)
PLUGIN_REMOVED = EventKind(
    "plugin_removed",
    "A plugin was removed from the run while it was in progress.",
    ("plugin", "withdrawn_patches"),
    recorded=True,
)
PLUGIN_REPLACED = EventKind(
    "plugin_replaced",
    "A plugin was replaced by another under the same instance name while the run was in progress.",
    ("plugin", "plugin_type", "withdrawn_patches"),
    recorded=True,
)

BUILTIN_EVENT_KINDS: "tuple[EventKind, ...]" = (
    AGENT_START,
    AGENT_END,
    STEP_START,
    STEP_END,
    TURN_START,
    TURN_END,
    TOOL_CALL_ADMITTED,
    TOOL_CALL_COMPLETED,
    SYSCALL_CALL_ADMITTED,
    SYSCALL_CALL_COMPLETED,
    METRICS_SAMPLE,
    PLUGIN_APPLIED,
    PLUGIN_ERROR,
    PLUGIN_ADDED,
    PLUGIN_REMOVED,
    PLUGIN_REPLACED,
)


class EventRegistry:
    """The event kinds a run may publish, by name."""

    def __init__(self, kinds: "tuple[EventKind, ...]" = BUILTIN_EVENT_KINDS) -> None:
        self._lock = threading.RLock()
        self._kinds: "dict[str, EventKind]" = {}
        for kind in kinds:
            self.register(kind)

    def register(self, kind: EventKind) -> EventKind:
        """Add *kind*. Registering the same kind again is a no-op; a different
        kind under a taken name raises."""
        with self._lock:
            existing = self._kinds.get(kind.name)
            if existing is not None and existing != kind:
                raise ValueError(f"event kind {kind.name!r} is already registered differently")
            self._kinds[kind.name] = kind
            return kind

    def get(self, name: str) -> EventKind:
        with self._lock:
            try:
                return self._kinds[name]
            except KeyError:
                raise KeyError(
                    f"no event kind {name!r} is registered; known kinds: {sorted(self._kinds)}"
                ) from None

    def names(self) -> "list[str]":
        with self._lock:
            return sorted(self._kinds)

    def __contains__(self, name: object) -> bool:
        with self._lock:
            return name in self._kinds


@dataclass
class RunEvent:
    """One published event: its kind, payload, position in the run's event
    sequence (from 1) and wall-clock time."""

    kind: EventKind
    payload: dict
    sequence: int
    timestamp: float = field(default_factory=time.time)

    @property
    def name(self) -> str:
        return self.kind.name

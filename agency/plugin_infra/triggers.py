"""Triggers: conditions on a run's state that gate a hook.

A trigger is evaluated at a checkpoint, right before its hook would run. It reads the
run's counters, metrics and latest event, and answers whether the hook runs now. Triggers
compose with ``&``, ``|`` and ``~``. They hold no state of their own: edge detection and
cooldowns keep their memory in the run state, so a trigger object can be shared by hooks
and reused across runs.

Counters count started things (a counter of 5 turns means five turns have started), so
``every(5)`` is true at the fifth, tenth, ... turn.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from .events import RunEvent
    from .state import RunState


class Trigger:
    def evaluate(self, state: "RunState", event: "RunEvent | None" = None) -> bool:
        raise NotImplementedError

    def describe(self) -> str:
        return type(self).__name__

    def references(self) -> "dict[str, set[str]]":
        """The names this trigger reads, by kind (``counters``, ``metrics``, ``events``), so a
        runtime can reject a trigger that names something unregistered before the run."""
        return {"counters": set(), "metrics": set(), "events": set()}

    def __and__(self, other: "Trigger") -> "Trigger":
        return AllOf(self, other)

    def __or__(self, other: "Trigger") -> "Trigger":
        return AnyOf(self, other)

    def __invert__(self) -> "Trigger":
        return Not(self)

    def _memory(self, state: "RunState") -> dict:
        return state.trigger_memory.setdefault(self, {})


def _merge(parts: "list[dict[str, set[str]]]") -> "dict[str, set[str]]":
    merged: "dict[str, set[str]]" = {"counters": set(), "metrics": set(), "events": set()}
    for part in parts:
        for key, names in part.items():
            merged[key] |= names
    return merged


class Always(Trigger):
    def evaluate(self, state, event=None) -> bool:
        return True

    def describe(self) -> str:
        return "always"


class OnEvent(Trigger):
    """True when the event under evaluation is *name*. For the LLM egress and tool output hooks
    of a turn that is the turn's own ``turn_start``, whatever else happened since. At the other
    hook points that are not about an event, it is the run's latest event."""

    def __init__(self, name: str) -> None:
        self.name = name

    def evaluate(self, state, event=None) -> bool:
        current = event if event is not None else state.last_event
        return current is not None and current.name == self.name

    def describe(self) -> str:
        return f"on {self.name}"

    def references(self):
        return {"counters": set(), "metrics": set(), "events": {self.name}}


def _count(state, event, name):
    # An overlapping request may already have advanced the run counter.
    if (
        name == "turns"
        and event is not None
        and event.name == "turn_start"
        and "turn_index" in event.payload
    ):
        return event.payload["turn_index"] + 1
    return state.counter(name)


class EveryN(Trigger):
    """True when *counter* is a positive multiple of *n*, optionally only from *start* on."""

    def __init__(self, n: int, counter: str = "turns", start: int = 1) -> None:
        if n < 1:
            raise ValueError("every(n) needs n >= 1")
        self.n, self.counter, self.start = n, counter, start

    def evaluate(self, state, event=None) -> bool:
        value = _count(state, event, self.counter)
        return value >= self.start and value > 0 and value % self.n == 0

    def describe(self) -> str:
        return f"every {self.n} of {self.counter}"

    def references(self):
        return {"counters": {self.counter}, "metrics": set(), "events": set()}


class AtCount(Trigger):
    def __init__(self, n: int, counter: str = "turns") -> None:
        self.n, self.counter = n, counter

    def evaluate(self, state, event=None) -> bool:
        return _count(state, event, self.counter) == self.n

    def describe(self) -> str:
        return f"{self.counter} == {self.n}"

    def references(self):
        return {"counters": {self.counter}, "metrics": set(), "events": set()}


class AfterCount(Trigger):
    def __init__(self, n: int, counter: str = "turns") -> None:
        self.n, self.counter = n, counter

    def evaluate(self, state, event=None) -> bool:
        return _count(state, event, self.counter) > self.n

    def describe(self) -> str:
        return f"{self.counter} > {self.n}"

    def references(self):
        return {"counters": {self.counter}, "metrics": set(), "events": set()}


class MetricAtLeast(Trigger):
    """True when *metric* is at least *threshold*. With *edge* (the default) it is true only
    at the evaluation where the metric first reaches the threshold, and again after it fell
    below and rose back."""

    def __init__(self, metric: str, threshold: float, *, edge: bool = True) -> None:
        self.metric, self.threshold, self.edge = metric, threshold, edge

    def evaluate(self, state, event=None) -> bool:
        reached = state.metric(self.metric) >= self.threshold
        if not self.edge:
            return reached
        memory = self._memory(state)
        with state.trigger_lock:
            was = memory.get("reached", False)
            memory["reached"] = reached
        return reached and not was

    def describe(self) -> str:
        kind = "crosses" if self.edge else "is at least"
        return f"{self.metric} {kind} {self.threshold}"

    def references(self):
        return {"counters": set(), "metrics": {self.metric}, "events": set()}


class Predicate(Trigger):
    def __init__(
        self, function: "Callable[[RunState, RunEvent | None], bool]", description: str = ""
    ) -> None:
        self.function = function
        self.description = description or getattr(function, "__name__", "predicate")

    def evaluate(self, state, event=None) -> bool:
        return bool(self.function(state, event))

    def describe(self) -> str:
        return self.description


class Once(Trigger):
    """True the first time *inner* is true, never again in the run."""

    def __init__(self, inner: Trigger) -> None:
        self.inner = inner

    def evaluate(self, state, event=None) -> bool:
        memory = self._memory(state)
        if memory.get("fired"):
            return False
        if self.inner.evaluate(state, event):
            # Evaluate user predicates outside the lock. Claim the firing only once.
            with state.trigger_lock:
                if memory.get("fired"):
                    return False
                memory["fired"] = True
            return True
        return False

    def describe(self) -> str:
        return f"once {self.inner.describe()}"

    def references(self):
        return self.inner.references()


class Cooldown(Trigger):
    """True when *inner* is true and *counter* has advanced by at least *minimum_gap* since
    this trigger last was."""

    def __init__(self, inner: Trigger, minimum_gap: int, counter: str = "turns") -> None:
        self.inner, self.minimum_gap, self.counter = inner, minimum_gap, counter

    def evaluate(self, state, event=None) -> bool:
        memory = self._memory(state)
        value = _count(state, event, self.counter)
        last = memory.get("last")
        if last is not None and value - last < self.minimum_gap:
            return False
        if self.inner.evaluate(state, event):
            with state.trigger_lock:
                last = memory.get("last")
                if last is not None and value - last < self.minimum_gap:
                    return False
                memory["last"] = value
            return True
        return False

    def describe(self) -> str:
        return f"{self.inner.describe()} with {self.minimum_gap} {self.counter} between"

    def references(self):
        merged = self.inner.references()
        return _merge([merged, {"counters": {self.counter}, "metrics": set(), "events": set()}])


class AllOf(Trigger):
    def __init__(self, *triggers: Trigger) -> None:
        self.triggers = triggers

    def evaluate(self, state, event=None) -> bool:
        # Every part is evaluated, so edge and cooldown memory advance on every checkpoint.
        results = [trigger.evaluate(state, event) for trigger in self.triggers]
        return all(results)

    def describe(self) -> str:
        return "(" + " and ".join(t.describe() for t in self.triggers) + ")"

    def references(self):
        return _merge([t.references() for t in self.triggers])


class AnyOf(Trigger):
    def __init__(self, *triggers: Trigger) -> None:
        self.triggers = triggers

    def evaluate(self, state, event=None) -> bool:
        results = [trigger.evaluate(state, event) for trigger in self.triggers]
        return any(results)

    def describe(self) -> str:
        return "(" + " or ".join(t.describe() for t in self.triggers) + ")"

    def references(self):
        return _merge([t.references() for t in self.triggers])


class Not(Trigger):
    def __init__(self, inner: Trigger) -> None:
        self.inner = inner

    def evaluate(self, state, event=None) -> bool:
        return not self.inner.evaluate(state, event)

    def describe(self) -> str:
        return f"not {self.inner.describe()}"

    def references(self):
        return self.inner.references()


def always() -> Trigger:
    return Always()


def on_event(name: str) -> Trigger:
    return OnEvent(name)


def every(n: int, counter: str = "turns", *, start: int = 1) -> Trigger:
    return EveryN(n, counter, start)


def at(n: int, counter: str = "turns") -> Trigger:
    return AtCount(n, counter)


def after(n: int, counter: str = "turns") -> Trigger:
    return AfterCount(n, counter)


def metric_at_least(metric: str, threshold: float, *, edge: bool = True) -> Trigger:
    return MetricAtLeast(metric, threshold, edge=edge)


def when(function: "Callable[[RunState, RunEvent | None], bool]", description: str = "") -> Trigger:
    return Predicate(function, description)


def once(inner: Trigger) -> Trigger:
    return Once(inner)


def cooldown(inner: Trigger, minimum_gap: int, counter: str = "turns") -> Trigger:
    return Cooldown(inner, minimum_gap, counter)

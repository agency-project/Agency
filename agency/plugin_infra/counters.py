"""Registered counters and metrics.

A counter is an integer that events move: it increments when one named event is
published and may reset when another is. A metric is a number a run sets from
measurements (token totals, seconds). Both are registered by name with a
description, so triggers can refer to them and be checked at construction.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from enum import Enum


class CounterScope(Enum):
    """Where a counter's value lives: for one skill run, or for the life of the agent."""

    RUN = "run"
    AGENT = "agent"


@dataclass(frozen=True)
class CounterSpec:
    name: str
    scope: CounterScope
    description: str
    increment_on: "str | None" = None
    reset_on: "str | None" = None


@dataclass(frozen=True)
class MetricSpec:
    name: str
    description: str
    unit: str = ""


BUILTIN_COUNTERS: "tuple[CounterSpec, ...]" = (
    CounterSpec(
        "turns",
        CounterScope.RUN,
        "LLM invocations started in this run, counting only requests the harness made.",
        increment_on="turn_start",
    ),
    CounterSpec(
        "turns_in_step",
        CounterScope.RUN,
        "LLM invocations started in the current step.",
        increment_on="turn_start",
        reset_on="step_start",
    ),
    CounterSpec(
        "steps",
        CounterScope.RUN,
        "Harness invocations started in this run.",
        increment_on="step_start",
    ),
    CounterSpec(
        "tool_calls",
        CounterScope.RUN,
        "Tool calls admitted in this run.",
        increment_on="tool_call_admitted",
    ),
    CounterSpec(
        "agent_runs_total",
        CounterScope.AGENT,
        "Skill runs started by this agent.",
        increment_on="agent_start",
    ),
    CounterSpec(
        "agent_steps_total",
        CounterScope.AGENT,
        "Harness invocations started by this agent.",
        increment_on="step_start",
    ),
    CounterSpec(
        "agent_turns_total",
        CounterScope.AGENT,
        "LLM invocations started by this agent.",
        increment_on="turn_start",
    ),
)

BUILTIN_METRICS: "tuple[MetricSpec, ...]" = (
    MetricSpec(
        "context_tokens_estimate",
        "Size of the whole prompt of the latest finished turn, as the provider reported it.",
        "tokens",
    ),
    MetricSpec("input_tokens_total", "Prompt tokens of all finished turns.", "tokens"),
    MetricSpec("output_tokens_total", "Completion tokens of all finished turns.", "tokens"),
    MetricSpec("cache_read_tokens_total", "Prompt tokens read from cache.", "tokens"),
    MetricSpec("cache_write_tokens_total", "Prompt tokens written to cache.", "tokens"),
    MetricSpec("llm_seconds_total", "Wall seconds spent in finished turns.", "seconds"),
    MetricSpec("tool_seconds_total", "Wall seconds spent in completed tool calls.", "seconds"),
    MetricSpec("wall_seconds", "Wall seconds since the run started.", "seconds"),
)


class CounterRegistry:
    def __init__(self, specs: "tuple[CounterSpec, ...]" = BUILTIN_COUNTERS) -> None:
        self._lock = threading.RLock()
        self._specs: "dict[str, CounterSpec]" = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: CounterSpec) -> CounterSpec:
        with self._lock:
            existing = self._specs.get(spec.name)
            if existing is not None and existing != spec:
                raise ValueError(f"counter {spec.name!r} is already registered differently")
            self._specs[spec.name] = spec
            return spec

    def get(self, name: str) -> CounterSpec:
        with self._lock:
            try:
                return self._specs[name]
            except KeyError:
                raise KeyError(
                    f"no counter {name!r} is registered; known counters: {sorted(self._specs)}"
                ) from None

    def specs(self) -> "list[CounterSpec]":
        with self._lock:
            return list(self._specs.values())

    def __contains__(self, name: object) -> bool:
        with self._lock:
            return name in self._specs


class MetricRegistry:
    def __init__(self, specs: "tuple[MetricSpec, ...]" = BUILTIN_METRICS) -> None:
        self._lock = threading.RLock()
        self._specs: "dict[str, MetricSpec]" = {}
        for spec in specs:
            self.register(spec)

    def register(self, spec: MetricSpec) -> MetricSpec:
        with self._lock:
            existing = self._specs.get(spec.name)
            if existing is not None and existing != spec:
                raise ValueError(f"metric {spec.name!r} is already registered differently")
            self._specs[spec.name] = spec
            return spec

    def get(self, name: str) -> MetricSpec:
        with self._lock:
            try:
                return self._specs[name]
            except KeyError:
                raise KeyError(
                    f"no metric {name!r} is registered; known metrics: {sorted(self._specs)}"
                ) from None

    def __contains__(self, name: object) -> bool:
        with self._lock:
            return name in self._specs

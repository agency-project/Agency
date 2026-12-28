"""Event and counter registries, run state, and trigger semantics."""

import pytest

from agency.plugin_infra import (
    AgentLifetimeState,
    CounterScope,
    CounterSpec,
    EventKind,
    MetricSpec,
    PluginRegistry,
    PluginRuntime,
    RunEvent,
    RunState,
    after,
    always,
    at,
    cooldown,
    every,
    metric_at_least,
    on_event,
    once,
    when,
)
from agency.plugin_infra.events import TURN_START


def _state(registry=None, agent_state=None):
    return RunState(registry or PluginRegistry(), agent_state=agent_state)


def _publish(state, name, payload=None, indexes=None):
    event = RunEvent(state.registry.events.get(name), dict(payload or {}), 0)
    state.apply_event(event, indexes)
    return event


# -- registries ------------------------------------------------------------------------


def test_every_built_in_event_kind_is_registered_with_a_description():
    registry = PluginRegistry()
    assert registry.events.names() == sorted(
        [
            "agent_start",
            "agent_end",
            "step_start",
            "step_end",
            "turn_start",
            "turn_end",
            "tool_call_admitted",
            "tool_call_completed",
            "syscall_call_admitted",
            "syscall_call_completed",
            "metrics_sample",
            "plugin_applied",
            "plugin_error",
            "plugin_added",
            "plugin_removed",
            "plugin_replaced",
        ]
    )
    assert all(registry.events.get(name).description for name in registry.events.names())


def test_an_unregistered_event_name_is_an_error_that_lists_the_known_ones():
    registry = PluginRegistry()
    with pytest.raises(KeyError, match="turn_start"):
        registry.events.get("compaction_fired")


def test_a_registered_kind_can_be_registered_again_but_not_redefined():
    registry = PluginRegistry()
    kind = EventKind("compaction_fired", "A compaction ran.", ("turns",))
    registry.events.register(kind)
    registry.events.register(kind)
    with pytest.raises(ValueError, match="already registered"):
        registry.events.register(EventKind("compaction_fired", "Different."))


def test_counters_and_metrics_register_the_same_way():
    registry = PluginRegistry()
    registry.counters.register(CounterSpec("compactions", CounterScope.RUN, "Compactions run."))
    registry.metrics.register(MetricSpec("saved_tokens", "Tokens a plugin removed.", "tokens"))
    assert "compactions" in registry.counters and "saved_tokens" in registry.metrics
    with pytest.raises(ValueError):
        registry.counters.register(CounterSpec("compactions", CounterScope.AGENT, "Other."))


# -- counters ---------------------------------------------------------------------------


def test_turns_and_steps_count_started_things_and_turns_in_step_restarts_with_each_step():
    state = _state()
    _publish(state, "step_start")
    _publish(state, "turn_start")
    _publish(state, "turn_start")
    assert (state.counter("steps"), state.counter("turns"), state.counter("turns_in_step")) == (
        1,
        2,
        2,
    )
    _publish(state, "step_start")
    _publish(state, "turn_start")
    assert (state.counter("steps"), state.counter("turns"), state.counter("turns_in_step")) == (
        2,
        3,
        1,
    )


def test_an_index_in_the_payload_is_the_counter_after_the_increment_minus_one():
    state = _state()
    first = _publish(state, "turn_start", indexes={"turn_index": "turns"})
    second = _publish(state, "turn_start", indexes={"turn_index": "turns"})
    assert (first.payload["turn_index"], second.payload["turn_index"]) == (0, 1)
    assert state.turn_index == 1 and state.step_index == -1


def test_agent_scope_counters_outlive_the_run_and_run_scope_counters_do_not():
    lifetime = AgentLifetimeState()
    first_run = _state(agent_state=lifetime)
    _publish(first_run, "agent_start")
    _publish(first_run, "turn_start")
    second_run = _state(agent_state=lifetime)
    _publish(second_run, "agent_start")
    assert second_run.counter("agent_runs_total") == 2
    assert second_run.counter("agent_turns_total") == 1
    assert second_run.counter("turns") == 0


def test_a_custom_counter_with_no_event_is_moved_by_hand():
    registry = PluginRegistry()
    registry.counters.register(CounterSpec("compactions", CounterScope.RUN, "Compactions run."))
    state = _state(registry)
    state.increment_counter("compactions")
    state.increment_counter("compactions", 2)
    assert state.counter("compactions") == 3
    state.reset_counter("compactions")
    assert state.counter("compactions") == 0


def test_a_counter_that_resets_and_increments_on_one_event_restarts_at_one():
    registry = PluginRegistry()
    registry.counters.register(
        CounterSpec(
            "since_marker",
            CounterScope.RUN,
            "Turns since the last marker.",
            increment_on="turn_start",
            reset_on="turn_start",
        )
    )
    state = _state(registry)
    for _ in range(3):
        _publish(state, "turn_start")
    assert state.counter("since_marker") == 1


def test_metrics_accumulate_and_wall_seconds_follows_the_clock():
    now = [100.0]
    state = RunState(PluginRegistry(), clock=lambda: now[0])
    state.add_to_metric("input_tokens_total", 40)
    state.add_to_metric("input_tokens_total", 60)
    state.set_metric("context_tokens_estimate", 7)
    now[0] = 112.5
    assert state.metric("input_tokens_total") == 100
    assert state.metric("wall_seconds") == pytest.approx(12.5)
    assert state.metrics_snapshot()["context_tokens_estimate"] == 7
    with pytest.raises(KeyError):
        state.metric("no_such_metric")


def test_plugin_state_dictionaries_are_private_per_plugin_and_per_scope():
    lifetime = AgentLifetimeState()
    state = _state(agent_state=lifetime)
    state.plugin_run_state("a")["x"] = 1
    state.plugin_agent_state("a")["y"] = 2
    assert state.plugin_run_state("b") == {}
    assert _state(agent_state=lifetime).plugin_agent_state("a") == {"y": 2}
    assert _state(agent_state=lifetime).plugin_run_state("a") == {}


# -- triggers ---------------------------------------------------------------------------


def _turns(state, count):
    for _ in range(count):
        _publish(state, "turn_start")


def test_every_is_true_at_each_multiple_and_never_before_the_first_event():
    state = _state()
    trigger = every(3)
    seen = []
    for _ in range(7):
        _turns(state, 1)
        seen.append(trigger.evaluate(state))
    assert seen == [False, False, True, False, False, True, False]
    assert not every(3).evaluate(_state())


def test_every_can_start_late_and_count_another_counter():
    state = _state()
    trigger = every(2, "steps", start=4)
    results = []
    for _ in range(6):
        _publish(state, "step_start")
        results.append(trigger.evaluate(state))
    assert results == [False, False, False, True, False, True]


def test_at_and_after_compare_a_counter_with_a_number():
    state = _state()
    _turns(state, 5)
    assert at(5).evaluate(state) and not at(4).evaluate(state)
    assert after(4).evaluate(state) and not after(5).evaluate(state)


def test_an_edge_metric_trigger_fires_when_the_metric_crosses_and_again_after_it_falls_back():
    state = _state()
    trigger = metric_at_least("context_tokens_estimate", 100)
    fired = []
    for value in [50, 120, 130, 90, 110]:
        state.set_metric("context_tokens_estimate", value)
        fired.append(trigger.evaluate(state))
    assert fired == [False, True, False, False, True]


def test_a_level_metric_trigger_is_true_for_as_long_as_the_metric_stays_over():
    state = _state()
    trigger = metric_at_least("context_tokens_estimate", 100, edge=False)
    fired = []
    for value in [50, 120, 130, 90]:
        state.set_metric("context_tokens_estimate", value)
        fired.append(trigger.evaluate(state))
    assert fired == [False, True, True, False]


def test_on_event_is_true_for_the_event_under_evaluation_or_else_the_latest_one():
    state = _state()
    _publish(state, "turn_start")
    assert on_event("turn_start").evaluate(state)
    assert not on_event("step_start").evaluate(state)
    other = RunEvent(state.registry.events.get("step_start"), {}, 9)
    assert on_event("step_start").evaluate(state, other)
    assert not on_event("turn_start").evaluate(state, other)


def test_once_fires_a_single_time_and_cooldown_waits_for_the_counter_to_advance():
    state = _state()
    single = once(every(1))
    spaced = cooldown(every(1), 3)
    singles, spaceds = [], []
    for _ in range(7):
        _turns(state, 1)
        singles.append(single.evaluate(state))
        spaceds.append(spaced.evaluate(state))
    assert singles == [True, False, False, False, False, False, False]
    assert spaceds == [True, False, False, True, False, False, True]


def test_triggers_compose_with_and_or_not():
    state = _state()
    _turns(state, 4)
    assert (every(2) & at(4)).evaluate(state)
    assert not (every(2) & at(3)).evaluate(state)
    assert (at(3) | at(4)).evaluate(state)
    assert (~at(3)).evaluate(state)
    assert always().evaluate(state)


def test_a_predicate_trigger_reads_the_state_and_the_event():
    state = _state()
    _turns(state, 2)
    trigger = when(lambda s, e: s.counter("turns") == 2 and e is None, "second turn")
    assert trigger.evaluate(state) and trigger.describe() == "second turn"


def test_edge_memory_is_kept_per_run_so_one_trigger_object_serves_two_runs():
    trigger = metric_at_least("context_tokens_estimate", 10)
    first, second = _state(), _state()
    first.set_metric("context_tokens_estimate", 20)
    second.set_metric("context_tokens_estimate", 20)
    assert trigger.evaluate(first) and trigger.evaluate(second)
    assert not trigger.evaluate(first)


def test_every_part_of_a_conjunction_is_evaluated_so_edge_memory_does_not_go_stale():
    state = _state()
    edge = metric_at_least("context_tokens_estimate", 10)
    gate = at(2)
    combined = gate & edge
    state.set_metric("context_tokens_estimate", 20)
    _turns(state, 1)
    assert not combined.evaluate(state)
    _turns(state, 1)
    assert not combined.evaluate(state)


def test_a_trigger_naming_something_unregistered_is_rejected_when_the_runtime_is_built():
    from agency.plugin_infra import Plugin, llm_egress

    class Bad(Plugin):
        name = "bad"

        @llm_egress(when=every(2, "no_such_counter"))
        def handler(self, context):
            pass

    with pytest.raises(KeyError, match="no_such_counter"):
        PluginRuntime([Bad()], registry=PluginRegistry())

    class BadEvent(Plugin):
        name = "bad_event"

        @llm_egress(when=on_event("no_such_event"))
        def handler(self, context):
            pass

    with pytest.raises(KeyError, match="no_such_event"):
        PluginRuntime([BadEvent()], registry=PluginRegistry())


def test_turn_start_is_the_event_that_moves_the_turn_counters():
    assert TURN_START.name == "turn_start"

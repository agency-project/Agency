"""The cost-optimization plugins together: batching, tool-output compaction, mechanical compaction
and subtask compaction attached to one run, on a long conversation sent one request at a time
through the LLM handler server, the way a harness sends it."""

from __future__ import annotations

import json


from agency.llm.message_store import split_request_envelope
from agency.plugin_infra import PluginRegistry, PluginRuntime
from plugins.cost_optimization.batched_tool_calls import CALLING_RULES, BatchedToolCalls
from plugins.cost_optimization.mechanical_compaction import (
    MechanicalCompaction,
    MechanicalCompactionOptions,
)
from plugins.cost_optimization.subtask_compaction import (
    SUBTASK_COMPACTION_EVENT,
    SubtaskCompaction,
)
from plugins.cost_optimization.tool_output_compaction import ToolOutputCompaction
from tests.engine.host_servers_tests.test_llm_handler_unusable_responses import (
    GOOD_TOOL,
    server_with,
)
from tests.plugin_infra.test_wiring import RecordingBackend
from tests.plugins.cost_optimization.test_mechanical_compaction import (
    constant_models,
    position_models,
)
from tests.plugins.cost_optimization.tool_output_compaction_sample_outputs import (
    numbered,
    pytest_run,
    python_module,
    search_hits,
)
from tests.plugins.cost_optimization.test_subtask_compaction import (
    call_turn,
    conversation,
    edit_turn,
    read_turn,
)

SYSTEM_PROMPT = "\n".join(
    f"Rule {number}: follow convention {number} in this repository." for number in range(60)
)


def history(length: int) -> list:
    """Turns of a coding session: read, search, edit, test, repeated."""
    turns = []
    for number in range(length):
        kind = number % 4
        if kind == 0:
            turns.append(read_turn(number, f"src/module_{number}.py", numbered(python_module())))
        elif kind == 1:
            turns.append(
                call_turn(
                    f"call_search_{number}",
                    "Grep",
                    {"pattern": "compute_total", "path": "src"},
                    search_hits(),
                )
            )
        elif kind == 2:
            turns.append(edit_turn(number))
        else:
            turns.append(
                call_turn(
                    f"call_check_{number}",
                    "Bash",
                    {"command": f"pytest -q tests/test_module_{number}.py"},
                    pytest_run(),
                )
            )
    return turns


def make_stack(*, system_prompt_compaction=True, models=None):
    registry = PluginRegistry()
    registry.events.register(SUBTASK_COMPACTION_EVENT)
    mechanical = MechanicalCompaction(
        MechanicalCompactionOptions(
            reuse_models=models if models is not None else constant_models(0.1, 0.1),
            remaining_calls=(30.0,) * 100,
            write_read_ratio=1.0,
            tool_output_compactor=None,
            compact_system_prompt=system_prompt_compaction,
        )
    )
    subtask = SubtaskCompaction(
        {
            "interval_segments": 3,
            "system_prompt_line_scorer": mechanical.line_scorer()
            if system_prompt_compaction
            else None,
            "remaining_calls": (30.0,) * 100,
            "model_price_table": (1.0, 0.1, 1.25, 5.0),
        }
    )
    plugins = [BatchedToolCalls(), ToolOutputCompaction(), mechanical, subtask]
    server, _ = server_with([[]])
    backend = RecordingBackend([GOOD_TOOL])
    server._backend = backend
    runtime = PluginRuntime(
        plugins, registry=registry, llm_handler_server=server, data_logger=server._data_logger
    )
    server._plugin_runtime = runtime
    runtime.attach()
    return server, backend, runtime


def sent_messages(backend, index=-1):
    return split_request_envelope(backend.requests[index]["messages"])[0]


def size(messages) -> int:
    return len(json.dumps(messages))


def assert_calls_and_results_pair_up(messages):
    """Every tool result answers a tool call before it, and every tool call has its result."""
    open_calls, answered = set(), set()
    for message in messages:
        for block in message["blocks"]:
            if block["type"] == "tool_use":
                open_calls.add(block["id"])
            elif block["type"] == "tool_result":
                assert block["tool_call_id"] in open_calls, "a result whose call was removed"
                answered.add(block["tool_call_id"])
    assert open_calls == answered, f"calls without a result: {sorted(open_calls - answered)}"


def run_session(server, turns):
    for length in range(1, len(turns) + 1):
        server.dispatch({"messages": conversation(*turns[:length], system=SYSTEM_PROMPT)})


def plugin_errors(server):
    return [payload for kind, payload, _ in server._data_logger.events if kind == "plugin_error"]


def test_the_stack_runs_a_long_session_without_a_plugin_error_and_shrinks_the_conversation():
    server, backend, runtime = make_stack()
    turns = history(24)
    run_session(server, turns)
    assert plugin_errors(server) == []
    original = size(conversation(*turns, system=SYSTEM_PROMPT))
    final = size(sent_messages(backend))
    assert final < original * 0.8, (final, original)
    assert runtime.state.counter("turns") == 24


def test_every_request_of_the_session_keeps_calls_and_results_paired():
    server, backend, _runtime = make_stack()
    run_session(server, history(24))
    for index in range(len(backend.requests)):
        assert_calls_and_results_pair_up(sent_messages(backend, index))


def test_the_calling_rules_are_in_the_first_user_message_once_in_every_request():
    server, backend, _runtime = make_stack()
    run_session(server, history(24))
    for index in range(len(backend.requests)):
        user_texts = [
            block["text"]
            for message in sent_messages(backend, index)
            if message["role"] == "user"
            for block in message["blocks"]
            if block["type"] == "text"
        ]
        assert sum(text.count(CALLING_RULES) for text in user_texts) == 1


def test_both_compactions_fire_on_the_session_and_each_leaves_its_record():
    server, _backend, runtime = make_stack()
    run_session(server, history(24))
    mechanical = runtime.state.plugin_run_state("mechanical_compaction")
    subtask = runtime.state.plugin_run_state("subtask_compaction")
    assert mechanical["windows_applied"] >= 1
    assert subtask["compactions"], "subtask compaction never fired"
    applied = [
        payload["plugin"]
        for kind, payload, _ in server._data_logger.events
        if kind == "plugin_applied"
    ]
    assert {"batched_tool_calls", "tool_output_compaction"} <= set(applied)


def test_the_same_conversation_sent_again_is_answered_with_the_same_prompt():
    server, backend, _runtime = make_stack()
    turns = history(24)
    run_session(server, turns)
    final = conversation(*turns, system=SYSTEM_PROMPT)
    server.dispatch({"messages": final})
    server.dispatch({"messages": final})
    assert sent_messages(backend, -1) == sent_messages(backend, -2)


def test_a_request_after_a_compaction_extends_the_prompt_before_it_unless_one_fired():
    """Between two requests the shown conversation only changes where a compaction acted."""
    server, backend, runtime = make_stack()
    turns = history(24)
    previous = None
    stable_extensions = 0
    for length in range(1, len(turns) + 1):
        windows_before = runtime.state.plugin_run_state("mechanical_compaction").get(
            "windows_applied", 0
        )
        subtask_before = len(
            runtime.state.plugin_run_state("subtask_compaction").get("compactions", [])
        )
        server.dispatch({"messages": conversation(*turns[:length], system=SYSTEM_PROMPT)})
        shown = sent_messages(backend)
        acted = (
            runtime.state.plugin_run_state("mechanical_compaction").get("windows_applied", 0)
            != windows_before
            or len(runtime.state.plugin_run_state("subtask_compaction").get("compactions", []))
            != subtask_before
        )
        if previous is not None and not acted:
            assert shown[: len(previous)] == previous, f"the prefix changed at turn {length}"
            stable_extensions += 1
        previous = shown
    assert stable_extensions >= 10


def system_text(messages) -> str:
    return "\n".join(
        block["text"]
        for message in messages
        if message["role"] == "system"
        for block in message["blocks"]
    )


def test_without_system_prompt_compaction_the_system_prompt_is_sent_unchanged():
    server, backend, _runtime = make_stack(system_prompt_compaction=False)
    run_session(server, history(12))
    for index in range(len(backend.requests)):
        assert system_text(sent_messages(backend, index)) == SYSTEM_PROMPT


def test_with_system_prompt_compaction_the_system_prompt_shrinks_and_stays_fixed_afterwards():
    server, backend, _runtime = make_stack(system_prompt_compaction=True, models=position_models())
    run_session(server, history(12))
    first = system_text(sent_messages(backend, 0))
    assert len(first) < len(SYSTEM_PROMPT)
    assert "omitted" in first
    for index in range(1, len(backend.requests)):
        assert system_text(sent_messages(backend, index)) == first

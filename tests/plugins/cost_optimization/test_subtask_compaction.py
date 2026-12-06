"""Subtask compaction: closed segments of the conversation are removed and one summary written by
the harness takes their place, run through the plugin runtime and the LLM handler server with a
scripted backend."""

from __future__ import annotations

import json

import pytest

from agency.llm.message_store import split_request_envelope
from agency.plugin_infra import Plugin, PluginRegistry, PluginRuntime, load_plugin_type, tool_output
from plugins.cost_optimization._subtask_compaction_labels import SUMMARY_HEADER
from plugins.cost_optimization._subtask_compaction_system_prompt import (
    LineScores,
    SystemPromptScoringContext,
)
from plugins.cost_optimization.subtask_compaction import (
    BOUNDARY_KEYS,
    SUBTASK_COMPACTION_EVENT,
    SubtaskCompaction,
    SubtaskCompactionOptions,
)
from tests.engine.host_servers_tests.test_llm_handler_unusable_responses import (
    GOOD_TOOL,
    run_stream,
    server_with,
)
from tests.plugin_infra.test_wiring import Recorder, RecordingBackend

SYSTEM_PROMPT = "You are a coding agent."
TASK = "Fix the failing test in the repository."
PLUGIN_NAME = "subtask_compaction"
PRICE_TABLE = (1.0, 0.1, 1.25, 5.0)


class ShortenChecks(Plugin):
    name = "shorten_checks"

    @tool_output()
    def shorten(self, context):
        if context.original_text.startswith("CHECK_OUTPUT"):
            context.replace_text("SHORTENED_CHECK")


def make_server(options=None, *extra_plugins):
    registry = PluginRegistry()
    registry.events.register(SUBTASK_COMPACTION_EVENT)
    plugin = SubtaskCompaction({"interval_segments": 2, **(options or {})})
    server, _ = server_with([[]])
    backend = RecordingBackend([GOOD_TOOL])
    server._backend = backend
    runtime = PluginRuntime(
        [plugin, *extra_plugins],
        registry=registry,
        llm_handler_server=server,
        data_logger=server._data_logger,
    )
    server._plugin_runtime = runtime
    return server, backend, runtime


def call_turn(call_id, name, arguments, output):
    return [
        {
            "role": "assistant",
            "blocks": [
                {
                    "type": "tool_use",
                    "id": call_id,
                    "name": name,
                    "arguments": json.dumps(arguments),
                }
            ],
        },
        {
            "role": "tool",
            "blocks": [{"type": "tool_result", "tool_call_id": call_id, "text": output}],
        },
    ]


def edit_turn(n):
    arguments = {
        "file_path": f"src/module_{n}.py",
        "old_string": f"old_{n}",
        "new_string": f"new_{n}",
    }
    return call_turn(
        f"call_edit_{n}", "Edit", arguments, f"EDIT_OUTPUT_{n} saved src/module_{n}.py"
    )


def check_turn(n):
    arguments = {"command": f"pytest -q tests/test_module_{n}.py"}
    output = f"CHECK_OUTPUT_{n}\n===== 1 failed, 4 passed in 0.{n}s ====="
    return call_turn(f"call_check_{n}", "Bash", arguments, output)


def read_turn(n, path, output=None, window=None):
    arguments = {"file_path": path, **(window or {})}
    body = output or f"1\tdef function_number_{n}(value):\n2\t    return value"
    return call_turn(f"call_read_{n}", "Read", arguments, body)


def search_turn(n, pattern="compute_total"):
    arguments = {"pattern": pattern, "path": "src"}
    return call_turn(f"call_search_{n}", "Grep", arguments, f"SEARCH_OUTPUT_{n}: src/a.py:3")


def conversation(*turns, system=SYSTEM_PROMPT):
    messages = [
        {"role": "system", "blocks": [{"type": "text", "text": system}]},
        {"role": "user", "blocks": [{"type": "text", "text": TASK}]},
    ]
    for turn in turns:
        messages.extend(turn)
    return messages


def work_session(segments_closed, *, before=()):
    """Turns that close the given number of segments and leave one more edit open."""
    pairs = [turn for n in range(segments_closed) for turn in (edit_turn(n), check_turn(n))]
    return [*before, *pairs, edit_turn(segments_closed)]


def shown(backend, index=-1):
    messages = split_request_envelope(backend.requests[index]["messages"])[0]
    return [(m["role"], [b.get("text") for b in m["blocks"]]) for m in messages]


def shown_texts(backend, index=-1):
    return [text for _role, texts in shown(backend, index) for text in texts]


def summary_of(backend, index=-1):
    found = [t for t in shown_texts(backend, index) if t and t.startswith(SUMMARY_HEADER)]
    assert len(found) == 1, found
    return found[0]


def run_state(runtime):
    return runtime.state.plugin_run_state(PLUGIN_NAME)


# -- when it acts -----------------------------------------------------------------------------


def test_nothing_changes_while_fewer_segments_than_the_interval_have_closed():
    server, backend, runtime = make_server()
    messages = conversation(edit_turn(0), check_turn(0), edit_turn(1))
    server.dispatch({"messages": messages})
    assert server.message_store.message_patch_lookup == {}
    assert SUMMARY_HEADER not in "".join(t or "" for t in shown_texts(backend))
    assert run_state(runtime)["segments_closed"] == 1
    assert run_state(runtime)["boundary_turn"] == -1
    assert run_state(runtime)["compactions"] == []


def test_nothing_changes_while_the_turns_are_no_more_than_the_interval():
    server, _backend, runtime = make_server({"interval_segments": 3})
    server.dispatch({"messages": conversation(edit_turn(0), check_turn(0), edit_turn(1))})
    assert server.message_store.message_patch_lookup == {}
    assert run_state(runtime)["compactions"] == []
    assert run_state(runtime)["segments_closed"] == 0


def test_a_request_with_no_assistant_turn_is_left_alone():
    server, backend, _runtime = make_server()
    server.dispatch({"messages": conversation()})
    assert server.message_store.message_patch_lookup == {}
    assert shown(backend) == [("system", [SYSTEM_PROMPT]), ("user", [TASK])]


def test_the_default_options_are_the_measured_settings():
    options = SubtaskCompactionOptions()
    assert options.interval_segments == 6
    assert options.cooldown_turns == 4
    assert options.exploration == "dropped"
    assert options.re_fetch_commands is True and options.name_index is True
    assert options.system_prompt == "line_score_at_first_compaction"
    assert options.system_prompt_line_scorer is None


# -- what it does -----------------------------------------------------------------------------


def test_closed_segments_are_replaced_by_one_summary_and_the_open_segment_is_kept():
    server, backend, runtime = make_server()
    server.dispatch({"messages": conversation(*work_session(2))})
    texts = shown_texts(backend)
    for removed in ("EDIT_OUTPUT_0", "CHECK_OUTPUT_0", "EDIT_OUTPUT_1", "CHECK_OUTPUT_1"):
        assert not any(t and removed in t for t in texts)
    assert "EDIT_OUTPUT_2 saved src/module_2.py" in texts
    assert [role for role, _ in shown(backend)] == [
        "system",
        "user",
        "assistant",
        "assistant",
        "tool",
    ]
    assert shown(backend)[0] == ("system", [SYSTEM_PROMPT])
    assert shown(backend)[1] == ("user", [TASK])
    assert run_state(runtime)["segments_closed"] == 2


def test_the_summary_lists_the_commands_the_edits_and_the_last_test_result():
    server, backend, _runtime = make_server()
    server.dispatch({"messages": conversation(*work_session(2))})
    summary = summary_of(backend)
    assert summary.startswith(SUMMARY_HEADER)
    assert "Commands run:" in summary
    assert "pytest -q tests/test_module_0.py" in summary
    assert "pytest -q tests/test_module_1.py" in summary
    assert "Edits:" in summary and "src/module_0.py" in summary and "new_1" in summary
    last_test = summary.split("Last test:\n", 1)[1]
    assert "pytest -q tests/test_module_1.py" in last_test
    assert "1 failed, 4 passed" in last_test
    assert "tests/test_module_0.py" not in last_test


def test_the_summary_stands_where_the_first_removed_turn_began():
    server, backend, _runtime = make_server()
    server.dispatch({"messages": conversation(*work_session(2))})
    role, texts = shown(backend)[2]
    assert role == "assistant" and texts[0].startswith(SUMMARY_HEADER)


def test_the_summary_goes_into_a_user_message_of_the_removed_turns_when_there_is_one():
    nudge = {"role": "user", "blocks": [{"type": "text", "text": "keep going"}]}
    server, backend, _runtime = make_server()
    messages = conversation(edit_turn(0), [nudge], check_turn(0), edit_turn(1), check_turn(1))
    messages += edit_turn(2)
    server.dispatch({"messages": messages})
    roles_and_texts = shown(backend)
    summaries = [
        role
        for role, texts in roles_and_texts
        if any(t and t.startswith(SUMMARY_HEADER) for t in texts)
    ]
    assert summaries == ["user"]
    assert not any("keep going" in (t or "") for _role, texts in roles_and_texts for t in texts)


def test_the_summary_is_built_from_the_outputs_as_the_model_was_shown_them():
    server, backend, _runtime = make_server(None, ShortenChecks())
    server.dispatch({"messages": conversation(*work_session(2))})
    last_test = summary_of(backend).split("Last test:\n", 1)[1]
    assert "pytest -q tests/test_module_1.py" in last_test
    assert "1 failed" not in last_test


def test_the_harnesss_own_record_of_the_request_is_not_changed():
    server, _backend, _runtime = make_server()
    server.dispatch({"messages": conversation(*work_session(2))})
    hashes = server._transcript[-1]["harness_message_hashes"]
    recorded = [
        payload.get("text")
        for digest in hashes
        for _hash, payload in server.message_store.payloads(digest)
    ]
    assert "CHECK_OUTPUT_0\n===== 1 failed, 4 passed in 0.0s =====" in recorded
    assert "EDIT_OUTPUT_1 saved src/module_1.py" in recorded
    assert not any(t and t.startswith(SUMMARY_HEADER) for t in recorded)


def test_a_streamed_request_is_compacted_the_same_way():
    server, backend, _runtime = make_server()
    run_stream(server, {"messages": conversation(*work_session(2))})
    assert summary_of(backend).startswith(SUMMARY_HEADER)
    assert "EDIT_OUTPUT_2 saved src/module_2.py" in shown_texts(backend)


def test_the_plugin_is_logged_once_with_the_sizes_and_publishes_its_event():
    recorder = Recorder([PLUGIN_NAME])
    server, _backend, _runtime = make_server(None, recorder)
    server.dispatch({"messages": conversation(*work_session(2))})
    server.dispatch({"messages": conversation(*work_session(2))})
    applied = [
        payload for kind, payload, _label in server._data_logger.events if kind == "plugin_applied"
    ]
    assert len(applied) == 1 and applied[0]["plugin"] == PLUGIN_NAME
    details = applied[0]["details"]
    assert details["turns"] == [0, 4] and details["open_turns"] == 1
    assert details["outputs_removed"] == 4 and details["turns_removed"] == 4
    assert details["chars_after"] < details["chars_before"]
    assert recorder.names() == [PLUGIN_NAME]
    event = recorder.seen[0][1]
    assert event["outputs_removed"] == 4 and event["summary_chars"] == details["summary_chars"]


def test_an_identical_request_sent_again_is_patched_identically():
    server, backend, _runtime = make_server()
    server.dispatch({"messages": conversation(*work_session(2))})
    server.dispatch({"messages": conversation(*work_session(2))})
    assert shown(backend, 0) == shown(backend, 1)


# -- exploration, re-fetch commands and the name index ------------------------------------------


def exploration_session():
    alpha = "1\tdef compute_total(items):\n2\t    return sum(items)\n3\t# compute_total again"
    return [
        read_turn(0, "src/alpha.py", alpha, {"offset": 10, "limit": 20}),
        search_turn(1),
        edit_turn(0),
        check_turn(0),
        edit_turn(1),
        check_turn(1),
        edit_turn(2),
    ]


def test_exploration_outputs_are_removed_with_commands_that_bring_them_back():
    server, backend, _runtime = make_server({"interval_segments": 3})
    server.dispatch({"messages": conversation(*exploration_session())})
    summary = summary_of(backend)
    assert not any(t and "SEARCH_OUTPUT_1" in t for t in shown_texts(backend))
    assert not any(t and "def compute_total" in t for t in shown_texts(backend))
    assert "To see a removed output again, run:" in summary
    assert "Read src/alpha.py offset 10 limit 20" in summary
    assert '{"pattern": "compute_total", "path": "src"}' in summary


def test_the_name_index_names_paths_and_definitions_of_the_removed_outputs():
    server, backend, _runtime = make_server({"interval_segments": 3})
    server.dispatch({"messages": conversation(*exploration_session())})
    names = summary_of(backend).split("Names in the removed outputs: ", 1)[1].split()
    assert "compute_total" in names and "src/a.py" in names and "src/module_0.py" in names


def test_the_re_fetch_commands_and_the_name_index_can_be_turned_off():
    options = {"interval_segments": 3, "re_fetch_commands": False, "name_index": False}
    server, backend, _runtime = make_server(options)
    server.dispatch({"messages": conversation(*exploration_session())})
    summary = summary_of(backend)
    assert "To see a removed output again" not in summary
    assert "Names in the removed outputs" not in summary


def test_kept_exploration_leaves_the_outputs_of_exploration_turns_whole():
    server, backend, _runtime = make_server({"interval_segments": 3, "exploration": "kept"})
    server.dispatch({"messages": conversation(*exploration_session())})
    texts = shown_texts(backend)
    assert any(t and "def compute_total" in t for t in texts)
    assert "SEARCH_OUTPUT_1: src/a.py:3" in texts
    assert not any(t and "EDIT_OUTPUT_0" in t for t in texts)
    assert "To see a removed output again" not in summary_of(backend)


def test_the_latest_read_of_each_file_is_kept_and_earlier_reads_are_removed():
    turns = [
        read_turn(0, "src/alpha.py", "1\tdef first_version_marker():\n2\t    pass"),
        read_turn(1, "src/alpha.py", "1\tdef second_version_marker():\n2\t    pass"),
        read_turn(2, "src/beta.py", "1\tdef beta_version_marker():\n2\t    pass"),
        edit_turn(0),
        check_turn(0),
        edit_turn(1),
        check_turn(1),
        edit_turn(2),
    ]
    options = {"interval_segments": 3, "exploration": "latest_read_per_file"}
    server, backend, _runtime = make_server(options)
    server.dispatch({"messages": conversation(*turns)})
    joined = "\n".join(t or "" for t in shown_texts(backend))
    assert "first_version_marker" not in joined.replace(summary_of(backend), "")
    assert "second_version_marker" in joined and "beta_version_marker" in joined


# -- over a run -------------------------------------------------------------------------------


def test_turns_made_final_are_not_compacted_again_and_the_next_compaction_sees_only_newer_turns():
    server, backend, runtime = make_server()
    first_request = conversation(*work_session(2))
    server.dispatch({"messages": first_request})
    later = [
        *work_session(2),
        check_turn(2),
        edit_turn(3),
        check_turn(3),
        edit_turn(4),
        check_turn(4),
        edit_turn(5),
    ]
    server.dispatch({"messages": conversation(*later)})
    texts = shown_texts(backend)
    assert "EDIT_OUTPUT_2 saved src/module_2.py" in texts
    assert not any(t and "CHECK_OUTPUT_3" in t for t in texts)
    assert "EDIT_OUTPUT_5 saved src/module_5.py" in texts
    summaries = [t for t in texts if t and t.startswith(SUMMARY_HEADER)]
    assert len(summaries) == 2
    assert "module_0.py" in summaries[0] and "module_3.py" not in summaries[0]
    assert "module_3.py" in summaries[1] and "module_0.py" not in summaries[1]
    state = run_state(runtime)
    assert len(state["compactions"]) == 2
    assert state["compactions"][1]["removed_turn_indexes"] == [5, 6, 7, 8, 9]
    assert state["boundary_turn"] == 10


def test_the_boundary_data_a_later_layer_reads_is_left_in_the_plugin_run_state():
    server, _backend, runtime = make_server()
    server.dispatch({"messages": conversation(*work_session(2))})
    state = run_state(runtime)
    assert set(BOUNDARY_KEYS) <= set(state)
    hashes = server._transcript[-1]["harness_message_hashes"]
    assistant_blocks = {
        block_hash
        for digest in hashes
        if server.message_store.role(digest) == "assistant"
        for block_hash, _payload in server.message_store.payloads(digest)
    }
    assert state["final_turn_first_message_blocks"] == assistant_blocks
    assert state["boundary_turn"] == 4
    record = state["compactions"][0]
    assert record["open_turn_indexes"] == [4]
    assert record["removed_turn_indexes"] == [0, 1, 2, 3]
    assert record["removed_call_ids"] == [
        "call_edit_0",
        "call_check_0",
        "call_edit_1",
        "call_check_1",
    ]
    assert record["host_block"] in server.message_store.message_patch_lookup


def test_a_block_that_stands_in_a_turn_that_stays_is_not_removed():
    server, backend, _runtime = make_server()
    repeated = edit_turn(0)
    messages = conversation(repeated, check_turn(0), edit_turn(1), check_turn(1), repeated)
    server.dispatch({"messages": messages})
    assert shown_texts(backend).count("EDIT_OUTPUT_0 saved src/module_0.py") == 2
    assert not any(t and "CHECK_OUTPUT_1" in t for t in shown_texts(backend))


def test_a_compaction_with_no_block_to_carry_the_summary_is_skipped_and_remembered():
    server, backend, runtime = make_server()
    pair = [edit_turn(0), check_turn(0)]
    server.dispatch({"messages": conversation(*pair, *pair, *pair, edit_turn(0))})
    assert server.message_store.message_patch_lookup == {}
    assert SUMMARY_HEADER not in "".join(t or "" for t in shown_texts(backend))
    assert run_state(runtime)["cooldown"]
    assert run_state(runtime)["compactions"] == []


# -- the other trigger ------------------------------------------------------------------------


def test_the_token_and_turn_trigger_acts_without_a_segment_count():
    options = {"interval_segments": 0, "interval_tokens": 1_000_000, "interval_steps": 3}
    server, backend, _runtime = make_server(options)
    server.dispatch({"messages": conversation(edit_turn(0), check_turn(0))})
    assert server.message_store.message_patch_lookup == {}
    server.dispatch({"messages": conversation(edit_turn(0), check_turn(0), edit_turn(1))})
    texts = shown_texts(backend)
    assert not any(t and "EDIT_OUTPUT_0" in t for t in texts)
    assert "EDIT_OUTPUT_1 saved src/module_1.py" in texts


def test_the_token_trigger_acts_when_the_turns_hold_enough_text():
    options = {"interval_segments": 0, "interval_tokens": 1, "interval_steps": 1000}
    server, backend, _runtime = make_server(options)
    server.dispatch({"messages": conversation(edit_turn(0), check_turn(0), edit_turn(1))})
    assert not any(t and "EDIT_OUTPUT_0" in t for t in shown_texts(backend))


# -- the system prompt ------------------------------------------------------------------------

KEPT_LINES = [f"Rule {n}: always follow the rule number {n} of the guide." for n in range(10)]
SKIPPABLE_LINES = [
    f"Background detail {n}: the history of the project, line {n}." for n in range(20)
]
LONG_SYSTEM_PROMPT = "\n".join([*KEPT_LINES, *SKIPPABLE_LINES])


class RecordingScorer:
    def __init__(self):
        self.calls = []

    def __call__(self, lines, context):
        self.calls.append((list(lines), context))
        probabilities = [0.9] * len(KEPT_LINES) + [0.01] * len(SKIPPABLE_LINES)
        return LineScores(probabilities, lambda probability: probability)


def scoring_options(scorer, **more):
    return {
        "system_prompt_line_scorer": scorer,
        "remaining_calls": (20.0,),
        "model_price_table": PRICE_TABLE,
        **more,
    }


def test_the_system_prompt_is_left_alone_with_no_line_scorer():
    server, backend, _runtime = make_server()
    server.dispatch({"messages": conversation(*work_session(2), system=LONG_SYSTEM_PROMPT)})
    assert shown(backend)[0] == ("system", [LONG_SYSTEM_PROMPT])


def test_the_first_compaction_removes_the_lines_the_scorer_finds_unlikely_to_be_needed():
    scorer = RecordingScorer()
    server, backend, runtime = make_server(scoring_options(scorer))
    server.dispatch({"messages": conversation(*work_session(2), system=LONG_SYSTEM_PROMPT)})
    role, texts = shown(backend)[0]
    assert role == "system"
    assert texts == ["\n".join([*KEPT_LINES, "[lines 11-30 omitted]"])]
    lines, context = scorer.calls[0]
    assert lines == LONG_SYSTEM_PROMPT.splitlines()
    assert context == SystemPromptScoringContext("system_prompt.md", context.task_text, 5, 20.0)
    assert TASK in context.task_text
    report = run_state(runtime)["compactions"][0]["system_prompt"]
    assert report["lines_removed"] == 20 and report["chars_after"] < report["chars_before"]


def test_the_system_prompt_is_scored_once_and_never_again_after_the_first_compaction():
    scorer = RecordingScorer()
    server, backend, _runtime = make_server(scoring_options(scorer))
    server.dispatch({"messages": conversation(*work_session(2), system=LONG_SYSTEM_PROMPT)})
    later = [*work_session(2), check_turn(2), edit_turn(3), check_turn(3), edit_turn(4)]
    later += [check_turn(4), edit_turn(5)]
    server.dispatch({"messages": conversation(*later, system=LONG_SYSTEM_PROMPT)})
    assert len(scorer.calls) == 1
    assert shown(backend)[0][1] == ["\n".join([*KEPT_LINES, "[lines 11-30 omitted]"])]


def test_the_removed_system_prompt_lines_can_leave_no_marker():
    server, backend, _runtime = make_server(scoring_options(RecordingScorer(), markers=False))
    server.dispatch({"messages": conversation(*work_session(2), system=LONG_SYSTEM_PROMPT)})
    assert shown(backend)[0][1] == ["\n".join(KEPT_LINES)]


def test_the_system_prompt_mode_untouched_ignores_a_given_scorer():
    scorer = RecordingScorer()
    options = scoring_options(scorer, system_prompt="untouched")
    server, backend, _runtime = make_server(options)
    server.dispatch({"messages": conversation(*work_session(2), system=LONG_SYSTEM_PROMPT)})
    assert shown(backend)[0] == ("system", [LONG_SYSTEM_PROMPT])
    assert scorer.calls == []


def test_a_system_prompt_whose_removal_does_not_pay_is_kept_whole():
    class Unsure(RecordingScorer):
        def __call__(self, lines, context):
            return LineScores([0.9] * len(lines), lambda probability: probability)

    server, backend, _runtime = make_server(scoring_options(Unsure()))
    server.dispatch({"messages": conversation(*work_session(2), system=LONG_SYSTEM_PROMPT)})
    assert shown(backend)[0] == ("system", [LONG_SYSTEM_PROMPT])
    assert "system_prompt" not in run_state(server._plugin_runtime)["compactions"][0]


# -- options and loading ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "options, message",
    [
        ({"interval_segments": -1}, "negative"),
        ({"interval_segments": 0}, "interval_segments > 0"),
        ({"interval_segments": 0, "interval_tokens": 5}, "interval_segments > 0"),
        ({"exploration": "all"}, "exploration"),
        ({"system_prompt": "everything"}, "system_prompt"),
        ({"system_prompt_line_scorer": lambda lines, context: None}, "remaining_calls"),
        (
            {
                "system_prompt_line_scorer": lambda lines, context: None,
                "remaining_calls": (1.0,),
                "model_price_table": (1.0, 2.0),
            },
            "model_price_table",
        ),
    ],
)
def test_options_are_checked_when_the_plugin_is_built(options, message):
    with pytest.raises(ValueError, match=message):
        SubtaskCompaction(options)


def test_the_plugin_is_found_by_import_reference_and_by_file_reference():
    by_import = PluginRegistry().create(
        "plugins.cost_optimization.subtask_compaction:SubtaskCompaction"
    )
    by_file = load_plugin_type("plugins/cost_optimization/subtask_compaction.py:SubtaskCompaction")
    assert type(by_import) is SubtaskCompaction
    assert by_file.__name__ == "SubtaskCompaction" and by_file.name == PLUGIN_NAME


def test_a_plugin_loaded_by_file_reference_compacts_like_the_imported_one():
    by_file = load_plugin_type("plugins/cost_optimization/subtask_compaction.py:SubtaskCompaction")
    registry = PluginRegistry()
    server, _ = server_with([[]])
    backend = RecordingBackend([GOOD_TOOL])
    server._backend = backend
    runtime = PluginRuntime(
        [by_file({"interval_segments": 2})],
        registry=registry,
        llm_handler_server=server,
        data_logger=server._data_logger,
    )
    server._plugin_runtime = runtime
    server.dispatch({"messages": conversation(*work_session(2))})
    assert summary_of(backend).startswith(SUMMARY_HEADER)
    assert "EDIT_OUTPUT_2 saved src/module_2.py" in shown_texts(backend)


def test_the_patches_are_withdrawn_when_the_run_detaches():
    server, backend, runtime = make_server()
    runtime.attach()
    server.dispatch({"messages": conversation(*work_session(2))})
    assert server.message_store.message_patch_lookup
    runtime.detach()
    assert server.message_store.message_patch_lookup == {}
    hashes = server._transcript[-1]["harness_message_hashes"]
    texts = [
        block.get("text")
        for message in server.message_store.materialize(hashes)
        for block in message["blocks"]
    ]
    assert "CHECK_OUTPUT_0\n===== 1 failed, 4 passed in 0.0s =====" in texts

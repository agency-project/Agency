"""Batched tool calls: the calling rules end the first user message, on every harness."""

from __future__ import annotations

import pytest

from agency.llm.message_store import split_request_envelope, with_tool_schema
from agency.plugin_infra import Plugin, PluginRegistry, PluginRuntime, load_plugin_type
from plugins.cost_optimization.plugin_batched_tool_calls import (
    CALLING_RULES,
    BatchedToolCalls,
    BatchedToolCallsOptions,
)
from tests.engine.host_servers_tests.test_llm_handler_unusable_responses import (
    GOOD_TEXT,
    GOOD_TOOL,
    end,
    run_stream,
    server_with,
    tool,
)
from tests.plugin_infra.test_wiring import RecordingBackend
from tests.product_space import EXTERNAL_HARNESSES

VERBATIM_RULES = (
    "Calling tools:\n"
    "- Batch as many independent parallel tool calls as you can: make every call you need whose "
    "arguments you can write now, without seeing the output of the others, in the same turn, as "
    "several tool calls in one response. Examples are reading several files, searching for "
    "several names, and running one check while printing a value. Make a call in a later turn "
    "only when it needs the output of an earlier one, such as editing a file you have just read, "
    "or running a check after the edit it verifies.\n"
    "- Think what you need to know next, and ask for all of it in one turn. Don't add a call you "
    "don't need: one call is fine when you have only one thing to do."
)
TASK = "Fix the failing test in the repository."


def make_server(plugin=None, harness="claude_code", script=GOOD_TOOL):
    server, _ = server_with([[]])
    backend = RecordingBackend([script])
    server._backend = backend
    runtime = PluginRuntime(
        [plugin or BatchedToolCalls()],
        registry=PluginRegistry(),
        harness=harness,
        llm_handler_server=server,
        data_logger=server._data_logger,
    )
    server._plugin_runtime = runtime
    return server, backend, runtime


def text_block(text):
    return {"type": "text", "text": text}


def rows_of(server, handler):
    """The plugin_applied rows of the plugin's handler *handler*, oldest first."""
    return [
        payload
        for kind, payload, _label in server._data_logger.events
        if kind == "plugin_applied" and payload["handler"] == f"batched_tool_calls.{handler}"
    ]


def several_calls(*names):
    calls = [
        tool('{"x": 1}', call_id=f"call_{number}", name=name, index=number)
        for number, name in enumerate(names)
    ]
    return [*calls, *end("tool_calls", {"prompt_tokens": 9, "completion_tokens": 3})]


def first_request(task=TASK):
    return [
        {"role": "system", "blocks": [text_block("You are a coding agent.")]},
        {"role": "user", "blocks": [text_block(task)]},
    ]


def later_request(task=TASK):
    return [
        *first_request(task),
        {
            "role": "assistant",
            "blocks": [
                {"type": "tool_use", "id": "call_1", "name": "Bash", "arguments": '{"c": "ls"}'}
            ],
        },
        {
            "role": "tool",
            "blocks": [{"type": "tool_result", "tool_call_id": "call_1", "text": "a.py b.py"}],
        },
        {"role": "user", "blocks": [text_block("keep going")]},
    ]


def sent_messages(backend, index=-1):
    return split_request_envelope(backend.requests[index]["messages"])[0]


def texts(message):
    return [block.get("text") for block in message["blocks"]]


# -- the text ---------------------------------------------------------------------------------


def test_the_calling_rules_are_the_measured_text_word_for_word():
    assert CALLING_RULES == VERBATIM_RULES
    assert BatchedToolCallsOptions().rules == VERBATIM_RULES


# -- where the rules go -----------------------------------------------------------------------


@pytest.mark.parametrize("harness", EXTERNAL_HARNESSES)
def test_a_cli_harness_gets_the_rules_as_a_new_block_ending_its_first_user_message(harness):
    server, backend, _runtime = make_server(harness=harness)
    server.dispatch({"messages": first_request()})
    system, user = sent_messages(backend)
    assert texts(system) == ["You are a coding agent."]
    assert texts(user) == [TASK, VERBATIM_RULES]


def test_the_native_harness_gets_the_rules_in_the_text_of_its_task_message():
    server, backend, _runtime = make_server(harness="native")
    server.dispatch({"messages": first_request()})
    system, user = sent_messages(backend)
    assert texts(system) == ["You are a coding agent."]
    assert texts(user) == [f"{TASK}\n\n{VERBATIM_RULES}"]


def test_the_rules_end_the_first_user_message_even_when_a_cli_puts_blocks_before_the_task():
    server, backend, _runtime = make_server()
    messages = [
        {"role": "system", "blocks": [text_block("system")]},
        {
            "role": "user",
            "blocks": [text_block("<system-reminder>context</system-reminder>"), text_block(TASK)],
        },
    ]
    server.dispatch({"messages": messages})
    assert texts(sent_messages(backend)[1]) == [
        "<system-reminder>context</system-reminder>",
        TASK,
        VERBATIM_RULES,
    ]


def test_only_the_first_user_message_gets_the_rules_and_system_and_developer_messages_do_not():
    server, backend, _runtime = make_server()
    messages = [
        {"role": "system", "blocks": [text_block("system")]},
        {"role": "developer", "blocks": [text_block("developer notes")]},
        {"role": "user", "blocks": [text_block("first")]},
        {"role": "assistant", "blocks": [text_block("ok")]},
        {"role": "user", "blocks": [text_block("second")]},
    ]
    server.dispatch({"messages": messages})
    sent = sent_messages(backend)
    assert [texts(message) for message in sent] == [
        ["system"],
        ["developer notes"],
        ["first", VERBATIM_RULES],
        ["ok"],
        ["second"],
    ]


def test_a_request_with_no_user_message_is_left_alone():
    server, backend, runtime = make_server()
    server.dispatch({"messages": [{"role": "system", "blocks": [text_block("only system")]}]})
    assert [texts(message) for message in sent_messages(backend)] == [["only system"]]
    assert server.message_store.message_patch_lookup == {}
    assert rows_of(server, "add_calling_rules") == []


# -- over a run -------------------------------------------------------------------------------


def test_the_rules_stay_where_they_were_put_on_every_later_request_and_appear_once():
    server, backend, _runtime = make_server()
    server.dispatch({"messages": first_request()})
    server.dispatch({"messages": later_request()})
    server.dispatch({"messages": later_request()})
    first_user_message = [texts(sent_messages(backend, i)[1]) for i in range(3)]
    assert first_user_message == [[TASK, VERBATIM_RULES]] * 3
    everything = [text for i in range(3) for m in sent_messages(backend, i) for text in texts(m)]
    assert everything.count(VERBATIM_RULES) == 3  # once per request


def test_later_messages_and_tool_results_are_untouched():
    server, backend, _runtime = make_server()
    server.dispatch({"messages": first_request()})
    server.dispatch({"messages": later_request()})
    assert [texts(message) for message in sent_messages(backend)[2:]] == [
        [None],
        ["a.py b.py"],
        ["keep going"],
    ]


def test_the_harnesss_own_record_of_the_request_is_not_changed():
    server, _backend, _runtime = make_server()
    server.dispatch({"messages": first_request()})
    hashes = server._transcript[-1]["harness_message_hashes"]
    recorded = [
        payload.get("text")
        for digest in hashes
        for _hash, payload in server.message_store.payloads(digest)
    ]
    assert recorded == ["You are a coding agent.", TASK]


def test_a_cli_that_adds_a_block_to_its_first_message_later_still_gets_the_rules_once():
    server, backend, _runtime = make_server()
    server.dispatch({"messages": first_request()})
    changed = first_request()
    changed[1]["blocks"].append(text_block("<system-reminder>added later</system-reminder>"))
    server.dispatch({"messages": changed})
    sent = [text for text in texts(sent_messages(backend)[1])]
    assert sent.count(VERBATIM_RULES) == 1
    assert sent[0] == TASK and "<system-reminder>added later</system-reminder>" in sent


def test_the_rules_are_logged_once_when_they_were_added_and_not_again():
    server, _backend, runtime = make_server()
    server.dispatch({"messages": first_request()})
    server.dispatch({"messages": later_request()})
    applied = rows_of(server, "add_calling_rules")
    assert len(applied) == 1
    assert applied[0]["plugin"] == "batched_tool_calls"
    assert applied[0]["details"]["message_index"] == 1


# -- the tool calls the model made -------------------------------------------------------------


def test_a_response_with_several_tool_calls_is_logged_as_batched_with_the_names_in_call_order():
    server, _backend, _runtime = make_server(script=several_calls("Read", "Grep", "Read"))
    server.dispatch({"messages": first_request()})
    (row,) = rows_of(server, "record_tool_calls")
    assert row["point"] == "llm_ingress"
    assert row["details"]["tools"] == ["Read", "Grep", "Read"]
    assert row["details"]["tool_call_count"] == 3
    assert row["details"]["batched"] is True
    assert row["patch_count"] == 0


def test_a_response_with_one_tool_call_is_not_logged():
    server, _backend, _runtime = make_server(script=several_calls("Bash"))
    server.dispatch({"messages": first_request()})
    assert rows_of(server, "record_tool_calls") == []


def test_a_response_with_one_tool_call_is_logged_as_not_batched_when_asked_for():
    plugin = BatchedToolCalls({"log_single_calls": True})
    server, _backend, _runtime = make_server(plugin, script=several_calls("Bash"))
    server.dispatch({"messages": first_request()})
    (row,) = rows_of(server, "record_tool_calls")
    assert row["details"]["tools"] == ["Bash"]
    assert row["details"]["tool_call_count"] == 1
    assert row["details"]["batched"] is False


def test_every_response_with_batched_calls_is_logged_in_its_turn():
    server, _backend, _runtime = make_server(script=several_calls("Read", "Grep"))
    server.dispatch({"messages": first_request()})
    server.dispatch({"messages": later_request()})
    assert [row["details"]["batched"] for row in rows_of(server, "record_tool_calls")] == [
        True,
        True,
    ]


def test_a_response_with_no_tool_call_is_not_logged():
    server, _backend, _runtime = make_server(script=GOOD_TEXT)
    server.dispatch({"messages": first_request()})
    assert rows_of(server, "record_tool_calls") == []


def test_logging_the_tool_calls_leaves_the_response_the_model_gave_unchanged():
    script = several_calls("Read", "Grep")
    with_plugin, _backend, _runtime = make_server(script=script)
    without_plugin, _backend, runtime = make_server(script=script)
    runtime.remove_plugin("batched_tool_calls")
    delivered = with_plugin.dispatch({"messages": first_request()})["message"]["blocks"]
    original = without_plugin.dispatch({"messages": first_request()})["message"]["blocks"]
    for block in (*delivered, *original):
        block.pop("ttft_ms", None)
    assert delivered == original


def test_a_request_agency_makes_itself_is_not_logged_as_tool_calls():
    server, _backend, _runtime = make_server(script=several_calls("Read", "Grep"))
    server.dispatch_internal(with_tool_schema(first_request()), [], kind="plugin_summary")
    assert rows_of(server, "record_tool_calls") == []


def test_a_streamed_request_is_patched_the_same_way():
    server, backend, _runtime = make_server()
    run_stream(server, {"messages": first_request()})
    assert texts(sent_messages(backend)[1]) == [TASK, VERBATIM_RULES]


def test_a_request_agency_makes_itself_carries_the_rules_the_run_already_has():
    server, backend, runtime = make_server()
    request = with_tool_schema(first_request())
    server.dispatch({"messages": request})
    server.dispatch_internal(request, [], kind="plugin_summary")
    assert texts(sent_messages(backend)[1]) == [TASK, VERBATIM_RULES]
    assert runtime.state.counter("turns") == 1


def test_the_patch_is_withdrawn_when_the_run_detaches():
    server, _backend, runtime = make_server()
    runtime.attach()
    server.dispatch({"messages": first_request()})
    hashes = server._transcript[-1]["harness_message_hashes"]
    shown = lambda: [texts(m) for m in server.message_store.materialize(hashes)]  # noqa: E731
    assert shown()[1] == [TASK, VERBATIM_RULES]
    runtime.detach()
    assert server.message_store.message_patch_lookup == {}
    assert shown()[1] == [TASK]


def test_a_plugin_added_in_the_middle_of_a_run_patches_the_requests_after_it():
    server, backend, runtime = make_server()
    runtime.remove_plugin("batched_tool_calls")
    server.dispatch({"messages": first_request()})
    assert texts(sent_messages(backend)[1]) == [TASK]
    runtime.add_plugin(BatchedToolCalls())
    server.dispatch({"messages": later_request()})
    assert texts(sent_messages(backend)[1]) == [TASK, VERBATIM_RULES]


# -- options ----------------------------------------------------------------------------------


def test_join_text_places_the_rules_in_the_text_for_any_harness():
    plugin = BatchedToolCalls({"placement": "join_text"})
    server, backend, _runtime = make_server(plugin, harness="claude_code")
    server.dispatch({"messages": first_request()})
    assert texts(sent_messages(backend)[1]) == [f"{TASK}\n\n{VERBATIM_RULES}"]


def test_new_block_places_the_rules_in_a_block_for_any_harness():
    plugin = BatchedToolCalls({"placement": "new_block"})
    server, backend, _runtime = make_server(plugin, harness="native")
    server.dispatch({"messages": first_request()})
    assert texts(sent_messages(backend)[1]) == [TASK, VERBATIM_RULES]


def test_joining_falls_back_to_a_new_block_when_the_last_block_is_not_one_text():
    plugin = BatchedToolCalls({"placement": "join_text"})
    server, backend, _runtime = make_server(plugin)
    messages = first_request()
    messages[1]["blocks"].append({"type": "image", "source": "attachment"})
    server.dispatch({"messages": messages})
    blocks = sent_messages(backend)[1]["blocks"]
    assert [block["type"] for block in blocks] == ["text", "image", "text"]
    assert blocks[-1]["text"] == VERBATIM_RULES


def test_the_rules_text_can_be_replaced():
    plugin = BatchedToolCalls({"rules": "Batch your calls."})
    server, backend, _runtime = make_server(plugin)
    server.dispatch({"messages": first_request()})
    assert texts(sent_messages(backend)[1]) == [TASK, "Batch your calls."]


def test_options_are_checked_when_the_plugin_is_built():
    with pytest.raises(ValueError, match="placement"):
        BatchedToolCalls({"placement": "somewhere"})
    with pytest.raises(ValueError, match="rules"):
        BatchedToolCalls({"rules": ""})


# -- naming the plugin ------------------------------------------------------------------------


def test_the_plugin_is_found_by_import_reference_and_by_file_reference():
    by_import = PluginRegistry().create(
        "plugins.cost_optimization.plugin_batched_tool_calls:BatchedToolCalls"
    )
    by_file = load_plugin_type(
        "plugins/cost_optimization/plugin_batched_tool_calls.py:BatchedToolCalls"
    )
    assert type(by_import) is BatchedToolCalls
    assert by_file.__name__ == "BatchedToolCalls" and by_file.name == "batched_tool_calls"
    assert issubclass(by_file, Plugin)

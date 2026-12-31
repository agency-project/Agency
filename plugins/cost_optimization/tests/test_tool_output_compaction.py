"""Tool output compaction: the rule library gives the measured results, and the plugin applies them
to the tool results of a run, once each, as message patches."""

from __future__ import annotations

import json
import logging
import re
import shutil
import sys
from pathlib import Path

import pytest

import plugins.cost_optimization.plugin_tool_output_compaction as plugin_module
from agency.llm.message_store import split_request_envelope, with_tool_schema
from agency.plugin_infra import PluginRegistry, PluginRuntime, load_plugin_type
from plugins.cost_optimization._tool_output_compaction import (
    ORDER,
    REGISTRY,
    Ctx,
    classify,
    compact_text,
    pipeline,
)
from plugins.cost_optimization._tool_output_compaction.structured import (
    JSON_COMPACTION_HEADER,
    YAML_COMPACTION_HEADER,
)
from plugins.cost_optimization.plugin_tool_output_compaction import (
    TECHNIQUE_OPTIONS,
    POINTERS_KEY,
    ToolOutputCompaction,
    ToolOutputCompactionOptions,
    command_of,
    rewrap,
    unwrap,
)
from tests.engine.host_servers_tests.test_llm_handler_unusable_responses import (
    GOOD_TOOL,
    run_stream,
    server_with,
)
from tests.plugin_infra.test_wiring import RecordingBackend
from plugins.cost_optimization.tests import tool_output_compaction_sample_outputs as samples

EXPECTED_RESULTS = json.loads(
    (Path(__file__).parent / "tool_output_compaction_expected_results.json").read_text()
)
TASK = "Make the checkout tests pass."
PYTEST_COMMAND = "python -m pytest tests -x"
POINTER = re.compile(r"\[same (\d+) lines as output #(\d+)(?: \(.*?\))?, lines (\d+)-(\d+)\]")

CASES = {case["name"]: case for case in samples.golden_cases()}


# -- the rule library: results of the measured implementation ----------------------------------


def library_context(case: dict, kind: str) -> Ctx:
    prior = [
        {"tool": tool, "command": command, "kind": classify(tool, command, text), "text": text}
        for tool, command, text in case["earlier"]
    ]
    return Ctx(
        tool=case["tool"],
        command=case["command"],
        kind=kind,
        prior=prior,
    )


@pytest.mark.parametrize("name", sorted(CASES))
def test_each_case_gives_the_text_and_techniques_of_the_measured_implementation(name):
    case = CASES[name]
    expected = EXPECTED_RESULTS[name]
    kind = classify(case["tool"], case["command"], case["text"])
    assert kind == expected["kind"]
    result = compact_text(case["text"], library_context(case, kind))
    assert result.applied == expected["applied"]
    assert result.text == expected["text"]
    assert not result.failures


def test_the_golden_cases_exercise_most_of_the_techniques():
    fired = {technique for name in CASES for technique in EXPECTED_RESULTS[name]["applied"]}
    assert fired >= {"M2", "M3", "M4"}


def test_compaction_never_makes_a_text_longer():
    for name, case in CASES.items():
        kind = classify(case["tool"], case["command"], case["text"])
        result = compact_text(case["text"], library_context(case, kind))
        assert len(result.text) <= len(case["text"]), name


def test_the_pipeline_runs_the_measured_technique_set():
    assert ORDER == ["M1", "M2", "M3", "M4"]
    assert set(REGISTRY) == set(ORDER)


def test_a_technique_that_raises_is_skipped_and_reported_and_the_others_still_apply(monkeypatch):
    def broken(text, ctx):
        raise RuntimeError("boom")

    monkeypatch.setattr(REGISTRY["M2"], "fn", broken)
    case = CASES["pytest_second_run"]
    kind = classify(case["tool"], case["command"], case["text"])
    result = compact_text(case["text"], library_context(case, kind))
    assert result.failures == [("M2", "RuntimeError: boom")]
    assert result.applied == ["M4"]
    assert len(result.text) < len(case["text"])


def test_a_technique_step_that_does_not_shorten_the_text_is_discarded(monkeypatch):
    monkeypatch.setattr(REGISTRY["M1"], "fn", lambda text, ctx: text + " padding")
    case = CASES["pytest_failure"]
    kind = classify(case["tool"], case["command"], case["text"])
    others = tuple(key for key in ORDER if key != "M1")
    result = compact_text(case["text"], library_context(case, kind), skip=others)
    assert result.applied == []
    assert result.text == case["text"]


def test_a_step_is_kept_only_if_it_saves_more_than_the_threshold(monkeypatch):
    case = CASES["pytest_failure"]
    context = library_context(case, classify(case["tool"], case["command"], case["text"]))
    monkeypatch.setattr(pipeline, "CHARACTERS_SAVED_THRESHOLD", len(case["text"]))
    assert compact_text(case["text"], context).applied == []


def test_techniques_are_gated_by_the_kind_of_output():
    text = samples.search_hits()
    assert (
        "M3"
        in compact_text(text, Ctx(tool="bash", command="grep -rn x", kind="search hits")).applied
    )
    assert (
        "M3" not in compact_text(text, Ctx(tool="bash", command="grep -rn x", kind="table")).applied
    )


def test_a_failing_test_run_keeps_what_the_model_needs_to_fix_it():
    case = CASES["pytest_failure"]
    kind = classify(case["tool"], case["command"], case["text"])
    text = compact_text(case["text"], library_context(case, kind)).text
    for needed in (
        "E       assert 14.5 == 15.0",
        "tests/test_orders.py:41: AssertionError",
        "FAILED tests/test_orders.py::test_checkout_total - assert 14.5 == 15.0",
        "1 failed, 240 passed in 14.82s",
    ):
        assert needed in text
    assert "test_case_100 PASSED" not in text
    assert len(text) < len(case["text"]) / 10


def test_a_long_json_array_becomes_one_header_and_a_row_for_every_entry():
    case = CASES["json_records"]
    kind = classify(case["tool"], case["command"], case["text"])
    text = compact_text(case["text"], library_context(case, kind)).text
    assert text.startswith(f"{JSON_COMPACTION_HEADER}\n@rows[120]{{")
    assert all(f"customer{i}@example.com" in text for i in range(120))
    assert len(text) < len(case["text"]) / 2


@pytest.mark.parametrize("name", ["file_read_numbered", "file_read_plain"])
def test_a_code_read_is_left_as_it_is(name):
    case = CASES[name]
    kind = classify(case["tool"], case["command"], case["text"])
    assert compact_text(case["text"], library_context(case, kind)).text == case["text"]


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ({"command": "ls -la"}, "ls -la"),
        ({"cmd": ["git", "status"]}, "git status"),
        ({"file_path": "/w/a.py", "limit": 10}, "/w/a.py"),
        ({"pattern": "fetch_order"}, "fetch_order"),
        ({"url": "https://example.com"}, "https://example.com"),
        ({"other": 1}, '{"other": 1}'),
        ({}, "{}"),
    ],
)
def test_the_command_of_a_call_is_its_command_then_its_path_pattern_or_url(arguments, expected):
    assert command_of(arguments) == expected


def test_a_json_wrapped_result_is_unwrapped_and_wrapped_again():
    whole = json.dumps({"output": "line one\nline two", "returncode": 1})
    text, wrapper = unwrap(whole)
    assert text == "line one\nline two"
    assert json.loads(rewrap("short", wrapper)) == {"output": "short", "returncode": 1}
    content = json.dumps({"content": "body", "ok": True})
    assert unwrap(content)[0] == "body"
    assert unwrap("{not json") == ("{not json", None)
    assert unwrap(json.dumps({"other": "x"}))[1] is None
    assert unwrap(json.dumps(["output"]))[1] is None
    assert rewrap("plain", None) == "plain"


# -- a run: helpers ---------------------------------------------------------------------------


def make_server(plugin=None, harness="native"):
    server, _ = server_with([[]])
    backend = RecordingBackend([GOOD_TOOL])
    server._backend = backend
    runtime = PluginRuntime(
        [plugin or ToolOutputCompaction()],
        registry=PluginRegistry(),
        harness=harness,
        llm_handler_server=server,
        data_logger=server._data_logger,
    )
    server._plugin_runtime = runtime
    return server, backend, runtime


def text_block(text):
    return {"type": "text", "text": text}


def tool_use(call_id, name, arguments):
    return {"type": "tool_use", "id": call_id, "name": name, "arguments": json.dumps(arguments)}


def tool_result(call_id, text, is_error=False):
    block = {"type": "tool_result", "tool_call_id": call_id, "text": text}
    if is_error:
        block["is_error"] = True
    return block


def turn(calls, results, said=""):
    """One assistant turn: *calls* are (id, tool, arguments), *results* are (id, text) or
    (id, text, is_error) in the order the harness returns them."""
    return {"said": said, "calls": calls, "results": results}


def conversation(turns, closing="keep going"):
    messages = [
        {"role": "system", "blocks": [text_block("You are a coding agent.")]},
        {"role": "user", "blocks": [text_block(TASK)]},
    ]
    for one in turns:
        blocks = [text_block(one["said"])] if one["said"] else []
        blocks += [tool_use(*call) for call in one["calls"]]
        messages.append({"role": "assistant", "blocks": blocks})
        results = [tool_result(*result) for result in one["results"]]
        messages.append({"role": "tool", "blocks": results})
    messages.append({"role": "user", "blocks": [text_block(closing)]})
    return messages


def pytest_turn(output=None, said="Running the tests.", call_id="call_1"):
    arguments = {"command": PYTEST_COMMAND}
    return turn(
        [(call_id, "Bash", arguments)],
        [(call_id, samples.pytest_run() if output is None else output)],
        said,
    )


def sent_messages(backend, index=-1):
    return split_request_envelope(backend.requests[index]["messages"])[0]


def sent_results(backend, index=-1):
    return [
        block["text"]
        for message in sent_messages(backend, index)
        for block in message["blocks"]
        if block.get("type") == "tool_result"
    ]


def applied_events(server):
    return [
        payload for kind, payload, _label in server._data_logger.events if kind == "plugin_applied"
    ]


def expected_text(output, command, tool="Bash", prior=()):
    ctx = Ctx(tool=tool, command=command, kind=classify(tool, command, output), prior=prior)
    return compact_text(output, ctx).text


# -- a run: compaction of one result ---------------------------------------------------------


def test_a_long_test_run_is_replaced_by_its_compaction_before_the_model_first_sees_it():
    server, backend, runtime = make_server()
    one = pytest_turn()
    server.dispatch({"messages": conversation([one])})
    [shown] = sent_results(backend)
    assert shown == expected_text(samples.pytest_run(), PYTEST_COMMAND)
    assert len(shown) < len(samples.pytest_run()) / 10
    assert "1 failed, 240 passed in 14.82s" in shown
    assert runtime.state.event_count("plugin_error") == 0


def test_the_harnesss_own_record_of_the_request_keeps_the_original_result():
    server, _backend, _runtime = make_server()
    server.dispatch({"messages": conversation([pytest_turn()])})
    hashes = server._transcript[-1]["harness_message_hashes"]
    recorded = [
        payload.get("text")
        for digest in hashes
        for _hash, payload in server.message_store.payloads(digest)
        if payload.get("type") == "tool_result"
    ]
    assert recorded == [samples.pytest_run()]


def test_the_plugin_is_logged_once_with_what_it_did():
    server, _backend, _runtime = make_server()
    messages = conversation([pytest_turn()])
    server.dispatch({"messages": messages})
    server.dispatch({"messages": messages})
    [event] = applied_events(server)
    assert event["plugin"] == "tool_output_compaction"
    details = event["details"]
    assert details["tool"] == "Bash" and details["kind"] == "test run"
    assert details["tool_call_id"] == "call_1"
    assert details["chars_before"] == len(samples.pytest_run())
    assert details["chars_after"] < details["chars_before"] / 10
    assert details["techniques"] == ["M2 test and build output"]


def test_the_compaction_is_the_same_on_every_later_request_and_made_once():
    server, backend, _runtime = make_server()
    first = pytest_turn()
    server.dispatch({"messages": conversation([first])})
    second = turn([("call_2", "Bash", {"command": "ls"})], [("call_2", "a.py\nb.py")], "Listing.")
    server.dispatch({"messages": conversation([first, second])})
    third = turn([("call_3", "Bash", {"command": "pwd"})], [("call_3", "/w")], "Where.")
    server.dispatch({"messages": conversation([first, second, third])})
    shown = [sent_results(backend, index)[0] for index in range(3)]
    assert shown[0] == shown[1] == shown[2]
    assert shown[0] != samples.pytest_run()
    assert len(applied_events(server)) == 1


def test_a_retry_of_the_same_request_sends_the_same_compaction():
    server, backend, _runtime = make_server()
    messages = conversation([pytest_turn()])
    server.dispatch({"messages": messages})
    server.dispatch({"messages": messages})
    assert sent_results(backend, 0) == sent_results(backend, 1)
    assert len(applied_events(server)) == 1


def test_a_streamed_request_is_compacted_the_same_way():
    server, backend, _runtime = make_server()
    run_stream(server, {"messages": conversation([pytest_turn()])})
    [shown] = sent_results(backend)
    assert "[240 passing-test lines omitted]" in shown


def test_a_request_agency_makes_itself_carries_the_compaction_without_counting_as_a_turn():
    server, backend, runtime = make_server()
    request = with_tool_schema(conversation([pytest_turn()]))
    server.dispatch({"messages": request})
    server.dispatch_internal(request, [], kind="plugin_summary")
    assert sent_results(backend, 0) == sent_results(backend, 1)
    assert "[240 passing-test lines omitted]" in sent_results(backend, 1)[0]
    assert runtime.state.counter("turns") == 1


def test_a_result_no_technique_shortens_is_left_alone_and_never_logged():
    server, backend, _runtime = make_server()
    one = turn([("call_1", "Bash", {"command": "ls"})], [("call_1", "a.py\nb.py")], "Listing.")
    server.dispatch({"messages": conversation([one])})
    assert sent_results(backend) == ["a.py\nb.py"]
    assert server.message_store.message_patch_lookup == {}
    assert applied_events(server) == []


def test_an_error_result_is_left_alone_even_when_it_is_long():
    server, backend, _runtime = make_server()
    long_error = samples.pytest_run()
    one = turn(
        [("call_1", "Bash", {"command": PYTEST_COMMAND})], [("call_1", long_error, True)], "Run."
    )
    server.dispatch({"messages": conversation([one])})
    assert sent_results(backend) == [long_error]
    assert applied_events(server) == []


def test_a_result_that_is_not_text_is_left_alone():
    server, backend, _runtime = make_server()
    messages = conversation([pytest_turn()])
    messages[3]["blocks"].append({"type": "tool_result", "tool_call_id": "call_9", "text": None})
    server.dispatch({"messages": messages})
    assert len(sent_results(backend)) == 2
    assert sent_results(backend)[1] is None


@pytest.mark.parametrize("field", ["output", "content"])
def test_a_json_wrapped_result_gets_its_text_field_compacted_and_the_rest_kept(field):
    server, backend, _runtime = make_server()
    wrapped = json.dumps({field: samples.pytest_run(), "returncode": 1, "duration": 14.8})
    one = pytest_turn(output=wrapped)
    server.dispatch({"messages": conversation([one])})
    [shown] = sent_results(backend)
    parsed = json.loads(shown)
    assert parsed[field] == expected_text(samples.pytest_run(), PYTEST_COMMAND)
    assert parsed["returncode"] == 1 and parsed["duration"] == 14.8


def test_a_json_result_without_a_text_field_is_compacted_as_text():
    server, backend, _runtime = make_server()
    records = samples.json_records()
    one = turn(
        [("call_1", "Bash", {"command": "curl -s https://api.example.com/customers"})],
        [("call_1", records)],
        "Fetching.",
    )
    server.dispatch({"messages": conversation([one])})
    [shown] = sent_results(backend)
    assert shown.startswith(f"{JSON_COMPACTION_HEADER}\n@rows[120]{{")


# -- a run: what the techniques are told ------------------------------------------------------


class Spy:
    """Records the contexts the plugin gives the rule library and runs the library."""

    def __init__(self, monkeypatch):
        self.calls = []
        real = plugin_module.compact_text

        def spy(text, ctx, *args, **kwargs):
            self.calls.append(
                {
                    "text": text,
                    "tool": ctx.tool,
                    "command": ctx.command,
                    "kind": ctx.kind,
                    "prior": [dict(entry) for entry in ctx.prior],
                }
            )
            return real(text, ctx, *args, **kwargs)

        monkeypatch.setattr(plugin_module, "compact_text", spy)


def test_each_result_is_compacted_with_its_call_its_kind_and_the_earlier_results(
    monkeypatch,
):
    spy = Spy(monkeypatch)
    server, _backend, _runtime = make_server()
    first = turn(
        [("call_1", "Bash", {"command": "ls"}), ("call_2", "Read", {"file_path": "/w/a.py"})],
        [("call_1", "a.py\nb.py"), ("call_2", "print(1)")],
        "Looking around.",
    )
    second = pytest_turn(said="Now the tests.", call_id="call_3")
    server.dispatch({"messages": conversation([first, second])})
    assert [call["command"] for call in spy.calls] == ["ls", "/w/a.py", PYTEST_COMMAND]
    assert [call["kind"] for call in spy.calls] == ["file listing", "file read", "test run"]
    assert [call["tool"] for call in spy.calls] == ["Bash", "Read", "Bash"]
    assert spy.calls[0]["prior"] == []
    assert spy.calls[1]["prior"] == [
        {"tool": "Bash", "command": "ls", "kind": "file listing", "text": "a.py\nb.py"}
    ]
    assert [entry["command"] for entry in spy.calls[2]["prior"]] == ["ls", "/w/a.py"]


def test_the_text_given_to_a_json_wrapped_call_is_the_unwrapped_output(monkeypatch):
    spy = Spy(monkeypatch)
    server, _backend, _runtime = make_server()
    wrapped = json.dumps({"output": samples.pytest_run(), "returncode": 1})
    server.dispatch({"messages": conversation([pytest_turn(output=wrapped)])})
    assert spy.calls[0]["text"] == samples.pytest_run()
    assert spy.calls[0]["kind"] == "test run"


def test_an_earlier_result_is_seen_as_the_model_sees_it_now_not_as_it_was_sent(monkeypatch):
    spy = Spy(monkeypatch)
    server, _backend, _runtime = make_server()
    first = pytest_turn()
    second = turn(
        [("call_2", "Bash", {"command": "git diff"})], [("call_2", samples.git_diff())], "Diff."
    )
    server.dispatch({"messages": conversation([first, second])})
    [earlier] = spy.calls[1]["prior"]
    assert earlier["text"] == expected_text(samples.pytest_run(), PYTEST_COMMAND)
    assert earlier["text"] != samples.pytest_run()


def test_a_wrapped_earlier_result_is_given_unwrapped(monkeypatch):
    spy = Spy(monkeypatch)
    server, _backend, _runtime = make_server()
    wrapped = json.dumps({"output": "first output", "returncode": 0})
    first = turn([("call_1", "Bash", {"command": "echo hi"})], [("call_1", wrapped)], "Echo.")
    second = turn([("call_2", "Bash", {"command": "ls"})], [("call_2", "a.py")], "List.")
    server.dispatch({"messages": conversation([first, second])})
    assert spy.calls[1]["prior"][0]["text"] == "first output"


def test_an_earlier_error_result_is_not_one_of_the_numbered_earlier_results(monkeypatch):
    spy = Spy(monkeypatch)
    server, _backend, _runtime = make_server()
    first = turn(
        [("call_1", "Bash", {"command": "make"}), ("call_2", "Bash", {"command": "ls"})],
        [("call_1", "make: *** error", True), ("call_2", "a.py")],
        "Build and list.",
    )
    second = turn([("call_3", "Bash", {"command": "pwd"})], [("call_3", "/w")], "Where.")
    server.dispatch({"messages": conversation([first, second])})
    assert [entry["command"] for entry in spy.calls[-1]["prior"]] == ["ls"]


def test_the_command_and_kind_of_a_result_are_decided_when_it_is_first_seen():
    server, _backend, runtime = make_server()
    first = turn([("call_1", "Bash", {"command": "ls"})], [("call_1", "a.py")], "List.")
    server.dispatch({"messages": conversation([first])})
    meta = runtime.state.plugin_run_state("tool_output_compaction")["meta"]
    assert list(meta.values()) == [["ls", "file listing"]]


# -- a run: pointers to earlier results -------------------------------------------------------


def two_diffs_in_one_message(first_is_error=False):
    calls = [
        ("call_1", "Bash", {"command": "git diff"}),
        ("call_2", "Bash", {"command": "git diff HEAD"}),
    ]
    results = [("call_1", samples.git_diff()), ("call_2", samples.git_diff(hunks=5))]
    if first_is_error:
        calls.insert(0, ("call_0", "Bash", {"command": "make"}))
        results.insert(0, ("call_0", "make: *** error", True))
    return turn(calls, results, "Diffs.")


def test_a_result_that_repeats_an_earlier_one_in_the_same_message_points_at_it():
    server, backend, _runtime = make_server()
    server.dispatch({"messages": conversation([two_diffs_in_one_message()])})
    first, second = sent_results(backend)
    match = POINTER.search(second)
    assert match is not None
    assert match.group(2) == "1" and int(match.group(1)) > 1
    assert first == samples.git_diff()


def test_the_numbering_of_pointers_counts_text_results_that_are_not_errors():
    server, backend, _runtime = make_server()
    server.dispatch({"messages": conversation([two_diffs_in_one_message(first_is_error=True)])})
    _error, _first, second = sent_results(backend)
    numbers = {int(match.group(2)) for match in POINTER.finditer(second)}
    assert numbers == {1}


def test_each_pointer_is_recorded_with_the_output_it_names_and_the_lines_it_stands_for():
    server, backend, runtime = make_server()
    server.dispatch({"messages": conversation([two_diffs_in_one_message()])})
    first, second = sent_results(backend)
    hash_of_call = {
        payload["tool_call_id"]: block_hash
        for digest in server._transcript[-1]["harness_message_hashes"]
        for block_hash, payload in server.message_store.payloads(digest)
        if payload.get("type") == "tool_result"
    }
    pointers = runtime.state.plugin_run_state("tool_output_compaction")[POINTERS_KEY]
    assert list(pointers) == [hash_of_call["call_2"]]
    recorded = pointers[hash_of_call["call_2"]]
    assert set(recorded) == {match.group(0) for match in POINTER.finditer(second)}
    for marker, (target_key, target_text, lines) in recorded.items():
        match = POINTER.fullmatch(marker)
        first_line, last_line = int(match.group(3)), int(match.group(4))
        assert target_key == hash_of_call["call_1"]
        assert target_text == first
        assert lines == "\n".join(first.split("\n")[first_line - 1 : last_line])
        assert lines


def test_a_result_that_repeats_a_result_of_an_earlier_turn_points_at_it():
    server, backend, _runtime = make_server()
    first = turn(
        [("call_1", "Bash", {"command": "git diff"})], [("call_1", samples.git_diff())], "Diff."
    )
    second = turn(
        [("call_2", "Bash", {"command": "git diff HEAD"})],
        [("call_2", samples.git_diff(hunks=5))],
        "Diff again.",
    )
    server.dispatch({"messages": conversation([first])})
    server.dispatch({"messages": conversation([first, second])})
    _first, shown = sent_results(backend)
    assert POINTER.search(shown) is not None


# -- a run: when a result is compacted --------------------------------------------------------


def test_results_from_before_the_plugin_was_added_are_not_taken_for_new_ones():
    server, backend, runtime = make_server()
    runtime.remove_plugin("tool_output_compaction")
    first = pytest_turn()
    server.dispatch({"messages": conversation([first])})
    runtime.add_plugin(ToolOutputCompaction())
    newer = pytest_turn(call_id="call_2", said="Again.")
    server.dispatch({"messages": conversation([first, newer])})
    old, new = sent_results(backend)
    assert old == samples.pytest_run()
    assert len(new) < len(old) / 10


def test_a_technique_that_is_switched_off_is_not_applied():
    plugin = ToolOutputCompaction({"test_and_build_output": False})
    server, backend, _runtime = make_server(plugin)
    server.dispatch({"messages": conversation([pytest_turn()])})
    [shown] = sent_results(backend)
    assert shown == samples.pytest_run()
    assert applied_events(server) == []


# -- a run: failures never break the tool result ----------------------------------------------


def test_a_handler_that_raises_leaves_the_result_as_it_was_and_is_logged(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("compaction bug")

    monkeypatch.setattr(plugin_module, "compact_text", broken)
    server, backend, runtime = make_server()
    server.dispatch({"messages": conversation([pytest_turn()])})
    assert sent_results(backend) == [samples.pytest_run()]
    assert runtime.state.event_count("plugin_error") == 1
    assert server.message_store.message_patch_lookup == {}


def test_a_technique_that_raises_is_logged_and_the_other_techniques_still_apply(
    monkeypatch, caplog
):
    def broken(text, ctx):
        raise RuntimeError("boom")

    monkeypatch.setattr(REGISTRY["M2"], "fn", broken)
    server, backend, runtime = make_server()
    turns = [pytest_turn(), pytest_turn(call_id="call_2", said="Again.")]
    with caplog.at_level(logging.WARNING, logger=plugin_module.LOGGER.name):
        server.dispatch({"messages": conversation(turns)})
    _first, second = sent_results(backend)
    assert POINTER.search(second)
    assert any("M2 failed: RuntimeError: boom" in record.getMessage() for record in caplog.records)
    assert runtime.state.event_count("plugin_error") == 0
    [event] = applied_events(server)
    assert event["details"]["techniques"] == ["M4 repeated content"]


# -- what a compacted text may not claim or lose ------------------------------------------------


@pytest.mark.parametrize("numbered", [False, True])
def test_a_file_read_keeps_the_blank_lines_and_trailing_spaces_an_edit_must_match(numbered):
    source = "".join(
        f"def step_{i}(order):\n    total = order.total({i})  \n    return total\n\n\n"
        for i in range(12)
    )
    text = samples.numbered(source) if numbered else source
    ctx = Ctx(tool="Bash", command="cat app/steps.py", kind="file read")
    assert compact_text(text, ctx).text == text


@pytest.mark.parametrize("wrapped", [False, True])
def test_lines_a_pointer_stands_for_come_back_when_the_output_it_names_leaves_the_request(wrapped):
    def output(text):
        return json.dumps({"output": text, "exit_code": 0}) if wrapped else text

    first = turn(
        [("call_1", "Bash", {"command": "git diff"})], [("call_1", output(samples.git_diff()))]
    )
    second = turn(
        [("call_2", "Bash", {"command": "git diff HEAD"})],
        [("call_2", output(samples.git_diff(hunks=5)))],
    )
    server, backend, runtime = make_server()
    server.dispatch({"messages": conversation([first])})
    server.dispatch({"messages": conversation([first, second])})
    pointing = unwrap(sent_results(backend)[1])[0]
    markers = {match.group(0) for match in POINTER.finditer(pointing)}
    assert markers
    recorded = runtime.state.plugin_run_state("tool_output_compaction")[POINTERS_KEY]
    [kept] = [dict(entry) for entry in recorded.values()]

    server.dispatch({"messages": conversation([first, second], closing="and now")})
    assert unwrap(sent_results(backend)[1])[0] == pointing

    # The harness drops the start of the conversation, and the output the pointer names with it.
    server.dispatch({"messages": conversation([second])})
    [alone] = sent_results(backend)
    expected = pointing
    for marker in markers:
        expected = expected.replace(marker, kept[marker][2])
    assert unwrap(alone)[0] == expected
    assert POINTER.search(alone) is None
    if wrapped:
        assert json.loads(alone)["exit_code"] == 0
    server.dispatch({"messages": conversation([second], closing="again")})
    assert sent_results(backend) == [alone]


# -- options and naming -----------------------------------------------------------------------


def test_a_literal_pointer_in_command_output_is_never_interpreted():
    literal = "[same 3 lines as output #1, lines 1-3]"
    server, backend, runtime = make_server()
    a = turn([("a", "Bash", {"command": "ls"})], [("a", "a\nb\nc")])
    b = turn([("b", "Bash", {"command": "echo"})], [("b", literal)])
    server.dispatch({"messages": conversation([a, b])})
    server.dispatch({"messages": conversation([b])})
    assert sent_results(backend) == [literal]
    assert not runtime.state.plugin_run_state("tool_output_compaction").get(POINTERS_KEY)


def test_a_literal_pointer_beside_a_folded_block_is_never_interpreted():
    literal = "[same 3 lines as output #1, lines 1-3]"
    block = "connecting to the payments service\nno response after thirty seconds\n"
    server, backend, runtime = make_server()
    a = turn([("a", "Bash", {"command": "ls"})], [("a", "a\nb\nc")])
    b = turn([("b", "Bash", {"command": "echo"})], [("b", f"{literal}\n{block * 4}")])
    server.dispatch({"messages": conversation([a, b])})
    folded = sent_results(backend)[1]
    assert literal in folded and "[R1 ×3]" in folded
    assert not runtime.state.plugin_run_state("tool_output_compaction").get(POINTERS_KEY)
    server.dispatch({"messages": conversation([b])})
    assert sent_results(backend) == [folded]


def test_options_are_checked_when_the_plugin_is_built():
    with pytest.raises(ValueError, match="layout_cleanup"):
        ToolOutputCompaction({"layout_cleanup": "false"})


def test_the_plugin_is_found_by_import_reference_and_by_file_reference():
    by_import = PluginRegistry().create(
        "plugins.cost_optimization.plugin_tool_output_compaction:ToolOutputCompaction"
    )
    by_file = load_plugin_type(
        "plugins/cost_optimization/plugin_tool_output_compaction.py:ToolOutputCompaction"
    )
    assert type(by_import) is ToolOutputCompaction
    assert by_file.__name__ == "ToolOutputCompaction" and by_file.name == "tool_output_compaction"


def test_loading_the_plugin_file_again_reads_the_changed_technique_library(tmp_path):
    folder = Path(plugin_module.__file__).parent
    shutil.copy(plugin_module.__file__, tmp_path)
    library = tmp_path / "_tool_output_compaction"
    shutil.copytree(folder / library.name, library, ignore=shutil.ignore_patterns("__pycache__"))
    reference = f"{tmp_path / Path(plugin_module.__file__).name}:ToolOutputCompaction"

    def technique_names():
        module = sys.modules[load_plugin_type(reference).__module__]
        return {key: technique.name for key, technique in module.REGISTRY.items()}

    assert technique_names()["M1"] == "layout cleanup"
    source = library / "layout_repeats.py"
    source.write_text(source.read_text().replace('"layout cleanup"', '"layout cleanup changed"'))
    assert technique_names()["M1"] == "layout cleanup changed"
    assert REGISTRY["M1"].name == "layout cleanup"


def test_each_applied_technique_has_the_text_it_left():
    case = CASES["pytest_second_run"]
    kind = classify(case["tool"], case["command"], case["text"])
    result = compact_text(case["text"], library_context(case, kind))
    assert len(result.outputs) == len(result.applied) > 1
    assert result.outputs[-1] == result.text
    lengths = [len(case["text"]), *map(len, result.outputs)]
    assert lengths == sorted(lengths, reverse=True)


def test_every_technique_has_an_option_that_turns_it_off():
    assert sorted(TECHNIQUE_OPTIONS.values()) == sorted(ORDER)
    defaults = ToolOutputCompactionOptions()
    assert all(getattr(defaults, name) is True for name in TECHNIQUE_OPTIONS)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("\x1b[31mred\x1b[0m", "red"),
        ("10%\r 50%\r100%", "100%"),
        ("[##    ]\r[######]\r\ndone", "[######]\r\ndone"),
        ("ssh: timed out\r\nnext", "ssh: timed out\r\nnext"),
        ("result: [Timeout, not responding.\r]", "result: [Timeout, not responding.\r]"),
        ("name:     value   \n\n\n\nend", "name:     value   \n\n\n\nend"),
    ],
)
def test_layout_cleanup_removes_only_codes_and_covered_progress_states(text, expected):
    assert REGISTRY["M1"].fn(text, Ctx(tool="bash", command="run", kind="other shell")) == expected


def run_test_and_build(text, command="run"):
    return REGISTRY["M2"].fn(text, Ctx(tool="Bash", command=command, kind="other shell"))


def test_alike_failures_and_compiler_messages_are_left_as_they_are():
    block = "________ test_{} ________\n\n>       assert total() == 10\nE       assert 7 == 10\n\nt.py:20: AssertionError\n"
    failures = (
        "=== FAILURES ===\n"
        + block.format("user")
        + block.format("order")
        + "=== 2 failed in 0.1s ==="
    )
    assert run_test_and_build(failures) == failures
    assert run_test_and_build(samples.compiler_log(), "make") == samples.compiler_log()


@pytest.mark.parametrize("user_frames", [0, 1])
def test_the_two_innermost_library_frames_are_always_shown(user_frames):
    library = [
        f'  File "/usr/lib/python3.12/json/encoder.py", line {n}, in step_{n}' for n in range(5)
    ]
    user = ['  File "/w/app.py", line 1, in main'] * user_frames
    text = "\n".join(["Traceback (most recent call last):", *user, *library, "ValueError: bad"])
    expected = ["Traceback (most recent call last):", *user, "  [3 library frames skipped]"]
    assert run_test_and_build(text) == "\n".join([*expected, *library[3:], "ValueError: bad"])


def test_the_innermost_library_frames_of_a_javascript_trace_are_its_first_ones():
    library = [f"    at step_{n} (node:internal/loader:{n}:1)" for n in range(5)]
    text = "\n".join(["Error: bad", *library, "    at main (/w/app.js:1:1)"])
    expected = ["Error: bad", *library[:2], "    [3 library frames skipped]"]
    assert run_test_and_build(text) == "\n".join([*expected, "    at main (/w/app.js:1:1)"])


ORDERS = [{"order_id": n, "status": "paid", "customer": f"customer {n}"} for n in range(8)]


@pytest.mark.parametrize(
    ("records", "header"),
    [
        (json.dumps(ORDERS, indent=2), JSON_COMPACTION_HEADER),
        ("\n".join(map(json.dumps, ORDERS)), JSON_COMPACTION_HEADER),
        (
            "\n".join(
                f"- order_id: {o['order_id']}\n  status: paid\n  customer: {o['customer']}"
                for o in ORDERS
            ),
            YAML_COMPACTION_HEADER,
        ),
    ],
    ids=["json_array", "json_lines", "yaml_list"],
)
def test_the_header_names_the_compacted_format_and_is_never_replaced_by_a_pointer(records, header):
    ctx = Ctx(tool="bash", command="python a.py", kind="script run")
    first = compact_text(records, ctx).text
    assert first.split("\n")[0] == header
    prior = [{"tool": "bash", "command": "python a.py", "kind": "script run", "text": first}]
    ctx = Ctx(tool="bash", command="python a.py", kind="script run", prior=prior)
    second = compact_text(records, ctx)
    assert second.applied == ["M3", "M4"]
    assert second.text.split("\n")[0] == header
    assert POINTER.search(second.text)


def test_the_content_of_a_file_is_left_alone_unless_it_is_a_log():
    text = "t.py::a PASSED\nt.py::b PASSED\nt.py::c PASSED\n=== 3 passed in 0.1s ==="
    assert run_test_and_build(text, "cat notes.md") == text
    assert "omitted" in run_test_and_build(text, "cat run.log")

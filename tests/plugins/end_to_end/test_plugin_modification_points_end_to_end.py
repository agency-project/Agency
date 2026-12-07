"""Every way a plugin can modify a run, each with a dummy plugin that does exactly one kind of
modification, on a real run: a skill run by ``agent.run()`` through the orchestrator, a real engine
and host servers, a real sandbox and the native harness running its real tools. Only the model is
scripted. Each test checks what the model saw, what the harness and the sandbox did, what the
recorded history kept, and the ``plugin_applied`` event of the modification in the agent's data log.

The matrix: every modification point and operation, and the test that covers it.

The model's context -- LLM egress (``LlmEgressContext``)
  replace_text ...... test_replace_text_changes_the_task_the_model_reads_on_every_request
  replace_block ..... test_replace_block_shows_two_blocks_where_one_was
  insert_before ..... test_insert_before_puts_a_block_in_front_of_the_task
  insert_after ...... test_egress_changes_what_the_model_sees_and_ingress_changes_what_the_harness_does
                      (test_plugin_hooks_end_to_end.py)
  remove_block ...... test_remove_block_takes_a_call_and_its_result_out_of_what_the_model_sees
  withdraw .......... test_a_withdrawn_patch_stops_applying_from_that_request_on
  persistence ....... test_an_egress_patch_stays_on_every_later_request (test_plugin_hooks_end_to_end.py)
  call_model ........ test_a_question_to_the_model_is_an_internal_request_and_not_a_turn
The model's response -- LLM ingress (``LlmIngressContext``)
  replace_block, append_block ... test_egress_changes_what_the_model_sees_and_ingress_changes_what_the_harness_does
                                  (test_plugin_hooks_end_to_end.py)
  remove_block, insert_block, append_block ... test_ingress_drops_inserts_and_appends_blocks_of_the_response
The tools
  tool output replace_text ...... test_the_model_sees_the_patched_tool_result_and_the_transcript_keeps_the_original
                                  (test_plugin_hooks_end_to_end.py)
  tool output, arrival only ..... test_an_arrival_only_tool_output_hook_is_offered_each_result_once
                                  (test_plugin_hooks_end_to_end.py)
  tool output, every request .... test_a_tool_output_hook_can_be_offered_every_result_on_every_request
  tool input set_argument, admission deny ... test_a_rewritten_command_is_what_runs_and_a_denied_one_never_runs
                                  (test_plugin_hooks_end_to_end.py)
  tool input rewrite_arguments .. test_rewrite_arguments_replaces_what_a_tool_call_asks_for
  tool input remove_argument .... test_remove_argument_takes_an_argument_out_of_a_tool_call
  host tools .................... test_the_model_calls_a_host_tool_of_a_plugin_and_a_failing_one_is_an_error_result
  host tool name clash .......... test_two_plugins_that_provide_one_host_tool_name_fail_the_run_at_its_start
The sandbox
  engine start: set_environment_variable, set_sandbox_environment_variable, write_file, and
  sandbox exec: set_environment_variable ... test_engine_start_and_exec_hooks_set_the_environment_the_tools_run_in
                                  (test_plugin_hooks_end_to_end.py)
  engine start: run_command, write_file, write_file_bytes ... test_engine_start_runs_a_command_and_writes_text_and_binary_files
  host-side record of those commands ... test_the_commands_of_a_plugin_at_engine_start_are_recorded_as_sandbox_exec_events
The plugin's own state, the data log and events
  event observation, counters, metrics, triggers ... test_events_counters_triggers_and_metrics_follow_a_run
                                  (test_plugin_hooks_end_to_end.py)
  run and agent scope state, data logger access, record_event ... test_state_survives_by_scope_and_a_plugin_writes_its_own_events
"""

from __future__ import annotations

import json

import pytest

from agency.llm.message_store import split_request_envelope
from tests.plugins.end_to_end.real_run import (
    FINAL_ANSWER,
    ScriptedModel,
    applied,
    finish,
    logged_events,
    make_skill,
    real_agent,
    run_to_completion,
    run_tool,
    say,
    texts,
    tool_result_for,
)
from tests.plugins.end_to_end.real_run_modification_plugins import (
    BINARY_CONTENT,
    MADE_DIRECTORY,
    TASK_PROMPT,
    AddingTool,
    AskTheModelAgain,
    EditTheResponse,
    EngineStartCommandAndFiles,
    FirstToolOwner,
    ForgetToolCall,
    InsertBeforeTask,
    NoteThatIsWithdrawn,
    RemoveAnArgument,
    ReplaceBlockWithTwo,
    ReplaceTaskText,
    RewriteWholeArguments,
    SecondToolOwner,
    SeeEveryResultOnEveryRequest,
    StateAndRecords,
)
from tests.plugins.end_to_end.real_run_plugins import (
    RunWatcher,
    finish_run,
    result_json,
    sequence,
    start_run,
)
from tests.plugins.end_to_end.test_plugin_hooks_end_to_end import (
    bash_call,
    logged_block_text,
    tool_output_of,
    transcript_blocks,
)

pytestmark = pytest.mark.timeout(420)


def conversation(request: dict) -> "list[dict]":
    return split_request_envelope(request["messages"])[0]


def user_text_blocks(request: dict) -> "list[str]":
    return [
        block["text"]
        for message in conversation(request)
        if message["role"] == "user"
        for block in message["blocks"]
        if block.get("type") == "text"
    ]


def tool_use_ids(request: dict) -> "list[str]":
    return [
        block["id"]
        for message in conversation(request)
        for block in message["blocks"]
        if block.get("type") == "tool_use"
    ]


def tool_result_ids(request: dict) -> "list[str]":
    return [
        block["tool_call_id"]
        for message in conversation(request)
        for block in message["blocks"]
        if block.get("type") == "tool_result"
    ]


def offered_tool_names(request: dict) -> "list[str]":
    tools = split_request_envelope(request["messages"])[1]["tools"] or []
    return [(tool.get("function") or tool).get("name") for tool in tools]


def transcript_user_text(agent) -> str:
    return "\n".join(block["text"] for block in transcript_blocks(agent, "user", "text"))


def has_a_tool_result(request: dict) -> bool:
    return bool(tool_result_ids(request))


def patches_of(agent, plugin: str) -> "list[tuple[str, list[str]]]":
    """The (original text, replacement texts) of every patch the plugin's events list, read from
    the blocks of the agent's data log."""
    found = []
    for event in applied(agent, plugin):
        for patch in event["patches"]:
            found.append(
                (
                    logged_block_text(agent, patch["original_block_hash"]),
                    [logged_block_text(agent, h) for h in patch["replacement_block_hashes"]],
                )
            )
    return found


# =============================== the model's context: LLM egress ===============================


def test_replace_text_changes_the_task_the_model_reads_on_every_request(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    model = ScriptedModel(
        sequence(bash_call("echo one", "call_one"), bash_call("echo two", "call_two"))
    )
    plugin = ReplaceTaskText({"new": "E2E-REPLACED-TASK"})
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        result = run_to_completion(agent, make_skill(plugins=[plugin]))
        assert result.to_dict() == {"answer": FINAL_ANSWER}

        for index, request in enumerate(model.requests):
            joined = "\n".join(user_text_blocks(request))
            assert "E2E-REPLACED-TASK" in joined and TASK_PROMPT not in joined, f"request {index}"

        assert TASK_PROMPT in transcript_user_text(agent)
        assert "E2E-REPLACED-TASK" not in transcript_user_text(agent)

        events = applied(agent, "replace_task_text")
        assert {e["point"] for e in events} == {"llm_egress"}
        ((original, (replacement,)),) = patches_of(agent, "replace_task_text")
        assert TASK_PROMPT in original and "E2E-REPLACED-TASK" in replacement


def test_replace_block_shows_two_blocks_where_one_was(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    model = ScriptedModel(sequence(bash_call("echo one", "call_one")))
    plugin = ReplaceBlockWithTwo({"first": "E2E-FIRST-BLOCK", "second": "E2E-SECOND-BLOCK"})
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        run_to_completion(agent, make_skill(plugins=[plugin]))

        for index, request in enumerate(model.requests):
            blocks = user_text_blocks(request)
            assert blocks.index("E2E-SECOND-BLOCK") == blocks.index("E2E-FIRST-BLOCK") + 1, index
            assert TASK_PROMPT not in "\n".join(blocks)

        assert TASK_PROMPT in transcript_user_text(agent)
        assert {e["point"] for e in applied(agent, "replace_block_with_two")} == {"llm_egress"}
        ((original, replacements),) = patches_of(agent, "replace_block_with_two")
        assert TASK_PROMPT in original
        assert replacements == ["E2E-FIRST-BLOCK", "E2E-SECOND-BLOCK"]


def test_insert_before_puts_a_block_in_front_of_the_task(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    model = ScriptedModel(sequence(bash_call("echo one", "call_one")))
    plugin = InsertBeforeTask({"note": "E2E-NOTE-BEFORE"})
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        run_to_completion(agent, make_skill(plugins=[plugin]))

        for index, request in enumerate(model.requests):
            blocks = user_text_blocks(request)
            assert blocks[0] == "E2E-NOTE-BEFORE", index
            assert TASK_PROMPT in blocks[1], index

        assert "E2E-NOTE-BEFORE" not in transcript_user_text(agent)
        assert {e["point"] for e in applied(agent, "insert_before_task")} == {"llm_egress"}
        ((_original, replacements),) = patches_of(agent, "insert_before_task")
        assert replacements[0] == "E2E-NOTE-BEFORE" and TASK_PROMPT in replacements[1]


def test_remove_block_takes_a_call_and_its_result_out_of_what_the_model_sees(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    model = ScriptedModel(
        sequence(
            bash_call("touch /tmp/e2e_forgotten_call.txt", "call_forgotten"),
            bash_call("echo kept", "call_kept"),
        )
    )
    plugin = ForgetToolCall({"call_id": "call_forgotten"})
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        result = run_to_completion(agent, make_skill(plugins=[plugin]))
        assert result.to_dict() == {"answer": FINAL_ANSWER}

        assert [tool_use_ids(r) for r in model.requests] == [[], [], ["call_kept"]]
        assert [tool_result_ids(r) for r in model.requests] == [[], [], ["call_kept"]]

        assert agent.sandbox.exec("test -e /tmp/e2e_forgotten_call.txt && printf ran") == ("ran", 0)
        recorded = {block["id"] for block in transcript_blocks(agent, "assistant", "tool_use")}
        assert recorded == {"call_forgotten", "call_kept"}
        assert {e["point"] for e in applied(agent, "forget_tool_call")} == {"llm_egress"}


def test_a_withdrawn_patch_stops_applying_from_that_request_on(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    model = ScriptedModel(
        sequence(
            bash_call("echo one", "call_one"),
            bash_call("echo two", "call_two"),
            bash_call("echo three", "call_three"),
        )
    )
    plugin = NoteThatIsWithdrawn({"note": "E2E-WITHDRAWN-NOTE"})
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        run_to_completion(agent, make_skill(plugins=[plugin]))

        assert [texts(r, "user").count("E2E-WITHDRAWN-NOTE") for r in model.requests] == [
            1,
            1,
            0,
            0,
        ]
        assert plugin.withdrawn == [True]
        assert {e["point"] for e in applied(agent, "note_that_is_withdrawn")} == {"llm_egress"}


def question_script(question: str, answer: str, harness_responses):
    """Answers the plugin's own question with *answer*, and the harness's requests from
    *harness_responses* in order, then with the final answer."""
    harness_requests = []

    def script(index, request):
        if question in json.dumps(request["messages"][-1]):
            return say(answer)
        number = len(harness_requests)
        harness_requests.append(request)
        if number < len(harness_responses):
            return harness_responses[number]
        return say(FINAL_ANSWER)

    return script


def test_a_question_to_the_model_is_an_internal_request_and_not_a_turn(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    question, answer = "E2E-INTERNAL-QUESTION", "E2E-INTERNAL-ANSWER"
    model = ScriptedModel(
        question_script(question, answer, [bash_call("echo one", "call_one")]),
    )
    plugin = AskTheModelAgain({"question": question})
    watcher = RunWatcher()
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        result = run_to_completion(agent, make_skill(plugins=[plugin, watcher]))
        assert result.to_dict() == {"answer": FINAL_ANSWER}

        asked = [r for r in model.requests if question in json.dumps(r["messages"][-1])]
        assert len(asked) == 1
        assert asked[0]["messages"][-1]["role"] == "user"
        assert TASK_PROMPT in "\n".join(user_text_blocks(asked[0]))
        harness_requests = len(model.requests) - 1
        assert harness_requests == 2

        (response,) = plugin.responses
        assert [b["text"] for b in response["message"]["blocks"] if b.get("type") == "text"] == [
            answer
        ]
        assert watcher.names().count("turn_start") == harness_requests
        assert watcher.at_end["turns"] == harness_requests
        assert applied(agent, "ask_the_model_again") == [], (
            "asking modifies nothing, so no patch event"
        )


# ============================ the model's response: LLM ingress ===============================


def test_ingress_drops_inserts_and_appends_blocks_of_the_response(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    command = json.dumps({"command": "echo from-the-edited-response"})
    response = [
        {"type": "block_delta", "index": 0, "block_type": "text", "text": "E2E-DROP-THIS"},
        {
            "type": "block_delta",
            "index": 1,
            "block_type": "tool_use",
            "id": "call_edited",
            "name": "bash",
            "arguments": command,
        },
        *finish("tool_calls"),
    ]
    model = ScriptedModel(sequence(response))
    plugin = EditTheResponse({"drop": "E2E-DROP-THIS", "front": "E2E-FRONT", "back": "E2E-BACK"})
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        result = run_to_completion(agent, make_skill(plugins=[plugin]))
        assert result.to_dict() == {"answer": FINAL_ANSWER}

        said = texts(model.requests[1], "assistant")
        assert "E2E-DROP-THIS" not in said
        assert "E2E-FRONT" in said and "E2E-BACK" in said
        assert said.index("E2E-FRONT") < said.index("E2E-BACK")
        assert tool_use_ids(model.requests[1]) == ["call_edited"]
        assert tool_output_of(model.requests[1], "call_edited") == {
            "output": "from-the-edited-response\n",
            "returncode": 0,
        }
        assert {e["point"] for e in applied(agent, "edit_the_response")} == {"llm_ingress"}


# ===================================== the tools =====================================


def test_a_tool_output_hook_can_be_offered_every_result_on_every_request(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    model = ScriptedModel(
        sequence(
            bash_call("echo one", "call_one"),
            bash_call("echo two", "call_two"),
            bash_call("echo three", "call_three"),
        )
    )
    plugin = SeeEveryResultOnEveryRequest()
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        run_to_completion(agent, make_skill(plugins=[plugin]))

    def ages(call_id):
        return [age for seen, age, _arrival in plugin.offered if seen == call_id]

    assert ages("call_one") == [0, 1, 2]
    assert ages("call_two") == [0, 1]
    assert ages("call_three") == [0]
    assert all(arrival == (age == 0) for _call, age, arrival in plugin.offered)


def test_rewrite_arguments_replaces_what_a_tool_call_asks_for(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    model = ScriptedModel(sequence(bash_call("echo E2E-ORIGINAL-COMMAND", "call_rewritten")))
    plugin = RewriteWholeArguments({"word": "ORIGINAL", "command": "echo rewritten-arguments"})
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        result = run_to_completion(agent, make_skill(plugins=[plugin]))
        assert result.to_dict() == {"answer": FINAL_ANSWER}

        assert tool_output_of(model.requests[1], "call_rewritten") == {
            "output": "rewritten-arguments\n",
            "returncode": 0,
        }
        assert {e["point"] for e in applied(agent, "rewrite_whole_arguments")} == {
            "tool_input_rewrite"
        }


def test_remove_argument_takes_an_argument_out_of_a_tool_call(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    path = "/tmp/e2e_three_lines.txt"
    model = ScriptedModel(
        sequence(
            bash_call(f"printf 'line1\\nline2\\nline3\\n' > {path}", "call_write"),
            run_tool("read", {"file_path": path, "limit": 1}, "call_read"),
        )
    )
    plugin = RemoveAnArgument({"tool": "read", "argument": "limit"})
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        result = run_to_completion(agent, make_skill(plugins=[plugin]))
        assert result.to_dict() == {"answer": FINAL_ANSWER}

        read = result_json(tool_result_for(model.requests[2], "call_read"))
        assert read["lines_shown"] == 3, read
        assert {e["point"] for e in applied(agent, "remove_an_argument")} == {"tool_input_rewrite"}


def test_the_model_calls_a_host_tool_of_a_plugin_and_a_failing_one_is_an_error_result(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    model = ScriptedModel(
        sequence(
            run_tool("e2e_add", {"a": 2, "b": 3}, "call_add"),
            run_tool("e2e_add", {"a": 10, "b": 20}, "call_add_again"),
            run_tool("e2e_fail", {}, "call_fail"),
        )
    )
    plugin = AddingTool()
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        result = run_to_completion(agent, make_skill(plugins=[plugin]))
        assert result.to_dict() == {"answer": FINAL_ANSWER}

        assert {"e2e_add", "e2e_fail"} <= set(offered_tool_names(model.requests[0]))
        assert json.loads(tool_result_for(model.requests[1], "call_add")) == {
            "sum": 5,
            "calls_so_far": 1,
        }
        assert json.loads(tool_result_for(model.requests[2], "call_add_again")) == {
            "sum": 30,
            "calls_so_far": 2,
        }
        failure = tool_result_for(model.requests[3], "call_fail")
        assert "ValueError" in failure and "the host tool failed on purpose" in failure

        errors = [
            e
            for e in logged_events(agent, "plugin_error")
            if "the host tool failed on purpose" in e["error"]
        ]
        assert len(errors) == 1 and "adding_tool" in errors[0]["plugin"]


def test_two_plugins_that_provide_one_host_tool_name_fail_the_run_at_its_start(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    model = ScriptedModel(sequence(bash_call("echo unreachable", "call_unreachable")))
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        handle = finish_run(
            start_run(agent, make_skill(plugins=[FirstToolOwner(), SecondToolOwner()]))
        )
        assert "e2e_shared_tool_name" in handle.error, handle.error
        assert "first_tool_owner" in handle.error and "second_tool_owner" in handle.error
        assert model.requests == []


# ===================================== the sandbox =====================================


def test_engine_start_runs_a_command_and_writes_text_and_binary_files(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    read_everything = (
        f"cat {MADE_DIRECTORY}/command.txt {MADE_DIRECTORY}/text.txt; "
        f"python3 -c \"print(list(open('{MADE_DIRECTORY}/binary.bin', 'rb').read()))\""
    )
    model = ScriptedModel(sequence(bash_call(read_everything, "call_files")))
    plugin = EngineStartCommandAndFiles()
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        result = run_to_completion(agent, make_skill(plugins=[plugin]))
        assert result.to_dict() == {"answer": FINAL_ANSWER}

        assert plugin.command_result == ("", 0)
        output = tool_output_of(model.requests[1], "call_files")
        assert output["returncode"] == 0
        assert output["output"].splitlines() == [
            "made-by-the-command",
            "written-as-text",
            str(list(BINARY_CONTENT)),
        ]
        assert {e["point"] for e in applied(agent, "engine_start_command_and_files")} == {
            "sandbox_engine_start"
        }


def test_the_commands_of_a_plugin_at_engine_start_are_recorded_as_sandbox_exec_events(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    model = ScriptedModel(sequence())
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        run_to_completion(agent, make_skill(plugins=[EngineStartCommandAndFiles()]))

        records = [
            event
            for event in logged_events(agent, "sandbox_exec")
            if "made-by-the-command" in event["command"]
        ]
        assert len(records) == 1, [e["command"] for e in logged_events(agent, "sandbox_exec")]
        record = records[0]
        assert record["returncode"] == 0 and record["workdir"] == "/"
        assert record["transport"] != "daemon", "no daemon exists before the harness launches"


# ===================== the plugin's own state, the data log and events =====================


def run_once_then_answer(command: str, call_id: str):
    """A script that asks for one tool call and answers once the result is back, however many
    runs the model has served."""

    def script(index, request):
        if has_a_tool_result(request):
            return say(FINAL_ANSWER)
        return bash_call(command, call_id)

    return script


def test_state_survives_by_scope_and_a_plugin_writes_its_own_events(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    model = ScriptedModel(run_once_then_answer("echo state", "call_state"))
    plugin = StateAndRecords()
    skill = make_skill(plugins=[plugin])
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        requests_per_run = []
        for _run in range(2):
            before = len(model.requests)
            result = run_to_completion(agent, skill)
            assert result.to_dict() == {"answer": FINAL_ANSWER}
            requests_per_run.append(len(model.requests) - before)

        # The second run resumes the agent's context, which already holds the tool result.
        assert requests_per_run == [2, 1]
        assert plugin.logger_at_attach == [True, True]
        assert plugin.states == [
            {"runs_in_agent_state": 1, "requests_in_run_state": 2},
            {"runs_in_agent_state": 2, "requests_in_run_state": 1},
        ]

        events = logged_events(agent, "e2e_custom_event")
        assert [(e["request_in_run"], e["runs_in_agent_state"]) for e in events] == [
            (1, 1),
            (2, 1),
            (1, 2),
        ]
        assert {e["plugin"] for e in events} == {"state_and_records"}
        assert all(e["logger_present"] for e in events)

"""Every plugin hook point on a real run: a skill run by ``agent.run()`` through the orchestrator,
a real engine and host servers, a real sandbox and the native harness running its real tools.
Only the model is scripted."""

from __future__ import annotations

import json
import sqlite3

import pytest

from agency.agpolicy import agpolicy
from tests.plugins.end_to_end.real_run import (
    FINAL_ANSWER,
    WAIT_SECONDS,
    ScriptedModel,
    applied,
    logged_events,
    make_skill,
    real_agent,
    run_to_completion,
    run_tool,
    say,
    texts,
    tool_result_for,
)
from tests.plugins.end_to_end.real_run_plugins import (
    DenyCommands,
    EgressNote,
    EngineStartSetup,
    ExecEnvironment,
    IngressChange,
    MetricGate,
    PatchToolOutput,
    RaisesAndStopsTheRun,
    RaisesInEgress,
    RewriteCommand,
    RunWatcher,
    TriggerRecorder,
    finish_run,
    result_json,
    sequence,
    start_run,
)

pytestmark = pytest.mark.timeout(420)


def bash_call(command: str, call_id: str, usage=None):
    return run_tool("bash", {"command": command}, call_id, usage=usage)


def transcript_blocks(agent, role: str, block_type: str) -> "list[dict]":
    return [
        block
        for message in agent.context.get_resolved_transcript()
        if message.get("role") == role
        for block in message.get("blocks", [])
        if block.get("type") == block_type
    ]


def tool_output_of(request, call_id: str) -> dict:
    return result_json(tool_result_for(request, call_id))


def logged_block_text(agent, block_hash: str) -> str:
    """The text of a block as the agent's data log holds it, by the block's hash."""
    agent.data_logger.flush()
    with sqlite3.connect(agent.data_logger.db_path) as connection:
        row = connection.execute(
            "SELECT payload FROM message_block_lookup WHERE hash = ?", (block_hash,)
        ).fetchone()
    assert row is not None, f"the data log has no block {block_hash}"
    return json.loads(row[0])["text"]


# -- tool output ----------------------------------------------------------------------------


def test_the_model_sees_the_patched_tool_result_and_the_transcript_keeps_the_original(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    produced = "ORIGINAL-1\nORIGINAL-2\nORIGINAL-3\nORIGINAL-4\nORIGINAL-5\n"
    model = ScriptedModel(
        sequence(
            bash_call("printf 'ORIGINAL-%s\\n' 1 2 3 4 5", "call_first"),
            bash_call("echo second", "call_second"),
        )
    )
    patcher = PatchToolOutput()
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        result = run_to_completion(agent, make_skill(plugins=[patcher]))
        assert result.to_dict() == {"answer": FINAL_ANSWER}

        original_first = json.dumps({"output": produced, "returncode": 0})
        original_second = json.dumps({"output": "second\n", "returncode": 0})
        assert patcher.originals[0] == original_first
        assert original_second in patcher.originals

        expected_first = f"PATCHED: {original_first[:30]}"
        assert tool_result_for(model.requests[1], "call_first") == expected_first
        assert tool_result_for(model.requests[2], "call_first") == expected_first
        assert tool_result_for(model.requests[2], "call_second") == (
            f"PATCHED: {original_second[:30]}"
        )

        transcript = {
            block["tool_call_id"]: block["text"]
            for block in transcript_blocks(agent, "tool", "tool_result")
        }
        assert transcript == {"call_first": original_first, "call_second": original_second}

        events = applied(agent, "patch_tool_output")
        assert {e["details"]["tool_call_id"] for e in events} == {"call_first", "call_second"}
        assert {e["point"] for e in events} == {"tool_output"}

        recorded = {}
        for event in events:
            assert event["patch_count"] == 1 and event["identity_patch_count"] == 0
            (patch,) = event["patches"]
            (replacement,) = patch["replacement_block_hashes"]
            recorded[event["details"]["tool_call_id"]] = (
                logged_block_text(agent, patch["original_block_hash"]),
                logged_block_text(agent, replacement),
            )
        assert recorded == {
            "call_first": (original_first, expected_first),
            "call_second": (original_second, f"PATCHED: {original_second[:30]}"),
        }


def test_an_arrival_only_tool_output_hook_is_offered_each_result_once(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    model = ScriptedModel(
        sequence(bash_call("echo one", "call_one"), bash_call("echo two", "call_two"))
    )
    patcher = PatchToolOutput()
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        run_to_completion(agent, make_skill(plugins=[patcher]))
    assert len(patcher.originals) == 2, patcher.originals


# -- tool input rewrite and admission ----------------------------------------------------------


def test_a_rewritten_command_is_what_runs_and_a_denied_one_never_runs(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    listing = "ls /tmp/e2e_*.txt 2>/dev/null || true"
    model = ScriptedModel(
        sequence(
            bash_call("echo content > /tmp/e2e_original.txt", "call_rewritten"),
            bash_call(listing, "call_listing"),
            bash_call("echo x > /tmp/e2e_forbidden.txt", "call_plugin_denied"),
            bash_call("echo x > /tmp/e2e_policy_blocked.txt", "call_policy_denied"),
            bash_call(listing, "call_final_listing"),
        )
    )
    rewriter = RewriteCommand({"old": "e2e_original", "new": "e2e_rewritten"})
    denier = DenyCommands({"word": "forbidden", "reason": "the deny plugin refused this command"})

    def policy_hook(tool_input):
        if "policy_blocked" in str(tool_input.get("command", "")):
            return False, "the permission policy refused this command"
        return True

    skill = make_skill(plugins=[rewriter, denier])
    skill.policy = agpolicy(tool_hooks={"bash": policy_hook})
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        result = run_to_completion(agent, skill)
        assert result.to_dict() == {"answer": FINAL_ANSWER}

        assert tool_output_of(model.requests[1], "call_rewritten") == {
            "output": "",
            "returncode": 0,
        }
        assert tool_output_of(model.requests[2], "call_listing") == {
            "output": "/tmp/e2e_rewritten.txt\n",
            "returncode": 0,
        }
        plugin_denial = tool_output_of(model.requests[3], "call_plugin_denied")
        assert "the deny plugin refused this command" in plugin_denial["error"]
        policy_denial = tool_output_of(model.requests[4], "call_policy_denied")
        assert "the permission policy refused this command" in policy_denial["error"]
        assert tool_output_of(model.requests[5], "call_final_listing") == {
            "output": "/tmp/e2e_rewritten.txt\n",
            "returncode": 0,
        }

        assert "echo content > /tmp/e2e_original.txt" in rewriter.seen
        assert "echo x > /tmp/e2e_forbidden.txt" in denier.asked
        assert "echo content > /tmp/e2e_rewritten.txt" in denier.asked
        assert "echo x > /tmp/e2e_policy_blocked.txt" not in denier.asked

        rewrite_events = applied(agent, "rewrite_command")
        assert [e["point"] for e in rewrite_events] == ["tool_input_rewrite"]
        admission_events = applied(agent, "deny_commands")
        assert [e["point"] for e in admission_events] == ["tool_input_admission"]


# -- LLM egress and ingress ---------------------------------------------------------------------


def test_egress_changes_what_the_model_sees_and_ingress_changes_what_the_harness_does(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    model = ScriptedModel(
        sequence(
            bash_call("echo hi > /tmp/e2e_ingress_before.txt", "call_ingress"),
            bash_call("ls /tmp/e2e_ingress_*", "call_listing"),
        )
    )
    egress = EgressNote({"note": "E2E-EGRESS-NOTE"})
    ingress = IngressChange(
        {"old": "e2e_ingress_before", "new": "e2e_ingress_after", "note": "E2E-INGRESS-NOTE"}
    )
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        result = run_to_completion(agent, make_skill(plugins=[egress, ingress]))
        assert result.to_dict() == {"answer": FINAL_ANSWER}

        assert texts(model.requests[0], "user").count("E2E-EGRESS-NOTE") == 1
        transcript_user_text = "\n".join(
            block["text"] for block in transcript_blocks(agent, "user", "text")
        )
        assert "E2E-EGRESS-NOTE" not in transcript_user_text

        assert tool_output_of(model.requests[2], "call_listing") == {
            "output": "/tmp/e2e_ingress_after.txt\n",
            "returncode": 0,
        }
        assert "E2E-INGRESS-NOTE" in texts(model.requests[1], "assistant")
        assert "E2E-INGRESS-NOTE" in texts(model.requests[2], "assistant")

        assert {e["point"] for e in applied(agent, "egress_note")} == {"llm_egress"}
        assert {e["point"] for e in applied(agent, "ingress_change")} == {"llm_ingress"}


def test_an_egress_patch_stays_on_every_later_request(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    model = ScriptedModel(
        sequence(bash_call("echo one", "call_one"), bash_call("echo two", "call_two"))
    )
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        run_to_completion(agent, make_skill(plugins=[EgressNote({"note": "E2E-EGRESS-NOTE"})]))
    assert [texts(request, "user").count("E2E-EGRESS-NOTE") for request in model.requests] == [
        1,
        1,
        1,
    ]


# -- sandbox hooks ----------------------------------------------------------------------------


def test_engine_start_and_exec_hooks_set_the_environment_the_tools_run_in(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    command = (
        "printf 'sandbox_wide=%s\\nharness_launch=%s\\nexec_hook=%s\\nfile=%s\\n' "
        '"$E2E_SANDBOX_WIDE" "$E2E_HARNESS_LAUNCH" "$E2E_EXEC_VAR" '
        '"$(cat /tmp/e2e_engine_start.txt)"'
    )
    model = ScriptedModel(sequence(bash_call(command, "call_environment")))
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        result = run_to_completion(
            agent, make_skill(plugins=[EngineStartSetup(), ExecEnvironment()])
        )
        assert result.to_dict() == {"answer": FINAL_ANSWER}

        output = tool_output_of(model.requests[1], "call_environment")
        assert output["returncode"] == 0
        seen = dict(line.split("=", 1) for line in output["output"].splitlines())
        print("TOOL SAW SANDBOX-WIDE VARIABLE:", repr(seen.pop("sandbox_wide")))
        assert seen == {
            "harness_launch": "harness-launch",
            "exec_hook": "from-exec-hook",
            "file": "written at engine start",
        }

        sandbox_output, sandbox_code = agent.sandbox.exec('printf "%s" "$E2E_SANDBOX_WIDE"')
        assert (sandbox_output, sandbox_code) == ("sandbox-wide", 0)

        assert {e["point"] for e in applied(agent, "engine_start_setup")} == {
            "sandbox_engine_start"
        }
        assert {e["point"] for e in applied(agent, "exec_environment")} == {"sandbox_exec"}


# -- events, counters, triggers, metrics ----------------------------------------------------


def usage(prompt_tokens: int, completion_tokens: int) -> dict:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


def test_events_counters_triggers_and_metrics_follow_a_run(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    model = ScriptedModel(
        sequence(
            bash_call("echo 1", "call_1", usage(1000, 50)),
            bash_call("echo 2", "call_2", usage(1000, 60)),
            bash_call("echo 3", "call_3", usage(1000, 70)),
            bash_call("echo 4", "call_4", usage(1000, 80)),
            say(FINAL_ANSWER, usage(1000, 90)),
        )
    )
    watcher, recorder, gate = RunWatcher(), TriggerRecorder(), MetricGate()
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        result = run_to_completion(agent, make_skill(plugins=[watcher, recorder, gate]))
        assert result.to_dict() == {"answer": FINAL_ANSWER}
        assert [p["outcome"] for p in watcher.payloads("agent_end")] == ["ok"]

        names = watcher.names()
        assert names[0] == "agent_start" and names[-1] == "agent_end"
        assert names.count("agent_start") == 1
        assert names.count("step_start") == names.count("step_end") == 1
        assert names.count("turn_start") == names.count("turn_end") == 5
        assert names.count("tool_call_admitted") == names.count("tool_call_completed") == 4
        assert [p["turn_index"] for p in watcher.payloads("turn_start")] == [0, 1, 2, 3, 4]
        assert [p["outcome"] for p in watcher.payloads("turn_end")] == ["ok"] * 5
        assert {p["tool_name"] for p in watcher.payloads("tool_call_completed")} == {"bash"}
        assert [p["outcome"] for p in watcher.payloads("tool_call_completed")] == ["success"] * 4

        assert watcher.at_end["turns"] == 5
        assert watcher.at_end["steps"] == 1
        assert watcher.at_end["tool_calls"] == 4
        assert watcher.at_end["agent_runs_total"] == 1
        assert watcher.at_end["agent_turns_total"] == 5
        assert watcher.at_end["input_tokens_total"] == 5000
        assert watcher.at_end["output_tokens_total"] == 350
        assert watcher.at_end["context_tokens_estimate"] == 1000

        assert recorder.every_second_turn == [2, 4]
        assert recorder.third_turn == [3]
        assert gate.ran_at == [(4, 3000.0)]


def test_a_plugin_that_raises_is_recorded_and_the_run_still_completes(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    model = ScriptedModel(sequence(bash_call("echo carry on", "call_carry_on")))
    watcher = RunWatcher()
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        result = run_to_completion(agent, make_skill(plugins=[RaisesInEgress(), watcher]))
        assert result.to_dict() == {"answer": FINAL_ANSWER}
        assert tool_output_of(model.requests[1], "call_carry_on")["output"] == "carry on\n"
        assert [p["outcome"] for p in watcher.payloads("agent_end")] == ["ok"]

        errors = logged_events(agent, "plugin_error")
        assert len(errors) == len(model.requests) == 2
        assert {e["plugin"] for e in errors} == {"raises_in_egress.fail"}
        assert {e["point"] for e in errors} == {"llm_egress"}
        assert all("the plugin failed on purpose" in e["error"] for e in errors)


def test_a_plugin_with_the_raise_policy_fails_the_run(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    model = ScriptedModel(sequence(bash_call("echo unreachable", "call_unreachable")))
    watcher = RunWatcher()
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        handle = finish_run(start_run(agent, make_skill(plugins=[RaisesAndStopsTheRun(), watcher])))
        assert "native_harness exited" in handle.error
        assert [p["outcome"] for p in watcher.payloads("agent_end")] == ["error"]
        assert {p["outcome"] for p in watcher.payloads("turn_end")} == {"error"}
        errors = logged_events(agent, "plugin_error")
        assert errors
        assert {e["plugin"] for e in errors} == {"raises_and_stops_the_run.fail"}
        assert all("the plugin failed on purpose" in e["error"] for e in errors)
        assert all("echo unreachable" not in json.dumps(request) for request in model.requests)


def cancel_while_a_request_is_held(agent, model, skill):
    handle = start_run(agent, skill)
    assert model.arrived(1).wait(timeout=WAIT_SECONDS)
    agent.cancel(handle)
    model.release_all()
    return finish_run(handle)


def test_a_cancelled_run_resolves_as_cancelled_and_stops_its_tool_calls(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    model = ScriptedModel(
        sequence(bash_call("echo before", "call_before"), bash_call("echo after", "call_after"))
    )
    model.hold(1)
    watcher = RunWatcher()
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        handle = cancel_while_a_request_is_held(agent, model, make_skill(plugins=[watcher]))
        assert handle.error == "agent invocation cancelled"
        assert watcher.names().count("agent_end") == 1
        assert watcher.names().count("tool_call_admitted") == 1
        print("CANCELLED RUN TURN OUTCOMES", [p["outcome"] for p in watcher.payloads("turn_end")])


@pytest.mark.xfail(
    strict=True,
    reason=(
        "a run cancelled while the harness is attempting ends with the agent_end outcome error: "
        "the engine only reports cancelled when it notices the cancellation between attempts"
    ),
)
def test_a_cancelled_run_publishes_the_cancelled_agent_end_outcome(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    model = ScriptedModel(sequence(bash_call("echo before", "call_before")))
    model.hold(1)
    watcher = RunWatcher()
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        cancel_while_a_request_is_held(agent, model, make_skill(plugins=[watcher]))
        assert [p["outcome"] for p in watcher.payloads("agent_end")] == ["cancelled"]

"""The two cost-optimization plugins on real runs: ``agent.run()`` through the orchestrator, the
engine, the host servers, a real sandbox, the harness daemon and the native harness running its own
tools. Only the model is scripted."""

from __future__ import annotations

import subprocess
import sys

import pytest

from plugins.cost_optimization.plugin_batched_tool_calls import CALLING_RULES, BatchedToolCalls
from plugins.cost_optimization.plugin_cross_tool_output_pointers import (
    POINTER,
    CrossToolOutputPointers,
)
from plugins.cost_optimization.tests.end_to_end.real_run_cost_optimization import (
    SOURCE_DIRECTORY,
    TEST_RUN_PATH,
    TEST_RUN_SCRIPT,
    assert_every_request_pairs_up,
    bash_step,
    module_path,
    original_result_text,
    read_step,
    request_index_of_arrival,
    result_output,
    results_carrying_a_second_text,
    run_session,
    shown_result_text,
    user_texts,
    workspace_setup_steps,
)
from tests.plugins.end_to_end.real_run import FINAL_ANSWER

# -- batched tool calls -------------------------------------------------------------------------


@pytest.mark.timeout(420)
def test_batching_puts_the_calling_rules_once_in_the_first_user_message_of_every_request(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    steps = [bash_step(f"echo step number {number}") for number in range(4)]
    session = run_session(
        tmp_path, monkeypatch, product_sandbox, golden_image, steps, [BatchedToolCalls()]
    )
    assert session.answer == {"answer": FINAL_ANSWER}
    assert len(session.requests) == len(steps) + 1
    for index, request in enumerate(session.requests):
        texts = user_texts(request)
        assert sum(text.count(CALLING_RULES) for text in texts) == 1, f"request {index}"
        assert texts[0].endswith(CALLING_RULES), f"request {index}"
    assert_every_request_pairs_up(session.model)
    assert session.errors == []
    assert session.applied_by("batched_tool_calls")
    recorded_user_text = "\n".join(
        block.get("text", "")
        for message in session.transcript
        if message["role"] == "user"
        for block in message["blocks"]
    )
    assert CALLING_RULES not in recorded_user_text, "the recorded history was changed"


# -- cross tool output pointers ---------------------------------------------------------------------


def host_run_of_test_script(number: int) -> str:
    return subprocess.run(
        [sys.executable, "-c", TEST_RUN_SCRIPT, str(number)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


@pytest.mark.timeout(420)
def test_cross_tool_output_pointers_shortens_real_outputs_and_points_repeats_back(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    search = f"grep -rn 'compute_total' {SOURCE_DIRECTORY}"
    steps = workspace_setup_steps(12) + [
        bash_step(f"python3 {TEST_RUN_PATH} 0"),
        read_step(module_path(0)),
        bash_step(search),
        bash_step(f"python3 {TEST_RUN_PATH} 0"),
        read_step(module_path(0)),
        bash_step("echo done"),
    ]
    log_call, read_call, search_call, rerun_call, reread_call = (f"call_{n}" for n in range(3, 8))
    session = run_session(
        tmp_path, monkeypatch, product_sandbox, golden_image, steps, [CrossToolOutputPointers()]
    )
    assert session.answer == {"answer": FINAL_ANSWER}
    assert session.errors == []
    assert_every_request_pairs_up(session.model)
    final = session.requests[-1]

    original_log = result_output(original_result_text(session, log_call))
    assert original_log == host_run_of_test_script(0)
    shown_log = result_output(shown_result_text(final, log_call))
    assert len(shown_log) < 0.1 * len(original_log), (len(shown_log), len(original_log))
    assert "omitted" in shown_log
    assert "FAILED tests/test_orders.py::test_checkout_total_0" in shown_log
    assert "1 failed, 200 passed" in shown_log
    assert "test_case_100 PASSED" in original_log
    assert "test_case_100 PASSED" not in shown_log

    original_read = result_output(original_result_text(session, read_call))
    shown_read = result_output(shown_result_text(final, read_call))
    assert len(shown_read) < 0.6 * len(original_read), (len(shown_read), len(original_read))
    assert "elided" in shown_read
    assert "def handle_0_step_0" in shown_read

    original_search = result_output(original_result_text(session, search_call))
    shown_search = result_output(shown_result_text(final, search_call))
    assert len(original_search.splitlines()) == 12 * 20
    assert len(shown_search) < 0.6 * len(original_search), (len(shown_search), len(original_search))

    rerun = result_output(shown_result_text(final, rerun_call))
    assert POINTER.search(rerun), rerun
    assert len(rerun) < len(shown_log) * 1.2
    assert "1 failed, 200 passed" in rerun
    reread = result_output(shown_result_text(final, reread_call))
    assert POINTER.search(reread), reread
    assert len(reread) < 0.5 * len(shown_read)

    assert result_output(original_result_text(session, rerun_call)) == original_log
    assert result_output(original_result_text(session, reread_call)) == original_read

    for call in ("call_0", "call_1", "call_2"):
        assert shown_result_text(final, call) == original_result_text(session, call)

    arrival = request_index_of_arrival(session, log_call)
    assert shown_result_text(session.requests[arrival], log_call) == shown_result_text(
        final, log_call
    )
    compacted_calls = {
        e["details"]["tool_call_id"] for e in session.applied_by("cross_tool_output_pointers")
    }
    assert {log_call, read_call, search_call, rerun_call, reread_call} <= compacted_calls


@pytest.mark.timeout(420)
def test_a_compacted_tool_result_carries_no_copy_of_its_original_text(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    steps = workspace_setup_steps(2) + [
        bash_step(f"python3 {TEST_RUN_PATH} 0"),
        bash_step("echo after the log"),
    ]
    session = run_session(
        tmp_path, monkeypatch, product_sandbox, golden_image, steps, [CrossToolOutputPointers()]
    )
    assert session.errors == []
    assert session.applied_by("cross_tool_output_pointers")
    for index, request in enumerate(session.requests):
        assert results_carrying_a_second_text(request) == [], f"request {index}"


@pytest.mark.timeout(420)
def test_a_result_is_compacted_the_configured_number_of_turns_after_it_arrived(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    steps = (
        workspace_setup_steps(2)
        + [bash_step(f"python3 {TEST_RUN_PATH} 0")]
        + [bash_step(f"echo filler {number}") for number in range(3)]
    )
    session = run_session(
        tmp_path,
        monkeypatch,
        product_sandbox,
        golden_image,
        steps,
        [CrossToolOutputPointers({"delay_in_turns": 1})],
    )
    assert session.errors == []
    arrival = request_index_of_arrival(session, "call_3")
    original = original_result_text(session, "call_3")
    assert shown_result_text(session.requests[arrival], "call_3") == original
    assert len(shown_result_text(session.requests[arrival + 1], "call_3")) < 0.2 * len(original)

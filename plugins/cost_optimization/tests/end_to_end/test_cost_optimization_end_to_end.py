"""The five cost-optimization plugins on real runs: ``agent.run()`` through the orchestrator, the
engine, the host servers, a real sandbox, the harness daemon and the native harness running its own
tools. Only the model is scripted."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from agency.llm.message_store import split_request_envelope
from plugins.cost_optimization._filesystem_metadata_index_builder import describe_index
from plugins.cost_optimization.plugin_batched_tool_calls import CALLING_RULES, BatchedToolCalls
from plugins.cost_optimization.plugin_filesystem_metadata_index import FilesystemMetadataIndex
from plugins.cost_optimization.plugin_mechanical_compaction import (
    MechanicalCompaction,
    MechanicalCompactionOptions,
)
from plugins.cost_optimization.plugin_subtask_compaction import SubtaskCompaction
from plugins.cost_optimization._subtask_compaction_labels import SUMMARY_HEADER
from plugins.cost_optimization.plugin_tool_output_compaction import POINTER, ToolOutputCompaction
from plugins.cost_optimization.tests.test_mechanical_compaction import constant_models
from tests.plugins.end_to_end.real_run import FINAL_ANSWER, logged_events
from plugins.cost_optimization.tests.end_to_end.real_run_cost_optimization import (
    INDEXED_FUNCTIONS_PER_MODULE,
    INDEXED_MODULES,
    INDEXED_ROOT,
    SOURCE_DIRECTORY,
    CodeTreeAtEngineStart,
    TEST_RUN_PATH,
    TEST_RUN_SCRIPT,
    assert_every_request_pairs_up,
    bash_step,
    coding_session_steps,
    conversation,
    first_difference,
    module_path,
    original_result_text,
    read_step,
    request_index_of_arrival,
    result_output,
    results_carrying_a_second_text,
    run_session,
    shown_result_text,
    shown_view,
    size_of,
    user_texts,
    workspace_setup_steps,
    write_step,
)

MEASURED_REMAINING_CALLS = (30.0,) * 100


def mechanical_with_stand_in_models(**options) -> MechanicalCompaction:
    options.setdefault("compact_system_prompt", False)
    return MechanicalCompaction(
        MechanicalCompactionOptions(
            reuse_models=constant_models(0.1, 0.1),
            remaining_calls=MEASURED_REMAINING_CALLS,
            write_read_ratio=1.0,
            tool_output_compactor=None,
            **options,
        )
    )


def window_events(session):
    return [e for e in session.applied_by("mechanical_compaction") if "window" in e["details"]]


def messages_without_envelope(transcript):
    return [message for message in transcript if message["role"] != "request_envelope"]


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


# -- tool-output compaction ---------------------------------------------------------------------


def host_run_of_test_script(number: int) -> str:
    return subprocess.run(
        [sys.executable, "-c", TEST_RUN_SCRIPT, str(number)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


@pytest.mark.timeout(420)
def test_tool_output_compaction_shortens_real_outputs_and_points_repeats_back(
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
        tmp_path, monkeypatch, product_sandbox, golden_image, steps, [ToolOutputCompaction()]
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
        e["details"]["tool_call_id"] for e in session.applied_by("tool_output_compaction")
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
        tmp_path, monkeypatch, product_sandbox, golden_image, steps, [ToolOutputCompaction()]
    )
    assert session.errors == []
    assert session.applied_by("tool_output_compaction")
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
        [ToolOutputCompaction({"delay_in_turns": 1})],
    )
    assert session.errors == []
    arrival = request_index_of_arrival(session, "call_3")
    original = original_result_text(session, "call_3")
    assert shown_result_text(session.requests[arrival], "call_3") == original
    assert len(shown_result_text(session.requests[arrival + 1], "call_3")) < 0.2 * len(original)


# -- mechanical compaction ----------------------------------------------------------------------


@pytest.mark.timeout(420)
def test_mechanical_compaction_shrinks_a_long_real_run_in_contiguous_windows(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    steps = coding_session_steps(cycles=8, modules=4)
    session = run_session(
        tmp_path,
        monkeypatch,
        product_sandbox,
        golden_image,
        steps,
        [mechanical_with_stand_in_models()],
        watch=("mechanical_compaction", "window"),
    )
    assert session.answer == {"answer": FINAL_ANSWER}
    assert session.errors == []
    assert len(session.requests) == len(steps) + 1
    assert_every_request_pairs_up(session.model)

    windows = [e["details"]["window"] for e in window_events(session)]
    assert len(windows) >= 5
    assert windows[0]["first_turn"] == 0
    for earlier, later in zip(windows, windows[1:]):
        assert later["first_turn"] == earlier["last_turn"] + 1, "windows are not contiguous"
    assert all(window["chars_after"] < window["chars_before"] for window in windows)

    original_size = len(json.dumps(messages_without_envelope(session.transcript)))
    assert size_of(session.requests[-1]) < 0.85 * original_size, (
        size_of(session.requests[-1]),
        original_size,
    )

    fired = session.watched_before_request
    views = [shown_view(conversation(request)) for request in session.requests]
    stable = 0
    for index in range(2, len(views)):
        if fired[index] == fired[index - 1] == fired[index - 2]:
            assert first_difference(views[index - 1], views[index]) is None, (
                f"request {index}: the prompt before the new turn changed with no window"
            )
            stable += 1
    assert stable >= 10


@pytest.mark.timeout(420)
def test_a_window_stays_applied_in_the_request_after_it(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    session = run_session(
        tmp_path,
        monkeypatch,
        product_sandbox,
        golden_image,
        coding_session_steps(cycles=3, modules=4),
        [mechanical_with_stand_in_models()],
        watch=("mechanical_compaction", "window"),
    )
    assert session.errors == []
    fired = session.watched_before_request
    assert fired[-1] >= 1
    views = [shown_view(conversation(request)) for request in session.requests]
    for index in range(1, len(views)):
        if fired[index] == fired[index - 1]:
            assert first_difference(views[index - 1], views[index]) is None, (
                f"request {index} shows a message of request {index - 1} differently with no "
                "window in between"
            )


def require_scikit_learn() -> None:
    try:
        import joblib  # noqa: F401
        import numpy  # noqa: F401
        import sklearn  # noqa: F401
    except ImportError as error:
        pytest.fail(
            "the shipped mechanical compaction models need scikit-learn, joblib and numpy "
            f"({error}); install the project with its dev or cost-optimization extra: "
            "uv sync --extra dev"
        )


@pytest.mark.timeout(420)
def test_mechanical_compaction_runs_with_the_shipped_models_on_a_real_run(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    require_scikit_learn()
    plugin = MechanicalCompaction(
        MechanicalCompactionOptions(write_read_ratio=1.0, tool_output_compactor=None)
    )
    steps = coding_session_steps(cycles=8, modules=4)
    session = run_session(
        tmp_path,
        monkeypatch,
        product_sandbox,
        golden_image,
        steps,
        [plugin],
        watch=("mechanical_compaction", "window"),
    )
    assert session.answer == {"answer": FINAL_ANSWER}
    assert session.errors == []
    assert_every_request_pairs_up(session.model)
    assert window_events(session), "no window was applied with the shipped models"
    original_size = len(json.dumps(messages_without_envelope(session.transcript)))
    assert size_of(session.requests[-1]) < original_size


# -- subtask compaction -------------------------------------------------------------------------


@pytest.mark.timeout(420)
def test_subtask_compaction_replaces_closed_turns_with_a_summary_and_keeps_the_open_segment(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    steps = coding_session_steps(cycles=6, modules=4)
    session = run_session(
        tmp_path,
        monkeypatch,
        product_sandbox,
        golden_image,
        steps,
        [SubtaskCompaction({"interval_segments": 2})],
    )
    assert session.answer == {"answer": FINAL_ANSWER}
    assert session.errors == []
    assert_every_request_pairs_up(session.model)

    compactions = [e["details"] for e in session.applied_by("subtask_compaction")]
    assert len(compactions) >= 3
    assert all(c["summary_chars"] > 0 and c["turns_removed"] >= 3 for c in compactions)

    def summaries(request):
        return [
            block["text"]
            for message in conversation(request)
            for block in message["blocks"]
            if block.get("type") == "text" and block["text"].startswith(SUMMARY_HEADER)
        ]

    counts = [len(summaries(request)) for request in session.requests]
    first = next(index for index, count in enumerate(counts) if count)
    assert counts[:first] == [0] * first
    assert counts == sorted(counts), "a summary disappeared from a later request"
    assert counts[-1] == len(compactions)
    sizes = [size_of(request) for request in session.requests]
    assert sizes[first] < sizes[first - 1], "the request after the first compaction did not shrink"

    def call_ids(request):
        return {
            block["id"]
            for message in conversation(request)
            for block in message["blocks"]
            if block.get("type") == "tool_use"
        }

    before_compaction = call_ids(session.requests[first - 1])
    after_compaction = call_ids(session.requests[first])
    read_call, search_call = "call_3", "call_4"
    assert {read_call, search_call} <= before_compaction
    assert not {read_call, search_call} & after_compaction, "exploration turns were not removed"
    assert after_compaction == {"call_5"}, "the open segment was not kept alone"

    final_calls = call_ids(session.requests[-1])
    assert {"call_23", "call_24", "call_25", "call_26"} <= final_calls
    assert not {"call_3", "call_4", "call_6", "call_7", "call_8"} & final_calls

    last_summary = summaries(session.requests[-1])[-1]
    assert "Last test:" in last_summary
    assert "FAILED tests/test_orders.py::test_checkout_total_" in "\n".join(
        summaries(session.requests[-1])
    )
    assert f"python3 {TEST_RUN_PATH} 1" in "\n".join(summaries(session.requests[-1]))

    recorded_calls = {
        block["id"]
        for message in session.transcript
        for block in message.get("blocks", [])
        if block.get("type") == "tool_use"
    }
    assert recorded_calls == {f"call_{number}" for number in range(len(steps))}


# -- filesystem metadata index ------------------------------------------------------------------

QUERY_TOOL = "query_code_index"
RENAMED_FUNCTION = "handle_3_step_7_renamed"
ADDED_FILE = f"{INDEXED_ROOT}/added_module.py"


def index_plugin(tmp_path, **options) -> FilesystemMetadataIndex:
    return FilesystemMetadataIndex(
        {
            "root": INDEXED_ROOT,
            "min_files": 10,
            "cache_dir": str(tmp_path / "index_cache"),
            **options,
        }
    )


def query_step(sql: str):
    return QUERY_TOOL, {"sql": sql}


def answer_to(session, call_id: str) -> dict:
    """The index's answer to the query tool call *call_id*, as the model received it."""
    return json.loads(shown_result_text(session.requests[-1], call_id))


def refresh_events(agent) -> "list[dict]":
    return logged_events(agent, "filesystem_metadata_index_refresh")


def offered_tool_names(request: dict) -> "list[str]":
    tools = split_request_envelope(request["messages"])[1]["tools"] or []
    return [(tool.get("function") or tool).get("name") for tool in tools]


@pytest.mark.timeout(420)
def test_the_model_queries_the_code_index_through_its_tool_and_sees_its_own_edits(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    module_3 = f"{INDEXED_ROOT}/module_3.py"
    steps = [
        query_step("SELECT path, kind, line_start FROM definitions WHERE name = 'handle_3_step_7'"),
        (
            "edit",
            {
                "file_path": module_3,
                "old_string": "def handle_3_step_7(",
                "new_string": f"def {RENAMED_FUNCTION}(",
            },
        ),
        query_step(f"SELECT path FROM definitions WHERE name = '{RENAMED_FUNCTION}'"),
        query_step("SELECT COUNT(*) FROM definitions WHERE name = 'handle_3_step_7'"),
        write_step(ADDED_FILE, "def brand_new_function():\n    return 1\n"),
        bash_step(f"rm {INDEXED_ROOT}/module_5.py"),
        query_step("SELECT path FROM definitions WHERE name = 'brand_new_function'"),
        query_step("SELECT COUNT(*) FROM files WHERE path = 'module_5.py'"),
        query_step("SELECT COUNT(*) FROM files"),
        bash_step("test ! -e /index && echo no_index_directory_in_the_sandbox"),
    ]
    prompt = "Find where handle_3_step_7 is defined."
    session = run_session(
        tmp_path,
        monkeypatch,
        product_sandbox,
        golden_image,
        steps,
        [CodeTreeAtEngineStart(), index_plugin(tmp_path)],
        prompt=prompt,
        after_run=refresh_events,
    )
    assert session.answer == {"answer": FINAL_ANSWER}
    assert session.errors == []

    assert QUERY_TOOL in offered_tool_names(session.requests[0])
    description = describe_index(QUERY_TOOL, INDEXED_ROOT, 200)
    for index, request in enumerate(session.requests):
        assert any(f"{prompt}\n\n{description}" in text for text in user_texts(request)), (
            f"request {index} does not carry the description after the skill prompt"
        )

    first = answer_to(session, "call_0")
    assert first["columns"] == ["path", "kind", "line_start"]
    assert first["rows"] == [["module_3.py", "function", first["rows"][0][2]]]
    assert answer_to(session, "call_2")["rows"] == [["module_3.py"]]
    assert answer_to(session, "call_3")["rows"] == [[0]]
    assert answer_to(session, "call_6")["rows"] == [["added_module.py"]]
    assert answer_to(session, "call_7")["rows"] == [[0]]
    assert answer_to(session, "call_8")["rows"] == [[INDEXED_MODULES]]  # one added, one removed
    assert "no_index_directory_in_the_sandbox" in result_output(
        shown_result_text(session.requests[-1], "call_9")
    )

    refreshes = session.after_run
    assert [event["tool_name"].rsplit("__", 1)[-1] for event in refreshes] == [
        "edit",
        "write",
        "bash",
    ]
    assert [(e["files_indexed"], e["files_removed"]) for e in refreshes] == [
        (1, 0),
        (1, 0),
        (0, 1),
    ]
    mount = session.applied_by("filesystem_metadata_index")[0]["details"]
    assert mount["indexed_files"] == INDEXED_MODULES and mount["cache_hit"] is False
    assert mount["n_definitions"] == INDEXED_MODULES * INDEXED_FUNCTIONS_PER_MODULE


@pytest.mark.timeout(420)
def test_a_second_run_over_the_same_files_loads_the_cached_index(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    steps = [
        query_step("SELECT COUNT(*) FROM files"),
        query_step("SELECT COUNT(*) FROM definitions"),
    ]
    mounts, answers = [], []
    for run in range(2):
        session = run_session(
            tmp_path / f"run_{run}",
            monkeypatch,
            product_sandbox,
            golden_image,
            steps,
            [CodeTreeAtEngineStart(), index_plugin(tmp_path)],
        )
        assert session.errors == []
        mounts.append(
            [
                e["details"]
                for e in session.applied_by("filesystem_metadata_index")
                if "indexed_files" in e["details"]
            ]
        )
        answers.append([answer_to(session, "call_0")["rows"], answer_to(session, "call_1")["rows"]])
    assert [m[0]["cache_hit"] for m in mounts] == [False, True]
    assert mounts[0][0]["db_bytes"] == mounts[1][0]["db_bytes"]
    assert (
        answers[0]
        == answers[1]
        == [
            [[INDEXED_MODULES]],
            [[INDEXED_MODULES * INDEXED_FUNCTIONS_PER_MODULE]],
        ]
    )


# -- the five plugins together ------------------------------------------------------------------


def stack_plugins(tmp_path):
    mechanical = mechanical_with_stand_in_models(compact_system_prompt=True)
    subtask = SubtaskCompaction({"interval_segments": 3})
    return [
        CodeTreeAtEngineStart(),
        BatchedToolCalls(),
        ToolOutputCompaction(),
        mechanical,
        subtask,
        index_plugin(tmp_path),
    ]


@pytest.mark.timeout(420)
def test_the_five_plugins_stacked_on_one_long_real_run(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    steps = coding_session_steps(cycles=8, modules=4)
    baseline = run_session(
        tmp_path / "baseline", monkeypatch, product_sandbox, golden_image, steps, []
    )
    stacked = run_session(
        tmp_path / "stacked",
        monkeypatch,
        product_sandbox,
        golden_image,
        steps,
        stack_plugins(tmp_path),
    )
    assert baseline.answer == {"answer": FINAL_ANSWER}
    assert stacked.answer == {"answer": FINAL_ANSWER}
    assert stacked.errors == []
    assert len(stacked.requests) == len(baseline.requests) == len(steps) + 1
    assert_every_request_pairs_up(stacked.model)
    assert {e["plugin"] for e in stacked.applied_events} - {"code_tree_at_engine_start"} == {
        "batched_tool_calls",
        "tool_output_compaction",
        "mechanical_compaction",
        "subtask_compaction",
        "filesystem_metadata_index",
    }
    assert size_of(stacked.requests[-1]) < 0.5 * size_of(baseline.requests[-1]), (
        size_of(stacked.requests[-1]),
        size_of(baseline.requests[-1]),
    )
    for index, request in enumerate(stacked.requests):
        assert sum(text.count(CALLING_RULES) for text in user_texts(request)) == 1, (
            f"request {index}"
        )
    for number in range(len(steps)):
        call = f"call_{number}"
        assert original_result_text(stacked, call) == original_result_text(baseline, call), call

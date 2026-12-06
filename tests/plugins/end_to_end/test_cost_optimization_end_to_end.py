"""The five cost-optimization plugins on real runs: ``agent.run()`` through the orchestrator, the
engine, the host servers, a real sandbox, the harness daemon and the native harness running its own
tools. Only the model is scripted."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from plugins.cost_optimization._filesystem_metadata_index_builder import describe_index
from plugins.cost_optimization.batched_tool_calls import CALLING_RULES, BatchedToolCalls
from plugins.cost_optimization.filesystem_metadata_index import FilesystemMetadataIndex
from plugins.cost_optimization.mechanical_compaction import (
    MechanicalCompaction,
    MechanicalCompactionOptions,
)
from plugins.cost_optimization.subtask_compaction import SubtaskCompaction
from plugins.cost_optimization._subtask_compaction_labels import SUMMARY_HEADER
from plugins.cost_optimization.tool_output_compaction import POINTER, ToolOutputCompaction
from tests.plugins.cost_optimization.test_mechanical_compaction import constant_models
from tests.plugins.end_to_end.real_run import FINAL_ANSWER
from tests.plugins.end_to_end.real_run_cost_optimization import (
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
MODEL_PRICE_TABLE = (1.0, 0.1, 1.25, 5.0)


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

INDEX_QUERY_SCRIPT = f'''
import json
import os
import sqlite3

database = sqlite3.connect("file:/index/code.db?mode=ro", uri=True)
found = {{}}
found["tables"] = sorted(
    row[0] for row in database.execute("select name from sqlite_master where type = 'table'")
)
found["file_mode"] = oct(os.stat("/index/code.db").st_mode & 0o777)
found["files"] = database.execute("select count(*) from files").fetchone()[0]
found["definitions"] = database.execute("select count(*) from definitions").fetchone()[0]
found["function_rows"] = database.execute(
    "select path, kind, line_start, line_end from definitions where name = 'handle_3_step_7'"
).fetchall()
path, kind, start, end = found["function_rows"][0]
with open("{INDEXED_ROOT}/" + path) as source:
    source_lines = source.read().splitlines()
found["function_line_text"] = source_lines[start - 1]
found["span_ends_on_return"] = source_lines[end - 1].strip().startswith("return")
raw = open("/index/code.db", "rb").read()
long_lines = [line.strip() for line in source_lines if len(line.strip()) > 40]
found["source_lines_checked"] = len(long_lines)
found["source_lines_stored"] = sum(line.encode() in raw for line in long_lines)
print(json.dumps(found))
'''


def index_plugin(tmp_path, **options) -> FilesystemMetadataIndex:
    return FilesystemMetadataIndex(
        {
            "root": INDEXED_ROOT,
            "min_files": 10,
            "cache_dir": str(tmp_path / "index_cache"),
            **options,
        }
    )


def sandbox_has_index(agent) -> bool:
    output, return_code = agent.sandbox.exec("test -e /index", workdir="/", timeout=30)
    return return_code == 0


@pytest.mark.timeout(420)
def test_filesystem_metadata_index_is_in_the_sandbox_during_the_run_and_gone_after_it(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    query_path = "/tmp/index_query.py"
    steps = [
        write_step(query_path, INDEX_QUERY_SCRIPT),
        bash_step(f"python3 {query_path}"),
        bash_step("ls -la /index"),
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
        after_run=sandbox_has_index,
    )
    assert session.answer == {"answer": FINAL_ANSWER}
    assert session.errors == []
    found = json.loads(result_output(shown_result_text(session.requests[-1], "call_1")))
    assert found["tables"] == ["definitions", "files"]
    assert found["file_mode"] == "0o444"
    assert found["files"] == INDEXED_MODULES
    assert found["definitions"] == INDEXED_MODULES * INDEXED_FUNCTIONS_PER_MODULE
    assert found["function_rows"][0][:2] == ["module_3.py", "function"]
    assert found["function_line_text"].startswith("def handle_3_step_7(")
    assert found["span_ends_on_return"]
    assert found["source_lines_checked"] > 100
    assert found["source_lines_stored"] == 0, "the index holds the text of source files"
    listing = result_output(shown_result_text(session.requests[-1], "call_2"))
    assert "code.db" in listing

    description = describe_index("/index", INDEXED_ROOT)
    for index, request in enumerate(session.requests):
        assert any(f"{prompt}\n\n{description}" in text for text in user_texts(request)), (
            f"request {index} does not carry the description after the skill prompt"
        )
    mount = session.applied_by("filesystem_metadata_index")[0]["details"]
    assert mount["indexed_files"] == INDEXED_MODULES and mount["cache_hit"] is False
    assert session.after_run is False, "the index is still in the sandbox after the run"


@pytest.mark.timeout(420)
def test_a_second_run_over_the_same_files_reuses_the_cached_index(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    steps = [bash_step("ls /index")]
    mounts = []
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
        assert "code.db" in result_output(shown_result_text(session.requests[-1], "call_0"))
    assert [m[0]["cache_hit"] for m in mounts] == [False, True]
    assert mounts[0][0]["db_bytes"] == mounts[1][0]["db_bytes"]


# -- the five plugins together ------------------------------------------------------------------


def stack_plugins(tmp_path):
    mechanical = mechanical_with_stand_in_models(compact_system_prompt=True)
    subtask = SubtaskCompaction(
        {
            "interval_segments": 3,
            "system_prompt_line_scorer": mechanical.line_scorer(),
            "remaining_calls": MEASURED_REMAINING_CALLS,
            "model_price_table": MODEL_PRICE_TABLE,
        }
    )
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

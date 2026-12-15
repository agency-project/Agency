"""Mechanical compaction: the window rewrite, the reuse decision, the system prompt, the attach
checks and the data a later layer reads.

Most tests give the plugin stand-in reuse models (objects with the same keys as the shipped ones),
so they run without scikit-learn. The tests of the shipped models skip when scikit-learn is not
installed.
"""

from __future__ import annotations

import json
import sys
import warnings

import pytest

from agency.llm.message_store import MessageStore, split_request_envelope, with_tool_schema
from agency.plugin_infra import PluginRegistry, PluginRuntime
from agency.plugin_infra.plugin import ErrorPolicy
from plugins.cost_optimization import _mechanical_compaction_reuse_models as models_module
from plugins.cost_optimization import _mechanical_compaction_window as window_module
from plugins.cost_optimization._mechanical_compaction_text_features import (
    ToolCallRecord,
    view_rows,
    window_line_features,
)
from plugins.cost_optimization.plugin_mechanical_compaction import (
    DEFAULT_PRICE_TABLE,
    MechanicalCompaction,
    MechanicalCompactionOptions,
    ReuseModels,
    ReuseModelUnavailable,
    ToolOutputCompactionRequest,
    build_reuse_line_scorer,
    shipped_remaining_calls,
)
from tests.engine.host_servers_tests.test_llm_handler_unusable_responses import (
    GOOD_TOOL,
    server_with,
)
from tests.plugin_infra.test_wiring import RecordingBackend

INSTANCE_NAME = "mechanical_compaction"
ORIGIN = f"plugin:{INSTANCE_NAME}"
NOISY = (
    "=== test session starts ===\n"
    + "\n".join(f"tests/test_a.py::test_case_{i} PASSED [{i % 100}%]" for i in range(300))
    + "\n=== 300 passed ===\n"
)
CODE = "\n".join(
    f"{i}: def function_number_{i}(argument_value): return argument_value + {i}" for i in range(60)
)
SYSTEM_LINES = [f"rule {k}: " + "x" * 40 for k in range(20)]


# -- stand-in reuse models ----------------------------------------------------------------------


class ConstantModel:
    """A classifier that gives every row the same probability."""

    def __init__(self, probability):
        self.probability = probability
        self.rows_scored = 0

    def predict_proba(self, rows):
        self.rows_scored += len(rows)
        return [[1 - self.probability, self.probability] for _ in rows]


class PositionModel:
    """High probability for the rows whose first input is below the threshold, low for the rest."""

    def __init__(self, high=1.0, low=0.0, threshold=0.5):
        self.high, self.low, self.threshold = high, low, threshold
        self.rows_scored = 0

    def predict_proba(self, rows):
        self.rows_scored += len(rows)
        return [
            [1 - p, p] for p in (self.high if row[0] < self.threshold else self.low for row in rows)
        ]


class LinearCalibration:
    def __init__(self, at_zero=0.0, at_one=1.0):
        self.at_zero, self.at_one = at_zero, at_one

    def predict(self, values):
        return [self.at_zero + (self.at_one - self.at_zero) * min(1.0, max(0.0, v)) for v in values]


def reuse_entry(model, names=("chars",), calibration=None, returns_per_back=1.0):
    return {
        "model": model,
        "names": list(names),
        "fixed": {"removed": 1.0},
        "output_calibration": calibration or LinearCalibration(),
        "returns_per_back": returns_per_back,
    }


def constant_models(p_output, p_line, calibration=None):
    return ReuseModels(
        reuse_entry(ConstantModel(p_output), calibration=calibration),
        reuse_entry(ConstantModel(p_line), calibration=calibration),
    )


def position_models():
    """Line model: probability 1 for the first half of an output's lines and 0 for the second,
    and a 10% chance of a return at probability 0."""
    calibration = LinearCalibration(0.1, 0.9)
    return ReuseModels(
        reuse_entry(ConstantModel(0.9), calibration=calibration),
        reuse_entry(PositionModel(), names=("rel",), calibration=calibration),
    )


# -- running the plugin -------------------------------------------------------------------------


class StrictMechanicalCompaction(MechanicalCompaction):
    """The plugin, with its errors raised and every request handled again, as tests need."""

    error_policy = ErrorPolicy.RAISE
    replay_on_retry = False


def make_runtime(models, **options):
    options.setdefault("remaining_calls", (30.0,) * 50)
    options.setdefault("write_read_ratio", 1.0)
    options.setdefault("tool_output_compactor", None)
    plugin = StrictMechanicalCompaction(
        MechanicalCompactionOptions(reuse_models=models, **options), instance_name=INSTANCE_NAME
    )
    runtime = PluginRuntime([plugin], registry=PluginRegistry())
    runtime.attach()
    return runtime, MessageStore()


def send(runtime, store, messages):
    digests = store.add_messages(messages)
    runtime.apply_llm_egress(store, messages, digests, "request")
    return store.materialize(digests)


def run_state(runtime):
    return runtime.state.plugin_run_state(INSTANCE_NAME)


def last_window(runtime):
    return run_state(runtime)["window_boundaries"][-1]


def techniques(runtime):
    return last_window(runtime)["techniques"]


def task():
    return {"role": "user", "blocks": [{"type": "text", "text": "fix the bug"}]}


def call(n, name="bash", extra_blocks=(), **arguments):
    return {
        "role": "assistant",
        "blocks": [
            {"type": "text", "text": f"step {n}"},
            *extra_blocks,
            {"type": "tool_use", "id": f"c{n}", "name": name, "arguments": json.dumps(arguments)},
        ],
    }


def result(n, text="ok"):
    return {
        "role": "tool",
        "blocks": [{"type": "tool_result", "tool_call_id": f"c{n}", "text": text}],
    }


def read_body(i):
    return CODE.replace("function_number", f"fn{i}_number")


def read_turns(first, count, prefix="f"):
    out = []
    for i in range(first, first + count):
        out += [call(i, "read", file_path=f"/testbed/{prefix}{i}.py"), result(i, read_body(i))]
    return out


def reads(n):
    return [task(), *read_turns(0, n)]


def conversation(*turns):
    """The task message and one (call message, result message) pair per turn."""
    out = [task()]
    for pair in turns:
        out += list(pair)
    return out


def shown_texts(shown):
    return [block.get("text") for message in shown for block in message["blocks"]]


def tool_text(shown, n):
    for message in shown:
        for block in message["blocks"]:
            if block.get("type") == "tool_result" and block["tool_call_id"] == f"c{n}":
                return block["text"]
    raise AssertionError(f"no result c{n}")


def call_arguments(shown, n):
    for message in shown:
        for block in message["blocks"]:
            if block.get("type") == "tool_use" and block["id"] == f"c{n}":
                return json.loads(block["arguments"])
    raise AssertionError(f"no call c{n}")


# -- options and attach -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        {"price_table": (1.0, 2.0, 3.0)},
        {"price_table": (1.0, 2.0, 3.0, "x")},
        {"remaining_calls": ()},
        {"remaining_calls": (-1.0,)},
        {"write_read_ratio": 0},
        {"veto_probability": 1.5},
        {"tool_output_compactor": "something_else"},
    ],
)
def test_options_are_checked(bad):
    with pytest.raises(ValueError):
        MechanicalCompactionOptions(**bad)


def test_the_defaults_are_the_measured_configuration():
    options = MechanicalCompactionOptions()
    assert options.price_table == DEFAULT_PRICE_TABLE == (1.1e-7, 1.1e-8, 1.375e-7, 5.5e-7)
    assert options.write_read_ratio == 12.5
    assert options.veto_probability == 0.3
    assert options.markers and options.compact_system_prompt
    assert options.remaining_calls is None and options.reuse_models is None
    assert options.tool_output_compactor is None


def test_the_shipped_remaining_calls_table_is_the_measured_table():
    table = shipped_remaining_calls()
    assert len(table) == 301
    assert table[:4] == (26.0, 25.0, 24.0, 23.0)


def test_the_plugin_is_registered_by_its_import_reference():
    from agency.plugin_infra import load_plugin_type

    plugin_type = load_plugin_type(
        "plugins.cost_optimization.plugin_mechanical_compaction:MechanicalCompaction"
    )
    assert plugin_type is MechanicalCompaction and plugin_type.name == "mechanical_compaction"


def simulate_missing_libraries(monkeypatch, missing=("sklearn",)):
    real = models_module.importlib.import_module

    def fake(name, *args, **kwargs):
        if name in missing:
            raise ImportError(f"No module named {name!r}")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(models_module.importlib, "import_module", fake)


def test_attach_fails_with_an_install_message_when_the_model_libraries_cannot_be_imported(
    monkeypatch,
):
    simulate_missing_libraries(monkeypatch, missing=("sklearn", "joblib", "numpy"))
    runtime = PluginRuntime([MechanicalCompaction()], registry=PluginRegistry())
    with pytest.raises(ReuseModelUnavailable) as excinfo:
        runtime.attach()
    message = str(excinfo.value)
    for needle in ("scikit-learn", "joblib", "numpy", "pip install", "reuse_models", "optional"):
        assert needle in message


def test_attach_names_only_the_libraries_that_are_missing(monkeypatch):
    simulate_missing_libraries(monkeypatch, missing=("sklearn",))
    with pytest.raises(ReuseModelUnavailable) as excinfo:
        models_module.check_model_libraries()
    assert "not importable: scikit-learn" in str(excinfo.value)


def test_a_failing_attach_stops_the_run_before_any_request(monkeypatch):
    simulate_missing_libraries(monkeypatch)
    runtime = PluginRuntime([MechanicalCompaction()], registry=PluginRegistry())
    with pytest.raises(ReuseModelUnavailable):
        runtime.attach()
    assert runtime.state.event_count("plugin_applied") == 0


@pytest.mark.parametrize(
    "broken,needle",
    [
        ({"output": {}, "line": {}}, "lacks the keys"),
        ("not models", "ReuseModels or a dictionary"),
        (
            ReuseModels(
                {
                    "model": ConstantModel(0.5),
                    "names": [],
                    "output_calibration": LinearCalibration(),
                },
                reuse_entry(ConstantModel(0.5)),
            ),
            "no 'fixed' inputs",
        ),
        (
            ReuseModels(
                reuse_entry(object()),
                reuse_entry(ConstantModel(0.5)),
            ),
            "no predict_proba",
        ),
    ],
)
def test_attach_rejects_reuse_models_that_are_not_usable(broken, needle):
    runtime = PluginRuntime(
        [MechanicalCompaction(MechanicalCompactionOptions(reuse_models=broken))],
        registry=PluginRegistry(),
    )
    with pytest.raises(ReuseModelUnavailable, match=needle):
        runtime.attach()


def test_attach_fails_clearly_when_the_rule_library_cannot_be_imported(monkeypatch):
    import plugins.cost_optimization as package

    # An import by `from . import name` finds a module already set as an attribute of its
    # package before it looks in sys.modules, so both are hidden.
    monkeypatch.delattr(package, "_tool_output_compaction", raising=False)
    monkeypatch.setitem(sys.modules, "plugins.cost_optimization._tool_output_compaction", None)
    options = MechanicalCompactionOptions(
        reuse_models=constant_models(0.1, 0.1), tool_output_compactor="rule_library"
    )
    runtime = PluginRuntime([MechanicalCompaction(options)], registry=PluginRegistry())
    with pytest.raises(RuntimeError, match="rule library"):
        runtime.attach()


# -- the window rewrite -------------------------------------------------------------------------


def test_a_window_drops_unused_reads_up_to_the_tip_and_is_stable():
    runtime, store = make_runtime(constant_models(0.1, 0.1))
    messages = reads(5)
    shown = send(runtime, store, messages)
    window = last_window(runtime)
    assert (window["first_turn"], window["last_turn"]) == (0, 4)
    assert techniques(runtime)["drop unused outputs"]["items"] >= 3
    assert "[omitted:" not in tool_text(shown, 4)
    assert "[omitted:" in tool_text(shown, 0)
    assert [block["id"] for m in shown for block in m["blocks"] if block["type"] == "tool_use"] == [
        f"c{i}" for i in range(5)
    ]
    patches = dict(store.message_patch_lookup)
    send(runtime, store, messages)
    assert store.message_patch_lookup == patches
    assert run_state(runtime)["windows_applied"] == 1
    more = messages + [call(5, "read", file_path="/testbed/x.py"), result(5, read_body(5))]
    longer = send(runtime, store, more)
    assert run_state(runtime)["windows_applied"] == 1
    assert longer[: len(shown)] == shown


def test_a_window_keeps_the_used_lines_and_the_final_copy():
    runtime, store = make_runtime(constant_models(0.9, 0.9), veto_probability=0)
    used = "def function_number_7(argument_value): return argument_value + 7"
    messages = [
        task(),
        call(0, "bash", command="pytest -q"),
        result(0, NOISY),
        call(1, "bash", command="pytest -q"),
        result(1, NOISY),
        call(2, "read", file_path="/testbed/a.py"),
        result(2, CODE),
        call(3, "edit", file_path="/testbed/a.py", old_string=used, new_string="x"),
        result(3, "ok"),
        call(4, "bash", command="ls"),
        result(4, "a.py"),
    ]
    shown = send(runtime, store, messages)
    assert techniques(runtime)["drop replaced copies"]["items"] == 1
    assert tool_text(shown, 0).startswith("[omitted:")
    assert "omitted" not in tool_text(shown, 1)[:40]


@pytest.mark.parametrize("ratio,applied", [(1e9, False), (1.0, True)])
def test_a_window_is_applied_only_when_the_saving_pays_for_the_write(ratio, applied):
    runtime, store = make_runtime(constant_models(0.1, 0.1), write_read_ratio=ratio)
    send(runtime, store, reads(6))
    assert (run_state(runtime)["windows_applied"] == 1) is applied
    assert bool(store.message_patch_lookup) is applied


@pytest.mark.parametrize("probability,kept", [(0.9, True), (0.1, False)])
def test_unused_outputs_follow_the_reuse_models(probability, kept):
    runtime, store = make_runtime(constant_models(probability, probability))
    send(runtime, store, reads(5))
    stats = techniques(runtime) if run_state(runtime)["window_boundaries"] else None
    if kept:
        assert stats is None
        assert not store.message_patch_lookup
    else:
        assert stats["drop unused outputs"]["items"] > 0


def test_an_unused_output_kept_by_the_reuse_models_is_counted():
    runtime, store = make_runtime(constant_models(0.9, 0.9), write_read_ratio=0.001)
    messages = reads(5) + [
        call(5, "bash", command="ls " + "x" * 80),
        result(5, "a.py"),
        call(6, "bash", command="ls " + "x" * 80),
        result(6, "a.py"),
    ]
    send(runtime, store, messages)
    stats = techniques(runtime)
    assert stats["kept by the reuse prediction"]["items"] > 0
    assert stats["drop unused outputs"]["items"] == 0


def test_an_output_the_model_asked_for_again_after_a_drop_stays():
    runtime, store = make_runtime(constant_models(0.1, 0.1))

    messages = reads(5)
    send(runtime, store, messages)
    assert techniques(runtime)["drop unused outputs"]["items"] > 0
    assert tool_text(send(runtime, store, messages), 0).startswith("[omitted:")
    messages += [call(5, "read", file_path="/testbed/f0.py"), result(5, read_body(0))]
    messages += read_turns(6, 5, prefix="g")
    shown = send(runtime, store, messages)
    assert tool_text(shown, 5) == read_body(0)
    assert tool_text(shown, 6).startswith("[omitted:")


@pytest.mark.parametrize("probability,kept", [(0.9, True), (0.1, False)])
def test_the_veto_keeps_what_the_reuse_models_want(probability, kept):
    runtime, store = make_runtime(
        constant_models(probability, probability), veto_probability=0.5, write_read_ratio=0.001
    )
    messages = [
        task(),
        call(0, "bash", command="pytest -q"),
        result(0, NOISY),
        call(1, "bash", command="pytest -q"),
        result(1, NOISY),
        call(2, "bash", command="ls"),
        result(2, "a.py"),
        call(3, "bash", command="ls -la"),
        result(3, "a.py"),
    ]
    send(runtime, store, messages)
    if kept:
        assert not run_state(runtime)["window_boundaries"] or (
            techniques(runtime)["drop replaced copies"]["items"] == 0
            and techniques(runtime)["kept by the combined score"]["items"] > 0
        )
    else:
        stats = techniques(runtime)
        assert stats["drop replaced copies"]["items"] > 0
        assert stats["kept by the combined score"]["items"] == 0


def test_a_run_of_removed_lines_shorter_than_the_minimum_stays():
    lines = ["x" * 99] * 3 + ["short"] + ["y" * 99] * 3
    assert window_module.with_short_runs(lines, set(range(7)), {0, 1, 2, 4, 5, 6}) == set(range(7))
    assert window_module.with_short_runs(lines, set(range(7)), {3}) == {3}


def test_removed_runs_are_marked_with_the_file_and_line_numbers():
    lines = ["a", "b", "c", "d"]
    keep_lines = window_module.keep_lines
    assert keep_lines(lines, {0, 3}) == "a\n[2 lines omitted]\nd"
    labels = [("m.py", 10), ("m.py", 11), ("m.py", 12), ("m.py", 13)]
    assert keep_lines(lines, {0, 3}, labels) == "a\n[lines 11-12 omitted]\nd"
    mixed = [("m.py", 10), ("m.py", 11), (None, None), ("m.py", 13)]
    assert keep_lines(lines, {0}, mixed).endswith("[3 lines omitted]")
    across_files = [("m.py", 1), ("m.py", 2), ("n.py", 1), ("n.py", 2)]
    assert keep_lines(lines, {0, 3}, across_files) == "a\n[2 lines omitted]\nd"
    five = ["a", "b", "c", "d", "e"]
    two_files = [("m.py", 1), ("m.py", 2), ("m.py", 3), ("n.py", 1), ("n.py", 2)]
    assert (
        keep_lines(five, {2}, two_files) == "[m.py lines 1-2 omitted]\nc\n[n.py lines 1-2 omitted]"
    )


def test_removed_lines_leave_nothing_without_markers():
    lines = [f"line {i}" for i in range(6)]
    assert window_module.keep_lines(lines, {0, 5}) == "line 0\n[4 lines omitted]\nline 5"
    assert window_module.keep_lines(lines, {0, 5}, markers=False) == "line 0\nline 5"


def test_the_line_cut_off_removes_a_run_of_low_probability_lines_and_names_it():
    runtime, store = make_runtime(position_models(), price_table=(1.0, 1.0, 1.0, 1.0))
    shown = send(runtime, store, reads(5))
    text = tool_text(shown, 0)
    kept = read_body(0).splitlines()[:30]
    assert text == "\n".join([*kept, "[lines 30-59 omitted]"])
    assert tool_text(shown, 4) == read_body(4)
    entry = run_state(runtime)["compacted_outputs"]["c0"][0]
    assert entry["technique"] == "drop unused outputs"
    assert entry["removed_lines"] == list(range(30, 60))


@pytest.mark.parametrize("remaining,output_price,dropped", [(20.0, 1.0, True), (1.0, 1e4, False)])
def test_lines_go_only_when_the_saving_pays_for_a_reread(remaining, output_price, dropped):
    models = ReuseModels(
        reuse_entry(ConstantModel(0.0), calibration=LinearCalibration(0.1, 0.9)),
        reuse_entry(ConstantModel(0.0), calibration=LinearCalibration(0.1, 0.9)),
    )
    runtime, store = make_runtime(
        models,
        remaining_calls=(remaining,) * 50,
        price_table=(1.0, 1.0, 1.0, output_price),
        write_read_ratio=0.001,
    )
    send(runtime, store, reads(5))
    stats = techniques(runtime)
    assert (stats["drop unused outputs"]["items"] > 0) is dropped
    assert (stats["kept by the reuse prediction"]["items"] > 0) is (not dropped)


def test_a_window_names_its_anchor_message():
    runtime, store = make_runtime(constant_models(0.1, 0.1))
    messages = with_tool_schema(reads(5), [{"name": "read"}])
    send(runtime, store, messages)
    roles = [m.get("role") for m in messages]
    assert last_window(runtime)["anchor_message_index"] == roles.index("assistant") - 1
    assert last_window(runtime)["message_range"] == (roles.index("assistant"), len(messages))


# -- the techniques -----------------------------------------------------------------------------


def isolated_runtime(**options):
    """Reuse models that keep every unused output, and no veto: only the other techniques act."""
    options.setdefault("veto_probability", 0)
    options.setdefault("write_read_ratio", 0.001)
    return make_runtime(constant_models(0.99, 0.99), **options)


def filler(first, count):
    pair = []
    for n in range(first, first + count):
        pair += [call(n, "bash", command=f"echo filler {n}"), result(n, f"filler {n}")]
    return pair


def test_replaced_copies_keep_the_final_copy():
    runtime, store = isolated_runtime()
    messages = reads(1)[:1] + [
        call(0, "read", file_path="/testbed/a.py"),
        result(0, CODE),
        call(1, "read", file_path="/testbed/a.py"),
        result(1, CODE),
        *filler(2, 3),
    ]
    shown = send(runtime, store, messages)
    assert techniques(runtime)["drop replaced copies"]["items"] == 1
    assert tool_text(shown, 0).startswith("[omitted:")
    assert tool_text(shown, 1) == CODE


def test_an_unused_output_run_gets_a_shorter_pointer():
    runtime, store = make_runtime(constant_models(0.1, 0.1))
    long_command = "ls " + "directory_name_" * 8
    messages = [task()]
    for n in range(2):
        messages += [call(n, "bash", command=f"{long_command}{n}"), result(n, CODE)]
    messages += filler(2, 4)
    shown = send(runtime, store, messages)
    assert techniques(runtime)["collapse dead ends"]["items"] >= 1
    assert len(tool_text(shown, 1)) < len(f"[omitted: {long_command}1]")


def test_a_test_series_keeps_the_last_lines_of_the_earlier_runs():
    models = ReuseModels(reuse_entry(ConstantModel(0.9)), reuse_entry(ConstantModel(0.0)))
    runtime, store = make_runtime(models, veto_probability=0.5, write_read_ratio=0.001)
    messages = conversation(
        (call(0, "bash", command="pytest -q"), result(0, NOISY)),
        (call(1, "bash", command="pytest -q"), result(1, NOISY)),
        *[(call(n, "bash", command=f"echo {n}"), result(n, "x")) for n in range(2, 6)],
    )
    shown = send(runtime, store, messages)
    assert techniques(runtime)["reduce test series"]["items"] == 1
    assert tool_text(shown, 0).splitlines()[-1] == "=== 300 passed ==="
    assert len(tool_text(shown, 0)) < len(NOISY)


def test_a_failed_attempt_followed_by_the_same_tool_is_collapsed():
    runtime, store = isolated_runtime()
    failure = "Traceback (most recent call last):\n  File x.py\nNameError: name y is not defined"
    messages = conversation(
        (call(0, "bash", command="python x.py"), result(0, failure)),
        (call(1, "bash", command="python x.py --fixed"), result(1, "fine")),
        *[(call(n, "bash", command=f"echo {n}"), result(n, "x")) for n in range(2, 5)],
    )
    shown = send(runtime, store, messages)
    assert techniques(runtime)["collapse failed attempts"]["items"] == 1
    assert tool_text(shown, 0).startswith("[omitted: python x.py")


def test_a_view_loses_the_lines_an_edit_replaced():
    runtime, store = isolated_runtime()
    old = "\n".join(CODE.splitlines()[10:16])
    messages = conversation(
        (call(0, "read", file_path="/testbed/f.py"), result(0, CODE)),
        (
            call(1, "edit", file_path="/testbed/f.py", old_string=old, new_string="replacement"),
            result(1),
        ),
        *[(call(n, "bash", command=f"echo {n}"), result(n, "x")) for n in range(2, 5)],
    )
    shown = send(runtime, store, messages)
    assert techniques(runtime)["drop stale views"]["items"] == 1
    text = tool_text(shown, 0)
    assert "function_number_12(" not in text and "function_number_20(" in text


def test_an_output_is_cut_to_the_lines_a_later_call_used():
    runtime, store = isolated_runtime()
    body = "\n".join(f"{i}: result_{i} = unique_call_{i}(item_{i})" for i in range(60))
    used = body.splitlines()[30]
    messages = conversation(
        (call(0, "read", file_path="/testbed/f.py"), result(0, body)),
        (call(1, "bash", command=f"cat <<'EOF'\n{used}\nEOF"), result(1, "x")),
        *[(call(n, "bash", command=f"echo {n}"), result(n, "x")) for n in range(2, 6)],
    )
    shown = send(runtime, store, messages)
    assert techniques(runtime)["trim to used parts"]["items"] == 1
    text = tool_text(shown, 0)
    assert used in text and "unique_call_5(" not in text and "unique_call_27(" in text
    assert "omitted]" in text


def test_lines_an_earlier_output_already_showed_are_not_shown_again():
    runtime, store = isolated_runtime()
    messages = conversation(
        (call(0, "bash", command="python show_a.py"), result(0, CODE)),
        (call(1, "bash", command="python show_b.py"), result(1, CODE)),
        *[(call(n, "bash", command=f"echo {n}"), result(n, "x")) for n in range(2, 5)],
    )
    shown = send(runtime, store, messages)
    assert techniques(runtime)["remove duplicate lines"]["items"] >= 1
    assert tool_text(shown, 0) == CODE
    assert len(tool_text(shown, 1)) < len(CODE) // 2


def test_a_diff_of_an_edited_file_is_replaced_by_a_pointer():
    runtime, store = isolated_runtime()
    diff = "diff --git a/f.py b/f.py\n" + "\n".join(f"+changed line {i} in f.py" for i in range(20))
    messages = conversation(
        (call(0, "edit", file_path="/testbed/f.py", old_string="a", new_string="b"), result(0)),
        (call(1, "bash", command="git diff"), result(1, diff)),
        *[(call(n, "bash", command=f"echo {n}"), result(n, "x")) for n in range(2, 5)],
    )
    shown = send(runtime, store, messages)
    assert techniques(runtime)["keep one of edit and diff"]["items"] == 1
    assert tool_text(shown, 1) == "[omitted: git diff]"


def test_the_details_of_an_edit_are_dropped_once_the_file_is_looked_at_again():
    runtime, store = isolated_runtime()
    old, new = "old text " * 20, "new text " * 20
    messages = conversation(
        (call(0, "edit", file_path="/testbed/f.py", old_string=old, new_string=new), result(0)),
        (call(1, "read", file_path="/testbed/f.py"), result(1, CODE)),
        *[(call(n, "bash", command=f"echo {n}"), result(n, "x")) for n in range(2, 5)],
    )
    shown = send(runtime, store, messages)
    assert techniques(runtime)["drop stale edit details"]["items"] == 1
    arguments = call_arguments(shown, 0)
    assert arguments["old_string"] == arguments["new_string"] == "[edit details omitted]"
    assert arguments["file_path"] == "/testbed/f.py"


def test_a_written_file_is_shortened_once_the_file_is_edited_again():
    runtime, store = isolated_runtime()
    messages = conversation(
        (call(0, "write", file_path="/testbed/f.py", content=CODE), result(0)),
        (call(1, "edit", file_path="/testbed/f.py", old_string="a", new_string="b"), result(1)),
        *[(call(n, "bash", command=f"echo {n}"), result(n, "x")) for n in range(2, 5)],
    )
    shown = send(runtime, store, messages)
    assert techniques(runtime)["shorten written files"]["items"] == 1
    assert call_arguments(shown, 0)["content"] == "[edit details omitted]"


def test_a_long_one_off_script_is_shortened():
    runtime, store = isolated_runtime()
    script = (
        "python3 - <<'EOF'\n"
        + "\n".join(f"print({i})  # padding for length" for i in range(30))
        + "\nEOF"
    )
    messages = conversation(
        (call(0, "bash", command=script), result(0, "done")),
        *[(call(n, "bash", command=f"echo {n}"), result(n, "x")) for n in range(1, 5)],
    )
    shown = send(runtime, store, messages)
    assert techniques(runtime)["shorten one-off scripts"]["items"] == 1
    shortened = call_arguments(shown, 0)["command"]
    assert shortened.startswith("python3 - <<'EOF'") and f"{len(script)} chars" in shortened


def test_a_repeated_long_command_becomes_a_pointer_to_the_earlier_one():
    runtime, store = isolated_runtime()
    command = "grep -rn something_to_find " + "src/ " * 20
    messages = conversation(
        (call(0, "bash", command=command), result(0, "hit one")),
        (call(1, "bash", command=command), result(1, "hit two")),
        *[(call(n, "bash", command=f"echo {n}"), result(n, "x")) for n in range(2, 5)],
    )
    shown = send(runtime, store, messages)
    assert techniques(runtime)["pointers for repeated commands"]["items"] == 1
    assert call_arguments(shown, 0)["command"] == command
    assert call_arguments(shown, 1)["command"] == "[same command as earlier in the context]"


def test_thinking_and_narration_of_earlier_turns_are_dropped_and_the_newest_stays():
    runtime, store = isolated_runtime()

    def thinking(n):
        return {"type": "thinking", "text": f"thinking {n} " * 20, "signature": "sig"}

    messages = conversation(
        *[
            (call(n, "bash", extra_blocks=[thinking(n)], command=f"echo {n}"), result(n, "x"))
            for n in range(5)
        ]
    )
    shown = send(runtime, store, messages)
    stats = techniques(runtime)
    assert stats["drop thinking"]["items"] == 4
    assert stats["drop narration"]["items"] == 4
    texts = [t for t in shown_texts(shown) if t]
    assert "step 4" in texts and "step 0" not in texts
    assert any("thinking 4" in t for t in texts if isinstance(t, str))
    assert not any("thinking 0" in t for t in texts if isinstance(t, str))


def test_text_without_markers_leaves_nothing_where_it_was_removed():
    runtime, store = make_runtime(constant_models(0.1, 0.1), markers=False)
    shown = send(runtime, store, reads(5))
    assert tool_text(shown, 0) == ""


def test_a_tool_output_compactor_shortens_what_no_other_technique_changed():
    seen = []

    def compactor(text, request):
        seen.append(request)
        return text[:40]

    runtime, store = isolated_runtime(tool_output_compactor=compactor)
    messages = conversation(
        (call(0, "bash", command="python show.py"), result(0, CODE)),
        *[(call(n, "bash", command=f"echo {n}"), result(n, "x")) for n in range(1, 5)],
    )
    shown = send(runtime, store, messages)
    assert tool_text(shown, 0) == CODE[:40]
    assert techniques(runtime)["tool output compaction techniques"]["items"] >= 1
    request = next(r for r in seen if r.command == "python show.py")
    assert isinstance(request, ToolOutputCompactionRequest)
    assert request.tool_name == "bash" and request.prior_outputs == []


def test_a_tool_output_is_not_shortened_without_a_compactor():
    runtime, store = isolated_runtime()
    messages = conversation(
        (call(0, "bash", command="python show.py"), result(0, CODE)),
        *[(call(n, "bash", command=f"echo {n}"), result(n, "x")) for n in range(1, 5)],
    )
    assert tool_text(send(runtime, store, messages), 0) == CODE
    assert techniques(runtime)["tool output compaction techniques"]["items"] == 0


def test_the_rule_library_compactor_shortens_an_output_and_keeps_the_lines_it_is_told_to():
    from plugins.cost_optimization._mechanical_compaction_rule_library_adapter import (
        build_rule_library_compactor,
    )

    compact = build_rule_library_compactor()
    request = ToolOutputCompactionRequest(
        tool_name="bash",
        command="pytest -q",
        description="pytest -q",
        query="{}",
        prior_outputs=[],
    )
    assert len(compact(NOISY, request)) < len(NOISY)
    keep_everything = ToolOutputCompactionRequest(
        **{**request.__dict__, "keep_lines": frozenset(line.strip() for line in NOISY.splitlines())}
    )
    assert compact(NOISY, keep_everything) == NOISY


def test_the_rule_library_option_runs_the_library_in_the_window():
    runtime, store = isolated_runtime(tool_output_compactor="rule_library")
    messages = conversation(
        (call(0, "bash", command="pytest -q"), result(0, NOISY)),
        *[(call(n, "bash", command=f"echo {n}"), result(n, "x")) for n in range(1, 5)],
    )
    shown = send(runtime, store, messages)
    assert len(tool_text(shown, 0)) < len(NOISY)
    assert techniques(runtime)["tool output compaction techniques"]["chars_removed"] > 0


# -- the system prompt --------------------------------------------------------------------------


def system_and_task(text="\n".join(SYSTEM_LINES)):
    return [
        {"role": "system", "blocks": [{"type": "text", "text": text}]},
        task(),
    ]


@pytest.mark.parametrize("markers", [True, False])
def test_the_system_prompt_loses_its_low_probability_lines_at_the_first_request(markers):
    runtime, store = make_runtime(
        position_models(),
        remaining_calls=(20.0,) * 50,
        price_table=(1.0, 1.0, 1.0, 1.0),
        markers=markers,
    )
    first = system_and_task()
    shown = send(runtime, store, first)
    expected = "\n".join(SYSTEM_LINES[:10] + (["[lines 11-20 omitted]"] if markers else []))
    assert shown[0]["blocks"][0]["text"] == expected
    kept = run_state(runtime)["system_prompt_kept_lines"]
    assert list(kept.values()) == [set(range(10))]
    later = first + [call(0, command="ls"), result(0)]
    shown_later = send(runtime, store, later)
    assert shown_later[0]["blocks"][0]["text"] == expected and shown_later[1:] == later[1:]


def test_the_system_prompt_stays_when_removal_does_not_pay_and_is_never_scored_again():
    models = position_models()
    runtime, store = make_runtime(
        models, remaining_calls=(1.0,) * 50, price_table=(1.0, 1.0, 1.0, 1e4)
    )
    first = system_and_task()
    assert send(runtime, store, first) == first
    scored_at_first_request = models.line["model"].rows_scored
    assert scored_at_first_request == len(SYSTEM_LINES)
    assert {store.patch_origin(key) for key in store.message_patch_lookup} == {ORIGIN}
    later = first + [call(0, command="ls"), result(0)]
    assert send(runtime, store, later) == later
    assert models.line["model"].rows_scored == scored_at_first_request
    assert run_state(runtime)["system_prompt_kept_lines"]


def test_the_system_prompt_is_left_alone_when_its_compaction_is_off():
    runtime, store = make_runtime(
        position_models(),
        remaining_calls=(20.0,) * 50,
        price_table=(1.0, 1.0, 1.0, 1.0),
        compact_system_prompt=False,
    )
    first = system_and_task()
    assert send(runtime, store, first) == first
    assert not store.message_patch_lookup


def test_a_system_block_another_plugin_patched_is_not_scored():
    runtime, store = make_runtime(
        position_models(), remaining_calls=(20.0,) * 50, price_table=(1.0, 1.0, 1.0, 1.0)
    )
    first = system_and_task()
    digests = store.add_messages(first)
    block = store.message_structure_lookup[digests[0]]["blocks"][0]
    store.add_patch(block, [block])
    assert send(runtime, store, first) == first
    assert store.patch_origin(block) == "operator"


def test_the_line_scorer_gives_the_line_model_scores_in_the_form_a_subtask_layer_takes():
    models = position_models()
    scorer = build_reuse_line_scorer(models)

    class Context:
        file_name = "system_prompt.md"
        task_text = "fix the bug"
        turns = 3
        remaining_calls = 20.0

    scores = scorer(SYSTEM_LINES, Context())
    assert scores.probabilities == [1.0] * 10 + [0.0] * 10
    assert scores.return_probability(0.0) == pytest.approx(0.1)
    assert scores.return_probability(1.0) == pytest.approx(0.9)
    assert scores.returns_per_back == 1.0


def test_the_plugin_hands_out_the_scorer_of_its_own_models():
    runtime, _store = make_runtime(position_models())
    scorer = runtime.get_plugin(INSTANCE_NAME).line_scorer()

    class Context:
        file_name = "notes.md"
        task_text = ""
        turns = 0
        remaining_calls = 10.0

    assert len(scorer(["a", "b", "c"], Context()).probabilities) == 3


# -- what a later layer reads -------------------------------------------------------------------


def test_the_run_state_records_the_boundary_and_what_was_removed_of_each_window():
    runtime, store = make_runtime(constant_models(0.1, 0.1))
    messages = reads(5)
    send(runtime, store, messages)
    state = run_state(runtime)
    assert state["windows_applied"] == 1
    boundary = state["window_boundaries"][0]
    assert boundary["first_turn"] == 0 and boundary["last_turn"] == 4
    assert boundary["turns_total"] == 5
    assert boundary["anchor_message_index"] == 0
    assert boundary["message_range"] == (1, len(messages))
    assert boundary["chars_after"] < boundary["chars_before"]
    assert boundary["remaining_calls_estimate"] == 30.0
    assert set(boundary["techniques"]) >= set(window_module.TECHNIQUES)
    removed = state["compacted_outputs"]
    assert set(removed) == {"c0", "c1", "c2"}
    assert removed["c0"] == [
        {"window": 0, "technique": "drop unused outputs", "removed_lines": None}
    ]
    assert state["pointers"] == {} and state["system_prompt_kept_lines"] == {}


def test_a_second_window_starts_after_the_first_and_is_numbered():
    runtime, store = make_runtime(constant_models(0.1, 0.1))
    first = reads(5)
    send(runtime, store, first)
    messages = first + read_turns(5, 5, prefix="g")
    send(runtime, store, messages)
    state = run_state(runtime)
    assert state["windows_applied"] == 2
    assert [(b["first_turn"], b["last_turn"]) for b in state["window_boundaries"]] == [
        (0, 4),
        (5, 9),
    ]
    assert state["compacted_outputs"]["c5"][0]["window"] == 1


def test_a_window_starts_after_the_turns_another_origin_patched():
    runtime, store = make_runtime(constant_models(0.1, 0.1))
    messages = reads(6)
    digests = store.add_messages(messages)
    for digest in digests[1:5]:
        for block in store.message_structure_lookup[digest]["blocks"]:
            store.add_patch(block, [block], origin="plugin:some_other_layer")
    send(runtime, store, messages)
    assert last_window(runtime)["first_turn"] == 2


def test_the_patches_carry_the_origin_of_the_plugin_and_detaching_withdraws_them():
    runtime, store = make_runtime(constant_models(0.1, 0.1))
    messages = reads(5)
    original = send(make_runtime(constant_models(0.1, 0.1))[0], MessageStore(), messages)
    assert original != messages
    shown = send(runtime, store, messages)
    assert shown != messages
    assert {store.patch_origin(key) for key in store.message_patch_lookup} == {ORIGIN}
    runtime.handle.llm_handler_server = type("Server", (), {"message_store": store})()
    runtime.detach()
    assert store.message_patch_lookup == {}
    assert store.materialize(store.add_messages(messages)) == messages


def test_the_plugin_reports_a_window_to_the_run_and_the_data_log():
    runtime, store = make_runtime(constant_models(0.1, 0.1))
    logged = []

    class Logger:
        def record_event(self, **kwargs):
            logged.append(kwargs)

    runtime.handle.data_logger = Logger()
    send(runtime, store, reads(5))
    windows = [entry for entry in logged if entry["type"] == "mechanical_compaction_window"]
    assert len(windows) == 1
    assert windows[0]["payload"]["first_turn"] == 0 and windows[0]["payload"]["dropped"]
    assert runtime.state.event_count("plugin_applied") == 1


# -- through the LLM handler --------------------------------------------------------------------


def make_server_with_plugin(models, **options):
    server, _ = server_with([[]])
    backend = RecordingBackend([GOOD_TOOL])
    server._backend = backend
    options.setdefault("remaining_calls", (30.0,) * 50)
    options.setdefault("write_read_ratio", 1.0)
    options.setdefault("tool_output_compactor", None)
    plugin = StrictMechanicalCompaction(
        MechanicalCompactionOptions(reuse_models=models, **options), instance_name=INSTANCE_NAME
    )
    runtime = PluginRuntime(
        [plugin],
        registry=PluginRegistry(),
        harness="claude_code",
        llm_handler_server=server,
        data_logger=server._data_logger,
    )
    runtime.attach()
    server._plugin_runtime = runtime
    return server, backend, runtime


def sent(backend, index=-1):
    return split_request_envelope(backend.requests[index]["messages"])[0]


def test_the_model_is_sent_the_compacted_window_and_a_later_request_extends_it():
    server, backend, runtime = make_server_with_plugin(constant_models(0.1, 0.1))
    messages = reads(5)
    server.dispatch({"messages": messages})
    first = sent(backend)
    assert tool_text(first, 0).startswith("[omitted:") and tool_text(first, 4) == read_body(4)
    more = messages + [call(5, "read", file_path="/testbed/x.py"), result(5, read_body(5))]
    server.dispatch({"messages": more})
    second = sent(backend)
    assert second[: len(first)] == first
    assert run_state(runtime)["windows_applied"] == 1
    assert runtime.state.event_count("plugin_applied") == 1


def test_the_harnesss_own_record_of_the_request_is_not_changed_by_the_compaction():
    server, _backend, _runtime = make_server_with_plugin(constant_models(0.1, 0.1))
    messages = reads(5)
    server.dispatch({"messages": messages})
    hashes = server._transcript[-1]["harness_message_hashes"]
    assert server.message_store.materialize(hashes) != messages
    recorded = [
        payload.get("text")
        for digest in hashes
        for _hash, payload in server.message_store.payloads(digest)
        if payload.get("type") == "tool_result"
    ]
    assert recorded == [read_body(i) for i in range(5)]


def test_a_retried_request_is_sent_the_same_prompt():
    server, backend, _runtime = make_server_with_plugin(constant_models(0.1, 0.1))
    messages = reads(5)
    server.dispatch({"messages": messages})
    server.dispatch({"messages": messages})
    assert sent(backend, 0) == sent(backend, 1)


# -- the shipped models -------------------------------------------------------------------------


@pytest.fixture
def shipped_models():
    pytest.importorskip("sklearn")
    pytest.importorskip("joblib")
    pytest.importorskip("numpy")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return models_module.load_reuse_models()


def test_the_shipped_models_load_without_warnings_and_have_the_trained_shape(shipped_models):
    assert len(shipped_models.output["names"]) == 42
    assert len(shipped_models.line["names"]) == 79
    for entry in shipped_models:
        assert entry["fixed"] == {"removed": 1.0}
        assert list(entry["model"].classes_) == [False, True]
        assert callable(entry["output_calibration"].predict)
    assert shipped_models.line["returns_per_back"] == pytest.approx(1.6953382315682797)
    assert shipped_models.output["returns_per_back"] == 1.0


def test_the_shipped_models_attach_by_default_and_compact_a_run(shipped_models):
    options = MechanicalCompactionOptions(write_read_ratio=0.001)
    plugin = StrictMechanicalCompaction(options, instance_name=INSTANCE_NAME)
    runtime = PluginRuntime([plugin], registry=PluginRegistry())
    runtime.attach()
    store = MessageStore()
    messages = [task(), *read_turns(0, 8)]
    shown = send(runtime, store, messages)
    assert run_state(runtime)["windows_applied"] == 1
    assert "omitted" in " ".join(str(t) for t in shown_texts(shown))
    assert tool_text(shown, 7) == read_body(7)


def test_the_shipped_models_compact_a_system_prompt_of_unrelated_prose(shipped_models):
    words = (
        "license copyright permission granted software warranty liability fitness purpose".split()
    )
    prose = "\n".join(
        " ".join(words[(i * 7 + j * 3) % len(words)] for j in range(18)) for i in range(120)
    )
    runtime, store = make_runtime(shipped_models, remaining_calls=shipped_remaining_calls())
    first = system_and_task(prose)
    shown = send(runtime, store, first)
    text = shown[0]["blocks"][0]["text"]
    assert len(text) < len(prose) and "omitted]" in text
    assert list(run_state(runtime)["system_prompt_kept_lines"].values())[0] < set(range(120))


def test_the_shipped_line_model_scores_every_line_of_a_prompt(shipped_models):
    scorer = build_reuse_line_scorer(shipped_models)

    class Context:
        file_name = "system_prompt.md"
        task_text = "fix test_parse in parser.py"
        turns = 0
        remaining_calls = 26.0

    lines = ["rule one", "", "    indented rule two", "def helper(): pass"]
    scores = scorer(lines, Context())
    assert len(scores.probabilities) == 4
    assert all(0.0 <= p <= 1.0 for p in scores.probabilities)
    assert 0.0 <= scores.return_probability(max(scores.probabilities)) <= 1.0
    assert scores.returns_per_back == pytest.approx(1.6953382315682797)


def test_the_shipped_models_give_the_same_probability_in_one_batch_and_one_by_one(shipped_models):
    call_record = ToolCallRecord(
        turn=0,
        call_id="c0",
        tool_name="read",
        arguments={"file_path": "/testbed/f.py"},
        output="\n".join(f"{i + 1}\t{line}" for i, line in enumerate(CODE.splitlines())),
    )
    rows = window_line_features([call_record], 0, 3, "fix the bug", 20.0)
    assert len(rows) == 60 and len(view_rows(call_record)) == 60
    features = [row.features for row in rows]
    batch = models_module.positive_probabilities(shipped_models.line, features)
    singly = [models_module.positive_probabilities(shipped_models.line, [f])[0] for f in features]
    assert batch == pytest.approx(singly)


def test_attach_names_the_versions_when_a_model_file_cannot_be_loaded(tmp_path, shipped_models):
    for name in ("output.joblib", "line.joblib"):
        (tmp_path / name).write_bytes(b"not a joblib file")
    runtime = PluginRuntime(
        [MechanicalCompaction(MechanicalCompactionOptions(models_directory=str(tmp_path)))],
        registry=PluginRegistry(),
    )
    with pytest.raises(ReuseModelUnavailable, match=r"could not be loaded.*scikit-learn 1\.9\.1"):
        runtime.attach()


def test_attach_names_the_file_when_a_model_file_is_missing(tmp_path, shipped_models):
    runtime = PluginRuntime(
        [MechanicalCompaction(MechanicalCompactionOptions(models_directory=str(tmp_path)))],
        registry=PluginRegistry(),
    )
    with pytest.raises(ReuseModelUnavailable, match="output.joblib"):
        runtime.attach()


def test_the_shipped_models_decide_like_the_stand_in_interface_expects(shipped_models):
    models_module.check_reuse_models(shipped_models)
    probabilities = models_module.positive_probabilities(
        shipped_models.output, [{}, {"chars": 1000.0, "lines": 40.0}]
    )
    assert len(probabilities) == 2 and all(0.0 <= p <= 1.0 for p in probabilities)

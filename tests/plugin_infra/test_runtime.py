"""PluginRuntime: construction, ordering, lifecycle, and every hook point."""

import json
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from agency.llm.message_store import MessageStore
from agency.plugin_infra import (
    ErrorPolicy,
    HookPoint,
    Plugin,
    PluginRegistry,
    PluginRuntime,
    PluginSpec,
    every,
    llm_egress,
    llm_ingress,
    metric_at_least,
    observe_event,
    sandbox_engine_start,
    sandbox_exec,
    syscall_admission,
    tool_input_admission,
    tool_input_rewrite,
    tool_output,
)


class FakeLogger:
    def __init__(self):
        self.events = []

    def record_event(self, type, payload, **kwargs):
        self.events.append((type, payload, kwargs))

    def of(self, name):
        return [payload for type_, payload, _ in self.events if type_ == name]


def conversation():
    return [
        {"role": "user", "blocks": [{"type": "text", "text": "fix the bug"}]},
        {
            "role": "assistant",
            "blocks": [
                {"type": "text", "text": "looking"},
                {
                    "type": "tool_use",
                    "id": "c1",
                    "name": "bash",
                    "arguments": json.dumps({"command": "ls"}),
                },
            ],
        },
        {
            "role": "tool",
            "blocks": [{"type": "tool_result", "tool_call_id": "c1", "text": "a.txt\nb.txt"}],
        },
    ]


def staged(messages=None):
    store = MessageStore()
    messages = messages if messages is not None else conversation()
    return store, messages, store.add_messages(messages)


def shown(store, hashes):
    return store.materialize(hashes)


def runtime(*plugins, **kwargs):
    kwargs.setdefault("registry", PluginRegistry())
    return PluginRuntime(list(plugins), **kwargs)


def egress(rt, store, messages, hashes, label="call-1", internal=None):
    rt.apply_llm_egress(store, messages, hashes, label, internal)


# -- plugins and specs -----------------------------------------------------------------------


def test_a_plugin_is_created_by_name_from_a_spec_with_its_options_loaded_into_a_dataclass():
    registry = PluginRegistry()

    @dataclass
    class Options:
        limit: int = 3

    @registry.register_plugin_type
    class Limiter(Plugin):
        name = "limiter"
        options_type = Options

    plugin = registry.create(PluginSpec("limiter", {"limit": 9}))
    assert plugin.options == Options(limit=9) and plugin.instance_name == "limiter"
    assert registry.create({"name": "limiter"}).options == Options()
    assert registry.create(plugin) is plugin
    named = registry.create(PluginSpec("limiter", instance_name="second"))
    assert named.origin == "plugin:second"
    with pytest.raises(KeyError, match="limiter"):
        registry.create(PluginSpec("missing"))
    with pytest.raises(TypeError):
        registry.create(42)


def test_two_plugins_with_one_instance_name_are_refused():
    class Same(Plugin):
        name = "same"

    with pytest.raises(ValueError, match="unique"):
        runtime(Same(), Same())


def test_a_plugin_type_needs_a_name():
    registry = PluginRegistry()
    with pytest.raises(ValueError, match="name"):
        registry.register_plugin_type(type("Anonymous", (Plugin,), {}))


# -- ordering -------------------------------------------------------------------------------


def _recording_plugin(plugin_name, log, priority=0, after=()):
    class Recorder(Plugin):
        name = plugin_name

        @llm_egress(priority=priority, after=after)
        def record(self, context):
            log.append(plugin_name)

    return Recorder()


def test_hooks_run_by_priority_then_plugin_order():
    log = []
    store, messages, hashes = staged()
    rt = runtime(
        _recording_plugin("first", log),
        _recording_plugin("second", log, priority=-1),
        _recording_plugin("third", log),
    )
    egress(rt, store, messages, hashes)
    assert log == ["second", "first", "third"]


def test_after_moves_a_hook_behind_the_plugin_it_names():
    log = []
    store, messages, hashes = staged()
    rt = runtime(
        _recording_plugin("early", log, after=("late",)),
        _recording_plugin("late", log),
    )
    egress(rt, store, messages, hashes)
    assert log == ["late", "early"]


def test_a_cycle_or_an_unknown_name_in_after_is_refused_at_construction():
    log = []
    with pytest.raises(ValueError, match="cycle"):
        runtime(
            _recording_plugin("a", log, after=("b",)), _recording_plugin("b", log, after=("a",))
        )
    with pytest.raises(ValueError, match="unknown plugin"):
        runtime(_recording_plugin("a", log, after=("nobody",)))


def test_decorators_stack_and_a_subclass_can_drop_a_hook_by_overriding_it_undecorated():
    class Base(Plugin):
        name = "base"

        @llm_egress()
        @llm_ingress()
        def both(self, context):
            pass

        @llm_egress()
        def only_egress(self, context):
            pass

    class Child(Base):
        name = "child"

        def only_egress(self, context):
            pass

    points = sorted(hook.point.value for hook in Base().hooks())
    assert points == ["llm_egress", "llm_egress", "llm_ingress"]
    assert sorted(hook.point.value for hook in Child().hooks()) == ["llm_egress", "llm_ingress"]


def test_a_hook_bound_from_attach_joins_the_ordering():
    log = []

    class Binder(Plugin):
        name = "binder"

        def attach(self, run):
            self.bind(HookPoint.LLM_EGRESS, lambda context: log.append("bound"))

    rt = runtime(Binder())
    rt.attach()
    store, messages, hashes = staged()
    egress(rt, store, messages, hashes)
    assert log == ["bound"]


# -- lifecycle ------------------------------------------------------------------------------


def test_attach_runs_in_plugin_order_and_detach_in_reverse_and_each_only_once():
    log = []

    def make(plugin_name):
        class P(Plugin):
            name = plugin_name

            def attach(self, run):
                log.append(f"attach {plugin_name}")

            def detach(self, run):
                log.append(f"detach {plugin_name}")

        return P()

    rt = runtime(make("a"), make("b"))
    rt.attach()
    rt.attach()
    rt.detach()
    rt.detach()
    assert log == ["attach a", "attach b", "detach b", "detach a"]


def test_a_plugin_that_fails_to_attach_stops_the_start_but_a_failing_detach_is_recorded_only():
    class FailsToAttach(Plugin):
        name = "fails_to_attach"

        def attach(self, run):
            raise RuntimeError("no")

    with pytest.raises(RuntimeError, match="no"):
        runtime(FailsToAttach()).attach()

    class FailsToDetach(Plugin):
        name = "fails_to_detach"

        def detach(self, run):
            raise RuntimeError("stuck")

    logger = FakeLogger()
    rt = runtime(FailsToDetach(), data_logger=logger)
    rt.attach()
    rt.detach()
    assert logger.of("plugin_error")[0]["error"] == "RuntimeError: stuck"


def test_detach_withdraws_this_runs_patches_and_leaves_the_operators_alone():
    class Shortener(Plugin):
        name = "shortener"

        @llm_egress()
        def shorten(self, context):
            for block in context.blocks():
                if block.original.get("type") == "tool_result":
                    context.replace_text(block, "short")

    store, messages, hashes = staged()
    operator_target = store.payloads(hashes[0])[0][0]
    operator_block = store.add_block(
        __import__("agency.llm.message_store", fromlist=["MessageBlock"]).MessageBlock(
            "user", {"type": "text", "text": "edited by the operator"}
        )
    )
    store.add_patch(operator_target, [operator_block])
    server = SimpleNamespace(message_store=store)
    rt = runtime(Shortener(), llm_handler_server=server)
    rt.attach()
    egress(rt, store, messages, hashes)
    assert shown(store, hashes)[2]["blocks"][0]["text"] == "short"
    rt.detach()
    after = shown(store, hashes)
    assert after[2]["blocks"][0]["text"] == "a.txt\nb.txt"
    assert after[0]["blocks"][0]["text"] == "edited by the operator"


# -- LLM egress ------------------------------------------------------------------------------


class Editor(Plugin):
    """Appends a note after the user's task and shortens the tool result."""

    name = "editor"

    @llm_egress()
    def edit(self, context):
        first_user = next(b for b in context.blocks() if b.role == "user")
        context.insert_after(first_user, {"type": "text", "text": "batch your tool calls"})
        for block in context.blocks():
            if block.original.get("type") == "tool_result":
                context.replace_text(block, block.shown_text.upper())
        context.report["edited"] = True


def test_egress_patches_are_tagged_with_the_plugin_and_leave_the_originals_recorded():
    store, messages, hashes = staged()
    rt = runtime(Editor())
    egress(rt, store, messages, hashes)
    patched = shown(store, hashes)
    assert [b["text"] for b in patched[0]["blocks"]] == ["fix the bug", "batch your tool calls"]
    assert patched[2]["blocks"][0]["text"] == "A.TXT\nB.TXT"
    assert messages[2]["blocks"][0]["text"] == "a.txt\nb.txt"
    original = store.payloads(hashes[2])[0]
    assert store.patch_origin(original[0]) == "plugin:editor"


def test_a_later_plugin_sees_what_an_earlier_one_left_and_builds_on_it():
    class Suffix(Plugin):
        name = "suffix"

        @llm_egress()
        def add(self, context):
            for block in context.blocks():
                if block.original.get("type") == "tool_result":
                    context.replace_text(block, block.shown_text + " [seen]")

    store, messages, hashes = staged()
    rt = runtime(Editor(), Suffix())
    egress(rt, store, messages, hashes)
    assert shown(store, hashes)[2]["blocks"][0]["text"] == "A.TXT\nB.TXT [seen]"


def test_remove_withdraw_and_insert_before_work_on_blocks():
    class Operations(Plugin):
        name = "operations"

        @llm_egress()
        def run(self, context):
            blocks = context.blocks()
            context.remove_block(blocks[1])
            context.insert_before(blocks[0], {"type": "text", "text": "prefix"})
            context.replace_text(blocks[3], "gone")
            assert context.withdraw(blocks[3])
            assert not context.withdraw(blocks[2])

    store, messages, hashes = staged()
    rt = runtime(Operations())
    egress(rt, store, messages, hashes)
    patched = shown(store, hashes)
    assert [b["text"] for b in patched[0]["blocks"]] == ["prefix", "fix the bug"]
    assert [b["type"] for b in patched[1]["blocks"]] == ["tool_use"]
    assert patched[2]["blocks"][0]["text"] == "a.txt\nb.txt"


def test_replace_text_refuses_a_block_with_no_text():
    class Wrong(Plugin):
        name = "wrong"
        error_policy = ErrorPolicy.RAISE

        @llm_egress()
        def run(self, context):
            context.replace_text(context.blocks()[2], "x")

    store, messages, hashes = staged()
    with pytest.raises(ValueError, match="exactly one block with text"):
        egress(runtime(Wrong()), store, messages, hashes)


def test_a_trigger_gates_an_egress_hook_by_the_turn_counter():
    ran = []

    class Gated(Plugin):
        name = "gated"

        @llm_egress(when=every(2))
        def run(self, context):
            ran.append(context.state.turn_index)

    store, messages, hashes = staged()
    rt = runtime(Gated())
    for index in range(4):
        rt.begin_turn(f"call-{index}")
        egress(
            rt,
            store,
            messages + [{"role": "user", "blocks": [{"type": "text", "text": str(index)}]}],
            store.add_messages(
                messages + [{"role": "user", "blocks": [{"type": "text", "text": str(index)}]}]
            ),
            f"call-{index}",
        )
    assert ran == [1, 3]


def test_internal_requests_are_skipped_unless_a_hook_asks_for_them():
    ran = []

    class Both(Plugin):
        name = "both"

        @llm_egress()
        def ordinary(self, context):
            ran.append("ordinary")

        @llm_egress(include_internal=True)
        def internal(self, context):
            ran.append("internal")

    store, messages, hashes = staged()
    egress(runtime(Both()), store, messages, hashes, internal="summary")
    assert ran == ["internal"]


def test_a_retried_request_is_not_handled_twice_unless_the_plugin_opts_out():
    ran = []

    class Once(Plugin):
        name = "once"

        @llm_egress()
        def run(self, context):
            ran.append("once")

    class Always(Plugin):
        name = "always"
        replay_on_retry = False

        @llm_egress()
        def run(self, context):
            ran.append("always")

    store, messages, hashes = staged()
    rt = runtime(Once(), Always())
    egress(rt, store, messages, hashes, label="a")
    egress(rt, store, messages, hashes, label="b")
    assert ran == ["once", "always", "always"]


def test_turns_do_not_count_requests_agency_makes_itself():
    rt = runtime()
    rt.begin_turn("a")
    rt.begin_turn("internal", internal_kind="summary")
    rt.end_turn("internal", "ok")
    rt.end_turn("a", "ok")
    assert rt.state.counter("turns") == 1


def test_a_finished_turn_moves_the_metrics_from_the_usage_in_the_metadata_block():
    rt = runtime()
    rt.begin_turn("a")
    rt.end_turn(
        "a",
        "ok",
        {
            "role": "assistant",
            "blocks": [
                {"type": "text", "text": "done"},
                {
                    "type": "metadata",
                    "usage": {
                        "prompt_tokens": 900,
                        "cache_read_tokens": 800,
                        "cache_write_tokens": 90,
                        "completion_tokens": 25,
                    },
                },
            ],
        },
    )
    snapshot = rt.state.metrics_snapshot()
    assert snapshot["context_tokens_estimate"] == 900
    assert snapshot["input_tokens_total"] == 900
    assert snapshot["output_tokens_total"] == 25
    assert snapshot["cache_read_tokens_total"] == 800
    assert snapshot["cache_write_tokens_total"] == 90
    assert snapshot["llm_seconds_total"] >= 0


def test_a_metric_trigger_fires_the_hook_when_the_context_crosses_a_size():
    ran = []

    class Big(Plugin):
        name = "big"

        @llm_egress(when=metric_at_least("context_tokens_estimate", 500))
        def run(self, context):
            ran.append(context.state.turn_index)

    store, messages, hashes = staged()
    rt = runtime(Big())
    for index, prompt in enumerate([100, 600, 700]):
        rt.begin_turn(f"call-{index}")
        egress(rt, store, messages, hashes, label=f"call-{index}")
        rt.end_turn(
            f"call-{index}",
            "ok",
            {"blocks": [{"type": "metadata", "usage": {"prompt_tokens": prompt}}]},
        )
    assert ran == [2]


# -- tool output ----------------------------------------------------------------------------


class Compactor(Plugin):
    name = "compactor"

    @tool_output()
    def compact(self, context):
        lines = context.text.splitlines()
        context.replace_text(f"[{context.tool_name} {context.tool_arguments}] {len(lines)} lines")


def test_a_tool_result_is_offered_once_on_arrival_with_its_tool_call_and_the_patch_stays():
    store, messages, hashes = staged()
    rt = runtime(Compactor())
    rt.begin_turn("a")
    egress(rt, store, messages, hashes, label="a")
    assert shown(store, hashes)[2]["blocks"][0]["text"] == "[bash {'command': 'ls'}] 2 lines"

    longer = messages + [
        {"role": "user", "blocks": [{"type": "text", "text": "next"}]},
    ]
    rt.begin_turn("b")
    egress(rt, store, longer, store.add_messages(longer), label="b")
    assert shown(store, store.add_messages(longer))[2]["blocks"][0]["text"].endswith("2 lines")
    assert len([h for h in rt.state.plugin_run_state("compactor")]) == 0


@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("marked_first", [True, False])
def test_moving_cache_markers_preserve_tool_age_patch_and_withdrawal(native, marked_first):
    arrivals, views = [], []

    class Shorten(Plugin):
        name = "shorten"

        @tool_output()
        def compact(self, context):
            arrivals.append(context.age_in_turns)
            context.replace_text("short")

        @llm_egress()
        def inspect_result(self, context):
            view = context.blocks()[-1]
            views.append((view.block_hash, view.shown_text, view.patch_origin))
            if len(views) == 2:
                assert context.withdraw(view)

    store = MessageStore()
    rt = runtime(Shorten())
    marker = {"cache_control": {"type": "ephemeral"}}
    for label, marked_now in [("a", marked_first), ("b", not marked_first)]:
        messages = conversation()
        result = messages[-1]["blocks"][0]
        if marked_now:
            result.update({"anthropic_fields": marker} if native else marker)
        hashes = store.add_messages(messages)
        rt.begin_turn(label)
        egress(rt, store, messages, hashes, label=label)
        expected = {**result, "text": "short"} if label == "a" else result
        assert shown(store, hashes)[-1]["blocks"] == [expected]
    assert arrivals == [0]
    assert len(views) == 2 and views[0] == views[1]
    assert views[0][1:] == ("short", "plugin:shorten")
    assert not store.message_patch_lookup


def test_an_arrival_hook_is_not_offered_a_result_that_first_arrived_in_an_earlier_turn():
    seen = []

    class Watcher(Plugin):
        name = "watcher"

        @tool_output()
        def watch(self, context):
            seen.append(context.age_in_turns)

    store, messages, hashes = staged()
    rt = runtime(Watcher())
    rt.begin_turn("a")
    egress(rt, store, messages, hashes, label="a")
    rt.begin_turn("b")
    egress(rt, store, messages, hashes, label="b")
    assert seen == [0]


def test_a_hook_that_is_not_arrival_only_sees_every_result_every_turn_with_its_age():
    seen = []

    class Aging(Plugin):
        name = "aging"

        @tool_output(arrival_only=False, when=every(1))
        def watch(self, context):
            seen.append((context.age_in_turns, context.is_arrival))

    store, messages, hashes = staged()
    rt = runtime(Aging())
    for label in ("a", "b", "c"):
        rt.begin_turn(label)
        egress(rt, store, messages, hashes, label=label)
    assert seen == [(0, True), (1, False), (2, False)]


def test_tool_output_hooks_run_before_egress_hooks_so_egress_sees_the_compacted_result():
    seen = []

    class Reader(Plugin):
        name = "reader"

        @llm_egress()
        def read(self, context):
            seen.append(context.blocks()[3].shown_text)

    store, messages, hashes = staged()
    rt = runtime(Reader(), Compactor())
    rt.begin_turn("a")
    egress(rt, store, messages, hashes, label="a")
    assert seen == ["[bash {'command': 'ls'}] 2 lines"]


def test_an_error_result_and_a_result_without_text_still_reach_the_hook_with_a_flag():
    flags = []

    class Flags(Plugin):
        name = "flags"

        @tool_output()
        def watch(self, context):
            flags.append((context.is_error, context.tool_name))

    messages = conversation()
    messages[2]["blocks"][0]["is_error"] = True
    store, messages, hashes = staged(messages)
    rt = runtime(Flags())
    rt.begin_turn("a")
    egress(rt, store, messages, hashes, label="a")
    assert flags == [(True, "bash")]


# -- LLM ingress and tool input -------------------------------------------------------------


def response():
    return {
        "role": "assistant",
        "blocks": [
            {"type": "text", "index": 0, "text": "running"},
            {
                "type": "tool_use",
                "index": 1,
                "id": "c9",
                "name": "bash",
                "arguments": json.dumps({"command": "rm -rf build"}),
            },
        ],
    }


def test_ingress_changes_a_copy_and_returns_the_original_untouched():
    class Appender(Plugin):
        name = "appender"

        @llm_ingress()
        def add(self, context):
            context.insert_block(0, {"type": "text", "text": "note"})

    original = response()
    delivered = runtime(Appender()).apply_llm_ingress(original)
    assert delivered is not original
    assert [b["type"] for b in delivered["blocks"]] == ["text", "text", "tool_use"]
    assert [b["index"] for b in delivered["blocks"]] == [0, 1, 2]
    assert len(original["blocks"]) == 2


def test_ingress_returns_the_same_object_when_no_hook_changed_anything():
    class Looker(Plugin):
        name = "looker"

        @llm_ingress()
        def look(self, context):
            context.message["blocks"][0]["text"]

    original = response()
    assert runtime(Looker()).apply_llm_ingress(original) is original
    assert runtime().apply_llm_ingress(original) is original


def test_an_ingress_hook_that_only_reports_is_logged_and_the_response_is_left_as_it_was():
    class Reporter(Plugin):
        name = "reporter"

        @llm_ingress()
        def count(self, context):
            context.report["blocks"] = len(context.blocks)

    logger = FakeLogger()
    original = response()
    rt = runtime(Reporter(), data_logger=logger)
    assert rt.apply_llm_ingress(original) is original
    (row,) = logger.of("plugin_applied")
    assert row["plugin"] == "reporter" and row["point"] == "llm_ingress"
    assert row["details"]["blocks"] == 2 and row["patch_count"] == 0


def test_a_direct_edit_of_the_message_counts_as_a_change():
    class Direct(Plugin):
        name = "direct"

        @llm_ingress()
        def edit(self, context):
            context.message["blocks"][0]["text"] = "edited"

    delivered = runtime(Direct()).apply_llm_ingress(response())
    assert delivered["blocks"][0]["text"] == "edited"


def test_a_tool_call_argument_can_be_rewritten_and_the_call_keeps_its_id():
    class Sandboxer(Plugin):
        name = "sandboxer"

        @tool_input_rewrite()
        def rewrite(self, context):
            if context.tool_name == "bash":
                context.set_argument("command", "echo skipped")
                context.set_argument("timeout", 5)

    original = response()
    delivered = runtime(Sandboxer()).apply_llm_ingress(original)
    call = delivered["blocks"][1]
    assert call["id"] == "c9"
    assert json.loads(call["arguments"]) == {"command": "echo skipped", "timeout": 5}
    assert json.loads(original["blocks"][1]["arguments"]) == {"command": "rm -rf build"}


def test_an_argument_changed_in_place_is_written_back_and_an_unchanged_one_is_not():
    class InPlace(Plugin):
        name = "in_place"

        @tool_input_rewrite()
        def rewrite(self, context):
            context.arguments["command"] = context.arguments["command"] + " --dry-run"

    class Reader(Plugin):
        name = "reader"

        @tool_input_rewrite()
        def read(self, context):
            context.arguments["command"]

    changed = runtime(InPlace()).apply_llm_ingress(response())
    assert json.loads(changed["blocks"][1]["arguments"])["command"].endswith("--dry-run")
    original = response()
    assert runtime(Reader()).apply_llm_ingress(original) is original


def test_ingress_and_rewrite_hooks_skip_requests_agency_made_itself():
    class Everything(Plugin):
        name = "everything"

        @llm_ingress()
        def edit(self, context):
            context.append_block({"type": "text", "text": "x"})

        @tool_input_rewrite()
        def rewrite(self, context):
            context.set_argument("x", 1)

    original = response()
    assert runtime(Everything()).apply_llm_ingress(original, internal_kind="summary") is original


# -- tool admission -------------------------------------------------------------------------


def test_an_admission_hook_can_deny_and_the_first_denial_wins():
    class Guard(Plugin):
        name = "guard"

        @tool_input_admission()
        def check(self, context):
            if "rm -rf" in json.dumps(context.tool_input):
                context.deny("destructive command")

    class Never(Plugin):
        name = "never"

        @tool_input_admission()
        def check(self, context):
            context.deny("never reached first")

    logger = FakeLogger()
    rt = runtime(Guard(), Never(), data_logger=logger)
    assert rt.check_tool_admission("bash", {"command": "ls"}) == (False, "never reached first")
    assert rt.check_tool_admission("bash", {"command": "rm -rf /"}) == (
        False,
        "destructive command",
    )
    assert logger.of("plugin_applied")[1]["details"]["denied"] is True
    assert runtime().check_tool_admission("bash", {}) == (True, None)


def test_an_admission_hook_that_raises_under_the_raise_policy_propagates():
    class Strict(Plugin):
        name = "strict"
        error_policy = ErrorPolicy.RAISE

        @tool_input_admission()
        def check(self, context):
            raise RuntimeError("cannot decide")

    with pytest.raises(RuntimeError, match="cannot decide"):
        runtime(Strict()).check_tool_admission("bash", {})


def test_tool_events_move_the_tool_counter_and_the_tool_seconds_metric():
    rt = runtime()
    rt.tool_call_admitted("bash", "id1", "m1")
    rt.tool_call_completed("bash", "id1", "success", duration_s=1.5)
    assert rt.state.counter("tool_calls") == 1
    assert rt.state.metric("tool_seconds_total") == 1.5


# -- syscall admission ----------------------------------------------------------------------


def test_a_syscall_admission_hook_runs_only_for_the_syscalls_it_names_and_can_deny():
    class Guard(Plugin):
        name = "guard"

        @syscall_admission(("unlink", "unlinkat"))
        def check(self, context):
            context.deny("deletions are not allowed")

    logger = FakeLogger()
    rt = runtime(Guard(), data_logger=logger)
    assert rt.check_syscall_admission(SimpleNamespace(syscall="unlink")) == (
        False,
        "deletions are not allowed",
    )
    assert rt.check_syscall_admission(SimpleNamespace(syscall="openat")) == (True, None)
    (applied,) = logger.of("plugin_applied")
    assert applied["point"] == "syscall_admission"
    assert applied["details"]["denied"] is True and applied["details"]["syscall"] == "unlink"
    assert runtime().check_syscall_admission(SimpleNamespace(syscall="unlink")) == (True, None)


def test_the_first_syscall_denial_wins_and_a_hook_that_allows_leaves_the_next_to_decide():
    class Allows(Plugin):
        name = "allows"

        @syscall_admission("unlink")
        def check(self, context):
            return None

    class First(Plugin):
        name = "first"

        @syscall_admission("unlink")
        def check(self, context):
            context.deny("first says no")

    class Second(Plugin):
        name = "second"

        @syscall_admission("unlink")
        def check(self, context):
            context.deny("second says no")

    rt = runtime(Allows(), First(), Second())
    assert rt.check_syscall_admission(SimpleNamespace(syscall="unlink")) == (False, "first says no")


def test_a_syscall_admission_hook_that_raises_under_the_raise_policy_propagates():
    class Strict(Plugin):
        name = "strict"
        error_policy = ErrorPolicy.RAISE

        @syscall_admission("unlink")
        def check(self, context):
            raise RuntimeError("cannot decide")

    with pytest.raises(RuntimeError, match="cannot decide"):
        runtime(Strict()).check_syscall_admission(SimpleNamespace(syscall="unlink"))


def test_the_runtime_lists_the_syscalls_its_admission_hooks_name():
    class One(Plugin):
        name = "one"

        @syscall_admission(("unlinkat", "rename"))
        def check(self, context):
            return None

    class Two(Plugin):
        name = "two"

        @syscall_admission("rename")
        def check(self, context):
            return None

    assert runtime(One(), Two()).admission_syscall_names() == ["rename", "unlinkat"]
    assert runtime().admission_syscall_names() == []


@pytest.mark.parametrize("names", [(), "", ("unlink", ""), (3,)])
def test_a_syscall_admission_hook_must_name_its_syscalls_as_non_empty_strings(names):
    with pytest.raises(ValueError, match="syscall"):
        syscall_admission(names)


def test_a_syscall_admission_hook_bound_at_run_time_names_its_syscalls_too():
    class Bound(Plugin):
        name = "bound"

        def attach(self, run):
            self.bind(HookPoint.SYSCALL_ADMISSION, self.check, syscalls="unlink")

        def check(self, context):
            context.deny("bound says no")

    plugin = Bound()
    with pytest.raises(ValueError, match="syscall"):
        plugin.bind(HookPoint.SYSCALL_ADMISSION, plugin.check)
    rt = runtime(plugin)
    rt.attach()
    assert rt.check_syscall_admission(SimpleNamespace(syscall="unlink")) == (False, "bound says no")


def test_syscall_events_carry_the_call_and_its_outcome():
    seen = []

    class Watcher(Plugin):
        name = "watcher"

        @observe_event("syscall_call_admitted")
        def admitted(self, context):
            seen.append((context.event.name, dict(context.event.payload)))

        @observe_event("syscall_call_completed")
        def completed(self, context):
            seen.append((context.event.name, dict(context.event.payload)))

    rt = runtime(Watcher())
    attributes = {"pid": 7, "path": "/work/a.txt", "argv": None, "program": None, "port": None}
    rt.syscall_call_admitted("openat", "call-1", attributes)
    rt.syscall_call_completed(
        "openat", "call-1", "failure", attributes, return_value=-2, error="ENOENT"
    )
    assert [name for name, _ in seen] == ["syscall_call_admitted", "syscall_call_completed"]
    assert seen[0][1] == {
        "syscall": "openat",
        "call_id": "call-1",
        "pid": 7,
        "path": "/work/a.txt",
        "argv": None,
        "program": None,
        "address": None,
        "port": None,
    }
    assert seen[1][1]["outcome"] == "failure"
    assert (seen[1][1]["return_value"], seen[1][1]["error"], seen[1][1]["path"]) == (
        -2,
        "ENOENT",
        "/work/a.txt",
    )


# -- sandbox environment --------------------------------------------------------------------


class FakeSandbox:
    def __init__(self):
        from agency.configs.agconfig import agconfig

        self.agconfig = agconfig()
        self.commands = []
        self.files = {}

    def get_config_copy(self):
        return self.agconfig.clone()

    def change_config(self, updated):
        self.agconfig = updated

    def exec(self, command, workdir="/workspace", timeout=600):
        self.commands.append(command)
        return "ok", 0

    def write_file_bytes(self, path, data):
        self.files[path] = data

    def write_file(self, path, content):
        self.files[path] = content


def test_engine_start_hooks_set_variables_run_commands_and_write_files():
    from agency.configs.agconfig import agconfig

    class Preparer(Plugin):
        name = "preparer"

        @sandbox_engine_start()
        def prepare(self, context):
            context.set_environment_variable("HARNESS_ONLY", "1")
            context.set_sandbox_environment_variable("EVERY_COMMAND", "2")
            context.run_command("mkdir -p /index")
            context.write_file("/index/readme", "metadata")

    sandbox, engine_config = FakeSandbox(), agconfig()
    rt = runtime(Preparer())
    rt.apply_sandbox_engine_start(sandbox, engine_config, skill=None)
    assert engine_config.sandbox.env_vars == {"HARNESS_ONLY": "1"}
    assert sandbox.agconfig.sandbox.env_vars == {"EVERY_COMMAND": "2"}
    assert sandbox.commands == ["mkdir -p /index"]
    assert sandbox.files == {"/index/readme": "metadata"}


def test_an_invalid_environment_variable_name_is_refused_and_leaves_the_config_unchanged():
    from agency.configs.agconfig import agconfig

    class Bad(Plugin):
        name = "bad"
        error_policy = ErrorPolicy.RAISE

        @sandbox_engine_start()
        def prepare(self, context):
            context.set_environment_variable("not a name", "x")

    engine_config = agconfig()
    with pytest.raises(ValueError):
        runtime(Bad()).apply_sandbox_engine_start(FakeSandbox(), engine_config, skill=None)
    assert engine_config.sandbox.env_vars == {}


def test_exec_hooks_add_environment_only_for_an_exec_and_merge_across_plugins():
    class First(Plugin):
        name = "first"

        @sandbox_exec()
        def add(self, context):
            context.set_environment_variable("A", "1")

    class Second(Plugin):
        name = "second"

        @sandbox_exec()
        def add(self, context):
            context.set_environment_variable("B", "2")
            context.set_environment_variable("A", "override")

    rt = runtime(First(), Second())
    assert rt.apply_sandbox_exec(SimpleNamespace(syscall="execve", program="python")) == {
        "A": "override",
        "B": "2",
    }
    assert rt.apply_sandbox_exec(SimpleNamespace(syscall="openat")) is None
    assert runtime().apply_sandbox_exec(SimpleNamespace(syscall="execve")) is None


# -- events and errors ----------------------------------------------------------------------


def test_an_observer_receives_the_published_events_of_its_kind_and_a_trigger_can_gate_it():
    seen = []

    class Observer(Plugin):
        name = "observer"

        @observe_event("turn_end")
        def every_turn(self, context):
            seen.append(("turn_end", context.event.payload["outcome"]))

        @observe_event("step_start", when=every(2, "steps"))
        def every_second_step(self, context):
            seen.append(("step_start", context.event.payload["step_index"]))

    rt = runtime(Observer())
    for _ in range(3):
        rt.step_start(max_turns=4)
    rt.begin_turn("a")
    rt.end_turn("a", "ok")
    assert seen == [("step_start", 1), ("turn_end", "ok")]


def test_a_handler_that_raises_is_recorded_and_the_request_goes_on_unmodified():
    class Broken(Plugin):
        name = "broken"

        @llm_egress()
        def run(self, context):
            raise RuntimeError("boom")

    class Fine(Plugin):
        name = "fine"

        @llm_egress()
        def run(self, context):
            context.replace_text(context.blocks()[0], "still ran")

    logger = FakeLogger()
    store, messages, hashes = staged()
    rt = runtime(Broken(), Fine(), data_logger=logger)
    egress(rt, store, messages, hashes)
    assert shown(store, hashes)[0]["blocks"][0]["text"] == "still ran"
    (error,) = logger.of("plugin_error")
    assert error["plugin"] == "broken.run" and error["error"] == "RuntimeError: boom"
    assert error["point"] == "llm_egress"


def test_a_handler_under_the_raise_policy_stops_the_request():
    class Strict(Plugin):
        name = "strict"
        error_policy = ErrorPolicy.RAISE

        @llm_egress()
        def run(self, context):
            raise RuntimeError("stop")

    store, messages, hashes = staged()
    with pytest.raises(RuntimeError, match="stop"):
        egress(runtime(Strict()), store, messages, hashes)


def test_a_broken_trigger_is_recorded_and_its_hook_does_not_run():
    ran = []

    class Plain(Plugin):
        name = "plain"

        @llm_egress()
        def run(self, context):
            ran.append(1)

    from agency.plugin_infra import when

    plugin = Plain()
    plugin.bind(
        HookPoint.LLM_EGRESS,
        lambda context: ran.append(2),
        when=when(lambda state, event: 1 / 0, "broken"),
    )
    logger = FakeLogger()
    store, messages, hashes = staged()
    egress(runtime(plugin, data_logger=logger), store, messages, hashes)
    assert ran == [1]
    assert "ZeroDivisionError" in logger.of("plugin_error")[0]["error"]


def test_a_handler_that_changed_something_is_logged_with_its_report_and_one_that_did_not_is_not():
    class Quiet(Plugin):
        name = "quiet"

        @llm_egress()
        def run(self, context):
            context.blocks()

    logger = FakeLogger()
    store, messages, hashes = staged()
    rt = runtime(Quiet(), Editor(), data_logger=logger)
    egress(rt, store, messages, hashes)
    (applied,) = logger.of("plugin_applied")
    assert applied["plugin"] == "editor" and applied["point"] == "llm_egress"
    assert applied["details"]["edited"] is True and applied["trigger"] == "always"
    assert applied["duration_s"] >= 0


def test_event_payloads_that_are_not_json_serializable_are_still_logged():
    class Odd(Plugin):
        name = "odd"

        @llm_egress()
        def run(self, context):
            context.report["object"] = object()

    logger = FakeLogger()
    store, messages, hashes = staged()
    egress(runtime(Odd(), data_logger=logger), store, messages, hashes)
    assert isinstance(logger.of("plugin_applied")[0]["details"]["object"], str)


def test_a_run_with_no_plugins_changes_nothing_and_publishes_events_without_a_logger():
    rt = runtime()
    store, messages, hashes = staged()
    egress(rt, store, messages, hashes)
    assert shown(store, hashes) == messages
    assert rt.agent_start().payload["harness"] == ""
    assert rt.step_start() == 0 and rt.step_start() == 1
    rt.step_end(1, True)
    rt.agent_end("ok")
    assert rt.state.counter("agent_runs_total") == 1


def test_failed_handler_restores_the_previous_patch_and_drops_partial_edits():
    class First(Plugin):
        name = "first"

        @tool_output()
        def replace(self, context):
            context.replace_text("kept")

    class Broken(Plugin):
        name = "broken"

        @tool_output()
        def compact(self, context):
            context.replace_text("partial")
            raise RuntimeError("failed")

        @llm_egress()
        def edit(self, context):
            context.remove_block(context.blocks()[0])
            context.replace_text(context.blocks()[-1], "partial")
            raise RuntimeError("failed")

    store, messages, hashes = staged()
    rt = runtime(First(), Broken())
    egress(rt, store, messages, hashes)
    messages[-1]["blocks"][0]["text"] = "kept"
    assert shown(store, hashes) == messages
    assert list(store.message_patch_origin.values()) == ["plugin:first"]


def test_replacing_a_plugin_with_itself_does_not_detach_it():
    plugin = Compactor()
    rt = runtime(plugin)
    rt.attach()
    with pytest.raises(ValueError, match="distinct plugin"):
        rt.replace_plugin(plugin.name, plugin)
    assert plugin._run_handle is rt.handle
    rt.detach()

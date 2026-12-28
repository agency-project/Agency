"""Plugins when requests overlap, when one plugin object serves several runs at once."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

from agency.plugin_infra import (
    HookPoint,
    Plugin,
    llm_egress,
    on_event,
    tool_output,
    every,
    once,
    when,
)
from tests.plugin_infra.test_runtime import (
    FakeLogger,
    egress,
    runtime,
    staged,
)


# -- requests that overlap --------------------------------------------------------------------


def test_a_result_is_new_to_the_request_that_brought_it_even_if_another_turn_started_since():
    ages = []

    class Watcher(Plugin):
        name = "watcher"

        @tool_output()
        def watch(self, context):
            ages.append(context.age_in_turns)

    rt = runtime(Watcher())
    store, messages, hashes = staged()
    rt.begin_turn("main")
    noted = rt._note_arrivals

    def another_turn_starts_after_the_arrival_is_noted(*args):
        noted(*args)
        rt.begin_turn("subagent")

    rt._note_arrivals = another_turn_starts_after_the_arrival_is_noted
    egress(rt, store, messages, hashes, label="main")
    assert ages == [0]


def test_on_event_turn_start_holds_for_every_egress_hook_of_the_turn():
    ran = []

    class First(Plugin):
        name = "first"

        @llm_egress(when=on_event("turn_start"))
        def change(self, context):
            ran.append("first")
            context.replace_text(context.blocks()[0], "changed")

    class Second(Plugin):
        name = "second"

        @llm_egress(when=on_event("turn_start"))
        def look(self, context):
            ran.append("second")

    rt = runtime(First(), Second())
    store, messages, hashes = staged()
    rt.begin_turn("main")
    rt.tool_call_admitted("bash", "from-a-subagent")
    egress(rt, store, messages, hashes, label="main")
    assert ran == ["first", "second"]


def test_a_plugin_removed_while_a_request_waited_no_longer_patches_it():
    class Shorten(Plugin):
        name = "shorten"

        @llm_egress()
        def shorten(self, context):
            context.replace_text(context.blocks()[0], "short")

    rt = runtime(Shorten())
    store, messages, hashes = staged()
    rt.handle.llm_handler_server = type("Server", (), {"message_store": store})()
    rt.attach()
    rt.begin_turn("main")
    waiting = threading.Event()
    lock = rt._egress_lock

    class AnnouncedLock:
        def __enter__(self):
            if threading.current_thread() is request:
                waiting.set()
            return lock.__enter__()

        def __exit__(self, *exc):
            return lock.__exit__(*exc)

    request = threading.Thread(target=egress, args=(rt, store, messages, hashes, "main"))
    rt._egress_lock = AnnouncedLock()
    with lock:
        request.start()
        assert waiting.wait(10)
        rt.remove_plugin("shorten", withdraw_patches=True)
    request.join(10)
    assert not request.is_alive()
    assert store.message_patch_lookup == {}


# -- one plugin object in several runs ----------------------------------------------------------


class Recorder(Plugin):
    name = "recorder"

    def attach(self, run):
        self.bind(HookPoint.LLM_EGRESS, self.note)

    def note(self, context):
        self.record_event("noted", {"agent": context.run.state.agent_name})


def test_one_plugin_object_writes_to_the_log_of_the_run_it_is_working_for():
    plugin = Recorder()
    logs = {"a": FakeLogger(), "b": FakeLogger()}
    runs = {who: runtime(plugin, agent_name=who, data_logger=logs[who]) for who in logs}
    runs["a"].attach()
    runs["b"].attach()
    for who in ("a", "b"):
        egress(runs[who], *staged())
    assert {who: [p["agent"] for p in logs[who].of("noted")] for who in logs} == {
        "a": ["a"],
        "b": ["b"],
    }


def test_a_run_that_ends_leaves_the_plugin_object_working_for_the_others():
    plugin = Recorder()
    log = FakeLogger()
    still_going, ends = runtime(plugin, agent_name="a", data_logger=log), runtime(plugin)
    still_going.attach()
    ends.attach()
    ends.detach()
    egress(still_going, *staged())
    assert len(log.of("noted")) == 1
    assert plugin.data_logger is log
    still_going.detach()
    assert plugin.data_logger is None and plugin.hooks() == []


# -- hooks that share a function name ------------------------------------------------------------


def test_two_lambdas_bound_at_one_point_both_run():
    ran = []

    class Lambdas(Plugin):
        name = "lambdas"

        def attach(self, run):
            for point in (HookPoint.LLM_EGRESS, HookPoint.TOOL_OUTPUT):
                self.bind(point, lambda context, point=point: ran.append((point, 1)))
                self.bind(point, lambda context, point=point: ran.append((point, 2)))

    rt = runtime(Lambdas())
    rt.attach()
    store, messages, hashes = staged()
    egress(rt, store, messages, hashes)
    egress(rt, store, messages, hashes)
    assert sorted(ran, key=str) == [
        (HookPoint.LLM_EGRESS, 1),
        (HookPoint.LLM_EGRESS, 2),
        (HookPoint.TOOL_OUTPUT, 1),
        (HookPoint.TOOL_OUTPUT, 2),
    ]


def test_every_uses_the_index_of_the_request_being_processed():
    calls = []

    class Even(Plugin):
        name = "even"

        @llm_egress(when=every(2))
        def record(self, context):
            calls.append(context.call_label)

    rt = runtime(Even())
    rt.begin_turn("one")
    rt.begin_turn("two")
    egress(rt, *staged(), label="one")
    egress(rt, *staged(), label="two")
    assert calls == ["two"]


def test_once_claims_a_single_firing_when_two_predicates_finish_together():
    barrier = threading.Barrier(2, timeout=5)
    condition = once(when(lambda state, event: barrier.wait() >= 0))
    state = runtime().state
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(condition.evaluate, [state, state]))
    assert sorted(results) == [False, True]

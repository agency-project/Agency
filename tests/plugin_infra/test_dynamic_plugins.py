"""Adding, removing and replacing plugins while a run is in progress."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from agency.plugin_infra import (
    HookPoint,
    Plugin,
    PluginNameConflictError,
    PluginReferenceError,
    PluginRegistry,
    PluginRuntime,
    UnknownPluginError,
    every,
    llm_egress,
    tool_input_admission,
)
from tests.plugin_infra.sample_plugins import ShortenToolOutput
from tests.plugin_infra.test_wiring import (
    GOOD_TOOL,
    LONG_OUTPUT,
    Recorder,
    Shorten,
    conversation,
    llm_server,
    sent_text,
)

SECOND_OUTPUT = "abcdefghij" * 10


def second_round():
    return [
        *conversation(),
        {
            "role": "assistant",
            "blocks": [
                {"type": "tool_use", "id": "call_2", "name": "exec_command", "arguments": "{}"}
            ],
        },
        {
            "role": "tool",
            "blocks": [{"type": "tool_result", "tool_call_id": "call_2", "text": SECOND_OUTPUT}],
        },
    ]


class Lifecycle(Plugin):
    """Writes down its attaches and detaches."""

    name = "lifecycle"
    log: "list[str]" = []

    def attach(self, run):
        type(self).log.append(f"attach:{self.instance_name}")

    def detach(self, run):
        type(self).log.append(f"detach:{self.instance_name}")


class Counting(Plugin):
    name = "counting"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = 0

    @llm_egress()
    def count(self, context):
        self.calls += 1
        seen = context.plugin_run_state
        seen["handled"] = seen.get("handled", 0) + 1


def events(server, name):
    return [payload for kind, payload, _label in server._data_logger.events if kind == name]


@pytest.fixture(autouse=True)
def _clear_lifecycle_log():
    Lifecycle.log = []


# -- add ------------------------------------------------------------------------------------


def test_a_plugin_added_during_a_run_patches_the_results_that_arrive_after_it():
    server, backend, runtime = llm_server([GOOD_TOOL], [Recorder([])])
    server.dispatch({"messages": conversation()})
    runtime.add_plugin(Shorten())
    server.dispatch({"messages": second_round()})
    assert sent_text(backend, 1)[2] == LONG_OUTPUT
    assert sent_text(backend, 1)[-1] == SECOND_OUTPUT[:10]
    added = events(server, "plugin_added")
    assert [(e["plugin"], e["position"]) for e in added] == [("shorten", 1)]


def test_a_plugin_added_before_the_run_attaches_is_attached_with_the_others():
    runtime = PluginRuntime([], registry=PluginRegistry())
    runtime.add_plugin(Lifecycle(instance_name="early"))
    assert Lifecycle.log == []
    runtime.attach()
    runtime.add_plugin(Lifecycle(instance_name="late"))
    assert Lifecycle.log == ["attach:early", "attach:late"]
    runtime.detach()
    assert Lifecycle.log[2:] == ["detach:late", "detach:early"]


def test_dynamic_add_keeps_attach_state_and_each_replacement_gets_the_latest_state():
    class Next(Lifecycle):
        def attach(self, run):
            state = run.state.plugin_run_state(self.instance_name)
            state["generation"] = state.get("generation", 0) + 1

        @tool_input_admission()
        def change(self, context):
            context.run.replace_plugin(self.instance_name, Next())
            context.run.replace_plugin(self.instance_name, Next())

    runtime = PluginRuntime([], registry=PluginRegistry())
    runtime.attach()
    runtime.add_plugin(Next())
    assert runtime.state.plugin_run_state("lifecycle") == {"generation": 1}
    runtime.check_tool_admission("test", {})
    assert runtime.state.plugin_run_state("lifecycle") == {"generation": 3}


def test_a_plugin_goes_where_it_is_told():
    runtime = PluginRuntime(
        [Lifecycle(instance_name="a"), Lifecycle(instance_name="b")], registry=PluginRegistry()
    )
    runtime.add_plugin(Lifecycle(instance_name="after_a"), after="a")
    runtime.add_plugin(Lifecycle(instance_name="first"), position=0)
    runtime.add_plugin(Lifecycle(instance_name="last"))
    assert runtime.plugin_names() == ["first", "a", "after_a", "b", "last"]
    with pytest.raises(ValueError, match="either"):
        runtime.add_plugin(Lifecycle(instance_name="x"), after="a", position=0)
    with pytest.raises(ValueError, match="outside"):
        runtime.add_plugin(Lifecycle(instance_name="x"), position=99)
    with pytest.raises(UnknownPluginError):
        runtime.add_plugin(Lifecycle(instance_name="x"), after="nobody")


def test_a_name_that_is_taken_changes_nothing():
    runtime = PluginRuntime([Lifecycle(instance_name="a")], registry=PluginRegistry())
    runtime.attach()
    Lifecycle.log.clear()
    with pytest.raises(PluginNameConflictError):
        runtime.add_plugin(Lifecycle(instance_name="a"))
    assert runtime.plugin_names() == ["a"]
    assert Lifecycle.log == []


def test_a_plugin_whose_hooks_are_rejected_is_attached_no_longer_and_not_added():
    class NamesNoCounter(Lifecycle):
        name = "names_no_counter"

        @llm_egress(when=every(2, "no_such_counter"))
        def handler(self, context):
            pass

    runtime = PluginRuntime([], registry=PluginRegistry())
    runtime.attach()
    with pytest.raises(KeyError, match="no_such_counter"):
        runtime.add_plugin(NamesNoCounter())
    assert runtime.plugin_names() == []
    assert Lifecycle.log == ["attach:names_no_counter", "detach:names_no_counter"]


def test_a_plugin_that_fails_to_attach_is_not_added():
    class FailsToAttach(Lifecycle):
        name = "fails_to_attach"

        def attach(self, run):
            raise RuntimeError("attach failed")

    runtime = PluginRuntime([], registry=PluginRegistry())
    runtime.attach()
    with pytest.raises(RuntimeError, match="attach failed"):
        runtime.add_plugin(FailsToAttach())
    assert runtime.plugin_names() == []
    assert Lifecycle.log == ["detach:fails_to_attach"]


def test_a_registered_name_and_options_add_a_plugin():
    registry = PluginRegistry()
    registry.register_plugin_type(ShortenToolOutput)
    runtime = PluginRuntime([], registry=registry)
    plugin = runtime.add_plugin(
        {"name": "sample_shorten_tool_output", "options": {"limit": 3}, "instance_name": "short"}
    )
    assert (plugin.instance_name, plugin.options) == ("short", {"limit": 3})
    assert runtime.add_plugin("sample_shorten_tool_output").instance_name == (
        "sample_shorten_tool_output"
    )


# -- remove ---------------------------------------------------------------------------------


def patch_count(server):
    return len(server.message_store.message_patch_lookup)


def test_a_removed_plugin_stops_acting_but_its_patches_stay_until_the_run_detaches():
    server, backend, runtime = llm_server([GOOD_TOOL], [Shorten()])
    runtime.attach()
    server.dispatch({"messages": conversation()})
    assert patch_count(server) == 1
    assert runtime.remove_plugin("shorten") == 0
    server.dispatch({"messages": second_round()})
    assert sent_text(backend, 1)[2] == LONG_OUTPUT[:10]
    assert sent_text(backend, 1)[-1] == SECOND_OUTPUT
    runtime.detach()
    assert patch_count(server) == 0
    assert [e["plugin"] for e in events(server, "plugin_removed")] == ["shorten"]


def test_a_removed_plugins_patches_can_be_withdrawn_at_once():
    server, backend, runtime = llm_server([GOOD_TOOL], [Shorten()])
    server.dispatch({"messages": conversation()})
    assert runtime.remove_plugin("shorten", withdraw_patches=True) == 1
    server.dispatch({"messages": conversation()})
    assert sent_text(backend, 1)[2] == LONG_OUTPUT
    assert events(server, "plugin_removed")[0]["withdrawn_patches"] == 1


def test_a_plugin_another_plugin_runs_after_cannot_be_removed():
    class Follower(Lifecycle):
        name = "follower"

        @llm_egress(after=("a",))
        def handler(self, context):
            pass

    runtime = PluginRuntime([Lifecycle(instance_name="a"), Follower()], registry=PluginRegistry())
    runtime.attach()
    Lifecycle.log.clear()
    with pytest.raises(ValueError, match="unknown plugin"):
        runtime.remove_plugin("a")
    assert runtime.plugin_names() == ["a", "follower"]
    assert Lifecycle.log == []


def test_removing_an_unknown_plugin_is_an_error():
    runtime = PluginRuntime([], registry=PluginRegistry())
    with pytest.raises(UnknownPluginError, match="nobody"):
        runtime.remove_plugin("nobody")


def test_a_removed_plugin_loses_its_run_state_and_a_later_plugin_of_that_name_starts_afresh():
    server, _backend, runtime = llm_server([GOOD_TOOL], [Counting()])
    server.dispatch({"messages": conversation()})
    assert runtime.state.plugin_run_state("counting") == {"handled": 1}
    runtime.remove_plugin("counting")
    assert runtime.state.plugin_run_state("counting") == {}


# -- replace --------------------------------------------------------------------------------


def test_a_replacement_takes_the_place_and_handles_requests_the_old_plugin_already_did():
    old = Counting()
    server, _backend, runtime = llm_server(
        [GOOD_TOOL], [Lifecycle(instance_name="before"), old, Lifecycle(instance_name="after")]
    )
    server.dispatch({"messages": conversation()})
    server.dispatch({"messages": conversation()})
    assert old.calls == 1  # the second request is one it already handled
    new = runtime.replace_plugin("counting", Counting())
    assert runtime.plugin_names() == ["before", "counting", "after"]
    server.dispatch({"messages": conversation()})
    assert (old.calls, new.calls) == (1, 1)
    assert [e["plugin"] for e in events(server, "plugin_replaced")] == ["counting"]


def test_a_replacement_keeps_the_run_state_of_the_plugin_it_replaces():
    server, _backend, runtime = llm_server([GOOD_TOOL], [Counting()])
    server.dispatch({"messages": conversation()})
    runtime.replace_plugin("counting", Counting())
    server.dispatch({"messages": second_round()})
    assert runtime.state.plugin_run_state("counting") == {"handled": 2}


def test_a_replacement_is_given_the_name_it_replaces_and_a_spec_can_say_so():
    registry = PluginRegistry()
    registry.register_plugin_type(ShortenToolOutput)
    runtime = PluginRuntime([Lifecycle(instance_name="slot")], registry=registry)
    new = runtime.replace_plugin("slot", "sample_shorten_tool_output")
    assert (new.instance_name, type(new).__name__) == ("slot", "ShortenToolOutput")
    with pytest.raises(PluginReferenceError, match="cannot be given"):
        runtime.replace_plugin("slot", Lifecycle(instance_name="other"))


def test_a_replacement_that_fails_to_attach_leaves_the_old_plugin_in_place():
    class FailsToAttach(Lifecycle):
        name = "fails_to_attach"

        def attach(self, run):
            run.state.plugin_run_state(self.instance_name)["values"].append("candidate")
            raise RuntimeError("attach failed")

    old = Lifecycle(instance_name="slot")
    runtime = PluginRuntime([old], registry=PluginRegistry())
    runtime.attach()
    original = runtime.state.plugin_run_state("slot")
    original["values"] = ["old"]
    Lifecycle.log.clear()
    with pytest.raises(RuntimeError, match="attach failed"):
        runtime.replace_plugin("slot", FailsToAttach(instance_name="slot"))
    assert runtime.get_plugin("slot") is old
    assert runtime.state.plugin_run_state("slot") is original
    assert original == {"values": ["old"]}
    assert "detach:slot" in Lifecycle.log
    assert Lifecycle.log.count("detach:slot") == 1  # the failed newcomer's undo, not the old one


def test_replacement_with_uncopyable_state_leaves_the_original_attached():
    old = Lifecycle()
    runtime = PluginRuntime([old], registry=PluginRegistry())
    runtime.attach()
    runtime.state.plugin_run_state("lifecycle")["lock"] = threading.Lock()
    with pytest.raises(PluginReferenceError, match="cannot copy"):
        runtime.replace_plugin("lifecycle", Lifecycle())
    assert runtime.get_plugin("lifecycle") is old
    assert Lifecycle.log == ["attach:lifecycle"]


def test_replacing_an_unknown_plugin_is_an_error():
    runtime = PluginRuntime([], registry=PluginRegistry())
    with pytest.raises(UnknownPluginError):
        runtime.replace_plugin("nobody", Counting())


# -- from a plugin and from other threads ---------------------------------------------------


def test_a_plugin_can_change_the_plugins_of_its_own_run():
    class Child(Plugin):
        name = "child"

    class Spawner(Plugin):
        name = "spawner"

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.bind(HookPoint.EVENT, self.spawn, event_name="turn_start")

        def spawn(self, context):
            if "child" not in context.run.plugin_names():
                context.run.add_plugin(Child())
                context.run.remove_plugin("spawner")
                Lifecycle.log.append("finished")

        def detach(self, run):
            Lifecycle.log.append("detached")

    server, _backend, runtime = llm_server([GOOD_TOOL], [Spawner()])
    runtime.attach()
    server.dispatch({"messages": conversation()})
    assert runtime.plugin_names() == ["child"]
    assert Lifecycle.log == ["finished", "detached"]


def test_removal_waits_for_the_last_admission_using_the_old_handlers():
    entered, resume = threading.Barrier(3), threading.Event()

    class First(Plugin):
        name = "first"

        @tool_input_admission()
        def wait(self, context):
            if context.tool_name == "old":
                entered.wait(timeout=5)
                assert resume.wait(5)

    class Second(Lifecycle):
        @tool_input_admission()
        def check(self, context):
            Lifecycle.log.append("check")
            context.deny(context.plugin_run_state["reason"])

    second = Second()
    runtime = PluginRuntime([First(), second], registry=PluginRegistry())
    runtime.attach()
    runtime.state.plugin_run_state("lifecycle")["reason"] = "old rule"
    with ThreadPoolExecutor(2) as workers:
        pending = [workers.submit(runtime.check_tool_admission, "old", {}) for _ in range(2)]
        try:
            entered.wait(timeout=5)
            runtime.remove_plugin("lifecycle")
            assert runtime.check_tool_admission("new", {}) == (True, None)
            with pytest.raises(PluginReferenceError, match="detaching"):
                runtime.add_plugin(second)
            runtime.add_plugin(Counting(instance_name="lifecycle"))
        finally:
            resume.set()
        for decision in pending:
            assert decision.result(timeout=5) == (False, "old rule")
    assert Lifecycle.log == ["attach:lifecycle", "check", "check", "detach:lifecycle"]
    assert runtime.state.plugin_run_state("lifecycle") == {}


def test_withdrawal_affects_only_requests_staged_after_the_change(monkeypatch):
    server, backend, runtime = llm_server([GOOD_TOOL, GOOD_TOOL], [Shorten()])
    runtime.attach()
    applied, attempted = threading.Event(), threading.Event()
    apply = runtime.apply_llm_egress

    def pause_after_hooks(*args):
        apply(*args)
        applied.set()
        assert attempted.wait(5)

    monkeypatch.setattr(runtime, "apply_llm_egress", pause_after_hooks)
    with ThreadPoolExecutor(1) as workers:
        request = workers.submit(server.dispatch, {"messages": conversation()})
        assert applied.wait(5)
        try:
            if runtime._egress_lock.acquire(blocking=False):
                runtime._egress_lock.release()
                pytest.fail("patches can be withdrawn before the request is rebuilt")
        finally:
            attempted.set()
        assert runtime.remove_plugin("shorten", withdraw_patches=True) == 1
        request.result(timeout=5)
    assert sent_text(backend)[2] == LONG_OUTPUT[:10]
    server.dispatch({"messages": conversation()})
    assert sent_text(backend)[2] == LONG_OUTPUT


def test_other_threads_can_change_the_plugins_while_requests_are_served():
    server, _backend, runtime = llm_server([GOOD_TOOL], [Shorten(), Recorder([])])
    failures: "list[BaseException]" = []

    def churn(number):
        try:
            for _ in range(15):
                runtime.add_plugin(Counting(instance_name=f"worker_{number}"))
                runtime.replace_plugin(
                    f"worker_{number}", Counting(instance_name=f"worker_{number}")
                )
                runtime.remove_plugin(f"worker_{number}")
        except BaseException as exc:  # noqa: BLE001 - reported below
            failures.append(exc)

    threads = [threading.Thread(target=churn, args=(number,)) for number in range(6)]
    for thread in threads:
        thread.start()
    for _ in range(15):
        server.dispatch({"messages": conversation()})
    for thread in threads:
        thread.join()
    assert failures == []
    assert runtime.plugin_names() == ["shorten", "recorder"]
    assert events(server, "plugin_error") == []

"""Changing an agent's plugins from outside a run: scopes, persistence and errors."""

from __future__ import annotations

import gc
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from agency.configs.agconfig import agconfig
from agency.engine.plugin_server import NoActiveRunError, PluginController
from agency.plugin_infra import (
    PluginNameConflictError,
    PluginReferenceError,
    PluginRegistry,
    PluginRuntime,
    UnknownPluginError,
)
from tests.plugin_infra.sample_plugins import MarkerPlugin, ShortenToolOutput


class FakeEngine:
    def __init__(self, runtime):
        self._plugin_runtime = runtime


class FakeAgent:
    def __init__(self):
        self.agconfig = agconfig()
        self.engine = None


def make_registry():
    registry = PluginRegistry()
    registry.register_plugin_type(ShortenToolOutput)
    registry.register_plugin_type(MarkerPlugin)
    return registry


@pytest.fixture
def registry():
    return make_registry()


@pytest.fixture
def agent():
    return FakeAgent()


@pytest.fixture
def controller(agent, registry):
    return PluginController(agent, registry)


def start_run(agent, registry, plugins=()):
    runtime = PluginRuntime(list(plugins), registry=registry)
    runtime.attach()
    agent.engine = FakeEngine(runtime)
    return runtime


def configured(agent):
    return [entry if isinstance(entry, str) else entry for entry in agent.agconfig.plugin.specs]


# -- with no run in progress ----------------------------------------------------------------


def test_nothing_is_there_to_begin_with(controller):
    assert controller.names() == {
        "running": False,
        "applied_to_run": False,
        "persisted": False,
        "active": [],
        "configured": [],
        "options": {},
    }


def test_an_agent_scope_add_goes_into_the_configuration_for_the_next_run(controller, agent):
    result = controller.add("sample_marker")
    assert (result["applied_to_run"], result["persisted"]) == (False, True)
    assert result["configured"] == ["sample_marker"]
    assert agent.agconfig.plugin.specs[0].name == "sample_marker"


def test_an_added_plugin_goes_last_or_right_behind_the_one_named(controller):
    controller.add("sample_marker", instance_name="a")
    controller.add("sample_marker", instance_name="b")
    result = controller.add("sample_shorten_tool_output", instance_name="c", after="a")
    assert result["configured"] == ["a", "c", "b"]


def test_a_name_in_the_configuration_cannot_be_added_twice(controller):
    controller.add("sample_marker")
    with pytest.raises(PluginNameConflictError):
        controller.add("sample_marker")
    assert controller.names()["configured"] == ["sample_marker"]


def test_a_run_scope_change_needs_a_run(controller):
    with pytest.raises(NoActiveRunError, match="dynamic_updates"):
        controller.add("sample_marker", scope="run")
    with pytest.raises(NoActiveRunError):
        controller.remove("sample_marker", scope="run")
    with pytest.raises(NoActiveRunError):
        controller.replace("sample_marker", "sample_marker", scope="run")


def test_a_scope_that_is_neither_run_nor_agent_is_rejected(controller):
    with pytest.raises(ValueError, match="scope"):
        controller.add("sample_marker", scope="forever")


def test_a_reference_that_does_not_resolve_changes_nothing(controller):
    with pytest.raises(KeyError, match="no_such_type"):
        controller.add("no_such_type")
    with pytest.raises(PluginReferenceError):
        controller.add(3)
    assert controller.names()["configured"] == []


def test_an_instance_cannot_be_given_another_instance_name(controller):
    with pytest.raises(PluginReferenceError, match="cannot be given"):
        controller.add(MarkerPlugin(instance_name="a"), instance_name="b")


def test_removing_from_the_configuration(controller):
    controller.add("sample_marker", instance_name="a")
    controller.add("sample_marker", instance_name="b")
    result = controller.remove("a")
    assert (result["persisted"], result["applied_to_run"]) == (True, False)
    assert result["configured"] == ["b"]
    with pytest.raises(UnknownPluginError, match="known"):
        controller.remove("a")


def test_replacing_in_the_configuration_keeps_the_place(controller, agent):
    controller.add("sample_marker", instance_name="a")
    controller.add("sample_marker", instance_name="b")
    result = controller.replace(
        "a", {"name": "sample_shorten_tool_output", "options": {"limit": 3}}
    )
    assert result["configured"] == ["a", "b"]
    replacement = agent.agconfig.plugin.specs[0]
    assert (replacement.name, replacement.options, replacement.instance_name) == (
        "sample_shorten_tool_output",
        {"limit": 3},
        "a",
    )
    with pytest.raises(UnknownPluginError):
        controller.replace("nobody", "sample_marker")
    with pytest.raises(PluginReferenceError, match="cannot be given"):
        controller.replace("a", MarkerPlugin(instance_name="other"))


def test_configured_entries_may_be_instances_and_are_named_by_them(controller, agent):
    agent.agconfig.plugin.specs.append(MarkerPlugin(instance_name="instance_entry"))
    assert controller.names()["configured"] == ["instance_entry"]


# -- with a run in progress -----------------------------------------------------------------


def test_an_agent_scope_add_reaches_the_run_in_progress_and_the_configuration(
    controller, agent, registry
):
    runtime = start_run(agent, registry)
    result = controller.add("sample_marker")
    assert (result["running"], result["applied_to_run"], result["persisted"]) == (True, True, True)
    assert runtime.plugin_names() == ["sample_marker"] == result["active"]
    assert result["configured"] == ["sample_marker"]


def test_a_run_scope_add_reaches_only_the_run_in_progress(controller, agent, registry):
    runtime = start_run(agent, registry)
    result = controller.add("sample_marker", scope="run")
    assert (result["applied_to_run"], result["persisted"]) == (True, False)
    assert runtime.plugin_names() == ["sample_marker"]
    assert controller.names()["configured"] == []


def test_a_live_name_clash_changes_neither_the_run_nor_the_configuration(
    controller, agent, registry
):
    runtime = start_run(agent, registry, [MarkerPlugin()])
    with pytest.raises(PluginNameConflictError):
        controller.add("sample_marker")
    assert runtime.plugin_names() == ["sample_marker"]
    assert controller.names()["configured"] == []


def test_a_plugin_a_skill_brought_is_removed_from_the_run_and_not_from_the_configuration(
    controller, agent, registry
):
    runtime = start_run(agent, registry, [MarkerPlugin(instance_name="from_skill")])
    result = controller.remove("from_skill")
    assert (result["applied_to_run"], result["persisted"]) == (True, False)
    assert runtime.plugin_names() == []


def test_a_configured_plugin_is_removed_from_both(controller, agent, registry):
    runtime = start_run(agent, registry)
    controller.add("sample_marker")
    result = controller.remove("sample_marker")
    assert (result["applied_to_run"], result["persisted"]) == (True, True)
    assert runtime.plugin_names() == [] and result["configured"] == []


def test_a_replacement_reaches_the_run_and_the_configuration(controller, agent, registry):
    runtime = start_run(agent, registry)
    controller.add("sample_marker", instance_name="slot")
    result = controller.replace("slot", "sample_shorten_tool_output")
    assert (result["applied_to_run"], result["persisted"]) == (True, True)
    assert type(runtime.get_plugin("slot")) is ShortenToolOutput
    assert agent.agconfig.plugin.specs[0].name == "sample_shorten_tool_output"


def test_a_run_scope_removal_cannot_reach_the_configuration(controller, agent, registry):
    start_run(agent, registry)
    controller.add("sample_marker")
    result = controller.remove("sample_marker", scope="run")
    assert (result["applied_to_run"], result["persisted"]) == (True, False)
    assert result["configured"] == ["sample_marker"]


def test_a_failed_live_change_leaves_the_configuration_alone(controller, agent, registry):
    start_run(agent, registry, [MarkerPlugin(instance_name="taken")])
    with pytest.raises(PluginNameConflictError):
        controller.add("sample_marker", instance_name="taken")
    assert controller.names()["configured"] == []


def test_the_controller_does_not_keep_its_agent_alive(registry):
    agent = FakeAgent()
    controller = PluginController(agent, registry)
    del agent
    gc.collect()
    with pytest.raises(RuntimeError, match="no longer exists"):
        controller.names()


@pytest.mark.parametrize("live", [False, True])
def test_status_does_not_reload_a_file_added_without_an_instance_name(
    tmp_path, controller, agent, registry, live
):
    if live:
        start_run(agent, registry)
    count = tmp_path / "loads"
    path = tmp_path / "plugin_example.py"
    path.write_text(
        "from agency.plugin_infra import Plugin\n"
        f"with open({str(count)!r}, 'a') as out: out.write('x')\n"
        "class Example(Plugin):\n"
        "    name = 'example'\n"
    )
    reference = f"{path}:Example"
    controller.add(reference)
    assert controller.names()["configured"] == ["example"]
    assert controller.names()["options"] == {"example": {}}
    assert count.read_text() == "x"
    # An explicit replacement must still load the file afresh.
    controller.replace("example", reference)
    assert count.read_text() == "xx"


def test_status_reuses_a_configured_file_name_until_the_file_changes(tmp_path, controller, agent):
    count = tmp_path / "loads"
    path = tmp_path / "plugin_example.py"
    source = (
        "from agency.plugin_infra import Plugin\n"
        f"with open({str(count)!r}, 'a') as out: out.write('x')\n"
        "class Example(Plugin):\n"
        "    name = 'example'\n"
    )
    path.write_text(source)
    agent.agconfig.plugin.specs = [f"{path}:Example"]
    assert controller.names()["configured"] == ["example"]
    assert controller.names()["configured"] == ["example"]
    assert count.read_text() == "x"
    path.write_text(source.replace("example", "new_name"))
    assert controller.names()["configured"] == ["new_name"]
    assert count.read_text() == "xx"


@pytest.mark.parametrize("operation", ["add", "remove", "replace"])
def test_egress_can_read_names_while_a_change_waits(agent, registry, controller, operation):
    runtime = start_run(agent, registry, [MarkerPlugin()])
    lock = runtime._egress_lock
    waiting = threading.Event()

    class AnnouncedLock:
        def __enter__(self):
            waiting.set()
            return lock.__enter__()

        def __exit__(self, *exc):
            return lock.__exit__(*exc)

    runtime._egress_lock = AnnouncedLock()
    with ThreadPoolExecutor(1) as workers:
        # Reproduce an egress hook querying its agent while a writer waits.
        with lock:
            if operation == "add":
                change = workers.submit(controller.add, ShortenToolOutput(), scope="run")
            elif operation == "remove":
                change = workers.submit(controller.remove, "sample_marker", scope="run")
            else:
                change = workers.submit(
                    controller.replace, "sample_marker", MarkerPlugin(), scope="run"
                )
            assert waiting.wait(5)
            assert controller._lock.acquire(timeout=2), "controller blocked the egress hook"
            try:
                assert controller.names()["active"] == ["sample_marker"]
            finally:
                controller._lock.release()
        assert change.result(timeout=5)["applied_to_run"]

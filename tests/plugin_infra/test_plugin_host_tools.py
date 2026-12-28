"""Host tools a plugin contributes: declaring them, handing them to the host MCP server, calling
them, and what a plugin that joins, leaves or is replaced during a run may do about them."""

from __future__ import annotations

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from agency.agdata import agerror
from agency.agpolicy import agpolicy
from agency.agskill import agskill
from agency.agtool import agtool
from agency.configs.agconfig import agconfig, dataloggerconfig, hostserverconfig, llmconfig
from agency.engine.host_servers.host_mcp_server import HostMcpServer
from agency.engine.host_servers.host_server_manager import HostServerManager
from agency.llm.usage_tracker import LlmUsageTracker
from agency.observability.agdatalogger import agDataLogger
from agency.plugin_infra import (
    HostToolContext,
    Plugin,
    PluginHostToolsLockedError,
    PluginNameConflictError,
    PluginRegistry,
    PluginReferenceError,
    PluginRuntime,
    host_tool,
)

GREET_PARAMETERS = {
    "type": "object",
    "properties": {"who": {"type": "string"}},
    "required": ["who"],
}


class Greeter(Plugin):
    name = "greeter"

    @host_tool(name="greet", description="Greet somebody.", parameters=GREET_PARAMETERS)
    def greet(self, context, arguments):
        context.plugin_run_state["greeted"] = arguments["who"]
        return {"greeting": f"hello {arguments['who']}", "tool": context.tool_name}

    @host_tool(name="fail", description="Always raises.")
    def fail(self, context, arguments):
        raise RuntimeError("boom")

    @host_tool(name="refuse", description="Answers with an error result.")
    def refuse(self, context, arguments):
        return agerror("refused on purpose")

    @host_tool(name="say_text", description="Returns a bare string.")
    def say_text(self, context, arguments):
        return "plain text"


class Quiet(Plugin):
    name = "quiet"


class OtherGreeter(Plugin):
    name = "greeter"

    @host_tool(name="greet", description="Greet, differently.", parameters=GREET_PARAMETERS)
    def greet(self, context, arguments):
        return {"greeting": f"hi {arguments['who']}"}


class Extra(Plugin):
    name = "extra"

    @host_tool(name="extra_tool", description="Not in the first plugin.")
    def extra_tool(self, context, arguments):
        return {"ok": True}


class SecondGreeter(Plugin):
    name = "second_greeter"

    @host_tool(name="greet", description="Same name as the other greeter.")
    def greet(self, context, arguments):
        return {}


def make_runtime(*plugins):
    runtime = PluginRuntime(list(plugins), registry=PluginRegistry())
    events = []
    runtime.handle.record_event = lambda kind, payload, call_label=None: events.append(
        (kind, payload)
    )
    return runtime, events


def call(tool: agtool, **arguments) -> dict:
    from agency.agdata import agdata

    return tool(agdata(**arguments)).to_dict()


# -- declaring and collecting ---------------------------------------------------------------


def test_a_plugin_lists_the_tools_declared_on_its_methods_in_definition_order():
    tools = Greeter().host_tools()
    assert [tool.name for tool in tools] == ["greet", "fail", "refuse", "say_text"]
    assert tools[0].description == "Greet somebody."
    assert tools[0].parameters == GREET_PARAMETERS
    assert tools[1].parameters == {"type": "object", "properties": {}}
    assert Quiet().host_tools() == []


def test_a_subclass_inherits_the_tools_and_may_redeclare_one():
    class Child(Greeter):
        @host_tool(name="greet", description="Redeclared.", parameters=GREET_PARAMETERS)
        def greet(self, context, arguments):
            return {"greeting": "child"}

    tools = {tool.name: tool for tool in Child().host_tools()}
    assert set(tools) == {"greet", "fail", "refuse", "say_text"}
    assert tools["greet"].description == "Redeclared."


def test_the_runtime_collects_agtools_with_the_declared_schema():
    runtime, _events = make_runtime(Greeter(), Quiet())
    tools = runtime.collect_host_tools()
    assert [tool.name for tool in tools] == ["greet", "fail", "refuse", "say_text"]
    assert all(isinstance(tool, agtool) for tool in tools)
    assert tools[0].params == GREET_PARAMETERS and tools[0].description == "Greet somebody."


def test_two_plugins_providing_one_tool_name_are_an_error():
    runtime, _events = make_runtime(Greeter(), SecondGreeter())
    with pytest.raises(PluginNameConflictError, match="greet"):
        runtime.collect_host_tools()


# -- calling ------------------------------------------------------------------------------------


def test_a_call_runs_the_handler_with_the_plugins_run_state_and_returns_its_dict():
    runtime, _events = make_runtime(Greeter())
    greet = {tool.name: tool for tool in runtime.collect_host_tools()}["greet"]
    assert call(greet, who="Ada") == {"greeting": "hello Ada", "tool": "greet"}
    assert runtime.state.plugin_run_state("greeter")["greeted"] == "Ada"


def test_the_handler_gets_a_host_tool_context_for_its_plugin():
    seen = []

    class Looker(Plugin):
        name = "looker"

        @host_tool(name="look", description="Looks.")
        def look(self, context, arguments):
            seen.append(context)
            return {}

    runtime, _events = make_runtime(Looker())
    call(runtime.collect_host_tools()[0])
    (context,) = seen
    assert isinstance(context, HostToolContext)
    assert context.run is runtime.handle and context.plugin.instance_name == "looker"
    assert context.tool_name == "look"


def test_a_bare_value_becomes_the_result_field_and_an_error_result_stays_an_error():
    runtime, _events = make_runtime(Greeter())
    tools = {tool.name: tool for tool in runtime.collect_host_tools()}
    assert call(tools["say_text"]) == {"result": "plain text"}
    assert call(tools["refuse"]) == {"error": "refused on purpose"}


def test_a_handler_that_raises_gives_an_error_result_and_a_plugin_error_event():
    runtime, events = make_runtime(Greeter())
    tools = {tool.name: tool for tool in runtime.collect_host_tools()}
    assert call(tools["fail"]) == {"error": "RuntimeError: boom"}
    errors = [payload for kind, payload in events if kind == "plugin_error"]
    assert len(errors) == 1
    assert errors[0]["plugin"] == "greeter" and errors[0]["point"] == "host_tool:fail"
    assert "boom" in errors[0]["error"]


# -- joining, leaving and being replaced during a run -------------------------------------------


def test_before_the_tools_are_collected_a_plugin_with_tools_can_still_join():
    runtime, _events = make_runtime(Quiet())
    runtime.add_plugin(Extra())
    assert [tool.name for tool in runtime.collect_host_tools()] == ["extra_tool"]


def test_after_the_tools_are_collected_a_plugin_that_would_add_a_tool_is_refused():
    runtime, _events = make_runtime(Quiet())
    runtime.collect_host_tools()
    with pytest.raises(PluginHostToolsLockedError, match="extra_tool"):
        runtime.add_plugin(Extra())
    assert runtime.plugin_names() == ["quiet"]
    assert issubclass(PluginHostToolsLockedError, PluginReferenceError)


def test_after_the_tools_are_collected_a_plugin_without_tools_can_still_join():
    runtime, _events = make_runtime(Quiet())
    runtime.collect_host_tools()
    runtime.add_plugin(Quiet(instance_name="another_quiet"))
    assert runtime.plugin_names() == ["quiet", "another_quiet"]


def test_a_replacement_may_provide_the_tools_of_the_plugin_it_replaces_and_no_others():
    runtime, _events = make_runtime(Greeter())
    runtime.collect_host_tools()
    runtime.replace_plugin("greeter", Greeter())
    with pytest.raises(PluginHostToolsLockedError, match="extra_tool"):
        runtime.replace_plugin("greeter", Extra(instance_name="greeter"))
    assert type(runtime.get_plugin("greeter")) is Greeter


def test_a_tool_of_a_removed_plugin_answers_with_an_error():
    runtime, _events = make_runtime(Greeter())
    greet = {tool.name: tool for tool in runtime.collect_host_tools()}["greet"]
    runtime.remove_plugin("greeter")
    assert "not active" in call(greet, who="Ada")["error"]


def test_a_tool_of_a_replaced_plugin_is_answered_by_the_replacement():
    runtime, _events = make_runtime(Greeter())
    greet = {tool.name: tool for tool in runtime.collect_host_tools()}["greet"]
    runtime.replace_plugin("greeter", OtherGreeter())
    assert call(greet, who="Ada") == {"greeting": "hi Ada"}


def test_replacement_detaches_the_old_tool_only_after_its_call_finishes():
    entered, resume, detached = threading.Event(), threading.Event(), threading.Event()

    class SlowGreeter(Greeter):
        @host_tool(name="greet", description="Wait before greeting.", parameters=GREET_PARAMETERS)
        def greet(self, context, arguments):
            entered.set()
            assert resume.wait(5)
            return super().greet(context, arguments)

        def detach(self, run):
            detached.set()

    runtime, _events = make_runtime(SlowGreeter())
    runtime.attach()
    greet = {tool.name: tool for tool in runtime.collect_host_tools()}["greet"]
    with ThreadPoolExecutor(1) as workers:
        pending = workers.submit(call, greet, who="Ada")
        try:
            assert entered.wait(5)
            runtime.replace_plugin("greeter", OtherGreeter())
            assert call(greet, who="Bob") == {"greeting": "hi Bob"}
            assert not detached.is_set()
        finally:
            resume.set()
        assert pending.result(timeout=5)["greeting"] == "hello Ada"
    assert detached.is_set()
    assert runtime.state.plugin_run_state("greeter") == {}


def test_a_tool_the_replacement_no_longer_provides_answers_with_an_error():
    class OnlyGreet(Plugin):
        name = "greeter"

        @host_tool(name="greet", description="Greet.", parameters=GREET_PARAMETERS)
        def greet(self, context, arguments):
            return {}

    runtime, _events = make_runtime(Greeter())
    tools = {tool.name: tool for tool in runtime.collect_host_tools()}
    runtime.replace_plugin("greeter", OnlyGreet())
    assert "no longer provides" in call(tools["say_text"])["error"]


# -- the host MCP server ----------------------------------------------------------------------


class _Logger:
    def record_event(self, *args, **kwargs):
        pass

    def record_span(self, *args, **kwargs):
        pass


def make_mcp_server(runtime, skill_tools=None):
    skill = agskill(name="s", prompt="p", add_host_mcp_tools=skill_tools)
    server = HostMcpServer(
        SimpleNamespace(),
        skill,
        SimpleNamespace(),
        _Logger(),
        plugin_tools=runtime.collect_host_tools if runtime is not None else None,
    )
    server.build_app()
    return server


def tool_names(server) -> set:
    return {tool.name for tool in server._mcp_server._tool_manager.list_tools()}


def test_the_host_mcp_server_serves_the_plugins_tools_next_to_the_skills_own():
    runtime, _events = make_runtime(Greeter())
    server = make_mcp_server(runtime)
    assert {"greet", "fail", "refuse", "say_text", "submit_output"} <= tool_names(server)
    tool = server._mcp_server._tool_manager.get_tool("greet")
    assert tool.parameters["required"] == ["who"]
    assert tool.parameters["properties"]["who"]["type"] == "string"


def test_a_model_call_reaches_the_plugins_handler_through_the_mcp_server():
    runtime, _events = make_runtime(Greeter())
    server = make_mcp_server(runtime)
    result = asyncio.run(server._mcp_server.call_tool("greet", {"who": "Ada"}))
    assert result.is_error is False
    assert json.loads(result.content[0].text) == {"greeting": "hello Ada", "tool": "greet"}
    assert runtime.state.plugin_run_state("greeter")["greeted"] == "Ada"


def test_without_a_runtime_the_host_mcp_server_has_only_the_skills_tools():
    server = make_mcp_server(None)
    assert "greet" not in tool_names(server)


def test_a_plugin_tool_named_like_a_skill_tool_is_an_error():
    runtime, _events = make_runtime(Greeter())
    skill_tool = agtool(name="greet", description="d", fn=lambda arg: arg)
    with pytest.raises(ValueError, match="greet"):
        make_mcp_server(runtime, skill_tools=[skill_tool])


def test_building_the_server_freezes_the_tools_of_the_run():
    runtime, _events = make_runtime(Quiet())
    make_mcp_server(runtime)
    with pytest.raises(PluginHostToolsLockedError):
        runtime.add_plugin(Extra())


# -- the host server manager ------------------------------------------------------------------


def make_manager(tmp_path, runtime):
    config = agconfig(
        llmconfig(model="test-model", base_url="http://x/v1"),
        hostserverconfig(uds_path=str(tmp_path / "host.sock")),
        dataloggerconfig(db_path=str(tmp_path / "agent.db")),
    )
    agent = SimpleNamespace(
        agname="agent-1",
        agconfig=config,
        harness="claude_code",
        data_logger=agDataLogger(config),
        llm_usage_tracker=LlmUsageTracker(),
    )
    sandbox = SimpleNamespace(
        ensure_real_gpu_acquired=lambda _agname, *, is_cancelled, holder=None: None,
        current_real_gpu_ids=lambda: None,
    )
    skill = SimpleNamespace(
        name="test-skill", policy=agpolicy(), host_mcp_tools=[], output_schema=None
    )
    return HostServerManager(agent, sandbox, skill, SimpleNamespace(), plugin_runtime=runtime)


def test_the_manager_gives_its_mcp_server_the_runtimes_tools(tmp_path):
    runtime, _events = make_runtime(Greeter())
    manager = make_manager(tmp_path, runtime)
    manager.host_mcp_server.build_app()
    assert "greet" in tool_names(manager.host_mcp_server)

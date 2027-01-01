"""The plugin runtime as wired into the LLM handler server, the host interaction server and the
engine, run with scripted backends and fakes."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agency.agdata import agdata, agerror
from agency.agcontext import agcontext
from agency.agpolicy import agpolicy
from agency.agskill import agskill
from agency.configs.agconfig import agconfig
from agency.engine import engine as engine_module
from agency.engine.engine import AgentEngine
from agency.engine.host_servers.host_interaction_server import HostInteractionServer
from agency.harness._syscall_event import agsyscallevent
from agency.harness.protocol import HarnessAttemptResult
from agency.llm.message_store import split_request_envelope, with_tool_schema
from agency.plugin_infra import (
    HookPoint,
    Plugin,
    PluginRegistry,
    PluginRuntime,
    llm_ingress,
    sandbox_engine_start,
    sandbox_exec,
    tool_input_admission,
    tool_input_rewrite,
    tool_output,
)
from tests.engine.host_servers_tests.test_llm_handler_unusable_responses import (
    GOOD_TOOL,
    Logger,
    Raises,
    ScriptedBackend,
    run_stream,
    server_with,
)
from tests.engine.test_engine import _FakeAgent, _install_fake_host_server_manager

LONG_OUTPUT = "0123456789" * 10


class RecordingBackend(ScriptedBackend):
    """A scripted backend that also keeps each request it was asked."""

    def __init__(self, scripts, cap=4096, log=None, requests=None):
        super().__init__(scripts, cap, log)
        self.requests = requests if requests is not None else []

    def with_output_token_cap(self, tokens):
        return RecordingBackend(self.scripts, tokens, self.log, self.requests)

    def dispatch(self, request):
        self.requests.append(request)
        result = super().dispatch(request)
        # The backends put the response's usage on its metadata block.
        for block in result["message"]["blocks"]:
            if block["type"] == "metadata":
                block["usage"], block["stop_reason"] = result["usage"], result["stop_reason"]
        return result

    def dispatch_stream(self, request, on_client=None):
        self.requests.append(request)
        return super().dispatch_stream(request, on_client)


class LoggerWithSpans(Logger):
    def record_span(self, *args, **kwargs):
        pass


class Recorder(Plugin):
    """Keeps every event of the kinds it was given."""

    name = "recorder"

    def __init__(self, event_names, **kwargs):
        super().__init__(**kwargs)
        self.seen: "list[tuple[str, dict]]" = []
        for event_name in event_names:
            self.bind(HookPoint.EVENT, self._record, event_name=event_name)

    def _record(self, context):
        self.seen.append((context.event.name, dict(context.event.payload)))

    def names(self):
        return [name for name, _payload in self.seen]


def conversation(output=LONG_OUTPUT):
    return [
        {"role": "user", "blocks": [{"type": "text", "text": "list the files"}]},
        {
            "role": "assistant",
            "blocks": [
                {"type": "tool_use", "id": "call_1", "name": "exec_command", "arguments": "{}"}
            ],
        },
        {
            "role": "tool",
            "blocks": [{"type": "tool_result", "tool_call_id": "call_1", "text": output}],
        },
    ]


def llm_server(scripts, plugins, **llm):
    server, _ = server_with([[]], **llm)
    backend = RecordingBackend(scripts)
    server._backend = backend
    runtime = PluginRuntime(
        plugins,
        registry=PluginRegistry(),
        llm_handler_server=server,
        data_logger=server._data_logger,
    )
    server._plugin_runtime = runtime
    return server, backend, runtime


def sent_text(backend, request_index=-1):
    """The text of every block the backend was sent, with the request envelope left out."""
    messages = split_request_envelope(backend.requests[request_index]["messages"])[0]
    return [block.get("text") for message in messages for block in message["blocks"]]


# -- LLM egress and turns ------------------------------------------------------------------


class Shorten(Plugin):
    name = "shorten"

    @tool_output()
    def shorten(self, context):
        context.replace_text(context.original_text[:10])


def test_a_tool_output_patch_reaches_the_backend_while_the_record_keeps_the_original():
    server, backend, _runtime = llm_server([GOOD_TOOL], [Shorten()])
    server.dispatch({"messages": conversation()})
    assert sent_text(backend)[-1] == LONG_OUTPUT[:10]
    harness_hashes = server._transcript[-1]["harness_message_hashes"]
    recorded = [
        payload.get("text")
        for digest in harness_hashes
        for _hash, payload in server.message_store.payloads(digest)
    ]
    assert recorded[-1] == LONG_OUTPUT


def test_a_patch_applies_to_every_later_request_of_the_run():
    server, backend, _runtime = llm_server([GOOD_TOOL], [Shorten()])
    server.dispatch({"messages": conversation()})
    longer = [*conversation(), {"role": "user", "blocks": [{"type": "text", "text": "and?"}]}]
    server.dispatch({"messages": longer})
    assert sent_text(backend, 0)[2] == LONG_OUTPUT[:10]
    assert sent_text(backend, 1)[2] == LONG_OUTPUT[:10]


def test_turns_count_the_requests_a_harness_made_and_not_the_ones_agency_made():
    recorder = Recorder(["turn_start", "turn_end", "metrics_sample"])
    server, backend, runtime = llm_server([GOOD_TOOL], [recorder])
    server.dispatch({"messages": conversation()})
    internal = with_tool_schema(conversation(), consumed={"agency_internal_kind": "check_tool"})
    server.dispatch({"messages": internal})
    server.dispatch({"messages": conversation()})
    assert runtime.state.counter("turns") == 2
    assert recorder.names() == [
        "turn_start",
        "turn_end",
        "metrics_sample",
        "turn_start",
        "turn_end",
        "metrics_sample",
    ]
    ended = [payload for name, payload in recorder.seen if name == "turn_end"]
    assert [payload["turn_index"] for payload in ended] == [0, 1]
    assert {payload["outcome"] for payload in ended} == {"ok"}


@pytest.mark.parametrize("streaming", [False, True])
def test_the_usage_of_a_finished_turn_moves_the_metrics(streaming):
    server, _backend, runtime = llm_server([GOOD_TOOL], [Recorder([])])
    if streaming:
        run_stream(server, {"messages": conversation()})
    else:
        server.dispatch({"messages": conversation()})
    assert runtime.state.metric("output_tokens_total") == 3
    assert runtime.state.metric("input_tokens_total") == 9
    assert runtime.state.metric("context_tokens_estimate") == 9


def test_a_failed_request_ends_its_turn_as_an_error():
    recorder = Recorder(["turn_end"])
    server, _backend, runtime = llm_server([[]], [recorder])
    server._backend = RecordingBackend([[Raises(RuntimeError("down"))]])
    with pytest.raises(RuntimeError):
        server.dispatch({"messages": conversation()})
    assert [payload["outcome"] for _name, payload in recorder.seen] == ["error"]
    assert runtime.state.counter("turns") == 1


def test_with_no_plugins_the_server_runs_as_before():
    server, backend = server_with([GOOD_TOOL])
    assert server._plugin_runtime is None
    assert server.dispatch({"messages": conversation()})["stop_reason"] == "tool_calls"


def test_dispatch_internal_asks_on_the_same_messages_as_an_internal_call():
    server, backend, runtime = llm_server([GOOD_TOOL], [Shorten()])
    request_messages = with_tool_schema(
        conversation(), tools=[{"name": "exec_command"}], tool_choice="required"
    )
    server.dispatch({"messages": request_messages})
    extra = [{"role": "user", "blocks": [{"type": "text", "text": "summarize"}]}]
    server.dispatch_internal(request_messages, extra, kind="plugin_summary", tool_choice="none")
    internal_messages = backend.requests[-1]["messages"]
    chat, envelope = split_request_envelope(internal_messages)
    assert envelope["consumed"]["agency_internal_kind"] == "plugin_summary"
    assert envelope["tool_choice"] == "none"
    assert envelope["tools"] == [{"name": "exec_command"}]
    assert chat[2]["blocks"][0]["text"] == LONG_OUTPUT[:10]
    assert chat[-1]["blocks"][0]["text"] == "summarize"
    assert runtime.state.counter("turns") == 1


def test_dispatch_internal_keeps_the_harness_tool_choice_when_none_is_given():
    server, backend, _runtime = llm_server([GOOD_TOOL], [Recorder([])])
    request_messages = with_tool_schema(conversation(), tool_choice="required")
    server.dispatch_internal(request_messages, [], kind="plugin_summary")
    assert split_request_envelope(backend.requests[-1]["messages"])[1]["tool_choice"] == "required"


# -- LLM ingress and tool input rewrite ----------------------------------------------------


class Rewrite(Plugin):
    name = "rewrite"

    @tool_input_rewrite()
    def force_command(self, context):
        context.set_argument("cmd", "pwd")

    @llm_ingress()
    def mark(self, context):
        context.append_block({"type": "text", "text": "marked"})


def delivered_blocks(message):
    return [block for block in message["blocks"] if block["type"] != "metadata"]


def test_the_harness_receives_the_rewritten_response_and_it_is_what_is_recorded():
    server, _backend, _runtime = llm_server([GOOD_TOOL], [Rewrite()])
    result = server.dispatch({"messages": conversation()})
    blocks = delivered_blocks(result["message"])
    assert json.loads(blocks[0]["arguments"]) == {"cmd": "pwd"}
    assert blocks[-1]["text"] == "marked"
    assert server._transcript[-1]["response"] == result["message"]


def test_a_streamed_response_is_rewritten_before_it_is_delivered():
    server, _backend, _runtime = llm_server([GOOD_TOOL], [Rewrite()])
    item = run_stream(server, {"messages": conversation()})
    blocks = delivered_blocks(item["message"])
    assert json.loads(blocks[0]["arguments"]) == {"cmd": "pwd"}
    assert blocks[-1]["text"] == "marked"


def test_an_internal_response_is_not_rewritten():
    server, _backend, _runtime = llm_server([GOOD_TOOL], [Rewrite()])
    internal = with_tool_schema(conversation(), consumed={"agency_internal_kind": "check_tool"})
    result = server.dispatch({"messages": internal})
    assert json.loads(delivered_blocks(result["message"])[0]["arguments"]) == {"cmd": "nproc"}


# -- host interaction server -----------------------------------------------------------------


class Gatekeeper(Plugin):
    name = "gatekeeper"

    def __init__(self, blocked, **kwargs):
        super().__init__(**kwargs)
        self.blocked = blocked
        self.asked = []

    @tool_input_admission()
    def check(self, context):
        self.asked.append(context.tool_name)
        if context.tool_name in self.blocked:
            context.deny("blocked by the gatekeeper")


class ExecEnvironment(Plugin):
    name = "exec_environment"

    @sandbox_exec()
    def add(self, context):
        context.set_environment_variable("PLUGIN_MARK", "1")


def interaction_server(plugins, policy=None):
    logger = LoggerWithSpans()
    runtime = PluginRuntime(plugins, registry=PluginRegistry(), data_logger=logger)
    server = HostInteractionServer(
        SimpleNamespace(policy=policy or agpolicy()),
        logger,
        "agent",
        plugin_runtime=runtime,
    )
    return server, runtime


def test_a_plugin_can_deny_a_tool_call_the_policy_allowed():
    gatekeeper = Gatekeeper({"bash"})
    recorder = Recorder(["tool_call_admitted", "tool_call_completed"])
    server, _runtime = interaction_server([gatekeeper, recorder])
    denied = server.admit_tool_call("bash", {"cmd": "ls"})
    allowed = server.admit_tool_call("read", {"path": "x"})
    assert (denied["allowed"], denied["reason"]) == (False, "blocked by the gatekeeper")
    assert allowed["allowed"] is True
    assert recorder.names() == ["tool_call_admitted"]
    assert recorder.seen[0][1]["tool_name"] == "read"


def test_the_policy_decides_first_and_a_denied_call_never_reaches_the_plugins():
    gatekeeper = Gatekeeper(set())
    server, _runtime = interaction_server([gatekeeper], policy=agpolicy(default_to_deny=True))
    assert server.admit_tool_call("bash", {})["allowed"] is False
    assert gatekeeper.asked == []


def test_a_completed_tool_call_is_published_with_its_outcome_and_time():
    recorder = Recorder(["tool_call_completed"])
    server, runtime = interaction_server([recorder])
    admitted = server.admit_tool_call("bash", {"cmd": "ls"})
    server.complete_tool_call(admitted["call_id"], result="a.txt")
    server.complete_tool_call(admitted["call_id"], result="again")
    assert [payload["outcome"] for _name, payload in recorder.seen] == ["success"]
    assert runtime.state.metric("tool_seconds_total") >= 0


def exec_event(syscall="execve"):
    return agsyscallevent(
        syscall=syscall,
        pid=1,
        tid=1,
        argv=["/bin/ls"],
        envp=None,
        path="/bin/ls",
        timestamp=0.0,
        program="/bin/ls",
    )


def test_an_exec_hook_hands_environment_variables_to_the_admitted_process():
    server, _runtime = interaction_server([ExecEnvironment()])
    admission = server.admit_syscall(exec_event())
    assert admission["allowed"] is True
    assert admission["env_overrides"] == {"PLUGIN_MARK": "1"}


def test_other_syscalls_get_no_environment_variables():
    server, _runtime = interaction_server([ExecEnvironment()])
    assert server.admit_syscall(exec_event("openat"))["env_overrides"] is None


def test_a_denied_exec_gets_no_environment_variables():
    server, _runtime = interaction_server(
        [ExecEnvironment()], policy=agpolicy(default_to_deny=True)
    )
    admission = server.admit_syscall(exec_event())
    assert admission["allowed"] is False and admission["env_overrides"] is None


class SyscallGate(Plugin):
    name = "syscall_gate"

    def __init__(self, blocked_paths, syscalls=("unlink",), **kwargs):
        super().__init__(**kwargs)
        self.blocked_paths = blocked_paths
        self.asked = []
        self.bind(HookPoint.SYSCALL_ADMISSION, self.check, syscalls=syscalls)

    def check(self, context):
        self.asked.append(context.syscall.path)
        if context.syscall.path in self.blocked_paths:
            context.deny("this path is protected")


def file_event(syscall="unlink", path="/work/a.txt"):
    return agsyscallevent(
        syscall=syscall, pid=5, tid=5, argv=None, envp=None, path=path, timestamp=0.0
    )


def test_a_plugin_can_deny_a_syscall_the_daemon_holds_until_the_host_answers():
    gate = SyscallGate({"/work/secret.txt"})
    recorder = Recorder(["syscall_call_admitted"])
    server, _runtime = interaction_server([gate, recorder])
    denied = server.admit_syscall(file_event(path="/work/secret.txt"), "key-1")
    allowed = server.admit_syscall(file_event(path="/work/a.txt"), "key-2")
    assert (denied["allowed"], denied["reason"]) == (False, "this path is protected")
    assert allowed["allowed"] is True
    assert [payload["path"] for _name, payload in recorder.seen] == ["/work/a.txt"]


def test_a_syscall_the_daemon_does_not_hold_is_not_offered_to_admission_hooks():
    gate = SyscallGate({"/work/secret.txt"})
    server, _runtime = interaction_server([gate])
    admission = server.admit_syscall(file_event(path="/work/secret.txt"))
    assert admission["allowed"] is True
    assert gate.asked == []


def test_the_policy_decides_first_and_a_denied_syscall_never_reaches_the_plugins():
    gate = SyscallGate(set())
    server, _runtime = interaction_server([gate], policy=agpolicy(default_to_deny=True))
    assert server.admit_syscall(file_event(), "key")["allowed"] is False
    assert gate.asked == []


def test_a_syscall_admission_hook_is_asked_only_about_the_syscalls_it_names():
    gate = SyscallGate(set(), syscalls=("unlink",))
    server, _runtime = interaction_server([gate])
    server.admit_syscall(file_event("rename"), "key-1")
    server.admit_syscall(file_event("unlink"), "key-2")
    assert gate.asked == ["/work/a.txt"]


def test_an_admitted_syscall_and_its_completion_are_published_with_the_outcome():
    recorder = Recorder(["syscall_call_admitted", "syscall_call_completed"])
    server, _runtime = interaction_server([recorder])
    failed = server.admit_syscall(file_event("openat", "/work/missing.txt"))
    worked = server.admit_syscall(file_event("openat", "/work/a.txt"))
    unreported = server.admit_syscall(file_event("openat", "/work/b.txt"))
    server.complete_syscall(failed["call_id"], return_value=-2, error="ENOENT")
    server.complete_syscall(worked["call_id"], return_value=3)
    server.complete_syscall(worked["call_id"], return_value=3)
    server.complete_syscall(unreported["call_id"])
    completed = [payload for name, payload in recorder.seen if name == "syscall_call_completed"]
    assert [(p["path"], p["outcome"], p["return_value"], p["error"]) for p in completed] == [
        ("/work/missing.txt", "failure", -2, "ENOENT"),
        ("/work/a.txt", "success", 3, None),
        ("/work/b.txt", "unknown", None, None),
    ]
    assert recorder.names().count("syscall_call_admitted") == 3
    assert all(p["syscall"] == "openat" and p["pid"] == 5 for p in completed)


def test_a_denied_syscall_publishes_no_events():
    gate = SyscallGate({"/work/a.txt"})
    recorder = Recorder(["syscall_call_admitted", "syscall_call_completed"])
    server, _runtime = interaction_server([gate, recorder])
    denied = server.admit_syscall(file_event(), "key")
    server.complete_syscall(denied["call_id"], return_value=0)
    assert recorder.seen == []


def test_the_syscalls_plugins_name_join_the_ones_the_daemon_holds_at_harness_launch():
    from agency.engine.engine import AgentEngine
    from tests.engine.test_engine import _FakeAgent

    seen = []
    engine = AgentEngine(_FakeAgent())
    engine._plugin_runtime = PluginRuntime(
        [SyscallGate(set(), syscalls=("unlinkat", "rename"))], registry=PluginRegistry()
    )
    engine._host_server_manager = SimpleNamespace(
        bind_attempt_token=lambda token: None, clear_attempt_token=lambda token: True
    )
    engine._sandbox_interaction_client = SimpleNamespace(
        capabilities=lambda: {
            "syscall_policy": True,
            "traced_syscalls": ["execve", "rename", "unlinkat"],
        },
        run_harness_attempt=lambda request: (
            seen.append(request) or HarnessAttemptResult(ok=True, final_text="done")
        ),
    )
    engine._run_attempt(SimpleNamespace(system="system", user="user"), max_turns=1)
    assert seen[0].syscall_hooked_names == ["rename", "unlinkat"]


# -- engine ----------------------------------------------------------------------------------


class EngineStartEnvironment(Plugin):
    name = "engine_start_environment"

    @sandbox_engine_start()
    def set_variable(self, context):
        context.set_environment_variable("PLUGIN_ENGINE_START", "yes")


class WiringHostServerManager:
    """A host server manager that takes the plugin runtime, as the real one does."""

    def __init__(self, base):
        self.base = base

    def __call__(self, *args, plugin_runtime=None, **kwargs):
        manager = self.base(*args, **kwargs)
        manager.plugin_runtime = plugin_runtime
        return manager


def run_engine(monkeypatch, agent, skill, results):
    holder = _install_fake_host_server_manager(monkeypatch, results=results)
    monkeypatch.setattr(
        engine_module, "HostServerManager", WiringHostServerManager(engine_module.HostServerManager)
    )
    daemon_configs = []
    original = engine_module.ensure_harness_daemon

    def spy(*args, agconfig=None, **kwargs):
        daemon_configs.append(agconfig)
        return original(*args, agconfig=agconfig, **kwargs)

    monkeypatch.setattr(engine_module, "ensure_harness_daemon", spy)
    engine = AgentEngine(agent)
    result = engine.execute(agcontext(), skill, agdata(), None, agent.sandbox)
    return engine, result, holder, daemon_configs


def test_a_run_with_no_plugins_builds_no_runtime(monkeypatch):
    skill = agskill(name="plain", prompt="test")
    engine, result, holder, _configs = run_engine(
        monkeypatch, _FakeAgent(), skill, [HarnessAttemptResult(ok=True, final_text="done")]
    )
    assert not isinstance(result, agerror)
    assert holder["manager"].__dict__.get("plugin_runtime") is None
    assert engine._plugin_runtime is None


def test_the_plugins_of_the_agent_and_of_the_skill_run_around_the_harness(monkeypatch):
    recorder = Recorder(["agent_start", "agent_end", "step_start", "step_end"])
    agent = _FakeAgent()
    agent.agconfig.plugin.specs.append(EngineStartEnvironment())
    skill = agskill(name="with_plugins", prompt="test", plugins=[recorder])
    _engine, result, holder, daemon_configs = run_engine(
        monkeypatch, agent, skill, [HarnessAttemptResult(ok=True, final_text="done")]
    )
    assert not isinstance(result, agerror)
    assert recorder.names() == ["agent_start", "step_start", "step_end", "agent_end"]
    events = dict(recorder.seen)
    assert events["agent_start"]["skill"] == "with_plugins"
    assert events["step_start"]["step_index"] == 0
    assert events["step_end"]["ok"] is True
    assert events["agent_end"]["outcome"] == "ok"
    # The engine-start hook ran before the daemon launched, on the engine's own configuration.
    assert daemon_configs[0].sandbox.env_vars["PLUGIN_ENGINE_START"] == "yes"
    assert "PLUGIN_ENGINE_START" not in agent.agconfig.sandbox.env_vars


def test_each_harness_invocation_is_a_step_and_the_counter_survives_the_retry(monkeypatch):
    recorder = Recorder(["step_start", "step_end"])
    skill = agskill(
        name="retrying",
        prompt="test",
        output_schema=agdata(answer=str),
        plugins=[recorder],
    )
    results = [
        HarnessAttemptResult(ok=True, final_text="no answer yet"),
        HarnessAttemptResult(ok=True, final_text="done"),
    ]
    _install_fake_host_server_manager(
        monkeypatch, results=results, collected_sequence=[{}, {"answer": "x"}, {"answer": "x"}]
    )
    monkeypatch.setattr(
        engine_module, "HostServerManager", WiringHostServerManager(engine_module.HostServerManager)
    )
    agent = _FakeAgent()
    engine = AgentEngine(agent)
    engine.execute(agcontext(), skill, agdata(), None, agent.sandbox)
    started = [payload["step_index"] for name, payload in recorder.seen if name == "step_start"]
    assert started == [0, 1]
    assert [payload["ok"] for name, payload in recorder.seen if name == "step_end"] == [True, True]


@pytest.mark.parametrize(
    "result, outcome",
    [
        (HarnessAttemptResult(ok=False, error_message="boom"), "error"),
        (HarnessAttemptResult(ok=True, final_text="done"), "ok"),
    ],
)
def test_the_end_of_the_run_reports_how_it_ended(monkeypatch, result, outcome):
    recorder = Recorder(["agent_end"])
    skill = agskill(name="ending", prompt="test", plugins=[recorder])
    _engine, _result, _holder, _configs = run_engine(monkeypatch, _FakeAgent(), skill, [result])
    assert [payload["outcome"] for _name, payload in recorder.seen] == [outcome]


def test_plugins_detach_when_the_run_fails_to_start(monkeypatch):
    class Failing(Plugin):
        name = "failing"
        detached = False

        def attach(self, run):
            raise RuntimeError("attach failed")

        def detach(self, run):
            type(self).detached = True

    recorder = Recorder(["agent_end"])
    skill = agskill(name="failing_start", prompt="test", plugins=[Failing(), recorder])
    holder = _install_fake_host_server_manager(monkeypatch, results=[])
    monkeypatch.setattr(
        engine_module, "HostServerManager", WiringHostServerManager(engine_module.HostServerManager)
    )
    agent = _FakeAgent()
    engine = AgentEngine(agent)
    with pytest.raises(RuntimeError, match="attach failed"):
        engine.execute(agcontext(), skill, agdata(), None, agent.sandbox)
    assert Failing.detached is True
    assert [payload["outcome"] for _name, payload in recorder.seen] == ["error"]
    assert holder["manager"].stopped is True


def test_agent_scope_counters_carry_over_to_the_next_run_of_the_agent(monkeypatch):
    skill = agskill(name="again", prompt="test", plugins=[Recorder([])])
    _install_fake_host_server_manager(
        monkeypatch,
        results=[
            HarnessAttemptResult(ok=True, final_text="one"),
            HarnessAttemptResult(ok=True, final_text="two"),
        ],
    )
    monkeypatch.setattr(
        engine_module, "HostServerManager", WiringHostServerManager(engine_module.HostServerManager)
    )
    agent = _FakeAgent()
    engine = AgentEngine(agent)
    runtimes = []
    original = engine._build_plugin_runtime

    def capture(*args, **kwargs):
        runtime = original(*args, **kwargs)
        runtimes.append(runtime)
        return runtime

    engine._build_plugin_runtime = capture
    for _ in range(2):
        engine.execute(agcontext(), skill, agdata(), None, agent.sandbox)
    assert runtimes[-1].state.counter("agent_runs_total") == 2
    assert runtimes[-1].state.counter("steps") == 1


def test_cloning_a_config_keeps_plugin_instances_and_copies_the_rest():
    config = agconfig()
    plugin = Recorder([])
    spec = {"name": "recorder", "options": {"a": 1}}
    config.plugin.specs.extend([plugin, spec, "recorder"])
    clone = config.clone()
    assert clone.plugin.specs[0] is plugin
    assert clone.plugin.specs[1] == spec and clone.plugin.specs[1] is not spec
    assert clone.plugin.specs[2] == "recorder"
    clone.plugin.specs.append("another")
    assert len(config.plugin.specs) == 3


def test_a_plugin_that_cannot_be_deep_copied_survives_a_config_clone():
    import threading

    class HoldsLock(Recorder):
        def __init__(self):
            super().__init__([])
            self.lock = threading.Lock()

    config = agconfig()
    plugin = HoldsLock()
    config.plugin.specs.append(plugin)
    assert config.clone().plugin.specs == [plugin]


def test_the_config_namespace_for_plugins_exists_and_clones():
    config = agconfig()
    config.plugin.specs.append({"name": "recorder"})
    assert config.clone().plugin.specs == [{"name": "recorder"}]
    snapshot = config.safe_snapshot()["plugin"]
    assert snapshot["specs"] == [{"name": "recorder"}]
    assert "server_token" not in snapshot

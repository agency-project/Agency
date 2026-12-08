"""Swarm coordination: two peers' runs share one board through their plugins, and the board's
tools, policy and notices reach each peer through its own runtime and LLM handler server."""

from __future__ import annotations

import json

import pytest

from agency.agdata import agdata
from agency.llm.message_store import split_request_envelope, with_tool_schema
from agency.plugin_infra import PluginRegistry, PluginRuntime, PluginSpec
from plugins.cost_optimization.swarm_coordination import (
    TOOL_NAMES,
    SwarmCoordination,
    SwarmCoordinationOptions,
    forget_board,
)
from tests.engine.host_servers_tests.test_llm_handler_unusable_responses import (
    GOOD_TEXT,
    GOOD_TOOL,
    end,
    server_with,
    tool,
)
from tests.plugin_infra.test_wiring import RecordingBackend

TASK = "Build the calculator."


class FakeBackend:
    """A sandbox backend over a dictionary of workspace files, with git HEAD in another."""

    def __init__(self, files=None, head=None, git=True):
        self.files = dict(files or {})
        self.head = dict(head if head is not None else files or {})
        self.git = git
        self.writes = []

    def read_file_bytes(self, path):
        relative = path.removeprefix("/workspace/")
        if relative not in self.files:
            raise FileNotFoundError(path)
        return self.files[relative].encode()

    def write_file_bytes(self, path, data):
        relative = path.removeprefix("/workspace/")
        self.files[relative] = data.decode()
        self.writes.append(relative)

    def exec(self, command, workdir="/", timeout=None):
        import base64

        if not self.git:
            return "", 3
        relative = command.split("HEAD:", 1)[1].split()[0].strip("'")
        if relative not in self.head:
            return "", 4
        return base64.b64encode(self.head[relative].encode()).decode(), 0


class FakeSandbox:
    def __init__(self, backend):
        self._backend = backend


def peer(plugin, name, backend=None, script=None, scripts=None):
    """One peer's run: its own LLM handler server and plugin runtime, attached. The backend
    answers with *scripts* in turn and then keeps answering with the last one."""
    server, _ = server_with([[]])
    recording = RecordingBackend(list(scripts or [script or GOOD_TOOL]))
    server._backend = recording
    runtime = PluginRuntime(
        [plugin],
        registry=PluginRegistry(),
        agent_name=name,
        harness="claude_code",
        llm_handler_server=server,
        sandbox=FakeSandbox(backend or FakeBackend()),
        data_logger=server._data_logger,
    )
    events = []
    runtime.handle.record_event = lambda kind, payload, call_label=None: events.append(
        (kind, payload)
    )
    server._plugin_runtime = runtime
    runtime.attach()
    tools = {tool.name: tool for tool in runtime.collect_host_tools()}
    return {
        "server": server,
        "llm": recording,
        "runtime": runtime,
        "tools": tools,
        "events": events,
    }


def call(the_peer, tool, **arguments):
    return the_peer["tools"][tool](agdata(**arguments)).to_dict()


def text_block(text):
    return {"type": "text", "text": text}


# What the harness is offered: its own tool and, through the host MCP server, the swarm tools.
OFFERED_TOOLS = [
    {"name": "Bash", "description": "Run a command.", "parameters": {"type": "object"}},
    *(
        {"name": f"mcp__agency__{name}", "description": name, "parameters": {"type": "object"}}
        for name in TOOL_NAMES
    ),
]


def offered(messages, tools=OFFERED_TOOLS):
    return with_tool_schema(messages, tools=tools)


def conversation(task=TASK):
    return [
        {"role": "system", "blocks": [text_block("You are a coding agent.")]},
        {"role": "user", "blocks": [text_block(task)]},
    ]


def first_request(task=TASK):
    return offered(conversation(task))


def request_with_tool_result(result, tool="Bash", call_id="call_1", task=TASK):
    return offered(_with_tool_result(conversation(task), result, tool, call_id))


def _with_tool_result(messages, result, tool, call_id):
    return [
        *messages,
        {
            "role": "assistant",
            "blocks": [{"type": "tool_use", "id": call_id, "name": tool, "arguments": "{}"}],
        },
        {
            "role": "tool",
            "blocks": [{"type": "tool_result", "tool_call_id": call_id, "text": result}],
        },
    ]


def sent(the_peer, index=-1):
    return split_request_envelope(the_peer["llm"].requests[index]["messages"])[0]


def texts(message):
    return [block.get("text") for block in message["blocks"]]


@pytest.fixture
def swarm():
    plugin = SwarmCoordination()
    yield plugin, peer(plugin, "agent-a"), peer(plugin, "agent-b")
    plugin.board.stop()


# -- one board, two runs ----------------------------------------------------------------------


def test_one_plugin_instance_gives_two_runs_one_board(swarm):
    plugin, a, b = swarm
    assert plugin.board.actors == ["agent-a", "agent-b"]
    reserved = call(a, "swarm_reserve", subject="parser", detail="parse expressions")
    assert reserved["won"] is True
    lost = call(b, "swarm_claim", item_id=reserved["item"])
    assert lost["won"] is False and lost["owner"] == "agent-a"


def test_peers_with_the_same_swarm_id_share_a_board_across_plugin_instances():
    try:
        # The import reference is what a peer's agconfig.plugin.specs would name.
        spec = PluginSpec(
            "plugins.cost_optimization.swarm_coordination:SwarmCoordination",
            {"swarm_id": "test-shared"},
        )
        registry = PluginRegistry()
        first, second = registry.create(spec), registry.create(spec)
        assert first is not second and first.board is second.board
    finally:
        forget_board("test-shared")


def test_a_peer_leaves_the_board_when_its_run_detaches(swarm):
    plugin, a, _b = swarm
    a["runtime"].detach()
    assert plugin.board.session_states()["agent-a"] == "ended"


def test_a_board_error_is_the_tools_error_result_and_is_recorded(swarm):
    _plugin, a, _b = swarm
    result = call(a, "swarm_claim", item_id="nope")
    assert "no item" in result["error"]
    assert (
        "swarm_board",
        {
            "plugin": "swarm_coordination",
            "actor": "agent-a",
            "op": "claim",
            "error": "no item 'nope'",
        },
    ) in a["events"]


# -- files across sandboxes -------------------------------------------------------------------


def test_a_published_file_is_read_from_the_publishers_sandbox_and_diffed_against_git_head():
    plugin = SwarmCoordination()
    a = peer(plugin, "agent-a", FakeBackend({"calc.py": "x = 2\n"}, head={"calc.py": "x = 1\n"}))
    b = peer(plugin, "agent-b", FakeBackend({"calc.py": "x = 1\n"}))
    item = call(a, "swarm_reserve", subject="calc", detail="d")["item"]
    done = call(a, "swarm_done", item_id=item, summary="calc fixed", files=["calc.py"])
    assert done["publication_id"]
    shown = call(b, "swarm_expand", entry_id=item)["files"][0]
    assert shown["change"] == "modified" and "+x = 2" in shown["text"]


def test_apply_writes_the_peers_file_into_the_callers_sandbox():
    plugin = SwarmCoordination()
    a = peer(plugin, "agent-a", FakeBackend({"calc.py": "x = 2\n"}, head={"calc.py": "x = 1\n"}))
    b_backend = FakeBackend({"calc.py": "x = 1\n"})
    b = peer(plugin, "agent-b", b_backend)
    item = call(a, "swarm_reserve", subject="calc", detail="d")["item"]
    call(a, "swarm_done", item_id=item, summary="calc fixed", files=["calc.py"])
    applied = call(b, "swarm_apply", entry_id=item)
    assert applied["written"] == ["calc.py"] and applied["decisions"] == {"calc.py": "write"}
    assert b_backend.files["calc.py"] == "x = 2\n"


def test_apply_refuses_to_overwrite_the_callers_own_edit():
    plugin = SwarmCoordination()
    a = peer(plugin, "agent-a", FakeBackend({"calc.py": "x = 2\n"}, head={"calc.py": "x = 1\n"}))
    b_backend = FakeBackend({"calc.py": "x = 3  # mine\n"}, head={"calc.py": "x = 1\n"})
    b = peer(plugin, "agent-b", b_backend)
    item = call(a, "swarm_reserve", subject="calc", detail="d")["item"]
    call(a, "swarm_done", item_id=item, summary="calc fixed", files=["calc.py"])
    refused = call(b, "swarm_apply", entry_id=item)
    assert refused["applied"] is False and refused["decisions"] == {"calc.py": "conflict"}
    assert b_backend.writes == []


def test_a_workspace_without_git_publishes_files_whose_original_is_unknown():
    plugin = SwarmCoordination()
    a = peer(plugin, "agent-a", FakeBackend({"calc.py": "x\n"}, git=False))
    b = peer(plugin, "agent-b")
    note = call(a, "swarm_note", type="FACT", text="t", scope="s", basis="b", files=["calc.py"])
    assert (
        call(b, "swarm_expand", entry_id=note["publication_id"])["files"][0]["change"] == "unknown"
    )


def test_a_missing_file_or_an_escaping_path_is_refused():
    plugin = SwarmCoordination()
    a = peer(plugin, "agent-a")
    peer(plugin, "agent-b")
    item = call(a, "swarm_reserve", subject="calc", detail="d")["item"]
    assert (
        "no such file" in call(a, "swarm_done", item_id=item, summary="s", files=["x.py"])["error"]
    )
    assert ".." in call(a, "swarm_done", item_id=item, summary="s", files=["../x.py"])["error"]


# -- the policy -------------------------------------------------------------------------------


def test_the_first_peer_is_told_to_split_and_the_second_to_explore(swarm):
    _plugin, a, b = swarm
    a["server"].dispatch({"messages": first_request()})
    b["server"].dispatch({"messages": first_request()})
    a_user, b_user = sent(a)[1], sent(b)[1]
    assert texts(a_user)[0] == TASK and "you split the work" in texts(a_user)[1]
    assert "agent-a" in texts(a_user)[1] and "agent-b" in texts(a_user)[1]
    assert "explore the entry point" in texts(b_user)[1]


def test_the_policy_is_added_once_and_stays_on_later_requests(swarm):
    _plugin, a, _b = swarm
    a["server"].dispatch({"messages": first_request()})
    a["server"].dispatch({"messages": request_with_tool_result("ok")})
    assert texts(sent(a, 0)[1]) == texts(sent(a, 1)[1])
    assert len(texts(sent(a, 1)[1])) == 2


def test_the_policy_can_be_turned_off():
    plugin = SwarmCoordination(SwarmCoordinationOptions(worker_policy=False))
    a = peer(plugin, "agent-a")
    a["server"].dispatch({"messages": first_request()})
    assert texts(sent(a)[1]) == [TASK]


# -- notices ----------------------------------------------------------------------------------


def test_a_tool_result_carries_a_notice_of_what_a_peer_did_since_the_last_read(swarm):
    _plugin, a, b = swarm
    call(b, "swarm_read")
    call(a, "swarm_reserve", subject="parser", detail="d")
    b["server"].dispatch({"messages": request_with_tool_result("tests: 3 passed")})
    result = texts(sent(b)[-1])[0]
    assert result.startswith("tests: 3 passed\n\n[swarm] Since your last swarm_read:")
    assert "agent-a claimed 'parser'" in result


def test_a_notice_is_given_once_and_the_patched_result_stays_on_later_requests(swarm):
    _plugin, a, b = swarm
    call(b, "swarm_read")
    call(a, "swarm_reserve", subject="parser", detail="d")
    b["server"].dispatch({"messages": request_with_tool_result("one")})
    later = [
        *_with_tool_result(conversation(), "one", "Bash", "call_1"),
        {
            "role": "assistant",
            "blocks": [{"type": "tool_use", "id": "call_2", "name": "Bash", "arguments": "{}"}],
        },
        {
            "role": "tool",
            "blocks": [{"type": "tool_result", "tool_call_id": "call_2", "text": "two"}],
        },
    ]
    b["server"].dispatch({"messages": offered(later)})
    results = [texts(m)[0] for m in sent(b) if m["role"] == "tool"]
    assert results[0].startswith("one\n\n[swarm]") and results[1] == "two"


def test_a_swarm_tools_own_result_gets_no_notice(swarm):
    _plugin, a, b = swarm
    call(b, "swarm_read")
    call(a, "swarm_reserve", subject="parser", detail="d")
    b["server"].dispatch(
        {"messages": request_with_tool_result('{"queue": []}', tool="mcp__agency__swarm_read")}
    )
    assert texts(sent(b)[-1]) == ['{"queue": []}']


def test_no_peer_activity_means_no_notice(swarm):
    _plugin, _a, b = swarm
    call(b, "swarm_read")
    b["server"].dispatch({"messages": request_with_tool_result("quiet")})
    assert texts(sent(b)[-1]) == ["quiet"]


# -- a harness's own subagents ----------------------------------------------------------------

SUBTASK = "Translate src/list.c; claim the item the lead published for it."


def swarm_call(name, arguments, call_id="call_9"):
    """A model response that calls one swarm tool, as the harness names it."""
    return [
        tool(json.dumps(arguments), call_id=call_id, name=f"mcp__agency__{name}"),
        *end("tool_calls", {"prompt_tokens": 9, "completion_tokens": 3}),
    ]


def delivered_arguments(response):
    block = next(b for b in response["message"]["blocks"] if b["type"] == "tool_use")
    return json.loads(block["arguments"])


def test_a_second_conversation_in_one_run_is_a_subagent_peer_with_its_own_policy():
    plugin = SwarmCoordination()
    a = peer(plugin, "agent-a")
    a["server"].dispatch({"messages": first_request()})
    a["server"].dispatch({"messages": first_request(SUBTASK)})
    assert plugin.board.actors == ["agent-a", "agent-a/sub-1"]
    lead_policy, sub_policy = texts(sent(a, 0)[1])[1], texts(sent(a, 1)[1])[1]
    assert "If you start subagents" in lead_policy
    assert sub_policy.startswith("You are agent-a/sub-1, a subagent agent-a started")
    assert texts(sent(a, 1)[1])[0] == SUBTASK


def test_a_conversation_keeps_its_peer_name_on_every_request():
    plugin = SwarmCoordination()
    a = peer(plugin, "agent-a")
    a["server"].dispatch({"messages": first_request()})
    a["server"].dispatch({"messages": first_request(SUBTASK)})
    a["server"].dispatch({"messages": request_with_tool_result("ok", task=SUBTASK)})
    a["server"].dispatch({"messages": request_with_tool_result("ok")})
    assert plugin.board.actors == ["agent-a", "agent-a/sub-1"]


def test_a_side_request_offered_no_tools_is_nobodys_and_left_alone():
    plugin = SwarmCoordination()
    a = peer(plugin, "agent-a")
    a["server"].dispatch({"messages": offered(conversation("Write a title."), tools=[])})
    assert texts(sent(a)[1]) == ["Write a title."]
    a["server"].dispatch({"messages": first_request()})
    assert plugin.board.actors == ["agent-a"]
    assert "If you start subagents" in texts(sent(a)[1])[1]


def test_the_response_names_the_conversations_peer_in_its_swarm_calls_over_a_forged_one():
    plugin = SwarmCoordination()
    script = swarm_call(
        "swarm_reserve", {"subject": "list", "detail": "d", "swarm_actor": "agent-a"}
    )
    a = peer(plugin, "agent-a", script=script)
    a["server"].dispatch({"messages": first_request()})
    response = a["server"].dispatch({"messages": first_request(SUBTASK)})
    assert delivered_arguments(response) == {
        "subject": "list",
        "detail": "d",
        "swarm_actor": "agent-a/sub-1",
    }


def test_other_tool_calls_and_side_requests_are_not_stamped():
    plugin = SwarmCoordination()
    a = peer(plugin, "agent-a")
    response = a["server"].dispatch({"messages": first_request()})
    assert delivered_arguments(response) == {"cmd": "nproc"}
    side = peer(SwarmCoordination(), "agent-b", script=swarm_call("swarm_read", {}))
    response = side["server"].dispatch({"messages": offered(conversation("title"), tools=[])})
    assert delivered_arguments(response) == {}


def test_a_tool_call_speaks_for_the_peer_named_in_it_and_an_unknown_name_for_the_agent():
    plugin = SwarmCoordination()
    a = peer(plugin, "agent-a")
    a["server"].dispatch({"messages": first_request()})
    a["server"].dispatch({"messages": first_request(SUBTASK)})
    item = call(a, "swarm_reserve", subject="list", detail="d", swarm_actor="agent-a/sub-1")
    assert item["owner"] == "agent-a/sub-1"
    other = call(a, "swarm_reserve", subject="map", detail="d", swarm_actor="agent-z/sub-9")
    assert other["owner"] == "agent-a"


def test_a_subagent_is_told_what_the_agent_did_and_the_agent_what_the_subagent_did():
    plugin = SwarmCoordination()
    a = peer(plugin, "agent-a")
    a["server"].dispatch({"messages": first_request()})
    a["server"].dispatch({"messages": first_request(SUBTASK)})
    call(a, "swarm_read", swarm_actor="agent-a/sub-1")
    call(a, "swarm_read")
    call(a, "swarm_reserve", subject="header", detail="d")
    a["server"].dispatch({"messages": request_with_tool_result("built", task=SUBTASK)})
    assert "agent-a claimed 'header'" in texts(sent(a)[-1])[0]
    call(
        a,
        "swarm_note",
        type="FACT",
        text="list uses i32",
        scope="s",
        basis="b",
        swarm_actor="agent-a/sub-1",
    )
    a["server"].dispatch({"messages": request_with_tool_result("ran", call_id="call_7")})
    assert "agent-a/sub-1 posted a FACT 'list uses i32'" in texts(sent(a)[-1])[0]


def test_subagents_and_agency_agents_share_one_board():
    plugin = SwarmCoordination()
    a, b = peer(plugin, "agent-a"), peer(plugin, "agent-b")
    a["server"].dispatch({"messages": first_request()})
    a["server"].dispatch({"messages": first_request(SUBTASK)})
    item = call(a, "swarm_reserve", subject="list", detail="d", swarm_actor="agent-a/sub-1")
    assert call(b, "swarm_claim", item_id=item["item"])["owner"] == "agent-a/sub-1"
    assert plugin.board.actors == ["agent-a", "agent-b", "agent-a/sub-1"]


def test_without_subagents_every_conversation_speaks_for_the_agent():
    plugin = SwarmCoordination(SwarmCoordinationOptions(subagents=False))
    a = peer(plugin, "agent-a")
    a["server"].dispatch({"messages": first_request()})
    a["server"].dispatch({"messages": first_request(SUBTASK)})
    assert plugin.board.actors == ["agent-a"]
    assert "If you start subagents" not in texts(sent(a)[1])[1]


def test_a_fixed_roster_admits_the_subagents_of_its_peers():
    plugin = SwarmCoordination(SwarmCoordinationOptions(roster=["agent-a"]))
    a = peer(plugin, "agent-a")
    a["server"].dispatch({"messages": first_request()})
    a["server"].dispatch({"messages": first_request(SUBTASK)})
    assert plugin.board.actors == ["agent-a", "agent-a/sub-1"]


def test_detach_ends_the_agent_and_its_subagents():
    plugin = SwarmCoordination()
    a = peer(plugin, "agent-a")
    a["server"].dispatch({"messages": first_request()})
    a["server"].dispatch({"messages": first_request(SUBTASK)})
    a["runtime"].detach()
    assert plugin.board.session_states() == {"agent-a": "ended", "agent-a/sub-1": "ended"}


def test_a_harness_that_defers_the_swarm_tools_still_has_its_conversations_coordinated():
    """Claude Code offers MCP tools only after the model looks them up with ToolSearch."""
    deferred = [
        {"name": "Bash", "description": "Run.", "parameters": {"type": "object"}},
        {"name": "ToolSearch", "description": "Find.", "parameters": {"type": "object"}},
    ]
    plugin = SwarmCoordination()
    a = peer(plugin, "agent-a", script=swarm_call("swarm_read", {}))
    a["server"].dispatch({"messages": offered(conversation(), tools=deferred)})
    response = a["server"].dispatch({"messages": offered(conversation(SUBTASK), tools=deferred)})
    assert plugin.board.actors == ["agent-a", "agent-a/sub-1"]
    assert "mcp__agency__swarm_read" in texts(sent(a)[1])[1]
    assert delivered_arguments(response) == {"swarm_actor": "agent-a/sub-1"}


def bash_call(call_id):
    return [tool('{"cmd":"ls"}', call_id=call_id, name="Bash"), *end("tool_calls")]


def answering(messages, call_id, tool_name="Bash", result="ok"):
    return offered(_with_tool_result(messages, result, tool_name, call_id))


def test_a_subagent_forked_with_its_parents_history_is_a_peer_of_its_own():
    """Codex's spawn_agent with fork_context: the child starts from a copy of the parent's
    history, first user message and all, taken before the spawn call was answered."""
    plugin = SwarmCoordination()
    a = peer(
        plugin,
        "agent-a",
        scripts=[
            bash_call("lead-1"),
            bash_call("spawn-1"),
            bash_call("child-1"),
            bash_call("lead-2"),
            bash_call("child-2"),
        ],
    )
    a["server"].dispatch({"messages": first_request()})
    history = _with_tool_result(conversation(), "ok", "Bash", "lead-1")
    a["server"].dispatch({"messages": offered(history)})  # answered with the spawn call
    fork = [*history, {"role": "user", "blocks": [text_block("Claim item 77b1.")]}]
    a["server"].dispatch({"messages": offered(fork)})
    assert plugin.board.actors == ["agent-a", "agent-a/sub-1"]
    # The copied first message still shows the agent's policy; the fork's own goes on its
    # own message, and says which name is current.
    shown = sent(a, 2)
    assert "You are agent-a," in texts(shown[1])[1]
    assert texts(shown[-1])[0] == "Claim item 77b1."
    assert texts(shown[-1])[1].startswith("You are agent-a/sub-1,")
    assert "that was agent-a's own policy" in texts(shown[-1])[1]
    a["server"].dispatch({"messages": answering(history, "spawn-1", "spawn_agent")})
    a["server"].dispatch({"messages": answering(fork, "child-1")})
    identities = a["runtime"].handle.state.plugin_run_state(plugin.instance_name)
    assert [identities["calls"][label] for label in identities["calls"]] == [
        "agent-a",
        "agent-a",
        "agent-a/sub-1",
        "agent-a",
        "agent-a/sub-1",
    ]


def test_a_request_sent_again_stays_with_its_conversation():
    plugin = SwarmCoordination()
    a = peer(plugin, "agent-a", scripts=[bash_call("lead-1"), bash_call("lead-2")])
    a["server"].dispatch({"messages": first_request()})
    again = answering(conversation(), "lead-1")
    a["server"].dispatch({"messages": again})
    a["server"].dispatch({"messages": again})  # the harness lost the answer and asks again
    assert plugin.board.actors == ["agent-a"]


def test_a_conversation_whose_last_answer_called_no_tool_continues_with_its_next_message():
    plugin = SwarmCoordination()
    a = peer(plugin, "agent-a", script=GOOD_TEXT)
    a["server"].dispatch({"messages": first_request()})
    nudged = [
        *conversation(),
        {"role": "assistant", "blocks": [text_block("done")]},
        {"role": "user", "blocks": [text_block("Submit your output.")]},
    ]
    a["server"].dispatch({"messages": offered(nudged)})
    assert plugin.board.actors == ["agent-a"]


def test_a_subagent_restarted_from_scratch_stays_the_same_peer():
    """Antigravity can cancel a subagent's first turn and start it again with more messages."""
    plugin = SwarmCoordination()
    a = peer(
        plugin, "agent-a", scripts=[bash_call("lead-1"), bash_call("sub-1"), bash_call("sub-again")]
    )
    a["server"].dispatch({"messages": first_request()})
    a["server"].dispatch({"messages": first_request(SUBTASK)})
    restarted = [*conversation(SUBTASK), {"role": "user", "blocks": [text_block("Continue.")]}]
    a["server"].dispatch({"messages": offered(restarted)})
    assert plugin.board.actors == ["agent-a", "agent-a/sub-1"]
    assert sum("You are agent-a/sub-1," in t for m in sent(a) for t in texts(m) if t) == 1


def test_a_child_started_from_the_agents_opening_messages_is_a_peer_not_a_restart():
    """Codex's spawn_agent without fork_context copies the parent's opening messages but not
    its tool history. Taken for a restart of the agent, the child spoke as the agent and the
    agent, answering its spawn calls next, became a subagent told not to submit the output."""
    plugin = SwarmCoordination()
    a = peer(
        plugin,
        "agent-a",
        scripts=[bash_call("lead-1"), bash_call("spawn-1"), bash_call("child-1"), GOOD_TEXT],
    )
    a["server"].dispatch({"messages": first_request()})
    history = _with_tool_result(conversation(), "ok", "Bash", "lead-1")
    a["server"].dispatch({"messages": offered(history)})  # answered with the spawn call
    child = [*conversation(), {"role": "user", "blocks": [text_block("Claim item 77b1.")]}]
    a["server"].dispatch({"messages": offered(child)})
    a["server"].dispatch({"messages": answering(history, "spawn-1", "spawn_agent")})
    identities = a["runtime"].handle.state.plugin_run_state(plugin.instance_name)
    assert list(identities["calls"].values()) == [
        "agent-a",
        "agent-a",
        "agent-a/sub-1",
        "agent-a",
    ]
    assert not any("You are agent-a/sub-1," in t for t in texts(sent(a)[1]) if t)


def output_call(call_id):
    return [
        tool(
            '{"field": "summary", "value": "v"}', call_id=call_id, name="mcp__agency__submit_output"
        ),
        *end("tool_calls"),
    ]


def test_only_the_agent_submits_the_runs_output():
    """A subagent forked with the agent's history also has the run's output tool."""
    plugin = SwarmCoordination()
    a = peer(plugin, "agent-a", scripts=[output_call("lead-out"), output_call("sub-out")])
    a["server"].dispatch({"messages": first_request()})
    a["server"].dispatch({"messages": first_request(SUBTASK)})
    check = a["runtime"].check_tool_admission
    allowed, reason = check("mcp__agency__submit_output", {}, None, "sub-out")
    assert not allowed and "only agent-a submits the run's output" in reason
    assert check("mcp__agency__submit_output", {}, None, "lead-out") == (True, None)
    assert check("Bash", {}, None, "sub-out") == (True, None)
    assert "Do not submit the run's output" in texts(sent(a, 1)[1])[1]


def test_a_side_request_answered_in_text_never_joins_the_board():
    """Claude Code asks for a progress line on a copy of a subagent's history, with tools."""
    plugin = SwarmCoordination()
    a = peer(
        plugin,
        "agent-a",
        scripts=[bash_call("lead-1"), bash_call("sub-1"), bash_call("sub-2"), GOOD_TEXT],
    )
    a["server"].dispatch({"messages": first_request()})
    a["server"].dispatch({"messages": first_request(SUBTASK)})
    history = _with_tool_result(conversation(SUBTASK), "ok", "Bash", "sub-1")
    a["server"].dispatch({"messages": offered(history)})  # the subagent goes on: sub-2
    progress = [*history, {"role": "user", "blocks": [text_block("Describe your last action.")]}]
    a["server"].dispatch({"messages": offered(progress)})
    assert plugin.board.actors == ["agent-a", "agent-a/sub-1"]


def test_a_subagent_handed_an_item_holds_it_from_its_start_and_finishes_it_with_its_answer():
    """Claim and done are bookkeeping: the board does them, not a model call each."""
    plugin = SwarmCoordination()
    a = peer(plugin, "agent-a", scripts=[bash_call("lead-1"), bash_call("sub-1"), GOOD_TEXT])
    a["server"].dispatch({"messages": first_request()})
    plugin.board.publish("agent-a", [{"subject": "list.c", "detail": "Translate it."}])
    item = plugin.board.queue_state()[0]["id"]
    task = f"Claim and complete swarm item {item}."
    a["server"].dispatch({"messages": first_request(task)})
    policy = texts(sent(a)[1])[1]
    assert f"Your work is item {item} (list.c)" in policy
    assert plugin.board.queue_state()[0]["state"] == "claimed"
    assert plugin.board.queue_state()[0]["owner"] == "agent-a/sub-1"
    # Claude Code's progress line: a copy of the subagent's history, ending on a user message.
    history = _with_tool_result(conversation(task), "ok", "Bash", "sub-1")
    side = [*history, {"role": "user", "blocks": [text_block("Describe your last action.")]}]
    a["server"].dispatch({"messages": offered(side)})
    assert plugin.board.queue_state()[0]["state"] == "claimed"
    a["server"].dispatch({"messages": offered(history)})  # the subagent's last turn
    done = plugin.board.queue_state()[0]
    assert (done["state"], done["owner"], done["summary"]) == ("done", "agent-a/sub-1", "done")


def test_the_agent_finishing_its_turn_leaves_its_own_items_to_it():
    plugin = SwarmCoordination()
    a = peer(plugin, "agent-a", scripts=[bash_call("lead-1"), GOOD_TEXT])
    a["server"].dispatch({"messages": first_request()})
    plugin.board.reserve("agent-a", "integration", "Assemble and test.")
    a["server"].dispatch({"messages": request_with_tool_result("ok", call_id="lead-1")})
    assert plugin.board.queue_state()[0]["state"] == "claimed"


def test_settling_subagents_can_be_turned_off():
    plugin = SwarmCoordination(SwarmCoordinationOptions(settle_subagents=False))
    a = peer(plugin, "agent-a", scripts=[bash_call("lead-1"), bash_call("sub-1")])
    a["server"].dispatch({"messages": first_request()})
    plugin.board.publish("agent-a", [{"subject": "list.c", "detail": "Translate it."}])
    item = plugin.board.queue_state()[0]["id"]
    a["server"].dispatch({"messages": first_request(f"Do item {item}.")})
    assert plugin.board.queue_state()[0]["state"] == "open"

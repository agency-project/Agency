"""Plugins the infrastructure end-to-end tests attach, and the script helpers they share.

The plugins are importable by reference (``tests.plugins.end_to_end.real_run_plugins:Name``), so
the control server tests can add them over HTTP by name.
"""

from __future__ import annotations

import json

from agency import agdata
from agency.plugin_infra import (
    ErrorPolicy,
    HookPoint,
    Plugin,
    at,
    every,
    llm_egress,
    llm_ingress,
    metric_at_least,
    sandbox_engine_start,
    sandbox_exec,
    tool_input_admission,
    tool_input_rewrite,
    tool_output,
)
from tests.plugins.end_to_end.real_run import FINAL_ANSWER, WAIT_SECONDS, say

REFERENCE_PREFIX = "tests.plugins.end_to_end.real_run_plugins"


def reference(class_name: str) -> str:
    """The import reference of one of the plugins in this module."""
    return f"{REFERENCE_PREFIX}:{class_name}"


def sequence(*responses):
    """A script answering request *i* with ``responses[i]`` (a list of stream items, or a
    callable taking the request and returning one), then with the final answer."""

    def script(index, request):
        if index >= len(responses):
            return say(FINAL_ANSWER)
        response = responses[index]
        return response(request) if callable(response) else response

    return script


class PatchToolOutput(Plugin):
    """Replaces every tool result with a marker and the start of what the tool printed."""

    name = "patch_tool_output"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.originals: "list[str]" = []

    @tool_output()
    def patch(self, context):
        self.originals.append(context.original_text)
        marker = self.options.get("marker", "PATCHED:")
        context.replace_text(f"{marker} {context.original_text[:30]}")


class RewriteCommand(Plugin):
    """Replaces a piece of every bash command the model asks for."""

    name = "rewrite_command"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seen: "list[str]" = []

    @tool_input_rewrite()
    def rewrite(self, context):
        if context.tool_name != "bash":
            return
        command = str(context.arguments.get("command", ""))
        self.seen.append(command)
        old, new = self.options.get("old", ""), self.options.get("new", "")
        if old and old in command:
            context.set_argument("command", command.replace(old, new))


class DenyCommands(Plugin):
    """Denies a bash call whose command contains a word, and writes down every command asked."""

    name = "deny_commands"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.asked: "list[str]" = []

    @tool_input_admission()
    def admit(self, context):
        command = str(context.tool_input.get("command", ""))
        self.asked.append(command)
        word = self.options.get("word", "forbidden")
        if word in command:
            context.deny(self.options.get("reason", "blocked by the deny_commands plugin"))


class EgressNote(Plugin):
    """Adds a note after the first user text block of the first request; the patch then applies to
    every later request."""

    name = "egress_note"

    @llm_egress(when=at(1))
    def add_note(self, context):
        for block in context.blocks():
            if block.role == "user" and block.original.get("type") == "text":
                context.insert_after(
                    block, {"type": "text", "text": self.options.get("note", "EGRESS-NOTE")}
                )
                return


class IngressChange(Plugin):
    """Changes the arguments of the model's tool calls and appends a note to its response."""

    name = "ingress_change"

    @llm_ingress()
    def change(self, context):
        old, new = self.options.get("old", ""), self.options.get("new", "")
        for index, block in enumerate(list(context.blocks)):
            if block.get("type") == "tool_use" and old and old in block.get("arguments", ""):
                context.replace_block(
                    index, {**block, "arguments": block["arguments"].replace(old, new)}
                )
        note = self.options.get("note")
        if note and any(block.get("type") == "tool_use" for block in context.blocks):
            context.append_block({"type": "text", "text": note})


class EngineStartSetup(Plugin):
    """Sets a sandbox-wide variable, a harness-launch variable and a file before the harness
    launches."""

    name = "engine_start_setup"

    @sandbox_engine_start()
    def prepare(self, context):
        context.set_sandbox_environment_variable("E2E_SANDBOX_WIDE", "sandbox-wide")
        context.set_environment_variable("E2E_HARNESS_LAUNCH", "harness-launch")
        context.write_file("/tmp/e2e_engine_start.txt", "written at engine start")


class ExecEnvironment(Plugin):
    """Adds a variable to every process the sandbox execs."""

    name = "exec_environment"

    @sandbox_exec()
    def add(self, context):
        context.set_environment_variable("E2E_EXEC_VAR", "from-exec-hook")


class RunWatcher(Plugin):
    """Writes down the events of a run and the counters and metrics when it ends."""

    name = "run_watcher"
    WATCHED = (
        "agent_start",
        "step_start",
        "step_end",
        "turn_start",
        "turn_end",
        "tool_call_admitted",
        "tool_call_completed",
        "agent_end",
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.events: "list[tuple[str, dict]]" = []
        self.at_end: "dict | None" = None
        for event_name in self.WATCHED:
            self.bind(HookPoint.EVENT, self._record, event_name=event_name)

    def _record(self, context):
        self.events.append((context.event.name, dict(context.event.payload)))
        if context.event.name == "agent_end":
            state = context.state
            self.at_end = {
                "turns": state.counter("turns"),
                "steps": state.counter("steps"),
                "tool_calls": state.counter("tool_calls"),
                "agent_runs_total": state.counter("agent_runs_total"),
                "agent_turns_total": state.counter("agent_turns_total"),
                "input_tokens_total": state.metric("input_tokens_total"),
                "output_tokens_total": state.metric("output_tokens_total"),
                "context_tokens_estimate": state.metric("context_tokens_estimate"),
            }

    def names(self) -> "list[str]":
        return [name for name, _payload in self.events]

    def payloads(self, event_name: str) -> "list[dict]":
        return [payload for name, payload in self.events if name == event_name]


class AgentRunCounter(Plugin):
    """Writes down the agent-scope counters at the start of each run."""

    name = "agent_run_counter"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.starts: "list[dict]" = []
        self.bind(HookPoint.EVENT, self._start, event_name="agent_start")

    def _start(self, context):
        state = context.state
        self.starts.append(
            {
                "agent_runs_total": state.counter("agent_runs_total"),
                "turns_in_this_run": state.counter("turns"),
            }
        )


class TriggerRecorder(Plugin):
    """Handlers gated by triggers, each writing down the turn it ran at."""

    name = "trigger_recorder"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.every_second_turn: "list[int]" = []
        self.third_turn: "list[int]" = []

    @llm_egress(when=every(2))
    def on_every_second(self, context):
        self.every_second_turn.append(context.state.counter("turns"))

    @llm_egress(when=at(3))
    def on_third(self, context):
        self.third_turn.append(context.state.counter("turns"))


class MetricGate(Plugin):
    """An egress handler gated on the prompt tokens of finished turns, writing down the turn and
    the metric each time it ran."""

    name = "metric_gate"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ran_at: "list[tuple[int, float]]" = []

    @llm_egress(when=metric_at_least("input_tokens_total", 2500))
    def on_threshold(self, context):
        self.ran_at.append(
            (context.state.counter("turns"), context.state.metric("input_tokens_total"))
        )


class RaisesInEgress(Plugin):
    """An egress handler that raises, under the default policy of carrying on."""

    name = "raises_in_egress"

    @llm_egress()
    def fail(self, context):
        raise RuntimeError("the plugin failed on purpose")


class RaisesAndStopsTheRun(RaisesInEgress):
    name = "raises_and_stops_the_run"
    error_policy = ErrorPolicy.RAISE


def result_json(text: str) -> dict:
    """What the native bash tool's JSON result holds."""
    return json.loads(text)


def start_run(agent, skill, instruction="go", max_turns=60):
    """Submit a run and return its result handle without waiting for it."""
    return agent.run(skill, agdata(instruction=instruction), max_turns=max_turns)


def finish_run(handle):
    """Wait for a submitted run."""
    handle.wait(timeout=WAIT_SECONDS)
    return handle

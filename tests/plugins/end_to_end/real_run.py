"""What the plugin end-to-end tests share: a scripted model that issues real tool calls, an agent
on a real sandbox that runs the native harness, and a reader for the agent's event log.

Only the model is synthetic. The sandbox, the harness daemon, the native harness, the tools it
runs, the host servers and the orchestrator are the product's own, as in the golden execution test.
"""

from __future__ import annotations

import copy
import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

from agency import Agent, agconfig, agdata, agrawstring, agskill
from agency.configs.agconfig import (
    agentconfig,
    llmconfig,
    resourcesconfig,
    sandboxconfig,
)
from agency.engine.host_servers import llm_handler_server
from agency.engine.host_servers.llm_handler_server import accumulate_stream_item_to_agency

METADATA_INDEX = 2**31 - 1
WAIT_SECONDS = 120
FINAL_ANSWER = "END_TO_END_DONE"


def finish(stop_reason, usage=None):
    usage = usage or {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}
    return [
        {
            "type": "block_delta",
            "index": METADATA_INDEX,
            "block_type": "metadata",
            "data": {"usage": usage, "stop_reason": stop_reason},
        },
        {"type": "usage", "usage": usage, "stop_reason": stop_reason},
    ]


def say(text: str, usage=None) -> list:
    """A response of plain text, which ends the harness's step."""
    block = {"type": "block_delta", "index": 0, "block_type": "text", "text": text}
    return [block, *finish("stop", usage)]


def run_tool(name: str, arguments: dict, call_id: str, usage=None) -> list:
    """A response asking the harness to call one tool."""
    block = {
        "type": "block_delta",
        "index": 0,
        "block_type": "tool_use",
        "id": call_id,
        "name": name,
        "arguments": json.dumps(arguments),
    }
    return [block, *finish("tool_calls", usage)]


class ScriptedModel:
    """A model backend answering each request from a script, keeping every request it was
    asked, and able to hold a request until a test lets it go.

    ``script(index, request)`` returns the stream items of the response to request number
    *index* (from 0). A request the host makes for its own purposes is answered the same way.
    """

    model = "scripted-model"

    def __init__(self, script):
        self.script = script
        self.requests: "list[dict]" = []
        self._lock = threading.Lock()
        self._arrived: "dict[int, threading.Event]" = {}
        self._released: "dict[int, threading.Event]" = {}
        self._held: "set[int]" = set()

    # What the host asks of a backend.
    def output_token_cap(self):
        return 32_000

    def with_output_token_cap(self, tokens):
        return self

    def fetch_context_limit(self):
        return 200_000

    def _event(self, table, index):
        with self._lock:
            return table.setdefault(index, threading.Event())

    def hold(self, index: int) -> None:
        """Hold the response to request *index* until ``release(index)``."""
        with self._lock:
            self._held.add(index)

    def arrived(self, index: int) -> threading.Event:
        return self._event(self._arrived, index)

    def release(self, index: int) -> None:
        self._event(self._released, index).set()

    def release_all(self) -> None:
        with self._lock:
            held = set(self._held) | set(self._arrived) | set(self._released)
        for index in held:
            self.release(index)

    def _next(self, request) -> list:
        with self._lock:
            index = len(self.requests)
            self.requests.append(copy.deepcopy(request))
            held = index in self._held
        self._event(self._arrived, index).set()
        if held:
            assert self._event(self._released, index).wait(WAIT_SECONDS), (
                f"request {index} was never released"
            )
        return self.script(index, request)

    def dispatch_stream(self, request, on_client=None):
        yield from self._next(request)

    def dispatch(self, request):
        blocks: "dict[int, dict]" = {}
        usage = stop_reason = None
        for item in self._next(request):
            if item["type"] == "usage":
                usage, stop_reason = item["usage"], item["stop_reason"]
                continue
            accumulate_stream_item_to_agency(item, blocks, 0.0)
        message = {
            "role": "assistant",
            "blocks": [{**blocks[i], "index": i} for i in sorted(blocks)],
        }
        return {"message": message, "usage": usage, "stop_reason": stop_reason}


def texts(request: dict, role: str) -> str:
    """All the text blocks of *role*'s messages in a request, joined."""
    return "\n".join(
        block.get("text", "")
        for message in request["messages"]
        if message.get("role") == role
        for block in message.get("blocks", [])
        if block.get("type") == "text"
    )


def tool_results(request: dict) -> "list[str]":
    """The text of every tool result in a request, in order."""
    return [
        block.get("text", "")
        for message in request["messages"]
        for block in message.get("blocks", [])
        if block.get("type") == "tool_result"
    ]


def tool_result_for(request: dict, call_id: str) -> str:
    for message in request["messages"]:
        for block in message.get("blocks", []):
            if block.get("type") == "tool_result" and block.get("tool_call_id") == call_id:
                return block.get("text", "")
    raise LookupError(f"request has no tool result for {call_id!r}")


def make_skill(name="end_to_end", plugins=None, prompt="Do the work with the tools you have."):
    return agskill(
        name,
        prompt,
        input_schema=agdata(instruction=agrawstring),
        output_schema=agdata(answer=agrawstring),
        max_output_schema_retries=0,
        plugins=plugins,
    )


@contextmanager
def real_agent(
    tmp_path: Path, monkeypatch, sandbox: str, image: str, model: ScriptedModel, **plugin_settings
):
    """An agent on a real *sandbox* running the native harness against *model*."""
    config = agconfig(
        agentconfig(harness="native", log_dir=str(tmp_path / "logs")),
        sandboxconfig(backend=sandbox, base_image=image),
        resourcesconfig(idle_cpus=None, idle_memory="2g"),
        llmconfig(provider="mock", model="claude-sonnet-4-6", context_limit=200_000),
    )
    config.plugin.update(**plugin_settings)
    monkeypatch.setattr(llm_handler_server.agllm, "for_config", lambda _config: model)
    agent = Agent(agconfig=config)
    try:
        yield agent
    finally:
        model.release_all()
        server = agent.plugin_server
        if server is not None:
            server.stop()
        if agent.sandbox is not None:
            agent.sandbox.destroy()


def run_to_completion(agent, skill, instruction="go", max_turns=60):
    result = agent.run(skill, agdata(instruction=instruction), max_turns=max_turns)
    result.wait(timeout=WAIT_SECONDS)
    return result


def logged_events(agent, *types: str) -> "list[dict]":
    """The payloads of the agent's logged events of the given types, oldest first."""
    agent.data_logger.flush()
    marks = ",".join("?" for _ in types)
    with sqlite3.connect(agent.data_logger.db_path) as connection:
        rows = connection.execute(
            f"SELECT type, payload FROM events WHERE type IN ({marks}) ORDER BY timestamp, rowid",
            types,
        ).fetchall()
    return [{"type": kind, **json.loads(payload)} for kind, payload in rows]


def applied(agent, plugin: str) -> "list[dict]":
    """The ``plugin_applied`` events of *plugin*."""
    return [e for e in logged_events(agent, "plugin_applied") if e.get("plugin") == plugin]

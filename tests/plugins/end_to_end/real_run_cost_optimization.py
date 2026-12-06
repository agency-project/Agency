"""What the cost-optimization end-to-end tests share: scripts that walk a real run through a fixed
list of tool calls, readers of the requests the scripted model received, and the sandbox commands
that produce long, realistic tool output."""

from __future__ import annotations

import json
import shlex
from dataclasses import dataclass, field

from agency.llm.message_store import split_request_envelope
from agency.plugin_infra import Plugin, sandbox_engine_start
from tests.plugins.end_to_end.real_run import (
    FINAL_ANSWER,
    ScriptedModel,
    applied,
    logged_events,
    make_skill,
    real_agent,
    run_to_completion,
    run_tool,
    say,
)

WORK_DIRECTORY = "/tmp/cost_optimization_work"


def plan_script(steps):
    """A script that answers request *i* with the tool call ``steps[i]`` (a ``(tool, arguments)``
    pair, given the call id ``call_<i>``), and with the final answer after the last one."""

    def script(index, request):
        if index >= len(steps):
            return say(FINAL_ANSWER)
        tool, arguments = steps[index]
        return run_tool(tool, arguments, f"call_{index}")

    return script


def bash_step(command: str):
    return "bash", {"command": command}


def write_step(path: str, content: str):
    return "write", {"file_path": path, "content": content}


def read_step(path: str, **window):
    return "read", {"file_path": path, **window}


def grep_step(pattern: str, path: str):
    return "grep", {"pattern": pattern, "path": path}


def edit_step(path: str, old: str, new: str):
    return "edit", {"file_path": path, "old_string": old, "new_string": new}


def conversation(request: dict) -> "list[dict]":
    """The messages of a request the model received, without the request envelope."""
    return split_request_envelope(request["messages"])[0]


def size_of(request: dict) -> int:
    return len(json.dumps(conversation(request)))


def user_texts(request: dict) -> "list[str]":
    return [
        block["text"]
        for message in conversation(request)
        if message["role"] == "user"
        for block in message.get("blocks", [])
        if block.get("type") == "text"
    ]


def assert_calls_and_results_pair_up(messages: "list[dict]") -> None:
    """Every tool result answers a tool call before it, and every tool call has its result."""
    open_calls, answered = set(), set()
    for message in messages:
        for block in message.get("blocks", []):
            if block.get("type") == "tool_use":
                open_calls.add(block["id"])
            elif block.get("type") == "tool_result":
                assert block["tool_call_id"] in open_calls, "a result whose call was removed"
                answered.add(block["tool_call_id"])
    assert open_calls == answered, f"calls without a result: {sorted(open_calls - answered)}"


def assert_every_request_pairs_up(model) -> None:
    for index, request in enumerate(model.requests):
        try:
            assert_calls_and_results_pair_up(conversation(request))
        except AssertionError as error:
            raise AssertionError(f"request {index}: {error}") from error


def plugin_errors(agent) -> "list[dict]":
    return logged_events(agent, "plugin_error")


def plugins_applied(agent) -> "set[str]":
    return {event["plugin"] for event in logged_events(agent, "plugin_applied")}


def file_creation_command(path: str, content: str) -> str:
    """A shell command that writes *content* to *path* in the sandbox."""
    directory = path.rsplit("/", 1)[0]
    return f"mkdir -p {shlex.quote(directory)} && printf %s {shlex.quote(content)} > {shlex.quote(path)}"


def shown_view(messages: "list[dict]") -> "list[tuple]":
    """The messages as the model reads them: role and, per block, its type, ids and text. Cache
    markers and other fields a harness adds to the last block of a request are left out."""
    return [
        (
            message["role"],
            tuple(
                (
                    block.get("type"),
                    block.get("id"),
                    block.get("tool_call_id"),
                    block.get("name"),
                    block.get("arguments"),
                    block.get("text"),
                )
                for block in message.get("blocks", [])
            ),
        )
        for message in messages
    ]


def first_difference(before: "list[tuple]", after: "list[tuple]") -> "int | None":
    """The index of the first message of *before* that *after* does not start with, or None when
    *after* starts with all of *before*."""
    for index, message in enumerate(before):
        if index >= len(after) or after[index] != message:
            return index
    return None


MODULE_GENERATOR_SCRIPT = '''
import os
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
for number in range(int(sys.argv[2])):
    lines = [
        f'"""Order handling number {number} for the shop service."""',
        "",
        "import logging",
        "",
        f'VERSION = "module-{number}-0"',
        "LOGGER = logging.getLogger(__name__)",
    ]
    for step in range(20):
        lines += [
            "",
            f"def handle_{number}_step_{step}(order, options=None):",
            f'    """Apply step {step} of workflow {number} and return the updated order."""',
            "    options = options or {}",
            f"    LOGGER.info('module {number} step {step} for order %s', order['id'])",
            "    total = sum(item['price'] * item['quantity'] for item in order['items'])",
            f"    if total > {100 * (step + 1)}:",
            f"        order['discount'] = {step} * 0.01",
            "    order['history'].append(compute_total(order, %d))" % step,
            "    return order",
        ]
    target = root / f"module_{number}.py"
    target.write_text("\\n".join(lines) + "\\n")
    os.utime(target, (1_700_000_000, 1_700_000_000))
'''

TEST_RUN_SCRIPT = """
import sys

number = int(sys.argv[1]) if len(sys.argv) > 1 else 0
passed = 200 + number
name = f"test_checkout_total_{number}"
print("=" * 29, "test session starts", "=" * 30)
print("platform linux -- Python 3.12, pytest-8.3.2, pluggy-1.5.0")
print("rootdir: /workspace/shop")
print(f"collected {passed + 1} items")
print()
for case in range(passed):
    print(f"tests/test_module_{case // 20:02d}.py::test_case_{case:03d} PASSED"
          f"{' ' * 20}[{(case + 1) * 100 // (passed + 1):3d}%]")
print(f"tests/test_orders.py::{name} FAILED{' ' * 14}[100%]")
print()
print("=" * 35, "FAILURES", "=" * 34)
print("_" * 31, name, "_" * 31)
print()
print(f"    def {name}():")
print("        cart = Cart(items=[Item('book', 12.5), Item('pen', 2.0)])")
print(f">       assert cart.total() == {15 + number}.0")
print(f"E       assert 14.5 == {15 + number}.0")
print()
print("tests/test_orders.py:41: AssertionError")
print("=" * 27, "short test summary info", "=" * 28)
print(f"FAILED tests/test_orders.py::{name} - assert 14.5 == {15 + number}.0")
print("=" * 25, f"1 failed, {passed} passed in 14.82s", "=" * 25)
"""

GENERATOR_PATH = f"{WORK_DIRECTORY}/generate_modules.py"
TEST_RUN_PATH = f"{WORK_DIRECTORY}/run_pytest_style_checks.py"
SOURCE_DIRECTORY = f"{WORK_DIRECTORY}/src"


def module_path(number: int) -> str:
    return f"{SOURCE_DIRECTORY}/module_{number}.py"


def workspace_setup_steps(modules: int):
    """The calls that create the source files and the test-run script in the sandbox."""
    return [
        write_step(GENERATOR_PATH, MODULE_GENERATOR_SCRIPT),
        bash_step(f"python3 {GENERATOR_PATH} {SOURCE_DIRECTORY} {modules}"),
        write_step(TEST_RUN_PATH, TEST_RUN_SCRIPT),
    ]


def coding_session_steps(cycles: int, modules: int):
    """A coding session of *cycles* rounds of read, search, edit and test over *modules* source
    files, after the workspace setup."""
    steps = workspace_setup_steps(modules)
    for cycle in range(cycles):
        number = cycle % modules
        steps += [
            read_step(module_path(number)),
            bash_step(f"grep -rn 'compute_total' {SOURCE_DIRECTORY}/module_{number}.py"),
            edit_step(
                module_path(number),
                f'VERSION = "module-{number}-0"',
                f'VERSION = "module-{number}-1"',
            ),
            bash_step(f"python3 {TEST_RUN_PATH} {cycle}"),
        ]
    return steps


@dataclass
class Session:
    """What a real run left behind, read before its sandbox was destroyed."""

    model: ScriptedModel
    answer: dict
    applied_events: "list[dict]"
    errors: "list[dict]"
    transcript: "list[dict]"
    watched_before_request: "list[int]" = field(default_factory=list)
    after_run: object = None

    @property
    def requests(self) -> "list[dict]":
        return self.model.requests

    def applied_by(self, plugin: str) -> "list[dict]":
        return [event for event in self.applied_events if event["plugin"] == plugin]


def run_session(
    tmp_path,
    monkeypatch,
    sandbox,
    image,
    steps,
    plugins,
    *,
    watch: "tuple[str, str] | None" = None,
    max_turns: int = 150,
    after_run=None,
    prompt: "str | None" = None,
) -> Session:
    """Run the native harness through *steps* with *plugins* attached, to the final answer.

    *watch* is ``(plugin, detail key)``: for every request the model receives, the number of
    ``plugin_applied`` events of that plugin carrying the detail key that were logged by then.
    *after_run(agent)* is called before the sandbox is destroyed and its value kept.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    holder: dict = {}
    watched: "list[int]" = []
    plan = plan_script(steps)

    def script(index, request):
        if watch is not None:
            plugin, key = watch
            watched.append(
                sum(key in event["details"] for event in applied(holder["agent"], plugin))
            )
        return plan(index, request)

    model = ScriptedModel(script)
    skill = (
        make_skill(plugins=plugins)
        if prompt is None
        else make_skill(plugins=plugins, prompt=prompt)
    )
    with real_agent(tmp_path, monkeypatch, sandbox, image, model) as agent:
        holder["agent"] = agent
        result = run_to_completion(agent, skill, max_turns=max_turns)
        return Session(
            model=model,
            answer=result.to_dict(),
            applied_events=logged_events(agent, "plugin_applied"),
            errors=plugin_errors(agent),
            transcript=agent.context.get_resolved_transcript(),
            watched_before_request=watched,
            after_run=after_run(agent) if after_run is not None else None,
        )


def result_output(text: str) -> str:
    """The text a native tool result holds: its ``output`` or ``content`` field."""
    parsed = json.loads(text)
    for key in ("output", "content"):
        if isinstance(parsed.get(key), str):
            return parsed[key]
    raise LookupError(f"a tool result with neither output nor content: {text[:100]!r}")


def result_blocks(messages: "list[dict]") -> "list[dict]":
    return [
        block
        for message in messages
        for block in message.get("blocks", [])
        if block.get("type") == "tool_result"
    ]


def original_result_text(session: Session, call_id: str) -> str:
    """The text of a tool result as the harness recorded it, before any plugin changed it."""
    for block in result_blocks(session.transcript):
        if block["tool_call_id"] == call_id:
            return block["text"]
    raise LookupError(f"the recorded history has no result for {call_id!r}")


def shown_result_text(request: dict, call_id: str) -> str:
    for block in result_blocks(conversation(request)):
        if block["tool_call_id"] == call_id:
            return block["text"]
    raise LookupError(f"request has no result for {call_id!r}")


def request_index_of_arrival(session: Session, call_id: str) -> int:
    """The index of the first request that carries the result of *call_id*."""
    for index, request in enumerate(session.requests):
        if any(block["tool_call_id"] == call_id for block in result_blocks(conversation(request))):
            return index
    raise LookupError(f"no request carries a result for {call_id!r}")


def results_carrying_a_second_text(request: dict) -> "list[str]":
    """The ids of the tool results of a request whose raw content holds text other than the
    result's own text."""
    found = []
    for block in result_blocks(conversation(request)):
        raw = block.get("raw_content")
        if raw is None:
            continue
        parts = raw if isinstance(raw, list) else [raw]
        texts = [part.get("text", "") for part in parts if isinstance(part, dict)]
        if any(text != block.get("text") for text in texts):
            found.append(block["tool_call_id"])
    return found


INDEXED_ROOT = "/workspace/orders"
INDEXED_MODULES = 40
INDEXED_FUNCTIONS_PER_MODULE = 20


class CodeTreeAtEngineStart(Plugin):
    """Creates a tree of Python modules in the sandbox before the harness launches, so a plugin
    that reads the sandbox's files at engine start has files to read whatever the sandbox's image
    holds. Put it before that plugin in the plugin list."""

    name = "code_tree_at_engine_start"

    @sandbox_engine_start()
    def create_tree(self, context):
        context.write_file(GENERATOR_PATH, MODULE_GENERATOR_SCRIPT)
        output, return_code = context.run_command(
            f"python3 {GENERATOR_PATH} {INDEXED_ROOT} {INDEXED_MODULES}", workdir="/", timeout=120
        )
        if return_code != 0:
            raise RuntimeError(f"creating the code tree failed with status {return_code}: {output}")

"""Dummy plugins that each make exactly one kind of modification, for the tests of every plugin
modification point (test_plugin_modification_points_end_to_end.py). Each writes down what it saw so
a test can compare it with what the model and the sandbox saw."""

from __future__ import annotations

from agency.plugin_infra import (
    HookPoint,
    Plugin,
    at,
    host_tool,
    llm_egress,
    llm_ingress,
    sandbox_engine_start,
    tool_input_rewrite,
    tool_output,
)

TASK_PROMPT = "Do the work with the tools you have."


def first_user_text_block(context):
    """The first text block the user sent in the request, as a view."""
    return next(
        view
        for view in context.blocks()
        if view.role == "user" and view.original.get("type") == "text"
    )


# -- the model's context: LLM egress ----------------------------------------------------------


class ReplaceTaskText(Plugin):
    """Changes the words of the task in the first user text block (replace_text)."""

    name = "replace_task_text"

    @llm_egress(when=at(1))
    def replace(self, context):
        block = first_user_text_block(context)
        context.replace_text(block, block.shown_text.replace(TASK_PROMPT, self.options["new"]))


class ReplaceBlockWithTwo(Plugin):
    """Shows two blocks where the first user text block is (replace_block with a list)."""

    name = "replace_block_with_two"

    @llm_egress(when=at(1))
    def replace(self, context):
        context.replace_block(
            first_user_text_block(context),
            [
                {"type": "text", "text": self.options["first"]},
                {"type": "text", "text": self.options["second"]},
            ],
        )


class InsertBeforeTask(Plugin):
    """Puts a block in front of the first user text block (insert_before)."""

    name = "insert_before_task"

    @llm_egress(when=at(1))
    def insert(self, context):
        context.insert_before(
            first_user_text_block(context), {"type": "text", "text": self.options["note"]}
        )


class ForgetToolCall(Plugin):
    """Removes a tool call and its result from what the model sees (remove_block), from the
    first request that carries the result."""

    name = "forget_tool_call"

    @llm_egress()
    def forget(self, context):
        call_id = self.options["call_id"]
        for view in context.blocks():
            original = view.original
            if (original.get("type") == "tool_use" and original.get("id") == call_id) or (
                original.get("type") == "tool_result" and original.get("tool_call_id") == call_id
            ):
                context.remove_block(view)


class NoteThatIsWithdrawn(Plugin):
    """Adds a note after the first user text block at the first request and withdraws its own
    patch at the third (withdraw)."""

    name = "note_that_is_withdrawn"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.withdrawn: "list[bool]" = []

    @llm_egress(when=at(1))
    def add(self, context):
        context.insert_after(
            first_user_text_block(context), {"type": "text", "text": self.options["note"]}
        )

    @llm_egress(when=at(3))
    def withdraw(self, context):
        self.withdrawn.append(context.withdraw(first_user_text_block(context)))


class AskTheModelAgain(Plugin):
    """Asks the model one more question at the first request (call_model) and keeps the answer."""

    name = "ask_the_model_again"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.responses: "list[dict]" = []

    @llm_egress(when=at(1))
    def ask(self, context):
        self.responses.append(
            context.call_model(
                [{"role": "user", "blocks": [{"type": "text", "text": self.options["question"]}]}],
                kind="e2e_probe",
            )
        )


# -- the model's response: LLM ingress -----------------------------------------------------------


class EditTheResponse(Plugin):
    """Drops a text block of the response, puts another in front of it and adds one at the end
    (remove_block, insert_block, append_block)."""

    name = "edit_the_response"

    @llm_ingress()
    def edit(self, context):
        dropped = self.options["drop"]
        for index, block in enumerate(list(context.blocks)):
            if block.get("type") == "text" and dropped in block.get("text", ""):
                context.remove_block(index)
                break
        else:
            return
        context.insert_block(0, {"type": "text", "text": self.options["front"]})
        context.append_block({"type": "text", "text": self.options["back"]})


# -- the tools -------------------------------------------------------------------------------


class SeeEveryResultOnEveryRequest(Plugin):
    """A tool output handler that is offered every result on every request, not only on arrival;
    it changes nothing and writes down what it was offered."""

    name = "see_every_result_on_every_request"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.offered: "list[tuple[str, int, bool]]" = []

    @tool_output(arrival_only=False)
    def look(self, context):
        self.offered.append((context.tool_call_id, context.age_in_turns, context.is_arrival))


class RewriteWholeArguments(Plugin):
    """Replaces the whole argument object of a bash call that names a word (rewrite_arguments)."""

    name = "rewrite_whole_arguments"

    @tool_input_rewrite()
    def rewrite(self, context):
        if context.tool_name == "bash" and self.options["word"] in str(
            context.arguments.get("command", "")
        ):
            context.rewrite_arguments({"command": self.options["command"]})


class RemoveAnArgument(Plugin):
    """Takes an argument out of every call of a tool (remove_argument)."""

    name = "remove_an_argument"

    @tool_input_rewrite()
    def remove(self, context):
        if context.tool_name == self.options["tool"]:
            context.remove_argument(self.options["argument"])


class AddingTool(Plugin):
    """A host tool the model calls, and one that fails (host_tool)."""

    name = "adding_tool"

    @host_tool(
        name="e2e_add",
        description="Add two whole numbers.",
        parameters={
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
    )
    def add(self, context, arguments):
        calls = context.plugin_run_state.setdefault("calls", [])
        calls.append(dict(arguments))
        return {"sum": arguments["a"] + arguments["b"], "calls_so_far": len(calls)}

    @host_tool(name="e2e_fail", description="Always fails.")
    def fail(self, context, arguments):
        raise ValueError("the host tool failed on purpose")


class FirstToolOwner(Plugin):
    name = "first_tool_owner"

    @host_tool(name="e2e_shared_tool_name", description="The first plugin's tool.")
    def tool(self, context, arguments):
        return {"owner": "first"}


class SecondToolOwner(Plugin):
    name = "second_tool_owner"

    @host_tool(name="e2e_shared_tool_name", description="The second plugin's tool.")
    def tool(self, context, arguments):
        return {"owner": "second"}


# -- the sandbox ---------------------------------------------------------------------------------

BINARY_CONTENT = bytes([0, 255, 254, 10, 128, 13])
MADE_DIRECTORY = "/tmp/e2e_engine_start"


class EngineStartCommandAndFiles(Plugin):
    """Before the harness launches: runs a command in the sandbox and writes a text file and a
    binary file there (run_command, write_file, write_file_bytes)."""

    name = "engine_start_command_and_files"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.command_result: "tuple | None" = None

    @sandbox_engine_start()
    def prepare(self, context):
        self.command_result = context.run_command(
            f"mkdir -p {MADE_DIRECTORY} && echo made-by-the-command > {MADE_DIRECTORY}/command.txt",
            workdir="/",
        )
        context.write_file(f"{MADE_DIRECTORY}/text.txt", "written-as-text\n")
        context.write_file_bytes(f"{MADE_DIRECTORY}/binary.bin", BINARY_CONTENT)


# -- the plugin's own state, the data log and events ---------------------------------------------


class StateAndRecords(Plugin):
    """Counts in its agent-scope and run-scope state, reaches the data logger and writes an event
    of its own at every request."""

    name = "state_and_records"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.logger_at_attach: "list[bool]" = []
        self.states: "list[dict]" = []
        self.bind(HookPoint.EVENT, self._run_started, event_name="agent_start")

    def attach(self, run):
        self.logger_at_attach.append(self.data_logger is not None)

    def _run_started(self, context):
        agent_state = context.plugin_agent_state
        agent_state["runs"] = agent_state.get("runs", 0) + 1
        self.states.append({"runs_in_agent_state": agent_state["runs"]})

    @llm_egress()
    def record(self, context):
        run_state = context.plugin_run_state
        run_state["requests"] = run_state.get("requests", 0) + 1
        context.record_event(
            "e2e_custom_event",
            {
                "request_in_run": run_state["requests"],
                "runs_in_agent_state": context.plugin_agent_state["runs"],
                "logger_present": context.data_logger is not None,
            },
        )
        self.states[-1]["requests_in_run_state"] = run_state["requests"]

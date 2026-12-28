"""Conversations of a coding session as a harness sends them to the LLM handler server: a system
prompt, the task, and turns of one tool call with its result."""

from __future__ import annotations

import json

SYSTEM_PROMPT = "You are a coding agent."
TASK = "Fix the failing test in the repository."


def call_turn(call_id, name, arguments, output):
    return [
        {
            "role": "assistant",
            "blocks": [
                {
                    "type": "tool_use",
                    "id": call_id,
                    "name": name,
                    "arguments": json.dumps(arguments),
                }
            ],
        },
        {
            "role": "tool",
            "blocks": [{"type": "tool_result", "tool_call_id": call_id, "text": output}],
        },
    ]


def edit_turn(n):
    arguments = {
        "file_path": f"src/module_{n}.py",
        "old_string": f"old_{n}",
        "new_string": f"new_{n}",
    }
    return call_turn(
        f"call_edit_{n}", "Edit", arguments, f"EDIT_OUTPUT_{n} saved src/module_{n}.py"
    )


def read_turn(n, path, output=None, window=None):
    arguments = {"file_path": path, **(window or {})}
    body = output or f"1\tdef function_number_{n}(value):\n2\t    return value"
    return call_turn(f"call_read_{n}", "Read", arguments, body)


def conversation(*turns, system=SYSTEM_PROMPT):
    messages = [
        {"role": "system", "blocks": [{"type": "text", "text": system}]},
        {"role": "user", "blocks": [{"type": "text", "text": TASK}]},
    ]
    for turn in turns:
        messages.extend(turn)
    return messages

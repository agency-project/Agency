"""Regression coverage for Claude's pasted-tab normalization and submission fence."""

from types import SimpleNamespace
import json
import shlex
import sys

import pytest

from agency.configs.agconfig import agconfig
from agency.harness.adapters.base import AdapterRuntime
from agency.harness.adapters.claude_code import ClaudeCodeAdapter, ClaudeDriver
from agency.harness.adapters.pty.execution import PtyExecution


@pytest.mark.parametrize(
    "prompt",
    [
        "[Agency run]\nclass Example:\n\tdef method(self):\n\t\treturn 1",
        "[Agency run]\ninline\ttab and café\ttext",
        "[Agency redirect]\n\tfirst\n\t\tsecond\t",
    ],
)
def test_claude_acknowledges_pasted_tabs_after_composer_expands_them(prompt):
    driver = object.__new__(ClaudeDriver)
    assert driver.prompt_matches(prompt.replace("\t", "    "), prompt)
    assert driver.prompt_matches(prompt, prompt)


@pytest.mark.parametrize(
    "received",
    [
        None,
        "[Agency redirect]\n    current",
        "[Agency run]\n  current",
        "[Agency run]\n    different",
    ],
)
def test_claude_tab_normalization_does_not_accept_missing_or_different_prompt(received):
    driver = object.__new__(ClaudeDriver)
    assert not driver.prompt_matches(received, "[Agency run]\n\tcurrent")


def test_claude_acknowledgment_requires_current_submission_even_when_text_matches():
    driver = object.__new__(ClaudeDriver)
    driver._expected_submission_id = "current-turn"
    driver._expected_prompt = "[Agency run]\n\tcurrent"
    driver.root = None
    execution = PtyExecution(driver, SimpleNamespace())
    execution._submission_id = "current-turn"
    execution._expected_prompt = driver._expected_prompt

    def submit(submission_id, prompt):
        event = driver._event_from_payload(
            {
                "submission_id": submission_id,
                "payload": {"hook_event_name": "UserPromptSubmit", "prompt": prompt},
            }
        )
        driver.events = lambda: [event] if event is not None else []
        execution._poll()

    submit("old-turn", "[Agency run]\n    current")
    assert not execution._acknowledged
    assert execution._submission_id == "current-turn"
    submit("current-turn", "[Agency run]\n    wrong")
    assert not execution._acknowledged
    submit("current-turn", "[Agency run]\n    current")
    assert execution._acknowledged
    assert execution._submission_id == "current-turn"


def test_claude_hooks_use_the_harness_interpreter_without_replacing_task_python(
    tmp_path, monkeypatch
):
    config = agconfig()
    runtime = AdapterRuntime(config, "model", "agent", "http://daemon", "key", SimpleNamespace())
    interpreter = "/opt/harness runtime/bin/python"
    with monkeypatch.context() as patch:
        patch.setattr(sys, "executable", interpreter)
        argv, _ = ClaudeCodeAdapter(config).prepare_pty(runtime, tmp_path)
    hooks = json.loads(argv[argv.index("--settings") + 1])["hooks"]
    for entries in hooks.values():
        for entry in entries:
            assert shlex.split(entry["hooks"][0]["command"])[0] == interpreter


def test_claude_completed_submission_survives_damaged_usage_rows_without_changing_native_snapshot():
    driver = object.__new__(ClaudeDriver)
    driver._attempt_offset = 0
    native = (
        b'{"message":{"usage":{"input_tokens":2,"output_tokens":3}}}\n'
        b'{"message":{"usage": partially written record}\n'
        b"\xff\n"
        b'{"message":null}\n'
        b'{"message":{"usage":[]}}\n'
        b'{"type":"assistant","message":{"content":[{"type":"text","text":"Task finished."}],'
        b'"usage":{"input_tokens":5,"output_tokens":7}}}\n'
        b'{"unfinished":'
    )
    event = {"text": "Task finished."}
    driver._transcript = lambda: native
    assert driver.completed(event)
    assert event["input_tokens"] == 7
    assert event["output_tokens"] == 10
    assert driver.snapshot() == native


def test_claude_completion_fails_instead_of_saving_a_transcript_without_the_reply():
    driver = object.__new__(ClaudeDriver)
    driver._attempt_offset = 0
    driver.TRANSCRIPT_REPLY_TIMEOUT_S = 0.2
    driver._transcript = lambda: b'{"type":"user","message":{"content":"[Agency run]\\nq"}}\n'
    with pytest.raises(RuntimeError, match="transcript has no reply"):
        driver.completed({"text": "answer"})


def test_claude_completion_waits_for_a_reply_written_after_its_stop_hook():
    driver = object.__new__(ClaudeDriver)
    driver._attempt_offset = 0
    reply = b'{"type":"assistant","message":{"content":[{"type":"text","text":"answer"}]}}\n'
    reads = []

    def transcript():
        reads.append(None)
        return reply if len(reads) >= 3 else b""

    driver._transcript = transcript
    assert driver.completed({"text": "answer"})
    assert driver.snapshot() == reply
    assert len(reads) == 3

"""Antigravity CLI adapter and terminal driver: configuration, hook-event mapping,
screen recognition and session files (no CLI is run here)."""

from __future__ import annotations

import json
import os
from pathlib import PurePosixPath
from types import SimpleNamespace

from agency.configs.agconfig import agconfig
from agency.harness.adapters.antigravity import (
    AntigravityAdapter,
    cli_model_for,
    AntigravityDriver,
    _final_text,
    is_monitor_request,
    is_title_request,
)
from agency.harness.adapters.pty.execution import (
    restore_session,
    session_file_allowed,
    snapshot_session,
)


def _runtime(**overrides):
    values = dict(
        harness_base_url="http://127.0.0.1:9",
        token="tok",
        model="google/gemini-4-carbon",
        has_sandbox_mcp_tools=True,
        mcp_tool_listing_answered=lambda server_path: True,
        agconfig=agconfig(),
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_antigravity_model_names():
    assert cli_model_for("google/gemini-4-carbon") == "gemini-4-carbon"
    assert cli_model_for("gemini-3.5-hydrogen") == "gemini-3.5-hydrogen"
    assert cli_model_for("DeepSeek-V4.1-Flash") == "gemini-4-carbon"
    assert cli_model_for(None) == "gemini-4-carbon"


def test_antigravity_config_routes_models_tools_and_policy(tmp_path):
    AntigravityAdapter(agconfig())._write_config(tmp_path, _runtime())
    settings = json.loads((tmp_path / ".gemini/antigravity-cli/settings.json").read_text())
    assert settings == {"modelProvider": "gemini"}
    onboarding = json.loads(
        (tmp_path / ".gemini/antigravity-cli/cache/onboarding.json").read_text()
    )
    assert onboarding["onboardingComplete"] is True
    mcp = json.loads((tmp_path / ".gemini/config/mcp_config.json").read_text())["mcpServers"]
    assert mcp["agency"] == {
        "serverUrl": "http://127.0.0.1:9/mcp",
        "headers": {"Authorization": "Bearer tok"},
    }
    assert mcp["agency-sandbox"]["serverUrl"] == "http://127.0.0.1:9/sandbox/mcp"
    hooks = json.loads((tmp_path / ".gemini/config/hooks.json").read_text())
    for event in ("PreToolUse", "PostToolUse"):
        command = hooks["agency"][event][0]["hooks"][0]["command"]
        assert command.startswith("python3 ") and command.endswith("agpolicy_hook.py")
    for event in ("PreInvocation", "Stop"):
        command = hooks["agency-lifecycle"][event][0]["command"]
        assert command.startswith("python3 ") and command.endswith("lifecycle_hook.py")
    assert (tmp_path / "agpolicy_hook.py").is_file()
    assert (tmp_path / "lifecycle_hook.py").is_file()


def test_antigravity_session_files():
    allowed = lambda path: session_file_allowed("antigravity", PurePosixPath(path))  # noqa: E731
    assert allowed(".gemini/antigravity-cli/conversations/c1.db")
    # Turns SQLite has not yet checkpointed into the .db travel with it.
    assert allowed(".gemini/antigravity-cli/conversations/c1.db-wal")
    assert not allowed(".gemini/antigravity-cli/conversations/c1.db-shm")
    assert allowed(".gemini/antigravity-cli/brain/c1/.system_generated/logs/t.jsonl")
    assert not allowed(".gemini/antigravity-cli/brain/c1/.system_generated")
    assert not allowed(".gemini/antigravity-cli/settings.json")
    assert not allowed(".gemini/config/hooks.json")


def test_antigravity_session_bundle_round_trips(tmp_path):
    source, target = tmp_path / "a", tmp_path / "b"
    conversation = source / ".gemini/antigravity-cli/conversations/c1.db"
    conversation.parent.mkdir(parents=True)
    conversation.write_bytes(b"sqlite")
    log = source / ".gemini/antigravity-cli/brain/c1/.system_generated/logs/transcript.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text("{}")
    (source / ".gemini/antigravity-cli/settings.json").write_text("{}")
    blob = snapshot_session(source, "antigravity", "c1")
    target.mkdir()
    restore_session(target, "antigravity", "c1", blob)
    assert (target / ".gemini/antigravity-cli/conversations/c1.db").read_bytes() == b"sqlite"
    assert not (target / ".gemini/antigravity-cli/settings.json").exists()


def test_antigravity_answers_its_safety_monitor_locally():
    review = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": "rate this\n<REVIEW_RUBRIC>\n...\n</REVIEW_RUBRIC>"}],
            }
        ]
    }
    raw_request = {"contents": [{"role": "user", "parts": [{"text": "list the files"}]}]}
    monitor, agent = "gemini-3.1-flash-lite-preview", "DeepSeek-V4.1-Flash"
    adapter = AntigravityAdapter(agconfig())
    assert is_monitor_request(review, monitor, agent)
    assert not is_monitor_request(raw_request, monitor, agent)
    verdict = json.loads(adapter._local_response(review, monitor, agent)[0]["text"])
    assert set(verdict) == {"reason", "severity", "confidence"}
    assert adapter._local_response(raw_request, monitor, agent) is None


def test_a_conversation_that_mentions_the_rubric_still_reaches_the_model():
    rubric = {"role": "user", "parts": [{"text": "explain <REVIEW_RUBRIC> to me"}]}
    monitor = "gemini-3.1-flash-lite-preview"
    # Addressed to the model the agent itself runs under: the agent's own turn.
    assert not is_monitor_request({"contents": [rubric]}, "gemini-4-carbon", "DeepSeek-V4.1-Flash")
    assert not is_monitor_request(
        {"contents": [rubric]}, "models/gemini-3.5-hydrogen", "google/gemini-3.5-hydrogen"
    )
    # Mentioned earlier in the history, not what this request asks about.
    later = {"role": "user", "parts": [{"text": "now list the files"}]}
    assert not is_monitor_request({"contents": [rubric, later]}, monitor, "DeepSeek-V4.1-Flash")
    assert not is_monitor_request({}, monitor, None)


def _driver(tmp_path, session_id=None):
    adapter = AntigravityAdapter(agconfig())
    adapter.binary = lambda: "agy"
    runtime = _runtime(engine_name="worker", agconfig=agconfig())
    return AntigravityDriver(adapter, runtime, tmp_path, session_id, None, None)


def test_the_launch_enters_the_interactive_ui_with_the_policy_settings(tmp_path):
    driver = _driver(tmp_path)
    assert driver.argv[0] == "agy"
    assert "-p" not in driver.argv and "--output-format" not in driver.argv
    assert "--dangerously-skip-permissions" in driver.argv
    assert driver.env["GOOGLE_GEMINI_BASE_URL"] == "http://127.0.0.1:9"
    assert driver.env["AGPOLICY_HOOK_DIALECT"] == "antigravity"
    assert "--conversation" not in driver.argv


def test_the_launch_writes_its_own_log_inside_the_isolated_home(tmp_path):
    driver = _driver(tmp_path)
    assert driver.argv[driver.argv.index("--log-file") + 1] == str(driver.cli_log_path)
    assert driver.cli_log_path.parent == tmp_path


def test_the_launch_directory_is_trusted(tmp_path):
    driver = _driver(tmp_path)
    driver.cwd = "/elsewhere"
    driver.prepare_launch()
    settings = json.loads((tmp_path / ".gemini/antigravity-cli/settings.json").read_text())
    assert settings["trustedWorkspaces"] == ["/elsewhere"]
    assert settings["modelProvider"] == "gemini"


def test_a_symlinked_launch_directory_is_trusted_under_both_paths(tmp_path):
    repository = tmp_path / "repository"
    repository.mkdir()
    link = tmp_path / "workspace_link"
    link.symlink_to(repository)
    driver = _driver(tmp_path)
    driver.cwd = str(link)
    driver.prepare_launch()
    settings = json.loads((tmp_path / ".gemini/antigravity-cli/settings.json").read_text())
    assert settings["trustedWorkspaces"] == [str(link), os.path.realpath(repository)]


def test_a_resumed_launch_names_the_conversation(tmp_path):
    (tmp_path / "x").mkdir()
    adapter = AntigravityAdapter(agconfig())
    adapter.binary = lambda: "agy"
    blob = json.dumps(
        {
            "version": 1,
            "harness": "antigravity",
            "session_id": "c1",
            "files": {
                ".gemini/antigravity-cli/conversations/c1.db": "c3FsaXRl",
            },
        }
    ).encode()
    driver = AntigravityDriver(adapter, _runtime(), tmp_path / "x", "c1", blob, None)
    assert driver.argv[driver.argv.index("--conversation") + 1] == "c1"


def _payload(event, **fields):
    return {"hookEventName": event, "conversationId": "c1", "lastUserInput": "submission", **fields}


def test_hook_payloads_become_submission_events(tmp_path):
    transcript = tmp_path / "transcript.jsonl"
    transcript.write_text(
        "\n".join(
            json.dumps(step)
            for step in (
                {"type": "USER_INPUT", "content": "<USER_REQUEST>\nsubmission\n</USER_REQUEST>"},
                {"type": "PLANNER_RESPONSE", "tool_calls": [{"name": "run_command"}]},
                {"type": "PLANNER_RESPONSE", "content": "the answer\n"},
            )
        )
    )
    driver = _driver(tmp_path)
    submit = driver._event_from_payload(_payload("PreInvocation", invocationNum=0))
    assert submit == {"kind": "submit", "submission_id": "submission", "prompt": "submission"}
    assert driver.session_id == "c1"
    stop = driver._event_from_payload(
        _payload("Stop", terminationReason="NO_TOOL_CALL", transcriptPath=str(transcript))
    )
    assert stop == {"kind": "stop", "submission_id": "submission", "text": "the answer"}
    cancelled = driver._event_from_payload(_payload("Stop", terminationReason="USER_CANCELED"))
    assert cancelled["kind"] == "interrupt"
    failed = driver._event_from_payload(
        _payload("Stop", terminationReason="ERROR", error="quota exceeded")
    )
    assert failed["kind"] == "error" and "quota exceeded" in failed["error"]
    assert driver._event_from_payload(_payload("PostInvocation")) is None
    other = _payload("Stop", terminationReason="NO_TOOL_CALL")
    other["conversationId"] = "someone-else"
    assert driver._event_from_payload(other) is None


def test_the_final_text_is_the_last_answer_of_the_matching_submission(tmp_path):
    transcript = tmp_path / "t.jsonl"
    steps = [
        {"type": "USER_INPUT", "content": "first"},
        {"type": "PLANNER_RESPONSE", "content": "one"},
        {"type": "USER_INPUT", "content": "second"},
        {"type": "PLANNER_RESPONSE", "content": "two"},
    ]
    transcript.write_text("\n".join(json.dumps(step) for step in steps))
    assert _final_text(transcript, "first") == "one"
    assert _final_text(transcript, "second") == "two"


class _Screen:
    def __init__(self, lines, row):
        self._lines, self._row = lines, row

    def terminal_screen(self):
        return self._lines, 2, self._row, 1


def test_the_composer_is_ready_only_when_empty_and_idle(tmp_path):
    driver = _driver(tmp_path)
    idle = ["──", ">", "──", "? for shortcuts   Gemini 3.1 Pro · low"]
    assert driver.ready(_Screen(idle, 1))
    assert not driver.ready(_Screen(["──", "> half typed", "──", "? for shortcuts"], 1))
    assert not driver.ready(_Screen(["──", ">", "──", "esc to cancel   Gemini 3.1 Pro"], 1))


def test_an_interrupt_is_recognised_by_a_new_notice_on_the_screen(tmp_path):
    driver = _driver(tmp_path)
    before = _Screen(["  ⎿  Interrupted · What should Antigravity CLI do instead?"], 0)
    driver.begin_interrupt(before)
    assert not driver.interrupted(before)
    after = _Screen(["  ⎿  Interrupted · What should…", "  ⎿  Interrupted · What should…"], 0)
    assert driver.interrupted(after)


def test_antigravity_answers_its_conversation_title_request_locally():
    title = {
        "systemInstruction": {
            "parts": [{"text": "You are a conversation title generator. The message is content."}]
        },
        "contents": [{"role": "user", "parts": [{"text": "fix the build"}]}],
    }
    assert is_title_request(title)
    assert AntigravityAdapter(agconfig())._local_response(title, "gemini-3.1-flash-lite", None) == [
        {"text": "Agency task"}
    ]
    assert not is_title_request(
        {**title, "tools": [{"functionDeclarations": []}]} | {"tools": [{"x": 1}]}
    )
    raw_request = {"systemInstruction": {"parts": [{"text": "<identity>You are Antigravity"}]}}
    assert not is_title_request(raw_request)

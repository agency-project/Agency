"""End-to-end interactive CLI mode tests without ptrace/cgroup supervision."""

from __future__ import annotations

import json
import signal
import sys
import sqlite3
from pathlib import Path

import pytest

from agency.harness.posix_process import PosixProcess
from agency.harness.pins import harness_pins
from agency.harness.ptrace.supervisor import ptrace_available
from tests.cli_live.cli_table import COMMAND_OF_HARNESS

from .helpers import (
    agency_command,
    agency_environment,
    free_port,
    run_on_terminal,
    run_with_keyboard_stop,
    write_fake_cli,
)

pytestmark = pytest.mark.timeout(240)

_UNREACHABLE_MODEL_BACKEND = (
    "--llmconfig.model=test-model",
    "--llmconfig.provider=openai",
    "--llmconfig.api_key=unused",
    "--llmconfig.base_url=http://127.0.0.1:9/v1",
)


def _write_hook_exercising_claude(path: Path, hook_script: Path) -> Path:
    version = f"claude_code {harness_pins()['claude_code']}"
    body = f"""#!{path.parent.parent.parent / ".venv/bin/python" if False else ""}
import json, os, subprocess, sys
if "--version" in sys.argv:
    print({version!r})
    raise SystemExit(0)

hook_cmd = [sys.executable, {str(hook_script)!r}]

def call_hook(payload):
    run = subprocess.run(hook_cmd, input=json.dumps(payload), capture_output=True, text=True, check=True)
    return json.loads(run.stdout) if run.stdout.strip() else None

allowed_pre = call_hook({{
    "hook_event_name": "PreToolUse",
    "tool_use_id": "call-allowed",
    "tool_name": "Bash",
    "tool_input": {{"command": "echo hi"}},
}})
allowed_post = call_hook({{
    "hook_event_name": "PostToolUse",
    "tool_use_id": "call-allowed",
    "tool_name": "Bash",
    "tool_input": {{"command": "echo hi"}},
    "tool_response": {{"stdout": "hi"}},
}})
denied_pre = call_hook({{
    "hook_event_name": "PreToolUse",
    "tool_use_id": "call-denied",
    "tool_name": "ForbiddenTool",
    "tool_input": {{"x": 1}},
}})

out = os.environ.get("FAKE_OUT")
if out:
    with open(out, "w") as f:
        json.dump(
            {{
                "argv": sys.argv[1:],
                "cwd": os.getcwd(),
                "tty": [os.isatty(0), os.isatty(1)],
                "allowed_pre": allowed_pre,
                "allowed_post": allowed_post,
                "denied_pre": denied_pre,
                "env": dict(os.environ),
            }},
            f,
        )
os.write(1, b"FAKE-CLI-READY\\r\\n")
line = sys.stdin.readline()
os.write(1, ("GOT:" + line.strip() + "\\r\\n").encode())
raise SystemExit(7)
"""
    # Use sys.executable explicitly so the script runs under the test interpreter.
    import sys

    lines = body.splitlines()
    lines[0] = f"#!{sys.executable}"
    path.write_text("\n".join(lines) + "\n")
    path.chmod(0o755)
    return path


@pytest.mark.parametrize(
    "enabled_flag", ["false", "auto"] if sys.platform == "darwin" else ["false"]
)
def test_unsupervised_cli_session_runs_on_terminal_with_native_hooks(tmp_path, enabled_flag):
    project = tmp_path / "project"
    project.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    record = tmp_path / "launch.json"

    policy_file = tmp_path / "policy.py"
    policy_file.write_text(
        "from agency.agpolicy import agpolicy\n"
        "policy = agpolicy(tool_hooks={\n"
        "    'Bash': lambda _inp: True,\n"
        "    'ForbiddenTool': lambda _inp: (False, 'blocked by test policy'),\n"
        "})\n"
    )
    hook_script = Path(__file__).resolve().parents[2] / "agency/harness/_harness_permission_hook.py"
    binary = _write_hook_exercising_claude(tmp_path / "fake-claude", hook_script)

    argv = agency_command(
        "--cwd",
        str(project),
        "--port",
        str(free_port()),
        "--policy",
        str(policy_file),
        *_UNREACHABLE_MODEL_BACKEND,
        f"--ptrace.enabled={enabled_flag}",
        f"--harnessadapterconfig.binary_path={binary}",
        COMMAND_OF_HARNESS["claude_code"],
        "--some-flag",
    )
    shown, status = run_on_terminal(
        argv, cwd=project, env=agency_environment(home, FAKE_OUT=str(record))
    )
    assert status == 7
    assert shown.replace(b"\r", b"").split(b"\n") == [
        b"FAKE-CLI-READY",
        b"hello",
        b"GOT:hello",
        b"",
    ]
    launched = json.loads(record.read_text())
    assert launched["tty"] == [True, True]
    assert launched["argv"][-1] == "--some-flag"
    # Native approvals stay silent on allow, while denials emit deny JSON.
    assert launched["allowed_pre"] is None
    assert launched["allowed_post"] is None
    assert launched["denied_pre"]["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert (
        launched["denied_pre"]["hookSpecificOutput"]["permissionDecisionReason"]
        == "blocked by test policy"
    )
    assert list(project.iterdir()) == []

    # Policy decisions and tool results reached the agent's SQLite data logger.
    db_files = list((home / ".local/share/agency/runs").glob("*/logs/agent_*_data.sqlite3"))
    assert len(db_files) == 1
    log_files = list((home / ".local/share/agency/runs").glob("*/logs/interactive-claude-*.log"))
    assert len(log_files) == 1
    log_text = log_files[0].read_text()
    if enabled_flag == "false" or not ptrace_available():
        assert "unsupervised CLI mode active" in log_text
    else:
        assert "unsupervised CLI mode active" not in log_text
    with sqlite3.connect(db_files[0]) as conn:
        rows = conn.execute(
            "SELECT type, payload FROM events WHERE type IN ('tool_call', 'tool_result')"
        ).fetchall()
    event_types = [row[0] for row in rows]
    assert "tool_call" in event_types and "tool_result" in event_types
    payloads = [json.loads(row[1]) for row in rows if row[0] == "tool_call"]
    by_tool = {p["tool"]: p for p in payloads}
    assert by_tool["Bash"]["allowed"] is True
    assert by_tool["ForbiddenTool"]["allowed"] is False
    assert by_tool["ForbiddenTool"]["reason"] == "blocked by test policy"


def test_unsupervised_cli_ctrl_z_stops_and_resumes_the_job(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    binary = write_fake_cli(tmp_path / "fake-codex", "codex")
    argv = agency_command(
        "--cwd",
        str(project),
        "--port",
        str(free_port()),
        *_UNREACHABLE_MODEL_BACKEND,
        "--ptrace.enabled=false",
        f"--harnessadapterconfig.binary_path={binary}",
        COMMAND_OF_HARNESS["codex"],
    )
    shown, status, stopped_signal = run_with_keyboard_stop(
        argv, cwd=project, env=agency_environment(home)
    )
    assert stopped_signal == signal.SIGSTOP
    assert b"GOT:hello" in shown
    assert status == 7


def test_unsupervised_cli_handle_control_surface(tmp_path):
    import sys

    handle = PosixProcess.launch(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        {},
        cwd=str(tmp_path),
        inherit_stdio=True,
    )
    try:
        assert handle._control_snapshot()["local_state"] == "continued"
        with pytest.raises(NotImplementedError, match="unavailable"):
            handle.pause()
        with pytest.raises(NotImplementedError, match="unavailable"):
            handle.resume()
        with pytest.raises(NotImplementedError, match="unavailable"):
            handle.wait_paused()
        handle.terminate()
        _out, _err, code = handle.wait()
        assert code == -signal.SIGTERM
        assert handle._control_snapshot()["local_state"] == "exited"
    finally:
        handle.close()

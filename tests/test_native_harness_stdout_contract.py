"""The native harness CLI prints exactly one JSON object on stdout, because the
adapter that launches it parses all of stdout as that object. Warnings from
best-effort paths therefore go to stderr; one on stdout would make a completed
attempt fail to parse."""

from __future__ import annotations

import ast
import json
import pathlib

import pytest

from agency.harness.adapters.native import _parse_cli_result
from agency.native_harness import bridge_client, cli, mcp_client, tools
from agency.native_harness.react_loop import ReactLoopResult


def _unreachable_bridge() -> bridge_client.BridgeClient:
    client = bridge_client.BridgeClient("http://bridge.invalid", "token")

    def refuse(*_args, **_kwargs):
        raise ConnectionError("bridge down")

    client._send = refuse
    return client


def _fail_mcp_discovery(monkeypatch) -> mcp_client.McpToolset:
    def refuse(*_args, **_kwargs):
        raise ConnectionError("mcp down")

    monkeypatch.setattr(mcp_client, "guarded_call", refuse)
    config = {"mcpServers": {"sandbox": {"type": "http", "url": "http://mcp.invalid/mcp"}}}
    return mcp_client.McpToolset(config)


def _fail_offload(tmp_path) -> None:
    not_a_directory = tmp_path / "occupied"
    not_a_directory.write_text("a file where the offload directory should go")
    oversized = json.dumps({"content": "x" * (tools._TOOL_OUTPUT_OFFLOAD_CHARS + 1)})
    returned = tools.offload_if_oversized("read", "call1", oversized, str(not_a_directory))
    assert returned == oversized


class TestWarningsStayOffStdout:
    def test_a_failed_tool_completion_report(self, capsys):
        _unreachable_bridge().complete_tool_policy("call1", "result")
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "complete_tool_policy request failed" in captured.err

    def test_an_unreachable_mcp_server(self, capsys, monkeypatch):
        assert _fail_mcp_discovery(monkeypatch).discover() == []
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "unreachable" in captured.err

    def test_a_failed_large_output_offload(self, capsys, tmp_path):
        _fail_offload(tmp_path)
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "failed to offload large tool output" in captured.err


def test_stdout_of_a_run_with_every_warning_is_one_json_object(capsys, monkeypatch, tmp_path):
    mcp = _fail_mcp_discovery(monkeypatch)
    bridge = _unreachable_bridge()

    def react_loop_that_hits_every_warning(messages, *_args, **_kwargs):
        mcp.discover()
        bridge.complete_tool_policy("call1", "result")
        _fail_offload(tmp_path)
        return ReactLoopResult(
            status="done",
            messages=messages,
            final_text="the summary",
            total_input_tokens=3,
            total_output_tokens=5,
        )

    monkeypatch.setattr(cli, "run_react_loop", react_loop_that_hits_every_warning)
    exit_code = cli.main(
        [
            "-p",
            "do the task",
            "--model",
            "any-model",
            "--llm-base-url",
            "http://llm.invalid",
            "--llm-api-key",
            "key",
            "--session-dir",
            str(tmp_path / "sessions"),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    payload = json.loads(captured.out)
    assert payload["result"] == "the summary"
    assert payload["usage"] == {"input_tokens": 3, "output_tokens": 5}
    for warning in ("complete_tool_policy", "unreachable", "failed to offload"):
        assert warning in captured.err


def test_no_print_in_the_native_harness_package_writes_to_stdout():
    package_dir = pathlib.Path(cli.__file__).parent
    offenders = []
    result_prints = 0
    for source_file in sorted(package_dir.glob("*.py")):
        for node in ast.walk(ast.parse(source_file.read_text(encoding="utf-8"))):
            is_print = (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "print"
            )
            if not is_print:
                continue
            target = {keyword.arg: keyword.value for keyword in node.keywords}.get("file")
            writes_to_stderr = (
                isinstance(target, ast.Attribute)
                and target.attr == "stderr"
                and isinstance(target.value, ast.Name)
                and target.value.id == "sys"
            )
            # cli.py's own final print is the one JSON result the caller reads.
            is_result_print = source_file.name == "cli.py" and target is None
            result_prints += is_result_print
            if not writes_to_stderr and not is_result_print:
                offenders.append(f"{source_file.name}:{node.lineno}")
    assert offenders == []
    assert result_prints == 1


RESULT = {"result": "the summary", "usage": {"input_tokens": 3, "output_tokens": 5}}


class TestAdapterParsesTheResult:
    def test_clean_stdout(self, capsys):
        assert _parse_cli_result(json.dumps(RESULT) + "\n") == RESULT
        assert capsys.readouterr().err == ""

    @pytest.mark.parametrize(
        "stdout",
        [
            "stray warning\n" + json.dumps(RESULT) + "\n",
            json.dumps(RESULT) + "\nstray warning\n",
            "before\n" + json.dumps(RESULT) + "\nafter\n",
            '{"unrelated": 1}\n' + json.dumps(RESULT) + "\n",
        ],
        ids=["text_before", "text_after", "text_around", "other_json_before"],
    )
    def test_text_around_the_result_is_skipped_with_a_warning(self, stdout, capsys):
        assert _parse_cli_result(stdout) == RESULT
        assert "ignored text around the harness result" in capsys.readouterr().err

    @pytest.mark.parametrize("stdout", ["", "only text\n", '{"unrelated": 1}\nstray\n'])
    def test_stdout_without_a_result_object_still_fails(self, stdout):
        with pytest.raises(ValueError):
            _parse_cli_result(stdout)

    def test_a_json_value_that_is_not_an_object_still_fails(self):
        with pytest.raises(ValueError):
            _parse_cli_result("[1, 2]\n")


HOOK_SCRIPTS = (
    "harness/_harness_permission_hook.py",
    "harness/_native_hooks.py",
    "harness/adapters/pty/_lifecycle_hook.py",
    "harness/adapters/pty/_claude_pty_hook.py",
)


def _is_hook_response(call: ast.Call) -> bool:
    """A print whose one argument is a JSON document: json.dumps(...) or "{}"."""
    if len(call.args) != 1:
        return False
    argument = call.args[0]
    if isinstance(argument, ast.Constant):
        return argument.value == "{}"
    return (
        isinstance(argument, ast.Call)
        and isinstance(argument.func, ast.Attribute)
        and argument.func.attr == "dumps"
        and isinstance(argument.func.value, ast.Name)
        and argument.func.value.id == "json"
    )


@pytest.mark.parametrize("relative_path", HOOK_SCRIPTS)
def test_hook_scripts_write_only_their_json_response_to_stdout(relative_path):
    # The harness binary parses a hook's stdout as its decision.
    package_dir = pathlib.Path(cli.__file__).parent.parent
    tree = ast.parse((package_dir / relative_path).read_text(encoding="utf-8"))
    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        is_print = isinstance(node.func, ast.Name) and node.func.id == "print"
        writes_stdout_directly = (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "stdout"
        )
        if writes_stdout_directly:
            offenders.append(node.lineno)
        if is_print:
            target = {keyword.arg: keyword.value for keyword in node.keywords}.get("file")
            to_stderr = (
                isinstance(target, ast.Attribute)
                and target.attr == "stderr"
                and isinstance(target.value, ast.Name)
                and target.value.id == "sys"
            )
            if not to_stderr and not _is_hook_response(node):
                offenders.append(node.lineno)
    assert offenders == []

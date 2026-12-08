"""The native harness CLI prints exactly one JSON object on stdout, because the
adapter that launches it parses all of stdout as that object. Warnings from
best-effort paths therefore go to stderr; one on stdout would make a completed
attempt fail to parse."""

from __future__ import annotations

import json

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
    import ast
    import pathlib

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

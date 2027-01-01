"""Local Mac integration tests using real Linux guests and a scripted model."""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

import pytest

from agency import Agent, agconfig, agdata, agprof, agskill
from agency.agpolicy import agpolicy
from agency.configs.agconfig import agentconfig, llmconfig, sandboxconfig
from agency.engine.host_servers import llm_handler_server
from agency.plugin_infra import HookPoint, Plugin
from tests.plugins.end_to_end.real_run import ScriptedModel, run_tool, say

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or os.environ.get("AGENCY_TEST_DOCKER_DESKTOP") != "1",
    reason="set AGENCY_TEST_DOCKER_DESKTOP=1 on a Mac with Docker Desktop",
)


def _config(tmp_path, backend):
    return agconfig(
        agentconfig(log_dir=str(tmp_path / "logs")),
        sandboxconfig(backend=backend, gpu_passthrough=False),
        llmconfig(provider="mock", model="claude-sonnet-4-6", context_limit=200_000),
    )


@pytest.mark.timeout(300)
def test_desktop_native_policy_checkpoint_and_profile(tmp_path, monkeypatch):
    denied = []
    sleeping = threading.Event()
    events = []

    class Watcher(Plugin):
        name = "desktop_watcher"

        def on_turn(self, context):
            events.append(context.event.name)

    watcher = Watcher()
    watcher.bind(HookPoint.EVENT, watcher.on_turn, event_name="turn_end")

    def policy(event):
        if event.path and Path(event.path).name == "touch":
            denied.append(event.path)
            return False, "blocked by the integration policy"
        if event.path and Path(event.path).name == "sleep":
            sleeping.set()
        return True

    def reply(index, _request):
        if index == 0:
            return run_tool(
                "bash",
                {"command": "printf allowed > marker; touch denied; sleep 2; uname -s"},
                "desktop-tool",
            )
        return say("DESKTOP_OK")

    model = ScriptedModel(reply)
    monkeypatch.setattr(llm_handler_server.agllm, "for_config", lambda _config: model)
    agent = Agent(agconfig=_config(tmp_path, "auto"))
    try:
        with agprof.session(tmp_path / "profile", sample_hz=4, sample_gpu=False):
            skill = agskill(
                "desktop_policy",
                "Use the requested terminal tool.",
                policy=agpolicy(syscall_hooks={"execve": policy}),
                plugins=[watcher],
            )
            result = agent.run(skill, agdata(), max_turns=4)
            assert sleeping.wait(120)
            agent.pause()
            assert agent._last_control_receipt["rpc_acknowledged"]
            assert result.is_pending()
            agent.resume()
            result.wait(timeout=120)
            assert result.to_dict() == {"result": "DESKTOP_OK"}
            assert denied and len(model.requests) >= 2
            assert events == ["turn_end", "turn_end"]
            assert agent.sandbox.read_file("/workspace/marker") == "allowed"
            assert agent.sandbox.exec("test ! -e /workspace/denied")[1] == 0
        guest = [
            row
            for row in agprof.summary_metrics()["sandbox_metrics"]
            if row.get("source") == "linux_guest_cgroup"
        ]
        assert len(guest) == 1
        assert guest[0]["cpu_time_seconds"] > 0
        assert guest[0]["memory_peak_mb"] > 0

        sandbox = agent.sandbox
        sandbox.update_limits(cpus=0.5, memory="512m")
        assert sandbox.exec("grep '^50000 100000$' /sys/fs/cgroup/cpu.max")[1] == 0
        checkpoint = sandbox.checkpoint()
        try:
            sandbox.write_file("/workspace/marker", "changed")
            sandbox.restore(checkpoint)
            assert sandbox.read_file("/workspace/marker") == "allowed"
        finally:
            sandbox.delete_checkpoint(checkpoint)
    finally:
        if agent.sandbox is not None:
            agent.sandbox.destroy()


@pytest.mark.timeout(180)
def test_desktop_managed_codex_uses_linux_harness(tmp_path, monkeypatch):
    model = ScriptedModel(lambda _index, _request: say("DESKTOP_CODEX_OK"))
    monkeypatch.setattr(llm_handler_server.agllm, "for_config", lambda _config: model)
    agent = Agent(agconfig=_config(tmp_path, "docker"), harness="codex")
    try:
        skill = agskill("desktop_codex", "Reply DESKTOP_CODEX_OK.")
        result = agent.run(skill, agdata(), max_turns=4)
        result.wait(timeout=120)
        assert result.to_dict() == {"result": "DESKTOP_CODEX_OK"}
        assert model.requests
    finally:
        if agent.sandbox is not None:
            agent.sandbox.destroy()


@pytest.mark.timeout(180)
def test_desktop_cancels_a_running_native_tool(tmp_path, monkeypatch):
    tool_started = threading.Event()

    def policy(event):
        if event.path and Path(event.path).name == "sleep":
            tool_started.set()
        return True

    model = ScriptedModel(
        lambda index, _request: (
            run_tool("bash", {"command": "sleep 60"}, "desktop-cancel")
            if index == 0
            else say("SHOULD_NOT_FINISH")
        )
    )
    monkeypatch.setattr(llm_handler_server.agllm, "for_config", lambda _config: model)
    agent = Agent(agconfig=_config(tmp_path, "docker"))
    try:
        skill = agskill(
            "desktop_cancel", "Use the terminal.", policy=agpolicy(syscall_hooks={"execve": policy})
        )
        result = agent.run(skill, agdata(), max_turns=4)
        assert tool_started.wait(120)
        agent.cancel(result)
        result.wait(timeout=20)
        assert "cancel" in result.to_dict().get("error", "").lower()
        assert len(model.requests) == 1
    finally:
        if agent.sandbox is not None:
            agent.sandbox.destroy()

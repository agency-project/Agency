"""Run the native harness through the public API with an explicit host workspace."""

from pathlib import Path

from agency import Agent, agconfig, agdata, agfile, agskill
from agency.configs.agconfig import agentconfig, llmconfig, sandboxconfig
from agency.engine.host_servers import llm_handler_server
from tests.plugins.end_to_end.real_run import ScriptedModel, run_tool, say


def test_managed_host_uses_real_workspace_and_agent_scratch(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace with spaces"
    workspace.mkdir()
    monkeypatch.setenv("AGENCY_PROFILE", "0")

    def reply(index, request):
        if index == 0:
            assert "/workspace/inputs/" not in str(request)
            return run_tool("bash", {"command": "printf 'host output' > result.txt"}, "call-1")
        return say("DONE")

    model = ScriptedModel(reply)
    monkeypatch.setattr(llm_handler_server.agllm, "for_config", lambda _config: model)
    config = agconfig(
        agentconfig(log_dir=str(tmp_path / "logs")),
        sandboxconfig(backend="host", host_workspace=str(workspace)),
        llmconfig(provider="mock", model="scripted-model", context_limit=200_000),
    )
    before = Path.cwd()
    agent = Agent(agconfig=config)
    try:
        skill = agskill("host_workspace", "Do the work.", input_schema=agdata(text=agfile))
        output = agent.run(skill, agdata(text="sample input"), max_turns=4)
        output.wait(timeout=40)
        assert len(model.requests) >= 2
        assert (workspace / "result.txt").read_text() == "host output"
        assert Path.cwd() == before
    finally:
        if agent.sandbox is not None:
            agent.sandbox.destroy()

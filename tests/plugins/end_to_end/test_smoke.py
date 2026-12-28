"""One plugin through one real run: the path every other end-to-end test relies on."""

from __future__ import annotations

import pytest

from agency.plugin_infra import HookPoint, Plugin
from tests.plugins.end_to_end.real_run import (
    FINAL_ANSWER,
    ScriptedModel,
    logged_events,
    make_skill,
    real_agent,
    run_to_completion,
    run_tool,
    say,
    tool_result_for,
)


class Watcher(Plugin):
    name = "watcher"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seen: "list[str]" = []
        for event_name in ("agent_start", "step_start", "turn_start", "turn_end", "agent_end"):
            self.bind(HookPoint.EVENT, self._on, event_name=event_name)

    def _on(self, context):
        self.seen.append(context.event.name)


@pytest.mark.timeout(420)
def test_a_plugin_sees_a_real_run_with_a_real_tool_call(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    model = ScriptedModel(
        lambda index, request: (
            run_tool("bash", {"command": "echo from the sandbox"}, "call_1")
            if index == 0
            else say(FINAL_ANSWER)
        )
    )
    watcher = Watcher()
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        result = run_to_completion(agent, make_skill(plugins=[watcher]))
        assert result.to_dict() == {"answer": FINAL_ANSWER}
        assert "from the sandbox" in tool_result_for(model.requests[1], "call_1")
        assert watcher.seen[0] == "agent_start" and watcher.seen[-1] == "agent_end"
        assert watcher.seen.count("turn_start") == 2 == watcher.seen.count("turn_end")
        assert logged_events(agent, "agent_state")

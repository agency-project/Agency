"""Plugins changed while a real run is in progress: through ``agent.plugins`` and through the
control server over its Unix socket, with the run held at a model request so a change lands at a
known point. The run is the product's own, as in the other end-to-end tests; only the model is
scripted."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import httpx
import pytest

from agency.plugin_infra import PluginSpec
from agency.utils.agutil import agharness_llm_gateway_dir
from tests.plugins.end_to_end.real_run import (
    FINAL_ANSWER,
    WAIT_SECONDS,
    ScriptedModel,
    logged_events,
    make_skill,
    real_agent,
    run_to_completion,
    run_tool,
    say,
    tool_result_for,
)
from tests.plugins.end_to_end.real_run_plugins import (
    AgentRunCounter,
    PatchToolOutput,
    RewriteCommand,
    finish_run,
    reference,
    result_json,
    sequence,
    start_run,
)

pytestmark = pytest.mark.timeout(420)

TOKEN_HEADER = "X-Agency-Plugin-Token"


def bash_call(command: str, call_id: str):
    return run_tool("bash", {"command": command}, call_id)


def hold_at(model: ScriptedModel, index: int) -> None:
    """Wait until request *index* is in the model, held."""
    assert model.arrived(index).wait(timeout=WAIT_SECONDS), f"request {index} never arrived"


def patch_spec(instance_name: str, marker: str) -> PluginSpec:
    return PluginSpec(
        name=reference("PatchToolOutput"),
        options={"marker": marker},
        instance_name=instance_name,
    )


def result_text(model: ScriptedModel, request_index: int, call_id: str) -> str:
    return tool_result_for(model.requests[request_index], call_id)


# -- agent.plugins during a run ---------------------------------------------------------------


def test_a_plugin_is_added_replaced_and_removed_in_the_run_in_progress(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    model = ScriptedModel(
        sequence(
            bash_call("echo r0", "call_0"),
            bash_call("echo r1", "call_1"),
            bash_call("echo r2", "call_2"),
            bash_call("echo r3", "call_3"),
            bash_call("echo r4", "call_4"),
        )
    )
    for index in (1, 3, 4):
        model.hold(index)
    with real_agent(
        tmp_path, monkeypatch, product_sandbox, golden_image, model, dynamic_updates=True
    ) as agent:
        assert agent.plugins.names() == {
            "running": False,
            "applied_to_run": False,
            "persisted": False,
            "active": [],
            "configured": [],
            "options": {},
        }
        handle = start_run(agent, make_skill())

        hold_at(model, 1)
        assert agent.plugins.names()["running"] is True
        assert agent.plugins.names()["active"] == []
        added = agent.plugins.add(patch_spec("patch_a", "A:"), scope="run")
        assert added["applied_to_run"] is True and added["persisted"] is False
        assert added["active"] == ["patch_a"] and added["configured"] == []
        model.release(1)

        hold_at(model, 3)
        replaced = agent.plugins.replace("patch_a", patch_spec("patch_a", "B:"), scope="run")
        assert replaced["applied_to_run"] is True and replaced["active"] == ["patch_a"]
        model.release(3)

        hold_at(model, 4)
        removed = agent.plugins.remove("patch_a", scope="run", withdraw_patches=True)
        assert removed["applied_to_run"] is True and removed["active"] == []
        model.release(4)

        assert finish_run(handle).to_dict() == {"answer": FINAL_ANSWER}

        assert result_json(result_text(model, 1, "call_0"))["output"] == "r0\n"
        assert result_text(model, 2, "call_1").startswith("A:")
        assert result_text(model, 3, "call_2").startswith("A:")
        assert result_text(model, 4, "call_3").startswith("B:")
        assert result_json(result_text(model, 5, "call_4"))["output"] == "r4\n"

        assert [e["plugin"] for e in logged_events(agent, "plugin_added")] == ["patch_a"]
        assert [e["plugin"] for e in logged_events(agent, "plugin_replaced")] == ["patch_a"]
        removals = logged_events(agent, "plugin_removed")
        assert [e["plugin"] for e in removals] == ["patch_a"]

        assert agent.plugins.names()["running"] is False
        assert agent.plugins.names()["active"] == []


def test_run_scope_changes_end_with_the_run_and_agent_scope_changes_last_across_runs(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    model = ScriptedModel(
        sequence(
            bash_call("echo c0", "call_c0"),
            bash_call("echo TARGET", "call_target"),
            say(FINAL_ANSWER),
            bash_call("echo TARGET", "call_second_run_target"),
        )
    )
    model.hold(1)
    counter = AgentRunCounter()
    run_scoped = PatchToolOutput({"marker": "RUN-SCOPE:"}, instance_name="run_scoped")
    agent_scoped = RewriteCommand(
        {"old": "TARGET", "new": "agent_scope_applied"}, instance_name="agent_scoped"
    )
    with real_agent(
        tmp_path,
        monkeypatch,
        product_sandbox,
        golden_image,
        model,
        dynamic_updates=True,
        specs=[counter],
    ) as agent:
        first = start_run(agent, make_skill())
        hold_at(model, 1)
        agent.plugins.add(run_scoped, scope="run")
        state = agent.plugins.add(agent_scoped, scope="agent")
        assert state["applied_to_run"] is True and state["persisted"] is True
        assert state["active"] == ["agent_run_counter", "run_scoped", "agent_scoped"]
        assert state["configured"] == ["agent_run_counter", "agent_scoped"]
        model.release(1)
        assert finish_run(first).to_dict() == {"answer": FINAL_ANSWER}

        assert agent.plugins.names()["running"] is False
        assert agent.plugins.names()["configured"] == ["agent_run_counter", "agent_scoped"]
        assert result_text(model, 2, "call_target").startswith("RUN-SCOPE:")
        assert len(run_scoped.originals) >= 1
        assert any("agent_scope_applied" in original for original in run_scoped.originals)
        run_scoped_offers = len(run_scoped.originals)

        # The second run is another engine: the agent-scope plugin is in it, the run-scope one
        # is not, and the agent-scope counter goes on from the first run.
        second = run_to_completion(agent, make_skill())
        assert second.to_dict() == {"answer": FINAL_ANSWER}
        assert result_json(result_text(model, 4, "call_second_run_target")) == {
            "output": "agent_scope_applied\n",
            "returncode": 0,
        }
        assert len(run_scoped.originals) == run_scoped_offers
        assert agent_scoped.seen.count("echo TARGET") == 2

        assert [start["agent_runs_total"] for start in counter.starts] == [1, 2]
        assert [start["turns_in_this_run"] for start in counter.starts] == [0, 0]

        # A change with scope agent and no run in progress waits for the next run.
        assert agent.plugins.remove("agent_scoped")["configured"] == ["agent_run_counter"]
        with pytest.raises(Exception, match="no run that takes plugin changes"):
            agent.plugins.remove("agent_run_counter", scope="run")


# -- the control server -----------------------------------------------------------------------


def socket_probe_command(socket_path: str) -> str:
    return (
        f"test -e {socket_path} && echo socket_visible || echo socket_not_visible; "
        f"python3 -c \"import socket; s = socket.socket(socket.AF_UNIX); s.connect('{socket_path}')\" "
        "2>/dev/null && echo connected || echo not_connected; "
        f"find / -path /proc -prune -o -name '{os.path.basename(socket_path)}*' -print 2>/dev/null; "
        "echo done"
    )


def test_the_control_server_changes_plugins_of_a_run_in_progress_and_is_closed_to_the_sandbox(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    paths: "dict[str, str]" = {}
    model = ScriptedModel(
        sequence(
            lambda _request: bash_call(socket_probe_command(paths["socket"]), "call_probe"),
            bash_call("echo r1", "call_1"),
            bash_call("echo r2", "call_2"),
            bash_call("echo r3", "call_3"),
        )
    )
    for index in (2, 3, 4):
        model.hold(index)
    with real_agent(
        tmp_path, monkeypatch, product_sandbox, golden_image, model, server_enabled=True
    ) as agent:
        server = agent.plugin_server
        assert server is not None and server.running
        socket_path, token = server.uds_path, server.token
        paths["socket"] = socket_path

        assert stat.S_IMODE(os.stat(socket_path).st_mode) == 0o600
        assert stat.S_IMODE(os.stat(f"{socket_path}.token").st_mode) == 0o600
        assert stat.S_IMODE(os.stat(Path(socket_path).parent).st_mode) == 0o700
        assert Path(f"{socket_path}.token").read_text() == token
        gateway = agharness_llm_gateway_dir().resolve()
        assert gateway not in Path(socket_path).resolve().parents
        assert Path(socket_path).resolve().parent != gateway
        assert [e["uds_path"] for e in logged_events(agent, "plugin_server_started")] == [
            socket_path
        ]

        client = httpx.Client(
            transport=httpx.HTTPTransport(uds=socket_path),
            base_url="http://plugin-control-server",
            headers={TOKEN_HEADER: token},
        )
        unauthenticated = httpx.Client(
            transport=httpx.HTTPTransport(uds=socket_path),
            base_url="http://plugin-control-server",
        )
        wrong_token = httpx.Client(
            transport=httpx.HTTPTransport(uds=socket_path),
            base_url="http://plugin-control-server",
            headers={TOKEN_HEADER: token[::-1]},
        )

        def add(client, marker, instance_name="http_patch", scope="run"):
            return client.post(
                "/plugins/add",
                json={
                    "reference": {
                        "name": reference("PatchToolOutput"),
                        "options": {"marker": marker},
                    },
                    "instance_name": instance_name,
                    "scope": scope,
                },
            )

        handle = start_run(agent, make_skill())
        hold_at(model, 2)

        listing = client.get("/plugins")
        assert listing.status_code == 200
        assert listing.json()["running"] is True and listing.json()["active"] == []

        for rejected in (unauthenticated, wrong_token):
            assert rejected.get("/plugins").status_code == 401
            assert add(rejected, "REJECTED:").status_code == 401
            assert (
                rejected.post(
                    "/plugins/remove", json={"instance_name": "http_patch", "scope": "run"}
                ).status_code
                == 401
            )
        assert client.get("/plugins").json()["active"] == []

        added = add(client, "HTTP-A:")
        assert added.status_code == 200, added.text
        assert added.json()["active"] == ["http_patch"] and added.json()["applied_to_run"] is True
        assert add(client, "HTTP-A:").status_code == 409
        assert (
            client.post(
                "/plugins/remove", json={"instance_name": "no_such_plugin", "scope": "run"}
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/plugins/add", json={"reference": "no.such.module:Plugin", "scope": "run"}
            ).status_code
            == 422
        )
        assert client.get("/plugins").json()["active"] == ["http_patch"]
        model.release(2)

        hold_at(model, 3)
        replaced = client.post(
            "/plugins/replace",
            json={
                "instance_name": "http_patch",
                "reference": {
                    "name": reference("PatchToolOutput"),
                    "options": {"marker": "HTTP-B:"},
                },
                "scope": "run",
            },
        )
        assert replaced.status_code == 200, replaced.text
        assert replaced.json()["active"] == ["http_patch"]
        model.release(3)

        hold_at(model, 4)
        removed = client.post(
            "/plugins/remove", json={"instance_name": "http_patch", "scope": "run"}
        )
        assert removed.status_code == 200, removed.text
        assert removed.json()["active"] == []
        model.release(4)

        assert finish_run(handle).to_dict() == {"answer": FINAL_ANSWER}

        probe = result_json(result_text(model, 1, "call_probe"))["output"].splitlines()
        assert probe == ["socket_not_visible", "not_connected", "done"], probe
        assert result_json(result_text(model, 2, "call_1"))["output"] == "r1\n"
        assert result_text(model, 3, "call_2").startswith("HTTP-A:")
        assert result_text(model, 4, "call_3").startswith("HTTP-B:")

        assert client.get("/plugins").json() == {
            "running": False,
            "applied_to_run": False,
            "persisted": False,
            "active": [],
            "configured": [],
            "options": {},
        }
        assert add(client, "NO-RUN:", scope="run").status_code == 409
        persisted = add(client, "NEXT-RUN:", instance_name="persisted_patch", scope="agent")
        assert persisted.status_code == 200 and persisted.json()["configured"] == [
            "persisted_patch"
        ]
        assert [e["plugin"] for e in logged_events(agent, "plugin_added")] == ["http_patch"]

        for opened in (client, unauthenticated, wrong_token):
            opened.close()


# -- plugins by file --------------------------------------------------------------------------

PLUGIN_FILE = """\
from agency.plugin_infra import Plugin, tool_output

from ._file_plugin_helper import MARKER


class FilePatch(Plugin):
    name = "file_patch"

    @tool_output()
    def patch(self, context):
        context.replace_text(f"{MARKER} {context.original_text[:30]}")
"""


def test_a_plugin_added_by_file_with_a_sibling_import_is_hot_replaced_by_the_changed_file(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    plugin_directory = tmp_path / "plugin_files"
    plugin_directory.mkdir()
    plugin_file = plugin_directory / "file_plugin.py"
    helper_file = plugin_directory / "_file_plugin_helper.py"
    plugin_file.write_text(PLUGIN_FILE)
    helper_file.write_text('MARKER = "FILE-ONE:"\n')
    file_reference = f"{plugin_file}:FilePatch"

    model = ScriptedModel(
        sequence(
            bash_call("echo r0", "call_0"),
            bash_call("echo r1", "call_1"),
            bash_call("echo r2", "call_2"),
            bash_call("echo r3", "call_3"),
        )
    )
    model.hold(1)
    model.hold(3)
    with real_agent(
        tmp_path, monkeypatch, product_sandbox, golden_image, model, dynamic_updates=True
    ) as agent:
        handle = start_run(agent, make_skill())

        hold_at(model, 1)
        added = agent.plugins.add(file_reference, scope="run")
        assert added["active"] == ["file_patch"]
        model.release(1)

        hold_at(model, 3)
        helper_file.write_text('MARKER = "FILE-TWO:"\n')
        replaced = agent.plugins.replace("file_patch", file_reference, scope="run")
        assert replaced["active"] == ["file_patch"]
        model.release(3)

        assert finish_run(handle).to_dict() == {"answer": FINAL_ANSWER}
        assert result_json(result_text(model, 1, "call_0"))["output"] == "r0\n"
        assert result_text(model, 2, "call_1").startswith("FILE-ONE:")
        assert result_text(model, 3, "call_2").startswith("FILE-ONE:")
        assert result_text(model, 4, "call_3").startswith("FILE-TWO:")
        assert [e["plugin"] for e in logged_events(agent, "plugin_added")] == ["file_patch"]
        assert [e["plugin"] for e in logged_events(agent, "plugin_replaced")] == ["file_patch"]

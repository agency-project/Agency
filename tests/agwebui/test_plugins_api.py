"""The plugins view's backend against a real agent, its real data log and its real plugin control
server over a real Unix socket. Nothing is faked between the webui routes and the controller."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agency.agent import agent
from agency.configs.agconfig import agconfig, agentconfig, llmconfig, sandboxconfig
from agency.engine.plugin_server import TOKEN_HEADER
from agency.observability.agwebui.plugins_api import (
    CONTROL_SERVER_TOKEN_HEADER,
    KEPT_PATCHES_OF_LARGE_ENTRY,
    MAXIMUM_ENTRY_CHARACTERS,
    create_router,
    locate_control_server,
)
from agency.plugin_infra import PluginRegistry
from tests.plugin_infra.sample_plugins import MarkerPlugin
from tests.plugin_infra.test_plugin_controller import start_run

TOKEN = "never-in-a-response"

PLUGIN_FILE_SOURCE = '''
"""Plugins the webui tests turn on."""

from dataclasses import dataclass

from agency.plugin_infra import Plugin


@dataclass
class TaggerOptions:
    tag: str = "default"
    """The tag it adds."""


class Tagger(Plugin):
    """Adds a tag."""

    name = "tagger"
    display_name = "Tag Adder"
    options_type = TaggerOptions


class Other(Plugin):
    name = "other_plugin"
'''


@pytest.fixture
def plugins_directory(tmp_path):
    directory = tmp_path / "available_plugins"
    directory.mkdir()
    (directory / "plugin_tagging.py").write_text(PLUGIN_FILE_SOURCE)
    return directory


def make_agent(tmp_path, **plugin_settings):
    sandbox = MagicMock()
    sandbox._lock = threading.RLock()
    config = agconfig(
        agentconfig(log_dir=str(tmp_path / "logs")),
        llmconfig(provider="mock", api_key="k", model=""),
        sandboxconfig(backend="docker", gpu_passthrough=False),
    )
    config.plugin.update(**plugin_settings)
    return agent(agconfig=config, sandbox=sandbox)


@pytest.fixture
def served_agent(tmp_path):
    ag = make_agent(tmp_path, server_enabled=True, server_token=TOKEN)
    ag.data_logger.flush()
    yield ag
    if ag.plugin_server is not None:
        ag.plugin_server.stop()


@pytest.fixture
def silent_agent(tmp_path):
    return make_agent(tmp_path / "silent")


def client_for(plugins_directory, *agents):
    known = {ag.agname: str(ag.data_logger.db_path) for ag in agents}
    app = FastAPI()
    app.include_router(create_router(lambda: known, lambda: plugins_directory))
    return TestClient(app, client=("127.0.0.1", 50000), base_url="http://127.0.0.1")


@pytest.fixture
def client(served_agent, plugins_directory):
    with client_for(plugins_directory, served_agent) as client:
        yield client


def url(ag, suffix=""):
    return f"/api/plugins/agents/{ag.agname}{suffix}"


def tagger_reference(plugins_directory):
    return f"{(plugins_directory / 'plugin_tagging.py').resolve()}:Tagger"


def names_on(client, ag):
    state = client.get(url(ag)).json()
    return {plugin["name"] for plugin in state["available"] if plugin["enabled"]}


# -- what is available -----------------------------------------------------------------------


def test_available_plugins_are_the_plugins_found_in_the_directory(client, plugins_directory):
    body = client.get("/api/plugins/available").json()
    assert body["directory"] == str(plugins_directory)
    assert [plugin["name"] for plugin in body["plugins"]] == ["other_plugin", "tagger"]
    tagger = body["plugins"][1]
    assert tagger["reference"] == tagger_reference(plugins_directory)
    assert tagger["summary"] == "Adds a tag."
    assert tagger["display_name"] == "Tag Adder"
    assert body["plugins"][0]["display_name"] == "other_plugin"
    assert tagger["options"][0]["name"] == "tag" and tagger["options"][0]["default"] == "default"


def test_the_agent_list_says_which_agents_have_a_control_server(
    served_agent, silent_agent, plugins_directory
):
    with client_for(plugins_directory, served_agent, silent_agent) as client:
        agents = client.get("/api/plugins/agents").json()["agents"]
    assert {a["agname"]: a["control_server"] for a in agents} == {
        served_agent.agname: "available",
        silent_agent.agname: "not_enabled",
    }


def test_an_unknown_agent_is_not_found(client):
    for response in (
        client.get("/api/plugins/agents/nobody"),
        client.get("/api/plugins/agents/nobody/logs"),
        client.post("/api/plugins/agents/nobody/remove", json={"instance_name": "x"}),
    ):
        assert response.status_code == 404


# -- turning plugins on and off through the control server ---------------------------------


def test_every_available_plugin_starts_off_and_the_control_server_is_reachable(
    client, served_agent
):
    state = client.get(url(served_agent)).json()
    assert state["control_server"] == {"state": "available", "message": ""}
    assert state["running"] is False and state["active"] == [] and state["configured"] == []
    assert [plugin["enabled"] for plugin in state["available"]] == [False, False]


def test_turning_a_plugin_on_adds_it_to_the_agents_configuration(
    client, served_agent, plugins_directory
):
    body = client.post(
        url(served_agent, "/add"),
        json={"plugin": tagger_reference(plugins_directory), "options": {"tag": "blue"}},
    )
    assert body.status_code == 200
    assert body.json()["persisted"] is True and body.json()["configured"] == ["tagger"]
    assert names_on(client, served_agent) == {"tagger"}
    spec = served_agent.agconfig.plugin.specs[0]
    assert spec.name == tagger_reference(plugins_directory)
    assert spec.options == {"tag": "blue"}


def test_turning_a_plugin_off_removes_it(client, served_agent, plugins_directory):
    reference = tagger_reference(plugins_directory)
    client.post(url(served_agent, "/add"), json={"plugin": reference})
    response = client.post(url(served_agent, "/remove"), json={"instance_name": "tagger"})
    assert response.status_code == 200 and response.json()["configured"] == []
    assert names_on(client, served_agent) == set()
    assert served_agent.agconfig.plugin.specs == []


def test_a_change_to_the_run_in_progress_reaches_its_runtime(
    client, served_agent, plugins_directory
):
    runtime = start_run(served_agent, PluginRegistry(), [MarkerPlugin()])
    reference = tagger_reference(plugins_directory)
    added = client.post(url(served_agent, "/add"), json={"plugin": reference, "scope": "run"})
    assert added.status_code == 200 and added.json()["applied_to_run"] is True
    assert runtime.plugin_names() == ["sample_marker", "tagger"]
    state = client.get(url(served_agent)).json()
    assert state["running"] is True and state["active"] == ["sample_marker", "tagger"]
    plugin = next(p for p in state["available"] if p["name"] == "tagger")
    assert plugin["enabled_in_run"] is True and plugin["enabled_in_configuration"] is False
    client.post(url(served_agent, "/remove"), json={"instance_name": "tagger", "scope": "run"})
    assert runtime.plugin_names() == ["sample_marker"]


def test_a_plugin_that_is_on_but_not_available_is_listed_so_it_can_be_turned_off(
    client, served_agent
):
    served_agent.plugins.add("tests.plugin_infra.sample_plugins:MarkerPlugin")
    state = client.get(url(served_agent)).json()
    assert state["configured"] == ["sample_marker"]
    assert all(not plugin["enabled"] for plugin in state["available"])
    assert (
        client.post(
            url(served_agent, "/remove"), json={"instance_name": "sample_marker"}
        ).status_code
        == 200
    )


def test_replacing_a_plugin_changes_its_options(client, served_agent, plugins_directory):
    reference = tagger_reference(plugins_directory)
    client.post(url(served_agent, "/add"), json={"plugin": reference, "options": {"tag": "a"}})
    response = client.post(
        url(served_agent, "/replace"),
        json={"instance_name": "tagger", "plugin": reference, "options": {"tag": "b"}},
    )
    assert response.status_code == 200
    assert served_agent.agconfig.plugin.specs[0].options == {"tag": "b"}


# -- what the control server refuses ---------------------------------------------------------


@pytest.mark.parametrize(
    "request_body, status, fragment",
    [
        ({"plugin": "REFERENCE", "scope": "run"}, 409, "no run that takes plugin changes"),
        ({"plugin": "REFERENCE", "options": {"unknown_option": 1}}, 422, "unknown_option"),
    ],
)
def test_a_refusal_keeps_its_status_and_message(
    client, served_agent, plugins_directory, request_body, status, fragment
):
    request_body = {**request_body, "plugin": tagger_reference(plugins_directory)}
    response = client.post(url(served_agent, "/add"), json=request_body)
    assert response.status_code == status
    assert fragment in response.json()["error"]
    assert served_agent.agconfig.plugin.specs == []


def test_a_name_that_is_taken_is_a_conflict(client, served_agent, plugins_directory):
    reference = tagger_reference(plugins_directory)
    assert client.post(url(served_agent, "/add"), json={"plugin": reference}).status_code == 200
    again = client.post(url(served_agent, "/add"), json={"plugin": reference})
    assert again.status_code == 409 and "already" in again.json()["error"]


def test_turning_off_a_plugin_that_is_not_on_is_not_found(client, served_agent):
    response = client.post(url(served_agent, "/remove"), json={"instance_name": "tagger"})
    assert response.status_code == 404 and "tagger" in response.json()["error"]


def test_a_plugin_outside_the_plugins_directory_is_never_sent_to_the_agent(
    client, served_agent, tmp_path
):
    outside = tmp_path / "outside.py"
    outside.write_text(PLUGIN_FILE_SOURCE)
    for reference in (
        f"{outside}:Tagger",
        "tests.plugin_infra.sample_plugins:MarkerPlugin",
        "os:system",
    ):
        response = client.post(url(served_agent, "/add"), json={"plugin": reference})
        assert response.status_code == 422
    replaced = client.post(
        url(served_agent, "/replace"),
        json={"instance_name": "tagger", "plugin": f"{outside}:Tagger"},
    )
    assert replaced.status_code == 422
    assert served_agent.agconfig.plugin.specs == []


def test_a_request_with_an_unknown_field_is_rejected(client, served_agent, plugins_directory):
    response = client.post(
        url(served_agent, "/add"),
        json={"plugin": tagger_reference(plugins_directory), "reference": "os:system"},
    )
    assert response.status_code == 422


def test_a_wrong_token_in_the_token_file_is_reported_as_unauthorized(
    client, served_agent, plugins_directory
):
    token_file = Path(f"{served_agent.plugin_server.uds_path}.token")
    token_file.write_text("someone-elses-token")
    state = client.get(url(served_agent)).json()
    assert state["control_server"]["state"] == "refused"
    assert "token" in state["control_server"]["message"]
    response = client.post(
        url(served_agent, "/add"), json={"plugin": tagger_reference(plugins_directory)}
    )
    assert response.status_code == 401


# -- an agent whose control server cannot be used ---------------------------------------------


def test_an_agent_without_a_control_server_is_read_only(silent_agent, plugins_directory):
    with client_for(plugins_directory, silent_agent) as client:
        state = client.get(url(silent_agent)).json()
        assert state["control_server"]["state"] == "not_enabled"
        assert "server_enabled" in state["control_server"]["message"]
        assert [plugin["enabled"] for plugin in state["available"]] == [False, False]
        response = client.post(
            url(silent_agent, "/add"), json={"plugin": tagger_reference(plugins_directory)}
        )
    assert response.status_code == 409 and response.json()["control_server"] == "not_enabled"


def test_a_stopped_control_server_is_reported_as_stopped(client, served_agent, plugins_directory):
    served_agent.plugin_server.stop()
    state = client.get(url(served_agent)).json()
    assert state["control_server"]["state"] == "stopped"
    response = client.post(
        url(served_agent, "/add"), json={"plugin": tagger_reference(plugins_directory)}
    )
    assert response.status_code == 409 and response.json()["control_server"] == "stopped"


def test_a_socket_others_can_use_is_not_trusted(client, served_agent, plugins_directory):
    os.chmod(served_agent.plugin_server.uds_path, 0o660)
    assert client.get(url(served_agent)).json()["control_server"]["state"] == "untrusted"
    os.chmod(served_agent.plugin_server.uds_path, 0o600)
    os.chmod(f"{served_agent.plugin_server.uds_path}.token", 0o644)
    assert client.get(url(served_agent)).json()["control_server"]["state"] == "untrusted"


def test_a_log_that_names_another_token_file_is_not_trusted(served_agent):
    uds_path = served_agent.plugin_server.uds_path
    served_agent.data_logger.record_event(
        type="plugin_server_started",
        payload={"uds_path": uds_path, "token_file": "/etc/passwd"},
        flush=True,
    )
    assert locate_control_server(served_agent.data_logger.db_path).state == "untrusted"
    served_agent.data_logger.record_event(
        type="plugin_server_started",
        payload={"uds_path": "relative.sock", "token_file": "relative.sock.token"},
        flush=True,
    )
    assert locate_control_server(served_agent.data_logger.db_path).state == "untrusted"


def test_the_newest_control_server_of_an_agent_is_the_one_used(served_agent):
    config = served_agent.get_config_copy()
    old_path = served_agent.plugin_server.uds_path
    config.plugin.server_uds_path = old_path + "x"
    served_agent.change_config(config)
    served_agent.data_logger.flush()
    location = locate_control_server(served_agent.data_logger.db_path)
    assert location.state == "available" and location.uds_path == old_path + "x"


def test_the_token_is_never_in_a_response_and_the_header_is_the_servers(
    client, served_agent, plugins_directory
):
    assert CONTROL_SERVER_TOKEN_HEADER == TOKEN_HEADER
    bodies = [
        client.get("/api/plugins/available").text,
        client.get("/api/plugins/agents").text,
        client.get(url(served_agent)).text,
        client.get(url(served_agent, "/logs")).text,
        client.post(
            url(served_agent, "/add"), json={"plugin": tagger_reference(plugins_directory)}
        ).text,
        client.post(url(served_agent, "/remove"), json={"instance_name": "missing"}).text,
    ]
    assert all(TOKEN not in body for body in bodies)


# -- logs ------------------------------------------------------------------------------------


def record(ag, type, payload):
    ag.data_logger.record_event(type=type, payload=payload, print_to_terminal=False)


@pytest.fixture
def logged(served_agent):
    for number in range(6):
        record(
            served_agent,
            "plugin_applied",
            {
                "plugin": "alpha" if number % 2 == 0 else "beta",
                "handler": "alpha.handler",
                "point": "llm_egress",
                "details": {"number": number},
                "patches": [{"original": f"o{number}", "replacements": [f"r{number}"]}],
                "patch_count": 1,
            },
        )
    record(
        served_agent,
        "plugin_error",
        {"plugin": "alpha.handler", "point": "llm_egress", "error": "boom"},
    )
    record(served_agent, "plugin_added", {"plugin": "beta", "plugin_type": "T", "position": 1})
    record(served_agent, "agent_state", {"state": "idle"})
    served_agent.data_logger.flush()
    return served_agent


def test_logs_are_plugin_rows_newest_first_with_their_fields(client, logged):
    page = client.get(url(logged, "/logs")).json()
    assert [entry["type"] for entry in page["entries"]] == [
        "plugin_added",
        "plugin_error",
        *["plugin_applied"] * 6,
    ]
    assert page["next_before"] is None and page["plugins"] == ["alpha", "beta"]
    newest_applied = page["entries"][2]
    assert newest_applied["plugin"] == "beta"
    assert newest_applied["payload"]["details"] == {"number": 5}
    assert newest_applied["payload"]["patches"] == [{"original": "o5", "replacements": ["r5"]}]
    ids = [entry["id"] for entry in page["entries"]]
    assert ids == sorted(ids, reverse=True)


def test_logs_come_with_the_display_name_of_each_available_plugin(client, logged):
    page = client.get(url(logged, "/logs")).json()
    assert page["display_names"] == {"other_plugin": "other_plugin", "tagger": "Tag Adder"}


def test_a_plugin_filter_keeps_its_rows_including_errors_named_by_handler(client, logged):
    alpha = client.get(url(logged, "/logs"), params={"plugin": "alpha"}).json()
    assert [entry["type"] for entry in alpha["entries"]] == [
        "plugin_error",
        *["plugin_applied"] * 3,
    ]
    assert {entry["plugin"] for entry in alpha["entries"]} == {"alpha"}
    beta = client.get(url(logged, "/logs"), params={"plugin": "beta"}).json()
    assert [entry["type"] for entry in beta["entries"]] == ["plugin_added", *["plugin_applied"] * 3]
    assert client.get(url(logged, "/logs"), params={"plugin": "alp"}).json()["entries"] == []


def test_logs_are_paged_by_a_cursor(client, logged):
    seen = []
    cursor = None
    pages = 0
    while True:
        params = {"limit": 3, **({"before": cursor} if cursor else {})}
        page = client.get(url(logged, "/logs"), params=params).json()
        seen += [entry["id"] for entry in page["entries"]]
        pages += 1
        cursor = page["next_before"]
        if cursor is None:
            break
    assert pages == 3 and len(seen) == 8 and len(set(seen)) == 8
    assert seen == sorted(seen, reverse=True)


def store_block(ag, digest, payload):
    import sqlite3

    connection = sqlite3.connect(str(ag.data_logger.db_path))
    try:
        connection.execute(
            "INSERT INTO message_block_lookup (hash, payload, timestamp) VALUES (?, ?, ?)",
            (digest, json.dumps(payload), 0.0),
        )
        connection.commit()
    finally:
        connection.close()


def test_a_row_with_patches_carries_a_diff_of_each_patch(client, served_agent):
    store_block(served_agent, "before", {"role": "tool", "type": "tool_result", "text": "a  \nb"})
    store_block(served_agent, "after", {"role": "tool", "type": "tool_result", "text": "a\nb"})
    record(
        served_agent,
        "plugin_applied",
        {
            "plugin": "alpha",
            "patches": [
                {"original_block_hash": "before", "replacement_block_hashes": ["after"]},
                {"original_block_hash": "before", "replacement_block_hashes": ["missing"]},
            ],
            "patch_count": 2,
        },
    )
    record(served_agent, "plugin_added", {"plugin": "alpha", "plugin_type": "T", "position": 0})
    served_agent.data_logger.flush()
    added, applied = client.get(url(served_agent, "/logs")).json()["entries"]
    assert "diffs" not in added
    first, second = applied["diffs"]
    assert (first["added"], first["removed"], first["block_type"]) == (1, 1, "tool_result")
    assert "unavailable" in second


def test_rows_asked_for_by_id_come_again_with_their_diffs_once_their_blocks_are_stored(
    client, served_agent
):
    waiting_patch = {"original_block_hash": "before", "replacement_block_hashes": ["after"]}
    record(served_agent, "plugin_applied", {"plugin": "alpha", "patches": [waiting_patch]})
    record(served_agent, "plugin_applied", {"plugin": "alpha", "point": "llm_egress"})
    served_agent.data_logger.flush()
    other, waiting = client.get(url(served_agent, "/logs")).json()["entries"]
    assert waiting["diffs"][0]["pending"] is True
    store_block(served_agent, "before", {"role": "tool", "type": "tool_result", "text": "a  \nb"})
    store_block(served_agent, "after", {"role": "tool", "type": "tool_result", "text": "a\nb"})
    page = client.get(url(served_agent, "/logs"), params={"ids": waiting["id"]}).json()
    assert [entry["id"] for entry in page["entries"]] == [waiting["id"]]
    (diff,) = page["entries"][0]["diffs"]
    assert (diff["added"], diff["removed"]) == (1, 1) and "pending" not in diff
    both = client.get(url(served_agent, "/logs"), params={"ids": f"{waiting['id']},{other['id']}"})
    assert [entry["id"] for entry in both.json()["entries"]] == [other["id"], waiting["id"]]


def test_ids_that_name_no_log_row_give_no_rows(client, logged):
    assert client.get(url(logged, "/logs"), params={"ids": "nothing,,else"}).json()["entries"] == []
    assert len(client.get(url(logged, "/logs"), params={"ids": ""}).json()["entries"]) == 8


def test_a_row_with_text_steps_carries_a_diff_of_each_step_and_not_the_texts(client, served_agent):
    text_steps = {
        "input": "a\nb\nc",
        "steps": [{"name": "first", "text": "a\nc"}, {"name": "second", "text": "a"}],
    }
    record(
        served_agent,
        "plugin_applied",
        {"plugin": "alpha", "details": {"tool": "Bash", "text_steps": text_steps}},
    )
    served_agent.data_logger.flush()
    (entry,) = client.get(url(served_agent, "/logs")).json()["entries"]
    assert entry["payload"]["details"] == {"tool": "Bash"}
    assert [(d["name"], d["removed"]) for d in entry["step_diffs"]] == [("first", 1), ("second", 1)]


def test_only_rows_newer_than_the_after_row_are_returned(client, logged):
    everything = client.get(url(logged, "/logs")).json()["entries"]
    newest_first_ids = [entry["id"] for entry in everything]
    after = newest_first_ids[3]
    newer = client.get(url(logged, "/logs"), params={"after": after}).json()
    assert [entry["id"] for entry in newer["entries"]] == newest_first_ids[:3]
    assert newer["next_before"] is None
    assert (
        client.get(url(logged, "/logs"), params={"after": newest_first_ids[0]}).json()["entries"]
        == []
    )


def test_rows_recorded_after_a_page_was_read_are_what_the_after_parameter_brings(client, logged):
    newest = client.get(url(logged, "/logs"), params={"limit": 1}).json()["entries"][0]["id"]
    record(logged, "plugin_applied", {"plugin": "gamma", "point": "llm_egress"})
    record(logged, "plugin_error", {"plugin": "gamma.handler", "error": "late"})
    logged.data_logger.flush()
    page = client.get(url(logged, "/logs"), params={"after": newest}).json()
    assert [(entry["type"], entry["plugin"]) for entry in page["entries"]] == [
        ("plugin_error", "gamma"),
        ("plugin_applied", "gamma"),
    ]
    assert "gamma" in page["plugins"]
    only_alpha = client.get(
        url(logged, "/logs"), params={"after": newest, "plugin": "alpha"}
    ).json()
    assert only_alpha["entries"] == []


def test_more_new_rows_than_a_page_hold_are_reported_with_a_cursor(client, logged):
    oldest = client.get(url(logged, "/logs")).json()["entries"][-1]["id"]
    page = client.get(url(logged, "/logs"), params={"after": oldest, "limit": 3}).json()
    assert len(page["entries"]) == 3
    assert page["next_before"] == page["entries"][-1]["id"]


def test_a_very_large_patch_list_keeps_its_first_patches_and_says_how_many_were_left_out(
    client, served_agent
):
    patches = [{"original": "x" * 200, "replacements": ["y" * 200]} for _ in range(400)]
    record(
        served_agent, "plugin_applied", {"plugin": "big", "patches": patches, "patch_count": 400}
    )
    served_agent.data_logger.flush()
    entry = client.get(url(served_agent, "/logs")).json()["entries"][0]
    assert len(json.dumps(entry["payload"])) < MAXIMUM_ENTRY_CHARACTERS
    assert len(entry["payload"]["patches"]) == KEPT_PATCHES_OF_LARGE_ENTRY
    assert entry["payload"]["patches_omitted"] == 400 - KEPT_PATCHES_OF_LARGE_ENTRY
    assert entry["payload"]["patch_count"] == 400


def test_rows_of_other_kinds_and_rows_without_a_plugin_are_not_logs(client, served_agent):
    record(served_agent, "agent_state", {"state": "running"})
    record(served_agent, "plugin_applied", {"details": {}})
    served_agent.data_logger.flush()
    page = client.get(url(served_agent, "/logs")).json()
    assert [entry["plugin"] for entry in page["entries"]] == [None]


def test_the_page_size_is_bounded(client, logged):
    assert len(client.get(url(logged, "/logs"), params={"limit": 1}).json()["entries"]) == 1
    assert len(client.get(url(logged, "/logs"), params={"limit": 0}).json()["entries"]) == 1
    assert len(client.get(url(logged, "/logs"), params={"limit": 100000}).json()["entries"]) == 8


# -- inside the webui server -------------------------------------------------------------------


@pytest.fixture
def webui(tmp_path):
    import agency.observability.agwebui.server as server
    from agency.configs.agconfig import dataloggerconfig
    from agency.observability.agdatalogger import agDataLogger

    saved = (server._run_dir, server._command_dir, server._plugins_directory)
    server._run_dir = tmp_path / "webui_run"
    server._command_dir = server._run_dir / "ui_commands"
    server._command_dir.mkdir(parents=True)
    with TestClient(server.app, client=("127.0.0.1", 50000), base_url="http://127.0.0.1") as client:
        yield client, server, (agDataLogger, agconfig, dataloggerconfig)
    server._run_dir, server._command_dir, server._plugins_directory = saved


def test_the_server_serves_the_plugins_page_and_routes_for_registered_agents(
    webui, served_agent, plugins_directory
):
    client, server, (logger_class, config_class, logger_config) = webui
    server._plugins_directory = plugins_directory
    registry = logger_class(
        config_class(logger_config(db_path=str(server._run_dir / "global_data.sqlite3")))
    )
    registry.start()
    registry.record_event(
        "agent_registered",
        {"db_path": str(served_agent.data_logger.db_path), "team": None},
        name=served_agent.agname,
        object="agent",
        update_latest_snapshot=True,
        print_to_terminal=False,
    )
    registry.stop()

    page = client.get("/plugins")
    assert page.status_code == 200 and b'src="/static/plugins.js"' in page.content
    assert page.headers["cache-control"] == "no-store"
    assert client.get("/static/plugins-model.js").status_code == 200
    agents = client.get("/api/plugins/agents").json()["agents"]
    assert agents == [{"agname": served_agent.agname, "control_server": "available"}]
    available = client.get("/api/plugins/available").json()
    assert available["directory"] == str(plugins_directory)
    added = client.post(
        f"/api/plugins/agents/{served_agent.agname}/add",
        json={"plugin": tagger_reference(plugins_directory)},
    )
    assert added.status_code == 200 and served_agent.agconfig.plugin.specs


def test_every_page_of_the_webui_links_to_the_plugins_view():
    static = Path(__file__).parents[2] / "agency/observability/agwebui/static"
    for name in ("investigator.html", "compare.html", "critical-path.html", "plugins.html"):
        assert 'href="/plugins"' in (static / name).read_text(), name
    assert 'href="/plugins"' in (static / "investigator.js").read_text()


def test_a_plugin_that_is_on_reports_its_option_values_and_replacing_it_changes_them(
    client, served_agent, plugins_directory
):
    reference = tagger_reference(plugins_directory)

    def values():
        state = client.get(url(served_agent)).json()
        return {plugin["name"]: plugin["values"] for plugin in state["available"]}

    assert values() == {"other_plugin": None, "tagger": None}
    client.post(url(served_agent, "/add"), json={"plugin": reference, "options": {"tag": "one"}})
    assert values()["tagger"] == {"tag": "one"}
    client.post(
        url(served_agent, "/replace"),
        json={"instance_name": "tagger", "plugin": reference, "options": {"tag": "two"}},
    )
    assert values()["tagger"] == {"tag": "two"}


def test_an_unknown_option_value_is_refused_with_no_run_in_progress(client, served_agent):
    plugins = Path(__file__).parents[2] / "plugins" / "cost_optimization"
    reference = f"{plugins / 'plugin_batched_tool_calls.py'}:BatchedToolCalls"
    served_agent.plugins.add({"name": reference, "options": {}})
    with pytest.raises(ValueError, match="placement"):
        served_agent.plugins.replace(
            "batched_tool_calls", {"name": reference, "options": {"placement": "nowhere"}}
        )
    assert served_agent.plugins.names()["options"]["batched_tool_calls"] == {}


# -- who may change plugins ----------------------------------------------------------------------


@pytest.mark.parametrize("route", ["add", "remove", "replace"])
@pytest.mark.parametrize(
    ("peer", "base_url"),
    [
        ("192.0.2.7", "http://192.0.2.1:7860"),
        ("192.0.2.7", "http://localhost:7860"),
        # A proxy on this machine, or a name a web page rebinds to it.
        ("127.0.0.1", "http://dashboard.example.com"),
    ],
)
def test_only_a_viewer_on_this_machine_may_change_plugins(
    served_agent, plugins_directory, route, peer, base_url
):
    served_agent.plugin_server._controller.add(MarkerPlugin(), scope="agent")
    before = served_agent.plugin_server._controller.names()
    bodies = {
        "add": {"plugin": tagger_reference(plugins_directory)},
        "remove": {"instance_name": "sample_marker"},
        "replace": {
            "instance_name": "sample_marker",
            "plugin": tagger_reference(plugins_directory),
        },
    }
    app = client_for(plugins_directory, served_agent).app
    with TestClient(app, client=(peer, 50000), base_url=base_url) as remote:
        response = remote.post(url(served_agent, f"/{route}"), json=bodies[route])
        assert response.status_code == 403
        assert "this machine" in response.json()["error"]
        assert remote.get(url(served_agent)).status_code == 200
    assert served_agent.plugin_server._controller.names() == before


@pytest.mark.parametrize(
    ("peer", "host"),
    [("127.0.0.1", "localhost:7860"), ("::1", "[::1]:7860"), ("127.0.0.1", "127.0.0.1")],
)
def test_a_viewer_on_this_machine_may_change_plugins(served_agent, plugins_directory, peer, host):
    app = client_for(plugins_directory, served_agent).app
    with TestClient(app, client=(peer, 50000)) as local:
        response = local.post(
            url(served_agent, "/add"),
            json={"plugin": tagger_reference(plugins_directory)},
            headers={"Host": host, "Origin": f"http://{host}"},
        )
        assert response.status_code == 200, response.text


@pytest.mark.parametrize(
    "headers",
    [
        {"Origin": "http://evil.example.com"},
        {"Origin": "null"},
        {"X-Forwarded-For": "192.0.2.7"},
        {"Host": ""},
    ],
)
def test_another_site_or_a_proxy_may_not_change_plugins(
    client, served_agent, plugins_directory, headers
):
    response = client.post(
        url(served_agent, "/add"),
        json={"plugin": tagger_reference(plugins_directory)},
        headers=headers,
    )
    assert response.status_code == 403

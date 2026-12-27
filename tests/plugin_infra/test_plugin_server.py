"""The plugin control server over a real Unix socket, and the agent and engine around it."""

from __future__ import annotations

import os
import stat
import threading
from unittest.mock import MagicMock

import httpx
import pytest

from agency.agdata import agdata, agerror
from agency.agent import agent
from agency.agcontext import agcontext
from agency.agskill import agskill
from agency.configs.agconfig import agconfig, llmconfig, sandboxconfig
from agency.engine import engine as engine_module
from agency.engine.engine import AgentEngine
from agency.engine.plugin_server import (
    TOKEN_HEADER,
    HostPluginServer,
    PluginController,
    token_file_path,
)
from agency.harness.protocol import HarnessAttemptResult
from agency.plugin_infra import PluginRegistry
from tests.engine.test_engine import _FakeAgent, _install_fake_host_server_manager
from tests.plugin_infra.sample_plugins import MarkerPlugin, ShortenToolOutput
from tests.plugin_infra.test_plugin_controller import FakeAgent, start_run
from tests.plugin_infra.test_wiring import Recorder, WiringHostServerManager

MARKER = "tests.plugin_infra.sample_plugins:MarkerPlugin"


@pytest.fixture
def registry():
    registry = PluginRegistry()
    registry.register_plugin_type(ShortenToolOutput)
    registry.register_plugin_type(MarkerPlugin)
    return registry


@pytest.fixture
def fake_agent():
    return FakeAgent()


@pytest.fixture
def server(fake_agent, registry):
    server = HostPluginServer(PluginController(fake_agent, registry), token="secret")
    server.start()
    yield server
    server.stop()


def client_for(server, token="secret"):
    headers = {TOKEN_HEADER: token} if token is not None else {}
    return httpx.Client(
        transport=httpx.HTTPTransport(uds=server.uds_path),
        base_url="http://plugins",
        headers=headers,
    )


@pytest.fixture
def http(server):
    with client_for(server) as client:
        yield client


# -- access ---------------------------------------------------------------------------------


def test_every_route_needs_the_token(server):
    for token in (None, "wrong", ""):
        with client_for(server, token) as client:
            assert client.get("/plugins").status_code == 401
            assert (
                client.post("/plugins/add", json={"reference": "sample_marker"}).status_code == 401
            )
            assert client.post("/plugins/remove", json={"instance_name": "x"}).status_code == 401
            assert (
                client.post(
                    "/plugins/replace", json={"instance_name": "x", "reference": "sample_marker"}
                ).status_code
                == 401
            )


def test_a_wrong_token_changes_nothing(server, fake_agent):
    with client_for(server, "wrong") as client:
        client.post("/plugins/add", json={"reference": "sample_marker"})
    assert fake_agent.agconfig.plugin.specs == []


def test_the_socket_the_token_file_and_their_directory_are_owner_only(server):
    def mode(path):
        return stat.S_IMODE(os.stat(path).st_mode)

    assert mode(server.uds_path) == 0o600
    assert mode(token_file_path(server.uds_path)) == 0o600
    assert mode(os.path.dirname(server.uds_path)) == 0o700
    with open(token_file_path(server.uds_path)) as handle:
        assert handle.read() == "secret"


def test_the_socket_is_outside_the_directory_mounted_into_sandboxes(server):
    from agency.utils.agutil import agharness_llm_gateway_dir

    assert str(agharness_llm_gateway_dir()) not in server.uds_path


def test_stopping_removes_the_socket_and_the_token_file(fake_agent, registry):
    server = HostPluginServer(PluginController(fake_agent, registry))
    path = server.start()
    assert server.running and server.token and os.path.exists(path)
    server.stop()
    assert not server.running
    assert not os.path.exists(path) and not os.path.exists(token_file_path(path))


def test_a_second_server_cannot_take_over_a_socket_that_is_in_use(server, registry):
    other = HostPluginServer(
        PluginController(FakeAgent(), registry), uds_path=server.uds_path, token="other"
    )
    with pytest.raises(RuntimeError, match="already listening"):
        other.start()
    other.stop()  # a server that never started removes nothing
    with client_for(server) as client:
        assert client.get("/plugins").status_code == 200
    assert os.path.exists(token_file_path(server.uds_path))


def test_a_leftover_socket_file_nobody_listens_on_is_taken_over(fake_agent, registry):
    first = HostPluginServer(PluginController(fake_agent, registry), token="a")
    path = first.start()
    first.stop()
    import socket as socket_module

    leftover = socket_module.socket(socket_module.AF_UNIX)
    leftover.bind(path)
    leftover.close()  # the file stays, with nothing listening
    second = HostPluginServer(PluginController(fake_agent, registry), uds_path=path, token="b")
    second.start()
    try:
        with client_for(second, "b") as client:
            assert client.get("/plugins").status_code == 200
    finally:
        second.stop()


def test_a_token_is_made_when_none_is_given(fake_agent, registry):
    server = HostPluginServer(PluginController(fake_agent, registry))
    server.start()
    try:
        assert len(server.token) >= 32
        with client_for(server, server.token) as client:
            assert client.get("/plugins").status_code == 200
    finally:
        server.stop()


# -- routes ---------------------------------------------------------------------------------


def test_the_names_route_reports_the_plugins_and_whether_a_run_is_in_progress(http):
    body = http.get("/plugins").json()
    assert body == {
        "running": False,
        "applied_to_run": False,
        "persisted": False,
        "active": [],
        "configured": [],
        "options": {},
    }


def test_adding_a_plugin_by_registered_name_import_reference_and_dictionary(http, fake_agent):
    assert http.post("/plugins/add", json={"reference": "sample_marker"}).json()["configured"] == [
        "sample_marker"
    ]
    added = http.post(
        "/plugins/add",
        json={
            "reference": {"name": MARKER, "options": {"a": 1}, "instance_name": "from_import"},
        },
    )
    assert added.status_code == 200
    assert added.json()["configured"] == ["sample_marker", "from_import"]
    after = http.post(
        "/plugins/add",
        json={
            "reference": "sample_marker",
            "instance_name": "after_first",
            "after": "sample_marker",
        },
    )
    assert after.json()["configured"] == ["sample_marker", "after_first", "from_import"]
    assert fake_agent.agconfig.plugin.specs[2].options == {"a": 1}


def test_a_change_with_a_run_in_progress_reports_where_it_took_effect(http, fake_agent, registry):
    runtime = start_run(fake_agent, registry)
    body = http.post("/plugins/add", json={"reference": "sample_marker", "scope": "run"}).json()
    assert (body["running"], body["applied_to_run"], body["persisted"]) == (True, True, False)
    assert runtime.plugin_names() == ["sample_marker"] == body["active"]


def test_removing_and_replacing(http):
    http.post("/plugins/add", json={"reference": "sample_marker", "instance_name": "slot"})
    replaced = http.post(
        "/plugins/replace",
        json={"instance_name": "slot", "reference": "sample_shorten_tool_output"},
    )
    assert replaced.status_code == 200 and replaced.json()["configured"] == ["slot"]
    removed = http.post("/plugins/remove", json={"instance_name": "slot"})
    assert removed.status_code == 200 and removed.json()["configured"] == []


@pytest.mark.parametrize(
    "route, body, status",
    [
        ("/plugins/add", {"reference": "no_such_type"}, 422),
        ("/plugins/add", {"reference": "no.such.module:Anything"}, 422),
        ("/plugins/add", {"reference": "sample_marker", "scope": "run"}, 409),
        ("/plugins/add", {"reference": "sample_marker", "scope": "forever"}, 422),
        ("/plugins/add", {"reference": "sample_marker", "unexpected": 1}, 422),
        ("/plugins/add", {"reference": {"name": "sample_marker", "other": 1}}, 422),
        ("/plugins/add", {}, 422),
        ("/plugins/remove", {"instance_name": "nobody"}, 404),
        ("/plugins/replace", {"instance_name": "nobody", "reference": "sample_marker"}, 404),
    ],
)
def test_what_goes_wrong_is_a_status_and_a_message(http, route, body, status):
    response = http.post(route, json=body)
    assert response.status_code == status
    if status != 422 or "error" in response.json():
        assert response.json().get("error") or response.json().get("detail")


def test_a_name_that_is_taken_is_a_conflict(http):
    http.post("/plugins/add", json={"reference": "sample_marker"})
    response = http.post("/plugins/add", json={"reference": "sample_marker"})
    assert response.status_code == 409 and "already" in response.json()["error"]


def test_a_plugin_that_raises_while_it_attaches_is_reported_and_not_added(
    http, fake_agent, registry, tmp_path
):
    path = tmp_path / "raises_on_attach.py"
    path.write_text(
        "from agency.plugin_infra import Plugin\n"
        "class RaisesOnAttach(Plugin):\n"
        "    name = 'raises_on_attach'\n"
        "    def attach(self, run):\n"
        "        raise RuntimeError('cannot attach')\n"
    )
    runtime = start_run(fake_agent, registry)
    response = http.post(
        "/plugins/add", json={"reference": f"{path}:RaisesOnAttach", "scope": "run"}
    )
    assert response.status_code == 422
    assert "cannot attach" in response.json()["error"]
    assert runtime.plugin_names() == []


# -- the agent ------------------------------------------------------------------------------


def make_agent(**plugin_settings):
    sandbox = MagicMock()
    sandbox._lock = threading.RLock()
    config = agconfig(
        llmconfig(provider="mock", api_key="k", model=""),
        sandboxconfig(backend="docker", gpu_passthrough=False),
    )
    config.plugin.update(**plugin_settings)
    return agent(agconfig=config, sandbox=sandbox)


def test_an_agent_serves_its_plugins_when_the_config_says_so():
    ag = make_agent(server_enabled=True)
    try:
        server = ag.plugin_server
        assert server is not None and server.running
        with client_for(server, server.token) as client:
            body = client.post("/plugins/add", json={"reference": MARKER}).json()
        assert body["configured"] == ["sample_marker"]
        assert [entry.name for entry in ag.agconfig.plugin.specs] == [MARKER]
        assert ag.plugins.names()["configured"] == ["sample_marker"]
    finally:
        ag.plugin_server.stop()


def test_an_agent_without_the_setting_serves_nothing():
    ag = make_agent()
    assert ag.plugin_server is None
    assert ag.plugins.add(MARKER)["persisted"] is True
    assert ag.agconfig.plugin.specs[0].name == MARKER


def test_changing_the_config_starts_and_stops_the_server():
    ag = make_agent()
    config = ag.get_config_copy()
    config.plugin.server_enabled = True
    ag.change_config(config)
    server = ag.plugin_server
    path = server.uds_path
    assert server.running and os.path.exists(path)
    ag.change_config(ag.get_config_copy())  # the same settings keep the same server
    assert ag.plugin_server is server
    config.plugin.server_enabled = False
    ag.change_config(config)
    assert ag.plugin_server is None and not os.path.exists(path)


def test_the_agents_snapshot_never_carries_the_server_token():
    ag = make_agent(server_enabled=True, server_token="do-not-log-this")
    try:
        assert "do-not-log-this" not in repr(ag.agconfig.safe_snapshot())
        with client_for(ag.plugin_server, "do-not-log-this") as client:
            assert client.get("/plugins").status_code == 200
    finally:
        ag.plugin_server.stop()


# -- the engine -----------------------------------------------------------------------------


def run_with_hook(monkeypatch, agent_, skill, during_attempt):
    """Run *skill* on a fresh engine of *agent_*; *during_attempt* runs while the harness is."""
    holder = _install_fake_host_server_manager(
        monkeypatch, results=[HarnessAttemptResult(ok=True, final_text="done")]
    )
    monkeypatch.setattr(
        engine_module, "HostServerManager", WiringHostServerManager(engine_module.HostServerManager)
    )
    client = holder["client"]
    original = client.run_harness_attempt

    def run_harness_attempt(request):
        during_attempt()
        return original(request)

    client.run_harness_attempt = run_harness_attempt
    engine = AgentEngine(agent_)
    agent_.engine = engine
    return engine.execute(agcontext(), skill, agdata(), None, agent_.sandbox)


def test_a_plugin_added_while_the_harness_runs_joins_the_run_and_the_run_ends_without_it(
    monkeypatch,
):
    agent_ = _FakeAgent()
    agent_.agconfig.plugin.dynamic_updates = True
    controller = PluginController(agent_, PluginRegistry())
    seen = {}

    def during_attempt():
        seen["before"] = controller.names()["active"]
        seen["result"] = controller.add(Recorder(["agent_end"]), scope="run")

    result = run_with_hook(monkeypatch, agent_, agskill(name="live", prompt="test"), during_attempt)
    assert not isinstance(result, agerror)
    assert seen["before"] == []
    assert seen["result"]["active"] == ["recorder"] and seen["result"]["applied_to_run"]
    assert controller.names()["running"] is False


def test_the_server_setting_alone_makes_every_run_take_plugin_changes(monkeypatch):
    agent_ = _FakeAgent()
    agent_.agconfig.plugin.server_enabled = True
    controller = PluginController(agent_, PluginRegistry())
    seen = {}
    run_with_hook(
        monkeypatch,
        agent_,
        agskill(name="live", prompt="test"),
        lambda: seen.update(running=controller.names()["running"]),
    )
    assert seen["running"] is True


def test_without_either_setting_a_run_with_no_plugins_takes_no_changes(monkeypatch):
    agent_ = _FakeAgent()
    controller = PluginController(agent_, PluginRegistry())
    seen = {}
    run_with_hook(
        monkeypatch,
        agent_,
        agskill(name="plain", prompt="test"),
        lambda: seen.update(running=controller.names()["running"]),
    )
    assert seen["running"] is False


def test_a_plugin_configured_for_the_agent_is_in_the_next_run(monkeypatch):
    agent_ = _FakeAgent()
    controller = PluginController(agent_, PluginRegistry())
    recorder = Recorder(["agent_start"])
    controller.add(recorder)
    run_with_hook(monkeypatch, agent_, agskill(name="next", prompt="test"), lambda: None)
    assert recorder.names() == ["agent_start"]


def test_plugin_state_that_belongs_to_the_agent_survives_the_next_run_which_has_its_own_engine(
    monkeypatch,
):
    agent_ = _FakeAgent()
    recorder = Recorder(["agent_start"])
    skill = agskill(name="again", prompt="test", plugins=[recorder])
    runtimes = []
    original_build = AgentEngine._build_plugin_runtime

    def capture(self, *args, **kwargs):
        runtime = original_build(self, *args, **kwargs)
        runtimes.append(runtime)
        return runtime

    monkeypatch.setattr(AgentEngine, "_build_plugin_runtime", capture)
    for _ in range(2):
        run_with_hook(monkeypatch, agent_, skill, lambda: None)
    assert len(runtimes) == 2
    assert runtimes[0].state.agent_state is runtimes[1].state.agent_state
    assert runtimes[1].state.counter("agent_runs_total") == 2
    assert runtimes[1].state.counter("steps") == 1


def test_restarting_with_a_stale_token_publishes_a_private_file(fake_agent, registry, tmp_path):
    path = str(tmp_path / "plugin.sock")
    token = tmp_path / "plugin.sock.token"
    token.write_text("stale")
    token.chmod(0o644)
    server = HostPluginServer(PluginController(fake_agent, registry), uds_path=path)
    server.start()
    try:
        assert stat.S_IMODE(token.stat().st_mode) == 0o600
        assert token.read_text() == server.token
    finally:
        server.stop()


def test_token_write_failure_stops_the_listener(fake_agent, registry, tmp_path):
    path = str(tmp_path / "plugin.sock")
    (tmp_path / "plugin.sock.token").mkdir()
    server = HostPluginServer(PluginController(fake_agent, registry), uds_path=path)
    with pytest.raises(OSError):
        server.start()
    assert not server.running and not os.path.exists(path)
    assert (tmp_path / "plugin.sock.token").is_dir()

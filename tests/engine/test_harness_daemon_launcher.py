from __future__ import annotations

import json
import os
import shlex
import shutil
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agency.configs.agconfig import (
    agconfig,
    agentconfig,
    dataloggerconfig,
    harnessadapterconfig,
    llmconfig,
)
from agency.engine import harness_daemon_launcher as launcher
from tests.product_space import EXTERNAL_HARNESSES


# A stand-in CLI that exists on this host: the launcher resolves and mounts the
# configured binary from the host (it never searches PATH or assumes the image
# has one), so a made-up path would be an error.
FAKE_CLAUDE = Path(tempfile.gettempdir()) / f"fake-harness-cli-{os.getpid()}" / "claude"


@pytest.fixture(autouse=True)
def _fake_cli():
    FAKE_CLAUDE.parent.mkdir(parents=True, exist_ok=True)
    FAKE_CLAUDE.write_text("#!/bin/sh\n")
    FAKE_CLAUDE.chmod(0o755)
    yield
    shutil.rmtree(FAKE_CLAUDE.parent, ignore_errors=True)


class _FakeSandbox:
    def __init__(self, sandbox_agconfig) -> None:
        self.detached = []
        self.agconfig = sandbox_agconfig
        self._backend = SimpleNamespace()

    def exec_detached(self, command, workdir):
        self.detached.append((command, workdir))

    def exec(self, command, **_kwargs):
        return "daemon log", 0


def _fake_sandbox(tmp_path, *namespaces, stand_in_cli=True) -> _FakeSandbox:
    """A fake sandbox whose agconfig.data_logger.db_path is pinned under
    pytest's own tmp_path -- keeps _preclaim_host_daemon_log's real
    filesystem writes hermetic to the test instead of touching the real
    process-wide agency_runs_dir() default."""
    if stand_in_cli and not any(isinstance(n, harnessadapterconfig) for n in namespaces):
        namespaces += (harnessadapterconfig(binary_path=str(FAKE_CLAUDE)),)
    cfg = agconfig(dataloggerconfig(db_path=str(tmp_path / "agent_data.sqlite3")), *namespaces)
    return _FakeSandbox(cfg)


def test_ensure_harness_daemon_launches_module_with_gateway_socket_paths(monkeypatch, tmp_path):
    sandbox = _fake_sandbox(tmp_path, harnessadapterconfig(binary_path=str(FAKE_CLAUDE)))
    sandbox._gateway_directory = Path("/tmp/agency/gw/agent-private").resolve()
    readiness = iter([False, True])
    monkeypatch.setattr(
        launcher, "_is_ready", lambda _handle, timeout_s=0.5, **_kw: next(readiness)
    )

    handle = launcher.ensure_harness_daemon(
        sandbox,
        str(sandbox._gateway_directory / "host-agent.sock"),
        "agent-1",
        "claude_code",
        agconfig=sandbox.agconfig,
        timeout_s=1.0,
    )

    assert handle.sandbox_uds_path == str(sandbox._gateway_directory / "sandbox-agent.sock")
    assert handle.container_host_uds_path == "/var/run/agency_host_gateway/host-agent.sock"
    assert handle.container_sandbox_uds_path == "/var/run/agency_host_gateway/sandbox-agent.sock"
    command, workdir = sandbox.detached[0]
    assert "python3 -m agency.harness.daemon" in command
    assert "--host-uds /var/run/agency_host_gateway/host-agent.sock" in command
    assert "--sandbox-uds /var/run/agency_host_gateway/sandbox-agent.sock" in command
    assert "--harness claude_code" in command
    assert f'"binary_path":"{FAKE_CLAUDE.resolve()}"' in command
    assert f"> {launcher.AGENCY_LOGS_CONTAINER_MOUNT}/daemon-agent-1.log" in command
    assert workdir == "/workspace"


def test_daemon_launcher_requires_the_mounted_socket_directory(tmp_path):
    sandbox = _fake_sandbox(tmp_path)
    sandbox._gateway_directory = tmp_path / "private-gateway"
    with pytest.raises(ValueError, match="inside the sandbox gateway"):
        launcher.ensure_harness_daemon(sandbox, "/tmp/host.sock", "agent-1", "claude_code")
    assert sandbox.detached == []


def _launch_command(monkeypatch, tmp_path, backend_kind, *namespaces):
    monkeypatch.setattr(launcher, "_is_ready", lambda *a, **kw: True)
    sandbox = _fake_sandbox(tmp_path, *namespaces)
    sandbox._backend = type("Backend", (), {"IMAGE_KIND": backend_kind})()
    launcher.ensure_harness_daemon(
        sandbox,
        "/tmp/agency/gw/run/host-agent.sock",
        "agent-1",
        "claude_code",
        agconfig=sandbox.agconfig,
        timeout_s=1.0,
    )
    return sandbox.detached[0][0]


def test_chroot_daemons_ask_the_kernel_for_their_own_api_port(monkeypatch, tmp_path):
    command = _launch_command(monkeypatch, tmp_path, "chroot")
    assert "--harness-api-port 0 " in command


def test_container_daemons_keep_the_default_api_port(monkeypatch, tmp_path):
    assert "--harness-api-port" not in _launch_command(monkeypatch, tmp_path, "container")


def test_a_configured_port_list_replaces_the_kernel_chosen_chroot_port(monkeypatch, tmp_path):
    from agency.configs.agconfig import sandboxconfig

    command = _launch_command(
        monkeypatch, tmp_path, "chroot", sandboxconfig(harness_api_ports=[9500, 9501])
    )
    assert "--harness-api-port" not in command
    assert '"harness_api_ports":[9500,9501]' in command


def test_pythonpath_is_exported_not_just_assigned(monkeypatch, tmp_path):
    """A bare `PYTHONPATH=val exec > log 2>&1` (no `export`) only persists it
    as a shell variable, per POSIX -- child processes (the bootstrap script,
    then the daemon itself) never see it in their own environment and
    `agency` becomes unimportable. Confirmed against a real container: PATH
    survived because it already existed in the environment before this
    reassignment, but a brand-new PYTHONPATH did not, until `export` was
    added. See ensure_harness_daemon's command-construction comment."""
    sandbox = _fake_sandbox(tmp_path, harnessadapterconfig(binary_path=str(FAKE_CLAUDE)))
    monkeypatch.setattr(launcher, "_is_ready", lambda *a, **kw: True)

    launcher.ensure_harness_daemon(
        sandbox, "/tmp/host.sock", "agent-1", "claude_code", agconfig=sandbox.agconfig
    )

    command = sandbox.detached[0][0]
    assert "export PATH=" in command
    assert "PYTHONPATH=" in command
    export_idx = command.index("export PATH=")
    pythonpath_idx = command.index(" PYTHONPATH=", export_idx)
    semicolon_idx = command.index(";", export_idx)
    assert export_idx < pythonpath_idx < semicolon_idx, (
        "PYTHONPATH must be part of the same `export` statement as PATH, "
        "before the first statement-ending ';'"
    )


def test_ensure_harness_daemon_default_timeout_is_600s():
    import inspect

    assert (
        inspect.signature(launcher.ensure_harness_daemon).parameters["timeout_s"].default == 600.0
    )


def test_package_bootstrap_runs_before_the_daemon_module_is_ever_imported(monkeypatch, tmp_path):
    """Importing agency.harness.daemon already needs most of these packages
    transitively -- the bootstrap that installs them must run as its own
    dependency-free command ahead of that import, not inside it."""
    sandbox = _fake_sandbox(tmp_path, harnessadapterconfig(binary_path=str(FAKE_CLAUDE)))
    monkeypatch.setattr(launcher, "_is_ready", lambda *a, **kw: True)

    launcher.ensure_harness_daemon(
        sandbox, "/tmp/host.sock", "agent-1", "claude_code", agconfig=sandbox.agconfig
    )

    command = sandbox.detached[0][0]
    bootstrap_index = command.index(
        "import http.client, importlib, json, os, socket, subprocess, sys, sysconfig, time"
    )
    daemon_index = command.index("-m agency.harness.daemon")
    assert bootstrap_index < daemon_index
    for pkg in launcher._REQUIRED_HARNESS_PACKAGES:
        assert repr(pkg).strip("'\"") in command or pkg in command
    assert " && exec " in command


def test_package_bootstrap_refuses_install_when_harness_python_is_pinned(monkeypatch, tmp_path):
    from agency.configs.agconfig import sandboxconfig

    sandbox = _fake_sandbox(
        tmp_path,
        harnessadapterconfig(binary_path=str(FAKE_CLAUDE)),
        sandboxconfig(harness_python_path="/opt/e1a1-venv/bin/python"),
    )
    monkeypatch.setattr(launcher, "_is_ready", lambda *a, **kw: True)

    launcher.ensure_harness_daemon(
        sandbox, "/tmp/host.sock", "agent-1", "claude_code", agconfig=sandbox.agconfig
    )

    command = sandbox.detached[0][0]
    assert "install_missing = False" in command


def test_pinned_harness_python_path_is_passed_through_for_the_daemon_to_check_itself(
    monkeypatch, tmp_path
):
    from agency.configs.agconfig import sandboxconfig

    sandbox = _fake_sandbox(
        tmp_path,
        harnessadapterconfig(binary_path=str(FAKE_CLAUDE)),
        sandboxconfig(harness_python_path="/opt/e1a1-venv/bin/python"),
    )
    monkeypatch.setattr(launcher, "_is_ready", lambda _handle, timeout_s=0.5, **_kw: True)
    launcher.ensure_harness_daemon(
        sandbox,
        "/tmp/agency/gw/run/host-agent.sock",
        "agent-1",
        "claude_code",
        agconfig=sandbox.agconfig,
        timeout_s=1.0,
    )
    command = sandbox.detached[0][0]
    # The daemon reads this back out of its own --config-json to decide
    # whether it may pip-install a missing package into itself (only when
    # unpinned) once it handles its first attempt.
    assert '"harness_python_path":"/opt/e1a1-venv/bin/python"' in command
    assert "exec /opt/e1a1-venv/bin/python -m agency.harness.daemon" in command


def test_ensure_harness_daemon_waits_for_readiness_before_returning(monkeypatch, tmp_path):
    sandbox = _fake_sandbox(tmp_path)
    probes = []

    def ready(_handle, timeout_s=0.5, **_kw):
        probes.append(timeout_s)
        return len(probes) == 3

    monkeypatch.setattr(launcher, "_is_ready", ready)
    monkeypatch.setattr(launcher, "_READY_POLL_INTERVAL_S", 0.01)

    launcher.ensure_harness_daemon(
        sandbox,
        "/tmp/host.sock",
        "agent-1",
        "claude_code",
        timeout_s=1.0,
    )

    assert len(probes) == 3


def test_readiness_polling_reuses_one_client_and_closes_it(monkeypatch, tmp_path):
    sandbox = _fake_sandbox(tmp_path)
    created, probes = [], []

    class _PollClient:
        closed = False

        def is_ready(self):
            probes.append(self)
            return len(probes) == 4

        def close(self):
            self.closed = True

    def client(self, timeout_s=300.0):
        created.append(timeout_s)
        return poll_client

    poll_client = _PollClient()
    monkeypatch.setattr(launcher.DaemonHandle, "client", client)
    monkeypatch.setattr(launcher, "_READY_POLL_INTERVAL_S", 0.01)

    launcher.ensure_harness_daemon(
        sandbox, "/tmp/host.sock", "agent-1", "claude_code", timeout_s=5.0
    )

    assert len(probes) == 4 and set(probes) == {poll_client}
    assert created.count(0.5) >= 1 and poll_client.closed


def test_readiness_poll_interval_is_half_a_second():
    assert launcher._READY_POLL_INTERVAL_S == 0.5


def test_ensure_harness_daemon_resets_deadline_on_fresh_progress_ping(monkeypatch, tmp_path):
    """A slow-but-still-progressing bootstrap (still pinging /record_event)
    must not time out just because total elapsed time exceeds timeout_s --
    only genuine silence for a full timeout_s window should. See
    ensure_harness_daemon's own docstring on `progress_source`."""
    sandbox = _fake_sandbox(tmp_path)
    monkeypatch.setattr(launcher, "_is_ready", lambda *a, **kw: False)

    progress = SimpleNamespace(last_bootstrap_ping_ts=None)
    clock = SimpleNamespace(now=0.0)

    def sleep(seconds):
        clock.now += seconds
        if clock.now >= 0.15 and progress.last_bootstrap_ping_ts is None:
            progress.last_bootstrap_ping_ts = clock.now

    monkeypatch.setattr(launcher, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    monkeypatch.setattr(launcher, "_READY_POLL_INTERVAL_S", 0.05)
    with pytest.raises(RuntimeError):
        launcher.ensure_harness_daemon(
            sandbox,
            "/tmp/host.sock",
            "agent-1",
            "claude_code",
            timeout_s=0.2,
            progress_source=progress,
        )
    # Without the reset this would time out at ~0.2s; the ping at ~0.15s
    # should push the deadline out to ~0.35s instead.
    assert clock.now > 0.3


def test_ensure_harness_daemon_ignores_progress_source_with_no_ping_yet(monkeypatch, tmp_path):
    sandbox = _fake_sandbox(tmp_path)
    monkeypatch.setattr(launcher, "_is_ready", lambda *a, **kw: False)
    monkeypatch.setattr(launcher, "_READY_POLL_INTERVAL_S", 0.05)
    progress = SimpleNamespace(last_bootstrap_ping_ts=None)

    start = time.monotonic()
    with pytest.raises(RuntimeError):
        launcher.ensure_harness_daemon(
            sandbox,
            "/tmp/host.sock",
            "agent-1",
            "claude_code",
            timeout_s=0.15,
            progress_source=progress,
        )
    elapsed = time.monotonic() - start
    assert elapsed < 0.3


def test_duplicate_ensure_reuses_ready_daemon_without_relaunching(monkeypatch, tmp_path):
    sandbox = _fake_sandbox(tmp_path)
    readiness = iter([True, True])
    monkeypatch.setattr(
        launcher, "_is_ready", lambda _handle, timeout_s=0.5, **_kw: next(readiness)
    )

    first = launcher.ensure_harness_daemon(
        sandbox,
        "/tmp/host.sock",
        "agent-1",
        "claude_code",
        timeout_s=1.0,
    )
    second = launcher.ensure_harness_daemon(
        sandbox,
        "/tmp/host.sock",
        "agent-1",
        "claude_code",
        timeout_s=1.0,
    )

    assert second is first
    assert len(sandbox.detached) == 1


def test_daemon_log_is_preclaimed_host_side_before_container_can_write_it(monkeypatch, tmp_path):
    """The container's own process (commonly root) must open, not create,
    daemon.log -- opening an existing file never changes its ownership, so
    pre-creating it here (world-writable, this test process's own uid) is
    what keeps it out of root's hands regardless of which side writes to it
    first. See _preclaim_host_daemon_log's docstring for the full story."""
    sandbox = _fake_sandbox(tmp_path)
    monkeypatch.setattr(launcher, "_is_ready", lambda _handle, timeout_s=0.5, **_kw: True)

    launcher.ensure_harness_daemon(
        sandbox,
        "/tmp/host.sock",
        "agent-1",
        "claude_code",
        timeout_s=1.0,
    )

    log_path = launcher._host_daemon_log_path(sandbox, "agent-1")
    assert log_path == tmp_path / "daemon-agent-1.log"
    assert log_path.exists()
    assert oct(log_path.stat().st_mode)[-3:] == "666"


def test_daemon_config_forwards_adapter_and_ptrace_settings_without_credentials():
    """Adapter settings and the daemon's sandbox controls survive JSON transport."""
    config = agconfig(
        harnessadapterconfig(
            binary_path=str(FAKE_CLAUDE), stream_keepalive_s=7.5, allow_subagents=True
        ),
        llmconfig(provider="anthropic", api_key="secret"),
        agentconfig(harness="claude_code"),
    )

    result = json.loads(json.dumps(launcher._daemon_config(config)))
    assert result["harness_adapter"]["binary_path"] == str(FAKE_CLAUDE)
    assert result["harness_adapter"]["stream_keepalive_s"] == 7.5
    assert result["sandbox"]["harness_python_path"] is None
    assert result["harness_adapter"]["allow_subagents"] is True
    assert result["ptrace"]["syscalls"] == list(config.ptrace.syscalls)
    assert result["llm_provider"] == "anthropic"
    # Only the provider identifier crosses this boundary, never credentials.
    assert "llm" not in result
    assert not any("secret" in json.dumps(section) for section in result.values())


@pytest.mark.parametrize("harness", EXTERNAL_HARNESSES)
def test_all_external_harnesses_receive_a_resolved_absolute_binary_path(
    monkeypatch, tmp_path, harness
):
    # The install directory is bind-mounted at its original host path, which
    # the daemon's own (deliberately narrow) PATH can't rediscover on its
    # own -- the harness's managed install (no explicit binary_path
    # configured) must come out resolved to an absolute path. A stand-in
    # executable in a temporary harness home keeps this independent of which
    # harness CLIs the host has installed.
    from agency.harness import pins

    monkeypatch.setenv(pins.HOME_ENV, str(tmp_path / "harnesses"))
    fake = pins.install_dir(harness) / pins.BINARY_RELPATH[harness]
    fake.parent.mkdir(parents=True)
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    sandbox = _fake_sandbox(tmp_path, agentconfig(harness=harness), stand_in_cli=False)
    monkeypatch.setattr(launcher, "_is_ready", lambda *a, **kw: True)
    launcher.ensure_harness_daemon(
        sandbox, "/tmp/host.sock", "agent-1", harness, agconfig=sandbox.agconfig
    )
    command = shlex.split(sandbox.detached[0][0])
    config = json.loads(command[command.index("--config-json") + 1])
    resolved = config["harness_adapter"]["binary_path"]
    assert resolved == str(fake.resolve())


def test_explicit_binary_path_is_resolved_the_same_way(monkeypatch, tmp_path):
    configured = str(FAKE_CLAUDE)
    sandbox = _fake_sandbox(
        tmp_path,
        agentconfig(harness="claude_code"),
        harnessadapterconfig(binary_path=configured),
    )
    monkeypatch.setattr(launcher, "_is_ready", lambda *a, **kw: True)
    launcher.ensure_harness_daemon(
        sandbox, "/tmp/host.sock", "agent-1", "claude_code", agconfig=sandbox.agconfig
    )
    command = shlex.split(sandbox.detached[0][0])
    config = json.loads(command[command.index("--config-json") + 1])
    assert config["harness_adapter"]["binary_path"] == str(Path(configured).resolve())


def test_bootstrap_retries_a_failing_install_then_reports_one_failure(monkeypatch, tmp_path):
    """Each failed install attempt pings a retry (ok=None); only the last one pings ok=False."""
    monkeypatch.setattr(launcher, "_INSTALL_RETRIES", 2)
    monkeypatch.setattr(launcher, "_INSTALL_RETRY_DELAY_S", 0)
    host_socket = str(Path(tempfile.mkdtemp()) / "host.sock")
    pings = []

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            while self.rfile.readline().strip():  # skip the request headers
                pass
            pings.append(json.loads(self.rfile.read1(65536))["payload"])
            self.wfile.write(b"HTTP/1.0 200 OK\r\nContent-Length: 2\r\n\r\n{}")

    server = socketserver.ThreadingUnixStreamServer(host_socket, Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    script = launcher._package_bootstrap_command(
        sys.executable,
        ("agency_missing_package",),
        True,
        engine_name="agent-1",
        container_host_uds_path=host_socket,
    )
    # Fail the pypi probe without touching the network.
    stubbed = f"import socket; socket.create_connection = lambda *a, **k: 1/0; exec(compile(open({str(tmp_path / 'script.py')!r}).read(), 'bootstrap', 'exec'))"
    (tmp_path / "script.py").write_text(shlex.split(script)[2])
    try:
        result = subprocess.run(
            [sys.executable, "-c", stubbed], capture_output=True, text=True, timeout=60
        )
    finally:
        server.shutdown()

    assert result.returncode != 0
    assert [ping["ok"] for ping in pings if "install" in ping["stage"]] == [None, None, None, False]
    assert "retry 1/2" in pings[2]["stage"] and "retry 2/2" in pings[3]["stage"]
    assert "after 2 retries" in pings[-1]["stage"]


def test_ensure_harness_daemon_raises_at_once_on_a_bootstrap_failure_ping(monkeypatch, tmp_path):
    sandbox = _fake_sandbox(tmp_path)
    monkeypatch.setattr(launcher, "_is_ready", lambda *a, **kw: False)
    progress = SimpleNamespace(last_bootstrap_ping_ts=None, bootstrap_failure=None)
    # The failing ping arrives once the bootstrap is running, i.e. after the launch command.
    sandbox.exec_detached = lambda *a, **kw: setattr(progress, "bootstrap_failure", "pip exploded")

    start = time.monotonic()
    with pytest.raises(RuntimeError, match="bootstrap failed: pip exploded"):
        launcher.ensure_harness_daemon(
            sandbox,
            "/tmp/host.sock",
            "agent-1",
            "claude_code",
            timeout_s=30.0,
            progress_source=progress,
        )
    assert time.monotonic() - start < 5


def test_host_server_keeps_the_stage_of_a_failed_bootstrap_ping():
    from agency.engine.host_servers.host_interaction_server import HostInteractionServer

    server = SimpleNamespace(
        last_bootstrap_ping_ts=None,
        bootstrap_failure=None,
        _data_logger=SimpleNamespace(record_event=lambda *a, **k: None),
        _profile_attributes={},
    )
    record = lambda payload: HostInteractionServer.record_event(  # noqa: E731
        server, "harness_bootstrap_progress", payload
    )

    record({"stage": "installing", "ok": None})
    assert server.last_bootstrap_ping_ts is not None and server.bootstrap_failure is None
    record({"stage": "pip exploded", "ok": False})
    assert server.bootstrap_failure == "pip exploded"


def test_ensure_harness_daemon_clears_a_bootstrap_failure_left_by_an_earlier_launch(
    monkeypatch, tmp_path
):
    sandbox = _fake_sandbox(tmp_path)
    monkeypatch.setattr(launcher, "_is_ready", lambda *a, **kw: True)
    progress = SimpleNamespace(last_bootstrap_ping_ts=None, bootstrap_failure="old failure")

    handle = launcher.ensure_harness_daemon(
        sandbox, "/tmp/host.sock", "agent-1", "claude_code", progress_source=progress
    )

    assert handle.engine_name == "agent-1"
    assert progress.bootstrap_failure is None


def test_daemon_config_rejects_system_owned_env_vars_and_ports_on_the_host():
    import pytest

    from agency.configs.agconfig import RESERVED_PORTS, agconfig

    config = agconfig()
    config.sandbox.env_vars = {"ANTHROPIC_BASE_URL": "http://elsewhere"}
    with pytest.raises(ValueError, match="reserved for the system"):
        launcher._daemon_config(config)

    config = agconfig()
    config.sandbox.harness_api_ports = [min(RESERVED_PORTS)]
    with pytest.raises(ValueError, match="reserved for the system"):
        launcher._daemon_config(config)


def test_bootstrap_install_carries_the_pep_668_override_when_the_marker_exists():
    script = shlex.split(
        launcher._package_bootstrap_command(
            sys.executable,
            ("fastapi",),
            True,
            engine_name="agent-1",
            container_host_uds_path="/unused.sock",
        )
    )[2]
    compile(script, "bootstrap", "exec")
    assert "EXTERNALLY-MANAGED" in script and "--break-system-packages" in script
    assert "*flags, *missing" in script


class _PinningBackend:
    IMAGE_KIND = "chroot"

    def __init__(self, fallback) -> None:
        self._fallback = fallback
        self.sinks = []

    def cpu_pinning_is_fallback(self):
        return self._fallback

    def set_cpu_pin_sink(self, sink):
        self.sinks.append(sink)


def _daemon_ptrace_config(sandbox) -> dict:
    command = sandbox.detached[0][0]
    config_json = shlex.split(command.split("--config-json ", 1)[1])[0]
    return json.loads(config_json)["ptrace"]


def test_a_daemon_of_a_sandbox_that_pins_cpus_is_told_to_pin(monkeypatch, tmp_path):
    monkeypatch.setattr(launcher, "_is_ready", lambda *a, **kw: True)
    sandbox = _fake_sandbox(tmp_path)
    sandbox._backend = _PinningBackend(True)
    launcher.ensure_harness_daemon(
        sandbox,
        "/tmp/agency/gw/run/host-agent.sock",
        "agent-1",
        "claude_code",
        agconfig=sandbox.agconfig,
        timeout_s=1.0,
    )
    assert _daemon_ptrace_config(sandbox)["cpu_pinning"] is True


@pytest.mark.parametrize("fallback", [False, None, "yes"])
def test_a_daemon_of_a_sandbox_that_does_not_pin_cpus_is_not_told_to(
    monkeypatch, tmp_path, fallback
):
    monkeypatch.setattr(launcher, "_is_ready", lambda *a, **kw: True)
    sandbox = _fake_sandbox(tmp_path)
    sandbox._backend = _PinningBackend(fallback)
    launcher.ensure_harness_daemon(
        sandbox,
        "/tmp/agency/gw/run/host-agent.sock",
        "agent-1",
        "claude_code",
        agconfig=sandbox.agconfig,
        timeout_s=1.0,
    )
    assert "cpu_pinning" not in _daemon_ptrace_config(sandbox)


def test_the_pinned_cpus_are_delivered_to_the_daemon_through_its_client(monkeypatch, tmp_path):
    delivered = []

    class Client:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

        def set_cpu_affinity(self, cpus):
            delivered.append(cpus)

    handle = SimpleNamespace(client=lambda timeout_s=None: Client())
    sandbox = _fake_sandbox(tmp_path)
    sandbox._backend = _PinningBackend(True)

    launcher._register_cpu_pinning(sandbox, handle)

    (sink,) = sandbox._backend.sinks
    sink([0, 1])
    sink(None)
    assert delivered == [[0, 1], None]


@pytest.mark.parametrize("fallback", [False, None])
def test_no_cpu_sink_is_registered_where_the_backend_does_not_pin(tmp_path, fallback):
    sandbox = _fake_sandbox(tmp_path)
    sandbox._backend = _PinningBackend(fallback)
    launcher._register_cpu_pinning(sandbox, SimpleNamespace())
    assert sandbox._backend.sinks == []


def test_a_backend_without_cpu_pinning_is_left_alone(tmp_path):
    sandbox = _fake_sandbox(tmp_path)
    launcher._register_cpu_pinning(sandbox, SimpleNamespace())


def test_daemon_uid_chowns_the_log_and_gateway_before_the_daemon_starts(monkeypatch, tmp_path):
    """With sandbox.daemon_uid set, the launch chowns the pre-created host-side
    log file (derived through the _agency_logs mount) and the gateway directory
    to the daemon's uid, before exec_detached runs."""
    import agency.engine.harness_daemon_launcher as launcher_mod

    log_dir = tmp_path / "logs"
    log_dir.mkdir()
    sandbox = _fake_sandbox(tmp_path, harnessadapterconfig(binary_path=str(FAKE_CLAUDE)))
    sandbox.agconfig.sandbox.daemon_uid = 165599
    # the _agency_logs mount agSandbox always injects: its source dir is where
    # the daemon's host-side log file lives
    sandbox.agconfig.sandbox.mounts["_agency_logs"] = (
        str(log_dir),
        launcher_mod.AGENCY_LOGS_CONTAINER_MOUNT,
        "rw",
    )
    gateway = tmp_path / "gateway"
    gateway.mkdir()
    sandbox._gateway_directory = gateway
    # the _agency_logs mount: the fake sandbox's data_logger db_path parent
    readiness = iter([False, True])
    monkeypatch.setattr(launcher_mod, "_is_ready", lambda _h, timeout_s=0.5, **_kw: next(readiness))
    chowns = []
    monkeypatch.setattr(
        launcher_mod.subprocess,
        "run",
        lambda cmd, **kw: chowns.append(tuple(cmd)) or subprocess.CompletedProcess(cmd, 0, "", ""),
    )

    launcher.ensure_harness_daemon(
        sandbox,
        str(gateway / "host-agent.sock"),
        "agent-1",
        "claude_code",
        agconfig=sandbox.agconfig,
        timeout_s=1.0,
    )

    assert chowns, "the launch must chown the daemon's files to its uid"
    chown_cmds = [c for c in chowns if c[0:3] == ("sudo", "-n", "chown")]
    assert chown_cmds, chowns
    # every chown targets the daemon uid
    assert all("165599:165599" in " ".join(c) for c in chown_cmds)
    # one chown command covers all targets: the pre-created log file (its host
    # path derived through the _agency_logs mount) and the gateway directory
    targets = {t for c in chown_cmds for t in c[4:]}
    assert any(str(gateway) in t for t in targets)
    log_files = [t for t in targets if "daemon-agent-1.log" in t]
    assert log_files and Path(log_files.pop()).exists()
    # the daemon command itself is unwrapped (the backend applies the uid)
    command, _workdir = sandbox.detached[0]
    assert "setpriv" not in command


def test_daemon_uid_is_absent_from_the_command_when_unset(monkeypatch, tmp_path):
    sandbox = _fake_sandbox(tmp_path, harnessadapterconfig(binary_path=str(FAKE_CLAUDE)))
    sandbox._gateway_directory = tmp_path / "gateway"
    readiness = iter([False, True])
    monkeypatch.setattr(launcher, "_is_ready", lambda _h, timeout_s=0.5, **_kw: next(readiness))
    launcher.ensure_harness_daemon(
        sandbox,
        str(sandbox._gateway_directory / "host-agent.sock"),
        "agent-1",
        "claude_code",
        agconfig=sandbox.agconfig,
        timeout_s=1.0,
    )
    command, _workdir = sandbox.detached[0]
    assert "setpriv" not in command and "chown" not in command


def _launch_with_a_daemon_uid(monkeypatch, tmp_path, run_command):
    gateway = tmp_path / "gateway"
    gateway.mkdir(mode=0o700)
    sandbox = _TokenWatchingSandbox(
        _fake_sandbox(tmp_path, harnessadapterconfig(binary_path=str(FAKE_CLAUDE))).agconfig,
        gateway / "sandbox-agent.sock.exec-token",
    )
    sandbox._backend = type("Backend", (), {"IMAGE_KIND": "chroot"})()
    sandbox.agconfig.sandbox.daemon_uid = 165599
    sandbox._gateway_directory = gateway
    readiness = iter([False, True])
    monkeypatch.setattr(launcher, "_is_ready", lambda _h, timeout_s=0.5, **_kw: next(readiness))
    monkeypatch.setattr(launcher.subprocess, "run", run_command)
    launcher.ensure_harness_daemon(
        sandbox,
        str(gateway / "host-agent.sock"),
        "agent-1",
        "claude_code",
        agconfig=sandbox.agconfig,
        timeout_s=1.0,
    )
    return sandbox


@pytest.mark.skipif(os.geteuid() == 0, reason="root may write to any directory")
def test_a_daemon_with_a_uid_of_its_own_is_given_the_exec_token(monkeypatch, tmp_path):
    """Once the gateway directory belongs to the daemon's uid, the engine cannot write there or
    remove anything from it. The stand-in for sudo takes the write permission away in the same way."""
    gateway = tmp_path / "gateway"
    owners = {}

    def as_root(command, **_kw):
        assert command[:2] == ["sudo", "-n"], command
        program, *arguments = command[2:]
        gateway.chmod(0o700)
        if program == "chown":
            owners.update({target: arguments[0] for target in arguments[1:]})
        elif program == "install":
            source, target = arguments[-2:]
            Path(target).unlink(missing_ok=True)
            Path(target).write_text(Path(source).read_text())
            Path(target).chmod(0o600)
            owners[target] = arguments[arguments.index("-o") + 1]
        elif program == "rm":
            Path(arguments[-1]).unlink(missing_ok=True)
        gateway.chmod(0o500)
        return subprocess.CompletedProcess(command, 0, "", "")

    try:
        sandbox = _launch_with_a_daemon_uid(monkeypatch, tmp_path, as_root)
        assert sandbox.token_at_launch and len(sandbox.token_at_launch) == 64
        assert sandbox.token_mode_at_launch == 0o600
        assert owners[str(sandbox.token_file)].startswith("165599")
        assert not sandbox.token_file.exists()
        assert [p.name for p in gateway.iterdir()] == []
    finally:
        gateway.chmod(0o700)


# -- exec through the daemon -----------------------------------------------------------------------


class _TokenWatchingSandbox(_FakeSandbox):
    """Reads the token file at the moment the daemon is launched."""

    def __init__(self, sandbox_agconfig, token_file) -> None:
        super().__init__(sandbox_agconfig)
        self.token_file = Path(token_file)
        self.token_at_launch = None
        self.token_mode_at_launch = None

    def exec_detached(self, command, workdir):
        if self.token_file.exists():
            self.token_at_launch = self.token_file.read_text()
            self.token_mode_at_launch = self.token_file.stat().st_mode & 0o777
        super().exec_detached(command, workdir)


class _ProgressSource:
    def __init__(self) -> None:
        self.tokens = []
        self.bootstrap_failure = None
        self.last_bootstrap_ping_ts = None

    def register_exec_token(self, token):
        self.tokens.append(token)


def _exec_sandbox(tmp_path, *namespaces):
    base = _fake_sandbox(tmp_path, *namespaces)
    sandbox = _TokenWatchingSandbox(base.agconfig, tmp_path / "sandbox-agent.sock.exec-token")
    sandbox._backend = type("Backend", (), {"IMAGE_KIND": "container"})()
    return sandbox


def _launch(sandbox, tmp_path, progress_source=None, **keywords):
    return launcher.ensure_harness_daemon(
        sandbox,
        str(tmp_path / "host-agent.sock"),
        "agent-1",
        "claude_code",
        agconfig=sandbox.agconfig,
        timeout_s=keywords.pop("timeout_s", 1.0),
        progress_source=progress_source,
    )


def test_the_exec_token_reaches_the_daemon_in_a_file_only_its_owner_can_read(monkeypatch, tmp_path):
    monkeypatch.setattr(launcher, "_is_ready", lambda *a, **kw: True)
    sandbox = _exec_sandbox(tmp_path)
    handle = _launch(sandbox, tmp_path)
    command = sandbox.detached[0][0]
    assert handle.exec_token and len(handle.exec_token) == 64
    assert sandbox.token_at_launch == handle.exec_token
    assert sandbox.token_mode_at_launch == 0o600
    assert "--exec-token-file /var/run/agency_host_gateway/sandbox-agent.sock.exec-token" in command
    assert handle.exec_token not in command
    assert handle.exec_token not in repr(handle)


def test_the_token_file_is_removed_once_the_daemon_is_ready(monkeypatch, tmp_path):
    monkeypatch.setattr(launcher, "_is_ready", lambda *a, **kw: True)
    sandbox = _exec_sandbox(tmp_path)
    _launch(sandbox, tmp_path)
    assert not sandbox.token_file.exists()


def test_the_token_file_is_removed_when_the_daemon_never_becomes_ready(monkeypatch, tmp_path):
    monkeypatch.setattr(launcher, "_is_ready", lambda *a, **kw: False)
    sandbox = _exec_sandbox(tmp_path)
    with pytest.raises(RuntimeError):
        _launch(sandbox, tmp_path, timeout_s=0.2)
    assert sandbox.token_at_launch is not None and not sandbox.token_file.exists()


def test_the_launch_records_path_and_pythonpath_before_it_replaces_them(monkeypatch, tmp_path):
    monkeypatch.setattr(launcher, "_is_ready", lambda *a, **kw: True)
    sandbox = _exec_sandbox(tmp_path)
    _launch(sandbox, tmp_path)
    command = sandbox.detached[0][0]
    assert command.index('AGENCY_EXEC_ORIGINAL_PATH="$PATH"') < command.index("export PATH=")
    assert command.index("AGENCY_EXEC_ORIGINAL_PYTHONPATH") < command.index("export PATH=")
    assert 'if [ -n "${PYTHONPATH+x}" ]' in command


def test_a_sandbox_that_turns_exec_off_gets_a_daemon_with_no_token(monkeypatch, tmp_path):
    from agency.configs.agconfig import sandboxconfig

    monkeypatch.setattr(launcher, "_is_ready", lambda *a, **kw: True)
    sandbox = _exec_sandbox(tmp_path, sandboxconfig(daemon_exec_enabled=False))
    handle = _launch(sandbox, tmp_path)
    assert handle.exec_token == "" and sandbox.token_at_launch is None
    assert "--exec-token-file" not in sandbox.detached[0][0]


def test_the_host_interaction_server_is_told_the_token_at_launch_and_again_on_reuse(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(launcher, "_is_ready", lambda *a, **kw: True)
    sandbox = _exec_sandbox(tmp_path)
    first_source, second_source = _ProgressSource(), _ProgressSource()
    handle = _launch(sandbox, tmp_path, first_source)
    again = _launch(sandbox, tmp_path, second_source)
    assert again is handle and len(sandbox.detached) == 1
    assert first_source.tokens == [handle.exec_token]
    assert second_source.tokens == [handle.exec_token]


def test_a_daemon_on_the_host_gets_no_token(monkeypatch, tmp_path):
    monkeypatch.setattr(launcher, "_is_ready", lambda *a, **kw: True)
    sandbox = _exec_sandbox(tmp_path)
    sandbox._backend = SimpleNamespace(
        IMAGE_KIND="host",
        HOST_PATHS_ARE_SANDBOX_PATHS=True,
        workspace_path=str(tmp_path),
        detached_exit_code=lambda: None,
        detached_pid=lambda: None,
    )
    with tempfile.TemporaryDirectory(prefix="agency-test-host-", dir="/tmp") as socket_dir:
        handle = _launch(sandbox, Path(socket_dir))
        assert handle.exec_token == "" and "--exec-token-file" not in sandbox.detached[0][0]


def test_the_daemon_is_told_how_much_of_each_command_to_report():
    from agency.configs.agconfig import sandboxconfig

    config = agconfig(sandboxconfig(exec_report_output_max_bytes=123))
    assert launcher._daemon_config(config)["sandbox"]["exec_report_output_max_bytes"] == 123


@pytest.mark.parametrize("value", [-1, 1.5, "8", True])
def test_a_report_limit_that_is_not_a_whole_number_of_bytes_is_refused_on_the_host(value):
    from agency.configs.agconfig import sandboxconfig

    config = agconfig(sandboxconfig(exec_report_output_max_bytes=value))
    with pytest.raises(ValueError, match="exec_report_output_max_bytes"):
        launcher._daemon_config(config)

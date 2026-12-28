from __future__ import annotations

import threading
import uuid
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from agency.configs.agconfig import agconfig, dataloggerconfig, hostserverconfig, llmconfig
from agency.observability.agdatalogger import agDataLogger
from agency.agpolicy import agpolicy
from agency.agskill import agskill
from agency.engine.host_servers.host_server_manager import HostServerManager
from agency.engine.clients import HarnessInteractionClient
from agency.harness.clients import HostServicesClient
from agency.harness.daemon import HarnessManager
from agency.harness.protocol import (
    ATTEMPT_TOKEN_HEADER,
    HarnessAttemptRequest,
    HarnessAttemptResult,
    PromptPayload,
)
from agency.harness.rpc_transport import TRANSPORT_TOKEN_HEADER, NetworkPeer
from agency.llm.usage_tracker import LlmUsageTracker
from tests.interactive.helpers import free_port


@pytest.mark.parametrize("network", [False, True], ids=["uds", "tcp"])
def test_reverse_host_rpc_completes_while_harness_attempt_rpc_remains_open(network):
    socket_dir = Path(f"/tmp/agency-dual-uds-{uuid.uuid4().hex[:8]}")
    host_socket = socket_dir / "host.sock"
    sandbox_socket = socket_dir / "sandbox.sock"
    database = socket_dir / "agent.db"
    socket_dir.mkdir(parents=True)

    policy_called = threading.Event()
    attempt_received = threading.Event()
    reverse_rpc_completed = threading.Event()
    release_attempt_result = threading.Event()
    seen_requests = []
    result_holder = {}
    errors = []
    attempt_token = "dual-uds-attempt"

    def mock_policy(tool_input):
        assert tool_input == {"path": "/workspace/example.py"}
        policy_called.set()
        return True, "mock policy allowed"

    config = agconfig(
        llmconfig(model="test-model", base_url="http://x/v1"),
        hostserverconfig(uds_path=str(host_socket)),
        dataloggerconfig(db_path=str(database)),
    )
    agent = SimpleNamespace(
        agname="agent-1",
        agconfig=config,
        data_logger=agDataLogger(config),
        llm_usage_tracker=LlmUsageTracker(),
    )
    skill = agskill(
        name="mock-attempt",
        prompt="mock",
        policy=agpolicy(tool_hooks={"read_file": mock_policy}),
    )
    sandbox = SimpleNamespace(
        _backend=SimpleNamespace(desktop_transport=network),
        ensure_real_gpu_acquired=lambda agname, *, is_cancelled=None, holder=None: None,
        current_real_gpu_ids=lambda: None,
    )
    host_manager = HostServerManager(agent, sandbox, skill, SimpleNamespace())
    sandbox_server = None
    host_client = None
    sandbox_client = None
    attempt_thread = None

    try:
        host_manager.bind_attempt_token(attempt_token)
        assert host_manager.start() == str(host_socket)
        host_endpoint = str(host_socket)
        sandbox_peer = None
        sandbox_port = None
        if network:
            peer = host_manager.network_peer
            host_endpoint = replace(peer, url=peer.url.replace("host.docker.internal", "127.0.0.1"))
            sandbox_port = free_port()
            sandbox_peer = NetworkPeer(f"http://127.0.0.1:{sandbox_port}", "current-daemon")
            # Transport auth is required even before an attempt, and an attempt
            # credential cannot stand in for it.
            response = httpx.post(
                host_endpoint.url + "/interaction/daemon_ping",
                headers={ATTEMPT_TOKEN_HEADER: attempt_token},
            )
            assert response.status_code == 401
            response = httpx.post(
                host_endpoint.url + "/interaction/check_tool",
                headers={TRANSPORT_TOKEN_HEADER: host_endpoint.token},
            )
            assert response.status_code == 401
        host_client = HostServicesClient(host_endpoint, timeout_s=2.0)
        host_client.register_attempt_token(attempt_token)

        def mock_attempt_handler(request):
            seen_requests.append(request)
            attempt_received.set()
            decision = host_client.check_tool_policy(
                attempt_token,
                "read_file",
                {"path": "/workspace/example.py"},
            )
            assert decision["decision"] == "allow"
            assert decision["reason"] == "mock policy allowed"
            reverse_rpc_completed.set()
            assert release_attempt_result.wait(timeout=2.0)
            return HarnessAttemptResult(
                ok=True,
                final_text="mock harness completed",
                input_tokens=12,
                output_tokens=3,
                session_id="mock-session",
                session_blob_b64="bW9jay1ibG9i",
            )

        sandbox_server = HarnessManager(
            str(sandbox_socket),
            host_endpoint,
            "mock-agent",
            "claude_code",
            attempt_handler=mock_attempt_handler,
            harness_api_port=0,
            control_port=sandbox_port,
            transport_token=sandbox_peer.token if sandbox_peer else "",
        )
        assert sandbox_server.start() == str(sandbox_socket)
        if sandbox_peer is not None:
            for headers in ({}, {TRANSPORT_TOKEN_HEADER: "previous-daemon"}):
                assert httpx.get(sandbox_peer.url + "/health", headers=headers).status_code == 401
                assert httpx.post(sandbox_peer.url + "/exec", headers=headers).status_code == 401
        sandbox_client = HarnessInteractionClient(
            str(sandbox_socket), timeout_s=3.0, peer=sandbox_peer
        )

        request = HarnessAttemptRequest(
            harness="claude_code",
            max_turns=20,
            prompt=PromptPayload(
                system_instruction="system",
                user_content="fix the bug",
                output_instruction="return JSON",
            ),
            attempt_token=attempt_token,
        )

        def run_attempt():
            try:
                result_holder["result"] = sandbox_client.run_harness_attempt(request)
            except BaseException as exc:
                errors.append(exc)

        attempt_thread = threading.Thread(target=run_attempt, name="mock-host-attempt")
        attempt_thread.start()

        assert attempt_received.wait(timeout=2.0)
        assert policy_called.wait(timeout=2.0)
        assert reverse_rpc_completed.wait(timeout=2.0)
        assert attempt_thread.is_alive(), "outer host → sandbox RPC returned too early"
        assert host_socket.exists() is not network
        assert sandbox_socket.exists() is not network

        release_attempt_result.set()
        attempt_thread.join(timeout=2.0)

        assert not attempt_thread.is_alive()
        assert errors == []
        assert seen_requests == [request]
        assert result_holder["result"] == HarnessAttemptResult(
            ok=True,
            final_text="mock harness completed",
            input_tokens=12,
            output_tokens=3,
            session_id="mock-session",
            session_blob_b64="bW9jay1ibG9i",
        )
    finally:
        release_attempt_result.set()
        if attempt_thread is not None:
            attempt_thread.join(timeout=2.0)
        if sandbox_client is not None:
            sandbox_client.close()
        if host_client is not None:
            host_client.close()
        if sandbox_server is not None:
            sandbox_server.stop()
        host_manager.stop()
        host_socket.unlink(missing_ok=True)
        sandbox_socket.unlink(missing_ok=True)
        database.unlink(missing_ok=True)
        socket_dir.rmdir()

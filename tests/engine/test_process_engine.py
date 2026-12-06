from __future__ import annotations

import os
import asyncio
import socket
import sqlite3
import struct
import threading

import pytest
import httpx2
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from agency import agent, agdata, agskill
from agency.agtool import agtool
from agency.configs.agconfig import agconfig
from agency.configs.agconfig import dataloggerconfig
from agency.engine.process_controller import ProcessEngine
from agency.engine.process_protocol import EngineChannel, EngineDisconnected, EngineOperationError
from agency.harness.clients.host_services_client import HostServicesClient
from agency.harness.protocol import ATTEMPT_TOKEN_HEADER, HarnessAttemptResult
from agency.llm.message_store import MessageBlock, MessageStore
from agency.observability.agdatalogger import agDataLogger, read_llm_exchanges
from agency.observability.profiler import agprof
from agency.sandbox.agsandbox import agSandbox


def test_worker_transports_only_explicit_sandbox_tools(process_agent):
    import base64
    import cloudpickle

    lock = threading.Lock()

    def host_only(args):
        with lock:
            return args

    def attempt(request):
        tools = cloudpickle.loads(base64.b64decode(request.sandbox_mcp_tools_b64))
        assert [tool.name for tool in tools] == ["sandbox"]
        assert tools[0](agdata(answer=42)).answer == 42
        return HarnessAttemptResult(ok=True, final_text="done")

    process_agent._test_attempt = attempt
    skill = agskill(
        "transport",
        "",
        add_host_mcp_tools=[agtool("host", "", host_only)],
        add_sandbox_mcp_tools=[agtool("sandbox", "", lambda args: args)],
    )
    assert process_agent.run(skill, agdata()).wait(timeout=15).to_dict() == {"result": "done"}


def test_unserializable_sandbox_tool_fails_before_launch(process_agent):
    class Unserializable:
        def __reduce__(self):
            raise ValueError("private callable contents")

    skill = agskill("broken", "", add_sandbox_mcp_tools=[agtool("broken", "", Unserializable())])
    result = process_agent.run(skill, agdata()).wait(timeout=10)
    assert "Sandbox MCP setup failed during serialization (ValueError)" in result.error
    assert "private callable contents" not in result.error
    assert process_agent.engine.host_engine_pid is None


def test_process_worker_reuses_daemon_and_returns_session_state(process_agent):
    received = []

    def attempt(request):
        received.append(request)
        return HarnessAttemptResult(
            ok=True, final_text="worker result", session_id="session", session_blob_b64="YQ=="
        )

    process_agent._test_attempt = attempt
    with agprof.session(sample_hz=0, auto_functions=False):
        first = process_agent.run(agskill("first", "first"), agdata()).wait(timeout=20)
        assert first.result == "worker result"
        first_engine = process_agent.engine
        second = process_agent.run(agskill("second", "second"), agdata()).wait(timeout=20)
        assert second.result == "worker result"
    second_engine = process_agent.engine
    assert isinstance(first_engine, ProcessEngine)
    assert first_engine._child.pid != os.getpid()
    assert second_engine._child.pid != first_engine._child.pid
    assert first_engine._child.returncode == second_engine._child.returncode == 0
    assert received[0].attempt_token != received[1].attempt_token
    assert received[1].resume_session_id == "session"
    assert received[1].prior_session_blob_b64 == "YQ=="
    assert len(process_agent.sandbox._agency_harness_daemon_handles) == 1
    process_agent.context.resolve_prev_dependencies()
    assert process_agent.context.harness_sessions["native"]["session_id"] == "session"
    assert any(
        record[6].get("agency.reporter_id") == first_engine._child.pid
        for record in agprof.profile_records()
    )


def test_process_worker_records_parent_callbacks_and_ordered_patches(process_agent):
    started = threading.Event()
    release = threading.Event()
    calls = []

    def parent_tool(args, sandbox, resource_pool):
        calls.append((args.value, sandbox, resource_pool, os.getpid()))
        return agdata(ok=True)

    def attempt(request):
        config = process_agent.get_config_copy()
        config.llm.model = "updated"
        process_agent.change_config(config)
        host_path = process_agent.sandbox._agency_harness_daemon_handles[
            str(process_agent.agname)
        ].host_uds_path

        async def call_tool():
            async with httpx2.AsyncClient(
                transport=httpx2.AsyncHTTPTransport(uds=host_path),
                base_url="http://localhost",
                headers={ATTEMPT_TOKEN_HEADER: request.attempt_token},
            ) as client:
                model = await client.get("/llm/resolve_model")
                assert model.json() == {"model": "updated"}
                async with streamable_http_client(
                    "http://localhost/mcp", http_client=client
                ) as streams:
                    async with ClientSession(streams[0], streams[1]) as session:
                        await session.initialize()
                        reply = await session.call_tool("custom", {"value": "seen"})
                        assert not reply.is_error

        asyncio.run(call_tool())
        started.set()
        assert release.wait(15)
        return HarnessAttemptResult(ok=True, final_text="done")

    process_agent._test_attempt = attempt
    skill = agskill(
        "tool",
        "tool",
        add_host_mcp_tools=[
            agtool(
                "custom",
                "",
                parent_tool,
                params={"type": "object", "properties": {"value": {"type": "string"}}},
            )
        ],
    )
    result = process_agent.run(skill, agdata())
    assert started.wait(15)
    try:
        old = MessageBlock("user", {"type": "text", "text": "old"})
        new = MessageBlock("user", {"type": "text", "text": "new"})
        process_agent.patch_history(old, [new])
    finally:
        release.set()
    assert result.wait(timeout=20).result == "done"
    assert calls == [
        ("seen", process_agent.sandbox, process_agent._orchestrator.agresource_pool, os.getpid())
    ]
    assert process_agent.context.get_resolved_transcript() == []
    assert process_agent.context.message_store.message_patch_lookup[old.hash] == [new.hash]


def test_cancel_reaches_daemon_before_a_running_attempt_returns(process_agent):
    started = threading.Event()
    cancelled = threading.Event()
    signals = []

    class ControlHandle:
        def kill(self):
            signals.append("kill")
            cancelled.set()

    def attempt(_request):
        daemon = process_agent._test_daemon
        daemon._register_control_handle(ControlHandle())
        started.set()
        assert cancelled.wait(10)
        return HarnessAttemptResult(ok=True, final_text="not committed")

    process_agent._test_attempt = attempt
    process_agent.sandbox.commit = lambda: pytest.fail("A cancelled result must not commit")
    handle = process_agent.run(agskill("cancel", "cancel"), agdata())
    assert started.wait(15)
    process_agent.cancel(handle)
    assert handle.wait(timeout=20).error == "agent invocation cancelled"
    assert signals == ["kill"]


def test_parent_pause_intent_is_applied_before_the_first_attempt(process_agent):
    def attempt(_request):
        assert process_agent._test_daemon._agent_paused
        return HarnessAttemptResult(ok=True, final_text="paused before attempt")

    process_agent._test_attempt = attempt
    process_agent.pause()
    result = process_agent.run(agskill("pause", "pause"), agdata()).wait(timeout=20)
    assert result.to_dict() == {"result": "paused before attempt"}


@pytest.mark.parametrize("shared_sandbox", [True, False])
def test_agents_serialize_only_when_sharing_a_sandbox(
    process_agent, tmp_path, monkeypatch, shared_sandbox
):
    first_started = threading.Event()
    release_first = threading.Event()
    second_waiting_to_execute = threading.Event()
    second_started = threading.Event()
    sandbox = process_agent.sandbox
    reservation = sandbox._execution_lock
    configuration = process_agent.get_config_copy()
    configuration.agent.log_dir = str(tmp_path / "second")
    if shared_sandbox:
        second_sandbox = sandbox
    else:
        second_sandbox = agSandbox("separate-process-test", agconfig=configuration)
        process_agent._register_test_cleanup(second_sandbox.destroy)
        second_sandbox.exec_detached = sandbox.exec_detached
        second_sandbox._has_pending_background_work = lambda: True
    second_agent = agent(sandbox=second_sandbox, agconfig=configuration)
    process_agent._register_test_cleanup(second_agent.data_logger.stop)

    class ObservedReservation:
        def __enter__(self):
            second_waiting_to_execute.set()
            return reservation.__enter__()

        def __exit__(self, *args):
            return reservation.__exit__(*args)

    def attempt(request):
        if "first" in request.prompt.system_instruction:
            first_started.set()
            assert release_first.wait(15)
        else:
            second_started.set()
        return HarnessAttemptResult(ok=True, final_text=request.prompt.system_instruction)

    process_agent._test_attempt = attempt
    first = process_agent.run(agskill("first", "first"), agdata())
    assert first_started.wait(15)
    if shared_sandbox:
        monkeypatch.setattr(sandbox, "_execution_lock", ObservedReservation())
    try:
        second = second_agent.run(agskill("second", "second"), agdata())
        if shared_sandbox:
            assert second_waiting_to_execute.wait(5)
            assert second_agent.engine.host_engine_pid is None
        else:
            assert second_started.wait(10)
            assert first.is_pending()
            assert second_agent.engine.host_engine_pid != process_agent.engine.host_engine_pid
    finally:
        release_first.set()
    assert first.wait(timeout=20).result == "first"
    assert second.wait(timeout=20).result == "second"
    assert process_agent.engine.host_engine_pid != second_agent.engine.host_engine_pid


def test_process_model_dispatch_applies_live_patch_and_persists_stream(process_agent, tmp_path):
    started = threading.Event()
    proceed = threading.Event()
    observed_prompts = []
    reply = {
        "role": "assistant",
        "blocks": [
            {"type": "text", "text": "worker stream"},
            {
                "type": "metadata",
                "usage": {"prompt_tokens": 12, "completion_tokens": 2},
                "stop_reason": "stop",
            },
        ],
    }
    replay_path = str(tmp_path / "replay.db")
    replay = agDataLogger(agconfig(dataloggerconfig(db_path=replay_path)))
    replay.start()
    store = MessageStore()
    replay.record_llm_exchange(
        "replay",
        exchange_type="llm_block",
        message_store=store,
        harness_message_hashes=[],
        patched_message_hashes=[],
        response_message_hashes=store.add_messages([reply]),
    )
    replay.stop()

    configuration = process_agent.get_config_copy()
    configuration.llm.provider = "mock"
    configuration.llm.replay_db_path = replay_path
    configuration.llm.timing_mode = "instant"
    configuration.llm.replay_dispatch_hook = observed_prompts.append
    process_agent.change_config(configuration)
    original = MessageBlock("user", {"type": "text", "text": "original"})

    def attempt(request):
        started.set()
        assert proceed.wait(15)
        daemon = process_agent.sandbox._agency_harness_daemon_handles[str(process_agent.agname)]
        host = HostServicesClient(daemon.host_uds_path, timeout_s=5)
        host.register_attempt_token(request.attempt_token)
        try:
            frames = list(
                host.dispatch_stream(
                    request.attempt_token,
                    {
                        "messages": [
                            {"role": "user", "blocks": [original.to_dict()]},
                        ]
                    },
                )
            )
        finally:
            host.client.close()
        assert frames[-1]["type"] == "done"
        return HarnessAttemptResult(ok=True, final_text="worker stream")

    process_agent._test_attempt = attempt
    result = process_agent.run(agskill("stream", "stream"), agdata())
    assert started.wait(15)
    try:
        process_agent.pause()
        process_agent.patch_history(
            original, [MessageBlock("user", {"type": "text", "text": "patched"})]
        )
        process_agent.resume()
    finally:
        proceed.set()
    assert result.wait(timeout=20).to_dict() == {"result": "worker stream"}
    assert observed_prompts[0]["messages"][0]["blocks"][0]["text"] == "patched"
    process_agent.data_logger.flush()
    database = process_agent.agconfig.data_logger.db_path
    (exchange,) = read_llm_exchanges(database, exchange_type="llm_block")
    assert exchange["prompt"][0]["text"] == "patched"
    assert exchange["response"][0]["text"] == "worker stream"
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM stream_deltas").fetchone() == (0,)


def test_model_usage_tracker_spans_multiple_worker_processes(process_agent, tmp_path):
    reply = {
        "role": "assistant",
        "blocks": [
            {"type": "text", "text": "answer"},
            {
                "type": "metadata",
                "usage": {"prompt_tokens": 12, "completion_tokens": 2},
                "stop_reason": "stop",
            },
        ],
    }
    replay_path = str(tmp_path / "replay-usage.db")
    replay = agDataLogger(agconfig(dataloggerconfig(db_path=replay_path)))
    replay.start()
    store = MessageStore()
    replay.record_llm_exchange(
        "replay",
        exchange_type="llm_block",
        message_store=store,
        harness_message_hashes=[],
        patched_message_hashes=[],
        response_message_hashes=store.add_messages([reply]),
    )
    replay.stop()
    configuration = process_agent.get_config_copy()
    configuration.llm.provider = "mock"
    configuration.llm.replay_db_path = replay_path
    process_agent.change_config(configuration)
    prompt = [{"role": "user", "blocks": [{"type": "text", "text": "question"}]}]
    token_counts = []

    def attempt(request):
        daemon = process_agent.sandbox._agency_harness_daemon_handles[str(process_agent.agname)]
        host = HostServicesClient(daemon.host_uds_path, timeout_s=5)
        host.register_attempt_token(request.attempt_token)
        try:
            response = host.dispatch(request.attempt_token, {"messages": prompt})["message"]
        finally:
            host.client.close()
        token_counts.append(response["blocks"][-1]["new_prompt_tokens"])
        prompt.extend(
            [response, {"role": "user", "blocks": [{"type": "text", "text": "follow-up"}]}]
        )
        return HarnessAttemptResult(ok=True, final_text="answer")

    process_agent._test_attempt = attempt
    skill = agskill("usage", "usage")
    assert process_agent.run(skill, agdata()).wait(timeout=20).result == "answer"
    assert process_agent.run(skill, agdata()).wait(timeout=20).result == "answer"
    assert token_counts == [12, 0]


def test_worker_exit_discards_without_committing(process_agent):
    started = threading.Event()
    release = threading.Event()
    discarded = []

    def attempt(_request):
        started.set()
        assert release.wait(15)
        return HarnessAttemptResult(ok=True, final_text="late result")

    process_agent._test_attempt = attempt
    pool = process_agent._orchestrator.agresource_pool
    pool.acquire_cpu_mem(process_agent.sandbox, cpus=1)
    process_agent.sandbox._virtual_gpu_count_requested = 1
    process_agent.sandbox.rm_container = lambda: discarded.append("discarded")
    process_agent.sandbox.commit = lambda: pytest.fail("A dead worker must not commit")
    result = process_agent.run(agskill("crash", "crash"), agdata())
    assert started.wait(15)
    try:
        process_agent.engine._child.kill()
        assert "Host engine process disconnected" in result.wait(timeout=20).error
        assert discarded == ["discarded"]
        assert pool.cpus_acquired == 0
        assert process_agent.sandbox._virtual_gpu_count_requested == 0
    finally:
        release.set()


def test_control_rpc_works_while_a_callback_is_waiting():
    left_socket, right_socket = socket.socketpair()
    waiting = threading.Event()
    release = threading.Event()
    results = []

    def block():
        waiting.set()
        assert release.wait(5)
        return {"binary": b"\x00\xff", "tuple": (1, 2)}

    left = EngineChannel(left_socket, max_bytes=4096, operations={"blocked": block})
    right = EngineChannel(right_socket, max_bytes=4096, operations={"control": lambda: "ok"})
    left.start()
    right.start()
    caller = threading.Thread(target=lambda: results.append(right.call("blocked")))
    caller.start()
    try:
        assert waiting.wait(5)
        assert left.call("control", reply_timeout=5) == "ok"
        with pytest.raises(EngineOperationError, match="Unsupported engine operation"):
            left.call("unknown", reply_timeout=5)
        release.set()
        caller.join(timeout=5)
        assert results == [{"binary": b"\x00\xff", "tuple": (1, 2)}]
    finally:
        release.set()
        left.close()
        right.close()
        caller.join(timeout=5)
    with pytest.raises(EngineDisconnected):
        left.call("control", reply_timeout=5)


def test_protocol_rejects_oversized_frame_without_waiting_for_payload():
    left_socket, right_socket = socket.socketpair()
    receiver = EngineChannel(left_socket, max_bytes=512)
    receiver.start()
    with right_socket:
        right_socket.sendall(struct.pack("!I", 513))
        assert receiver.closed.wait(5)
    receiver.join_reader(5)


def test_worker_rejects_mismatched_protocol_before_initializing():
    from agency.engine.process_protocol import PROTOCOL_VERSION
    from agency.engine.process_worker import EngineWorker

    parent_control, worker_control = socket.socketpair()
    parent_data, worker_data = socket.socketpair()
    worker = EngineWorker(worker_control, worker_data)
    control = EngineChannel(parent_control, max_bytes=4096)
    data = EngineChannel(parent_data, max_bytes=4096)
    worker.data.start()
    worker.control.start()
    control.start()
    data.start()
    try:
        with pytest.raises(EngineOperationError, match="Incompatible host engine protocol"):
            control.call("hello", PROTOCOL_VERSION + 1, reply_timeout=5)
        with pytest.raises(EngineOperationError, match="compatible handshake"):
            data.call("initialize", {}, reply_timeout=5)
    finally:
        control.close()
        data.close()
        worker.control.close()
        worker.data.close()


@pytest.mark.parametrize("checkpoint_ok", [True, False])
def test_checkpoint_result_controls_session_publication(process_agent, checkpoint_ok):
    process_agent._test_attempt = lambda request: HarnessAttemptResult(
        ok=True, final_text="prepared", session_id="new-session", session_blob_b64="YQ=="
    )
    process_agent.sandbox.commit = lambda: checkpoint_ok
    result = process_agent.run(agskill("checkpoint", "checkpoint"), agdata()).wait(timeout=20)
    process_agent.context.resolve_prev_dependencies()
    if checkpoint_ok:
        assert result.result == "prepared"
        assert process_agent.context.harness_sessions["native"]["session_id"] == "new-session"
    else:
        assert "Sandbox checkpoint was not created" in result.error
        assert process_agent.context.harness_sessions == {}

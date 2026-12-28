from __future__ import annotations

import base64
import errno
import socket
import threading
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from agency.configs.agconfig import DEFAULT_HARNESS_API_PORT, RESERVED_PORTS, agconfig
from agency.engine.clients import HarnessInteractionClient
from agency.harness import daemon
from agency.harness.adapters.base import (
    AdapterRuntime,
    AttemptResult,
    HarnessAdapter,
)
from agency.harness.daemon import _HarnessApiServer, HarnessManager
from agency.harness.protocol import HarnessAttemptRequest, HarnessAttemptResult, PromptPayload


def test_render_attempt_prompt_includes_system_instruction_for_a_fresh_session():
    request = HarnessAttemptRequest(
        prompt=PromptPayload("system prompt", "user turn"),
        harness="fake",
    )
    assert daemon._render_attempt_prompt(request) == "system prompt\n\nuser turn"


def test_render_attempt_prompt_drops_system_instruction_when_resuming_a_session():
    # A resumed harness session already has the system instruction from the
    # attempt that established it -- retyping it here would duplicate it in
    # the harness's own transcript. Covers both a schema retry (which resumes
    # the attempt it's retrying) and any later turn on a persistent agent.
    request = HarnessAttemptRequest(
        prompt=PromptPayload("system prompt", "user turn"),
        harness="fake",
        resume_session_id="session-1",
    )
    assert daemon._render_attempt_prompt(request) == "user turn"


def test_render_attempt_prompt_keeps_output_instruction_when_resuming():
    request = HarnessAttemptRequest(
        prompt=PromptPayload("system prompt", "user turn", "output instruction"),
        harness="fake",
        resume_session_id="session-1",
    )
    assert daemon._render_attempt_prompt(request) == "user turn\n\noutput instruction"


def test_render_attempt_prompt_includes_output_instruction_on_a_fresh_session():
    request = HarnessAttemptRequest(
        prompt=PromptPayload("system prompt", "user turn", "output instruction"),
        harness="fake",
    )
    assert (
        daemon._render_attempt_prompt(request) == "system prompt\n\nuser turn\n\noutput instruction"
    )


class _FakePingClient:
    """Records every POST made through it in the shared `posted` list --
    stands in for httpx.Client so _ping_daemon_lifecycle's tests don't need
    a real UDS listener."""

    def __init__(self, posted, *, raise_on_post=False, **_kwargs):
        self._posted = posted
        self._raise_on_post = raise_on_post

    def post(self, path, json):
        if self._raise_on_post:
            raise ConnectionError("daemon-side socket already gone")
        self._posted.append((path, json))
        return SimpleNamespace(status_code=200)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def test_ping_daemon_lifecycle_posts_a_started_event(monkeypatch):
    posted = []
    monkeypatch.setattr(daemon.httpx, "Client", lambda **kw: _FakePingClient(posted, **kw))
    daemon._ping_daemon_lifecycle("/tmp/fake.sock", "harness_daemon_started", "agent-1")

    assert len(posted) == 1
    path, body = posted[0]
    assert path == "/interaction/daemon_ping"
    assert body["type"] == "harness_daemon_started"
    assert body["payload"]["engine"] == "agent-1"
    assert "reason" not in body["payload"]
    assert body["term_message"] == "[agent-1] DAEMON started"


def test_ping_daemon_lifecycle_posts_an_exiting_event_with_its_reason(monkeypatch):
    posted = []
    monkeypatch.setattr(daemon.httpx, "Client", lambda **kw: _FakePingClient(posted, **kw))
    daemon._ping_daemon_lifecycle(
        "/tmp/fake.sock", "harness_daemon_exiting", "agent-1", reason="signal 15"
    )

    assert len(posted) == 1
    _path, body = posted[0]
    assert body["type"] == "harness_daemon_exiting"
    assert body["payload"]["reason"] == "signal 15"
    assert body["term_message"] == "[agent-1] DAEMON exiting: signal 15"


def test_ping_daemon_lifecycle_never_raises_when_the_post_fails(monkeypatch):
    monkeypatch.setattr(
        daemon.httpx, "Client", lambda **kw: _FakePingClient([], raise_on_post=True, **kw)
    )
    daemon._ping_daemon_lifecycle("/tmp/fake.sock", "harness_daemon_started", "agent-1")


@pytest.mark.parametrize(
    "event_type,label",
    [
        ("harness_daemon_setting_up_env", "setting up env"),
        ("harness_daemon_starting", "starting"),
        ("harness_daemon_dispatching_attempt", "dispatching attempt"),
        ("harness_daemon_attempt_completed", "attempt completed"),
        ("harness_daemon_signal_received", "signal received"),
    ],
)
def test_ping_daemon_lifecycle_derives_a_readable_label_from_any_event_type(
    monkeypatch, event_type, label
):
    posted = []
    monkeypatch.setattr(daemon.httpx, "Client", lambda **kw: _FakePingClient(posted, **kw))
    daemon._ping_daemon_lifecycle("/tmp/fake.sock", event_type, "agent-1")

    assert len(posted) == 1
    _path, body = posted[0]
    assert body["type"] == event_type
    assert body["term_message"] == f"[agent-1] DAEMON {label}"


def test_ping_daemon_lifecycle_passes_extra_fields_into_the_payload_only(monkeypatch):
    posted = []
    monkeypatch.setattr(daemon.httpx, "Client", lambda **kw: _FakePingClient(posted, **kw))
    daemon._ping_daemon_lifecycle(
        "/tmp/fake.sock",
        "harness_daemon_attempt_completed",
        "agent-1",
        request_id="req-1",
        ok=False,
        error="boom",
    )

    assert len(posted) == 1
    _path, body = posted[0]
    assert body["payload"]["request_id"] == "req-1"
    assert body["payload"]["ok"] is False
    assert body["payload"]["error"] == "boom"
    # Extra fields don't leak into the printed line -- only `reason` does.
    assert body["term_message"] == "[agent-1] DAEMON attempt completed"


@pytest.mark.parametrize("sandbox_payload", [None, "serialized-tools"])
def test_adapter_session_blob_crosses_daemon_protocol(monkeypatch, sandbox_payload):
    seen = {}

    class FakeAdapter(HarnessAdapter):
        engine_key = "fake"

        def run_daemon_attempt(self, runtime, **kwargs):
            seen["runtime"] = runtime
            seen.update(kwargs)
            return AttemptResult(
                ok=True,
                final_text="done",
                session_id="session-2",
                session_blob=b"updated session state",
            )

    monkeypatch.setattr(
        HarnessAdapter,
        "for_config",
        classmethod(lambda cls, name, config: FakeAdapter(config)),
    )
    request = HarnessAttemptRequest(
        prompt=PromptPayload("system", "user"),
        harness="fake",
        max_turns=7,
        resume_session_id="session-1",
        prior_session_blob_b64=base64.b64encode(b"prior session state").decode("ascii"),
        attempt_token="attempt-one",
        sandbox_mcp_tools_b64=sandbox_payload,
    )

    result = daemon._run_adapter_attempt(
        request,
        agconfig(),
        "http://127.0.0.1:8766",
        "model",
        "agent-1",
        object(),
        lambda handle: None,
        lambda handler: None,
    )

    assert seen["resume_session_id"] == "session-1"
    assert seen["prior_session_blob"] == b"prior session state"
    assert seen["max_turns"] == 7
    assert isinstance(seen["runtime"], AdapterRuntime)
    assert seen["runtime"].engine_name == "agent-1"
    assert seen["runtime"].model == "model"
    assert seen["runtime"].token == "attempt-one"
    assert seen["runtime"].has_sandbox_mcp_tools is (sandbox_payload is not None)
    assert result.session_id == "session-2"
    assert base64.b64decode(result.session_blob_b64) == b"updated session state"


def test_an_adapter_records_its_cli_log_under_the_attempt_token(monkeypatch):
    recorded = []

    class FakeAdapter(HarnessAdapter):
        def run_daemon_attempt(self, runtime, **kwargs):
            runtime.record_cli_log({"text": "started"})
            return AttemptResult(ok=True)

    monkeypatch.setattr(
        HarnessAdapter,
        "for_config",
        classmethod(lambda cls, name, config: FakeAdapter(config)),
    )
    request = HarnessAttemptRequest(
        prompt=PromptPayload("system", "user"), harness="fake", attempt_token="attempt-one"
    )

    daemon._run_adapter_attempt(
        request,
        agconfig(),
        "http://127.0.0.1:8766",
        "model",
        "agent-1",
        object(),
        lambda handle: None,
        lambda handler: None,
        record_harness_cli_log=lambda token, payload: recorded.append((token, payload)),
    )

    assert recorded == [("attempt-one", {"text": "started"})]


def test_daemon_dispatch_selects_adapter_from_request(monkeypatch):
    request = HarnessAttemptRequest(
        prompt=PromptPayload("system", "user"),
        harness="claude_code",
        max_turns=4,
        attempt_token="attempt-one",
    )
    expected = HarnessAttemptResult(ok=True, final_text="done")
    seen = []
    manager = HarnessManager.__new__(HarnessManager)
    manager._agconfig = agconfig()
    manager._harness = "claude_code"
    manager._bootstrapped = True
    manager._engine_name = "agent-1"
    manager._attempt_lock = threading.Lock()
    manager._current_attempt_token = None
    manager._control_lock = threading.Lock()
    manager._current_control_handle = None
    manager._agent_paused = False
    manager._persistent = False
    manager._live_control_handle = None
    policy = object()

    class HarnessApi:
        base_url = "http://127.0.0.1:8766"

        def __init__(self):
            self.events = []

        def register_attempt_token(self, token):
            self.events.append(("register", token))

        def clear_attempt_token(self, token):
            self.events.append(("clear", token))
            return True

        def resolve_model(self, token):
            self.events.append(("resolve", token))
            return "model"

        def syscall_policy(self, token, **_kwargs):
            self.events.append(("policy", token))
            return policy

        def record_harness_cli_log(self, token, payload):
            self.events.append(("cli_log", token))

    manager._harness_api = HarnessApi()
    manager._attempt_handler = manager._run_adapter_request

    def run_adapter(
        got_request,
        config,
        base_url,
        model,
        engine_name,
        syscall_policy,
        register_control_handle,
        register_redirect,
        *,
        record_harness_cli_log,
        launch_process,
    ):
        seen.append((got_request, config, base_url, model, engine_name, syscall_policy))
        return expected

    monkeypatch.setattr(daemon, "_run_adapter_attempt", run_adapter)

    assert manager._dispatch_attempt(request) is expected
    assert seen == [
        (
            request,
            manager._agconfig,
            "http://127.0.0.1:8766",
            "model",
            "agent-1",
            policy,
        )
    ]
    assert manager._harness_api.events == [
        ("register", "attempt-one"),
        ("resolve", "attempt-one"),
        ("policy", "attempt-one"),
        ("clear", "attempt-one"),
    ]
    assert manager._current_attempt_token is None


def test_daemon_dispatch_pings_dispatching_then_completed(monkeypatch):
    request = HarnessAttemptRequest(
        prompt=PromptPayload("system", "user"),
        harness="claude_code",
        request_id="req-1",
        attempt_token="attempt-one",
    )
    expected = HarnessAttemptResult(ok=True, final_text="done")
    manager = HarnessManager.__new__(HarnessManager)
    manager._agconfig = agconfig()
    manager._harness = "claude_code"
    manager._bootstrapped = True
    manager._engine_name = "agent-1"
    manager._host_uds_path = "/tmp/fake-host.sock"
    manager._attempt_lock = threading.Lock()
    manager._current_attempt_token = None
    manager._control_lock = threading.Lock()
    manager._current_control_handle = None
    manager._agent_paused = False
    manager._persistent = False
    manager._live_control_handle = None
    manager._harness_api = type(
        "HarnessApi",
        (),
        {
            "register_attempt_token": lambda self, token: None,
            "clear_attempt_token": lambda self, token: True,
        },
    )()
    manager._attempt_handler = lambda _request: expected

    pings = []
    monkeypatch.setattr(
        daemon,
        "_ping_daemon_lifecycle",
        lambda uds, event_type, engine, **extra: pings.append((uds, event_type, engine, extra)),
    )

    assert manager._dispatch_attempt(request) is expected
    assert [p[1] for p in pings] == [
        "harness_daemon_dispatching_attempt",
        "harness_daemon_attempt_completed",
    ]
    for uds, _event_type, engine, _extra in pings:
        assert uds == "/tmp/fake-host.sock"
        assert engine == "agent-1"
    assert pings[0][3] == {"request_id": "req-1"}
    assert pings[1][3] == {"request_id": "req-1", "ok": True, "error": None}


def test_daemon_dispatch_does_not_ping_completed_when_the_handler_raises(monkeypatch):
    request = HarnessAttemptRequest(
        prompt=PromptPayload("system", "user"),
        harness="claude_code",
        attempt_token="attempt-one",
    )
    manager = HarnessManager.__new__(HarnessManager)
    manager._agconfig = agconfig()
    manager._harness = "claude_code"
    manager._engine_name = "agent-1"
    manager._host_uds_path = "/tmp/fake-host.sock"
    manager._attempt_lock = threading.Lock()
    manager._current_attempt_token = None
    manager._control_lock = threading.Lock()
    manager._current_control_handle = None
    manager._agent_paused = False
    manager._persistent = False
    manager._live_control_handle = None
    manager._harness_api = type(
        "HarnessApi",
        (),
        {
            "register_attempt_token": lambda self, token: None,
            "clear_attempt_token": lambda self, token: True,
        },
    )()

    def fail(_request):
        raise RuntimeError("boom")

    manager._attempt_handler = fail

    pings = []
    monkeypatch.setattr(
        daemon,
        "_ping_daemon_lifecycle",
        lambda uds, event_type, engine, **extra: pings.append(event_type),
    )

    with pytest.raises(RuntimeError, match="boom"):
        manager._dispatch_attempt(request)

    assert pings == ["harness_daemon_dispatching_attempt"]


def test_daemon_rejects_missing_attempt_token_without_registering():
    manager = HarnessManager.__new__(HarnessManager)
    manager._attempt_lock = threading.Lock()
    manager._current_attempt_token = None
    manager._control_lock = threading.Lock()
    manager._current_control_handle = None
    manager._agent_paused = False
    manager._persistent = False
    manager._live_control_handle = None
    manager._harness_api = type(
        "HarnessApi",
        (),
        {"register_attempt_token": lambda self, token: (_ for _ in ()).throw(AssertionError())},
    )()
    manager._attempt_handler = lambda _request: (_ for _ in ()).throw(AssertionError())

    result = manager._dispatch_attempt(
        HarnessAttemptRequest(
            prompt=PromptPayload("system", "user"),
            harness="claude_code",
        )
    )

    assert result.ok is False
    assert result.error_message == "missing harness attempt token"


def test_daemon_revokes_attempt_token_when_handler_raises():
    events = []
    manager = HarnessManager.__new__(HarnessManager)
    manager._agconfig = agconfig()
    manager._attempt_lock = threading.Lock()
    manager._current_attempt_token = None
    manager._control_lock = threading.Lock()
    manager._current_control_handle = None
    manager._agent_paused = False
    manager._persistent = False
    manager._live_control_handle = None
    manager._harness_api = type(
        "HarnessApi",
        (),
        {
            "register_attempt_token": lambda self, token: events.append(("register", token)),
            "clear_attempt_token": lambda self, token: events.append(("clear", token)),
        },
    )()

    def fail(_request):
        raise RuntimeError("adapter failed")

    manager._attempt_handler = fail
    request = HarnessAttemptRequest(
        prompt=PromptPayload("system", "user"),
        harness="claude_code",
        attempt_token="attempt-one",
    )

    try:
        manager._dispatch_attempt(request)
    except RuntimeError as exc:
        assert str(exc) == "adapter failed"
    else:
        raise AssertionError("handler failure was swallowed")

    assert events == [("register", "attempt-one"), ("clear", "attempt-one")]
    assert manager._current_attempt_token is None


def _adapter_request_manager(*, bootstrapped: bool):
    """A HarnessManager stripped to just what _run_adapter_request() reads,
    with a _harness_api fake that fails loudly if reached before bootstrap
    should have already happened."""
    manager = HarnessManager.__new__(HarnessManager)
    manager._agconfig = agconfig()
    manager._harness = "codex"
    manager._bootstrapped = bootstrapped
    manager._current_attempt_token = "attempt-one"
    manager._live_local_token = None
    manager._persistent = False
    manager._engine_name = "agent-1"

    def _unexpected(*_args, **_kwargs):
        raise AssertionError("must not run before bootstrap completes")

    manager._harness_api = type(
        "HarnessApi",
        (),
        {
            "base_url": "http://127.0.0.1:8766",
            "resolve_model": (lambda self, token: "model") if bootstrapped else _unexpected,
            "syscall_policy": (lambda self, token, **kw: object()) if bootstrapped else _unexpected,
            "record_harness_cli_log": lambda self, token, payload: None,
        },
    )()
    return manager


def test_run_adapter_request_reports_bootstrap_failure_without_running_the_harness(monkeypatch):
    manager = _adapter_request_manager(bootstrapped=False)
    monkeypatch.setattr(
        daemon,
        "prepare_harness_executable_local",
        lambda harness, config: (_ for _ in ()).throw(RuntimeError("codex executable missing")),
    )
    monkeypatch.setattr(
        daemon,
        "_run_adapter_attempt",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not run the harness")),
    )
    request = HarnessAttemptRequest(
        prompt=PromptPayload("system", "user"), harness="codex", attempt_token="attempt-one"
    )

    result = manager._run_adapter_request(request)

    assert result.ok is False
    assert "codex executable missing" in result.error_message
    # Not sticky on failure -- a transient bootstrap problem (e.g. pip
    # install briefly lacking network) should be retried on the next attempt.
    assert manager._bootstrapped is False


def test_run_adapter_request_skips_bootstrap_once_already_done(monkeypatch):
    manager = _adapter_request_manager(bootstrapped=True)
    calls = []
    monkeypatch.setattr(
        daemon,
        "prepare_harness_executable_local",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("bootstrap must not re-run")),
    )
    expected = HarnessAttemptResult(ok=True, final_text="done")
    monkeypatch.setattr(
        daemon, "_run_adapter_attempt", lambda *a, **kw: calls.append(a) or expected
    )
    request = HarnessAttemptRequest(
        prompt=PromptPayload("system", "user"), harness="codex", attempt_token="attempt-one"
    )

    result = manager._run_adapter_request(request)

    assert result == expected
    assert len(calls) == 1


def test_harness_manager_start_pings_starting_before_bringing_up_servers(monkeypatch):
    manager = HarnessManager.__new__(HarnessManager)
    manager._agconfig = agconfig()
    manager._engine_name = "agent-1"
    manager._host_uds_path = "/tmp/fake-host.sock"
    calls = []
    manager._harness_api = type("HarnessApi", (), {"start": lambda self: calls.append("api")})()
    manager._interaction_server = type(
        "InteractionServer", (), {"start": lambda self: calls.append("interaction") or "started"}
    )()

    monkeypatch.setattr(
        daemon,
        "_ping_daemon_lifecycle",
        lambda uds, event_type, engine, **extra: calls.append(("ping", event_type, uds, engine)),
    )

    assert manager.start() == "started"
    assert calls == [
        ("ping", "harness_daemon_starting", "/tmp/fake-host.sock", "agent-1"),
        "api",
        "interaction",
    ]


def test_harness_manager_returns_attempt_result_on_original_rpc():
    socket_dir = Path(f"/tmp/agency-daemon-{uuid.uuid4().hex[:8]}")
    socket_dir.mkdir()
    socket_path = socket_dir / "sandbox.sock"
    request = HarnessAttemptRequest(
        prompt=PromptPayload("system", "user", "output"),
        harness="claude_code",
        max_turns=8,
        attempt_token="attempt-one",
    )
    expected = HarnessAttemptResult(
        ok=True,
        final_text="mock daemon result",
        input_tokens=5,
        output_tokens=2,
        session_id="session-1",
        session_blob_b64="c2Vzc2lvbiBzdGF0ZQ==",
    )
    seen = []
    manager = HarnessManager(
        str(socket_path),
        str(socket_dir / "host.sock"),
        "agent-1",
        "claude_code",
        attempt_handler=lambda got_request: seen.append(got_request) or expected,
        harness_api_port=0,
    )

    try:
        manager.start()
        with HarnessInteractionClient(str(socket_path), timeout_s=2.0) as client:
            assert client.is_ready()
            result = client.run_harness_attempt(request)
    finally:
        manager.stop()
        socket_path.unlink(missing_ok=True)
        socket_dir.rmdir()

    assert seen == [request]
    assert result == expected


def test_host_syscall_policy_check_forwards_hooked_syscalls_to_host_services():
    from types import SimpleNamespace

    from agency.harness.daemon import _HostSyscallPolicy

    class _FakeHostServices:
        def __init__(self):
            self.check_calls = []
            self.complete_calls = []

        def check_syscall_policy(self, token, syscall, idempotency_key=None):
            self.check_calls.append((token, syscall))
            return (True, None, "call-1")

        def complete_syscall_policy(self, token, call_id, return_value):
            self.complete_calls.append((token, call_id, return_value))

    host_services = _FakeHostServices()
    policy = _HostSyscallPolicy(
        host_services, "attempt-token", hooked_syscalls=frozenset({"openat"})
    )
    event = SimpleNamespace(syscall="openat")

    decision = policy.check(None, event)
    assert decision == (True, None, "call-1")
    assert host_services.check_calls == [("attempt-token", event)]

    policy.check_completion(None, "call-1", 3)
    assert host_services.complete_calls == [("attempt-token", "call-1", 3)]


def test_host_syscall_policy_check_completion_is_a_noop_without_a_call_id():
    from agency.harness.daemon import _HostSyscallPolicy

    class _FakeHostServices:
        def __init__(self):
            self.complete_calls = []

        def complete_syscall_policy(self, token, call_id, return_value):
            self.complete_calls.append((token, call_id, return_value))

    host_services = _FakeHostServices()
    policy = _HostSyscallPolicy(host_services, "attempt-token")

    policy.check_completion(None, None, 3)
    assert host_services.complete_calls == []


@pytest.mark.parametrize("completion", [False, True])
@pytest.mark.parametrize("retired", [False, True])
def test_syscall_racing_attempt_retirement_preserves_the_tracer(monkeypatch, completion, retired):
    from agency.harness._syscall_event import agsyscallevent
    from agency.harness.clients.host_services_client import HostServicesClient
    from agency.harness.daemon import _HostSyscallPolicy

    bridge = HostServicesClient("/unused/host.sock")
    bridge.register_attempt_token("attempt-token")
    policy = _HostSyscallPolicy(bridge, "attempt-token")

    def racing_request(*args, **kwargs):
        if retired:
            bridge.clear_attempt_token("attempt-token")
        raise RuntimeError("request failed")

    monkeypatch.setattr(bridge.client, "post", racing_request)
    event = agsyscallevent(
        syscall="execve", pid=1, tid=1, argv=[], envp={}, path="/bin/true", timestamp=0
    )
    invoke = (
        (lambda: policy.check_completion(None, "admitted-call", 0))
        if completion
        else (lambda: policy.check(None, event))
    )
    try:
        if retired:
            result = invoke()
            assert (
                result is None
                if completion
                else result == (False, "inactive harness attempt", None, None, None, None)
            )
        else:
            with pytest.raises(RuntimeError, match="request failed"):
                invoke()
    finally:
        bridge.close()


def _connection_reset():
    import httpx

    return httpx.ReadError("[Errno 104] Connection reset by peer")


def _policy_with_scripted_host(monkeypatch, outcomes, *, token_valid=True):
    from types import SimpleNamespace

    from agency.harness import daemon as daemon_module
    from agency.harness.daemon import _HostSyscallPolicy

    waits = []
    monkeypatch.setattr(daemon_module, "_retry_wait", waits.append)

    class _ScriptedHost:
        def __init__(self):
            self.check_keys = []
            self.complete_calls = 0

        def validate_token(self, token):
            return token_valid

        def check_syscall_policy(self, token, syscall, idempotency_key=None):
            self.check_keys.append(idempotency_key)
            outcome = outcomes[len(self.check_keys) - 1]
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        def complete_syscall_policy(self, token, call_id, return_value):
            self.complete_calls += 1
            outcome = outcomes[self.complete_calls - 1]
            if isinstance(outcome, BaseException):
                raise outcome

    host = _ScriptedHost()
    policy = _HostSyscallPolicy(host, "attempt-token", hooked_syscalls=frozenset({"openat"}))
    return policy, host, waits, SimpleNamespace(syscall="openat", pid=7)


def test_host_syscall_policy_retries_a_reset_connection_with_one_idempotency_key(monkeypatch):
    admitted = (True, None, "call-1", None, None)
    policy, host, waits, event = _policy_with_scripted_host(
        monkeypatch, [_connection_reset(), _connection_reset(), admitted]
    )

    assert policy.check(None, event) == admitted
    assert len(host.check_keys) == 3
    assert len(set(host.check_keys)) == 1 and host.check_keys[0]
    assert waits == [0.05, 0.2]


def test_host_syscall_policy_uses_a_fresh_idempotency_key_per_syscall(monkeypatch):
    admitted = (True, None, "call-1", None, None)
    policy, host, _waits, event = _policy_with_scripted_host(monkeypatch, [admitted, admitted])

    policy.check(None, event)
    policy.check(None, event)

    assert len(set(host.check_keys)) == 2


def test_host_syscall_policy_denies_one_syscall_when_the_host_stays_unreachable(
    monkeypatch, capsys
):
    policy, host, waits, event = _policy_with_scripted_host(monkeypatch, [_connection_reset()] * 4)

    allowed, reason, call_id, env_overrides, gpu_state, hidden_devices = policy.check(None, event)

    assert (allowed, call_id, env_overrides, gpu_state, hidden_devices) == (
        False,
        None,
        None,
        None,
        None,
    )
    assert "host unreachable after 4 attempts" in reason and "Connection reset" in reason
    assert len(host.check_keys) == 4
    assert waits == [0.05, 0.2, 0.8]
    assert "denying openat (pid 7)" in capsys.readouterr().err


def test_host_syscall_policy_keeps_serving_after_a_denied_syscall(monkeypatch):
    admitted = (True, None, "call-1", None, None)
    policy, _host, _waits, event = _policy_with_scripted_host(
        monkeypatch, [_connection_reset()] * 4 + [admitted]
    )

    assert policy.check(None, event)[0] is False
    assert policy.check(None, event) == admitted


def test_host_syscall_policy_does_not_retry_an_error_that_is_not_a_lost_connection(monkeypatch):
    policy, host, waits, event = _policy_with_scripted_host(
        monkeypatch, [RuntimeError("host rejected the request")]
    )

    with pytest.raises(RuntimeError, match="host rejected the request"):
        policy.check(None, event)
    assert len(host.check_keys) == 1 and waits == []


def test_host_syscall_policy_completion_retries_then_drops_without_raising(monkeypatch, capsys):
    policy, host, waits, _event = _policy_with_scripted_host(
        monkeypatch, [_connection_reset(), None]
    )
    policy.check_completion(None, "call-1", 0)
    assert host.complete_calls == 2 and waits == [0.05]

    policy, host, waits, _event = _policy_with_scripted_host(monkeypatch, [_connection_reset()] * 4)
    policy.check_completion(None, "call-1", 0)
    assert host.complete_calls == 4 and waits == [0.05, 0.2, 0.8]
    assert "dropping completion of call call-1" in capsys.readouterr().err


def test_pause_finishes_before_a_concurrent_redirect_can_start():
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    manager = HarnessManager("/unused/sandbox", "/unused/host", "agent", "claude_code")
    pause_entered, release_pause = threading.Event(), threading.Event()
    redirect_requested, redirect_entered = threading.Event(), threading.Event()
    order = []

    def pause():
        pause_entered.set()
        assert release_pause.wait(3)
        order.append("paused")

    def deliver(message):
        redirect_entered.set()
        order.append("redirect")
        return True

    def redirect():
        redirect_requested.set()
        return manager.redirect("run", "message")

    manager._current_control_handle = SimpleNamespace(pause=pause)
    manager._current_request_id = "run"
    manager._register_redirect(deliver)
    with ThreadPoolExecutor(max_workers=2) as pool:
        paused = pool.submit(manager.control, "pause")
        assert pause_entered.wait(2)
        redirected = pool.submit(redirect)
        try:
            assert redirect_requested.wait(2)
            assert not redirect_entered.wait(0.1)
        finally:
            release_pause.set()
        paused.result(timeout=2)
        assert redirected.result(timeout=2)
    assert order == ["paused", "redirect"]


def _attempt_started(manager, request_id):
    """What _dispatch_attempt does when an attempt begins, before its CLI runs."""
    with manager._control_lock:
        manager._current_request_id = request_id
        manager._redirect_handler = None
        manager._redirect_registration_pending = manager._accepts_redirects
        manager._notify_redirect_changed()


def test_redirect_during_startup_waits_for_the_attempt_to_accept_it():
    from concurrent.futures import ThreadPoolExecutor

    manager = HarnessManager("/unused/sandbox", "/unused/host", "agent", "claude_code")
    _attempt_started(manager, "run")
    delivered = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        redirected = pool.submit(manager.redirect, "run", "early message")
        # Control stays deliverable while the redirect waits.
        pool.submit(manager.control, "pause").result(timeout=2)
        assert not redirected.done()
        manager._register_redirect(lambda message: delivered.append(message) or True)
        assert redirected.result(timeout=2) is True
    assert delivered == ["early message"]


def test_redirect_during_startup_falls_back_when_the_attempt_ends_first():
    from concurrent.futures import ThreadPoolExecutor

    manager = HarnessManager("/unused/sandbox", "/unused/host", "agent", "claude_code")
    _attempt_started(manager, "run")
    with ThreadPoolExecutor(max_workers=1) as pool:
        redirected = pool.submit(manager.redirect, "run", "early message")
        assert not redirected.done()
        manager._clear_control_handle()
        assert redirected.result(timeout=2) is False


def test_redirect_for_another_request_or_native_harness_does_not_wait():
    manager = HarnessManager("/unused/sandbox", "/unused/host", "agent", "claude_code")
    _attempt_started(manager, "run")
    assert manager.redirect("other", "message") is False
    native = HarnessManager("/unused/sandbox", "/unused/host", "agent", "native")
    _attempt_started(native, "run")
    assert native.redirect("run", "message") is False


def test_host_syscall_policy_short_circuits_unhooked_syscalls_by_default():
    """No hook for this syscall -- the decision must be `not default_to_deny`,
    computed locally, without ever *waiting* on the host RPC (proven here by
    blocking that RPC until after the assertion on `decision` already ran).
    The same admission RPC still fires in the background for logging, and
    its result must never gate the syscall. The syscall's real return value
    is reported later, under the call id chosen with the decision."""
    import threading
    from types import SimpleNamespace

    from agency.harness.daemon import _HostSyscallPolicy

    entered_rpc = threading.Event()
    release_rpc = threading.Event()
    completed = threading.Event()

    class _FakeHostServices:
        def __init__(self):
            self.check_calls = []
            self.complete_calls = []

        def check_syscall_policy(self, token, syscall, call_id=None):
            entered_rpc.set()
            assert release_rpc.wait(timeout=5), "test never released the blocked RPC"
            self.check_calls.append((token, syscall, call_id))
            return (True, None, call_id)

        def complete_syscall_policy(self, token, call_id, return_value, error=None):
            self.complete_calls.append((token, call_id, return_value, error))
            completed.set()

    host_services = _FakeHostServices()
    policy = _HostSyscallPolicy(
        host_services, "attempt-token", hooked_syscalls=frozenset({"openat"})
    )
    # Not "execve"/"execveat" -- those are always forced onto the
    # synchronous path (see _HostSyscallPolicy._ALWAYS_SYNCHRONOUS), so
    # they'd defeat the point of this short-circuit test.
    event = SimpleNamespace(syscall="open")

    allowed, reason, call_id, env_overrides, gpu_state, hidden_devices = policy.check(None, event)
    # check() already returned even though the background RPC is still
    # blocked (or hasn't even started) -- proves it never waited on it.
    assert (allowed, reason, env_overrides, gpu_state, hidden_devices) == (
        True,
        None,
        None,
        None,
        None,
    )
    assert isinstance(call_id, str) and len(call_id) == 32

    release_rpc.set()
    assert entered_rpc.wait(timeout=5)
    # The admission alone completes nothing: the result belongs to the tracer.
    assert host_services.complete_calls == []

    policy.check_completion(None, call_id, 0)
    assert completed.wait(timeout=5)
    assert host_services.check_calls == [("attempt-token", event, call_id)]
    assert host_services.complete_calls == [("attempt-token", call_id, 0, None)]


@pytest.mark.parametrize(
    "return_value, expected_error",
    [
        (0, None),
        (-errno.ECONNREFUSED, "ECONNREFUSED"),
        (-errno.ENETUNREACH, "ENETUNREACH"),
        (-errno.EINPROGRESS, None),  # a non-blocking connect that has started is not a failure
        (None, None),
        (-99999, None),  # not an errno: nothing to name
    ],
)
def test_background_admission_completion_reports_the_return_value_and_error_name(
    return_value, expected_error
):
    import threading
    from types import SimpleNamespace

    from agency.harness.daemon import _HostSyscallPolicy

    completed = threading.Event()
    recorded = []

    class _FakeHostServices:
        def check_syscall_policy(self, token, syscall, call_id=None):
            return (True, None, call_id)

        def complete_syscall_policy(self, token, call_id, return_value, error=None):
            recorded.append((return_value, error))
            completed.set()

    policy = _HostSyscallPolicy(_FakeHostServices(), "attempt-token")
    call_id = policy.check(None, SimpleNamespace(syscall="connect"))[2]

    policy.check_completion(None, call_id, return_value)

    assert completed.wait(timeout=5)
    assert recorded == [(return_value, expected_error)]


def test_background_completion_is_sent_only_after_its_admission_was_recorded():
    import threading
    from types import SimpleNamespace

    from agency.harness.daemon import _HostSyscallPolicy

    release_admission = threading.Event()
    completed = threading.Event()
    order = []

    class _FakeHostServices:
        def check_syscall_policy(self, token, syscall, call_id=None):
            assert release_admission.wait(timeout=5)
            order.append("admitted")
            return (True, None, call_id)

        def complete_syscall_policy(self, token, call_id, return_value, error=None):
            order.append(("completed", return_value, error))
            completed.set()

    policy = _HostSyscallPolicy(_FakeHostServices(), "attempt-token")
    call_id = policy.check(None, SimpleNamespace(syscall="connect"))[2]
    policy.check_completion(
        None, call_id, -errno.ECONNREFUSED
    )  # reported while the admission is still running
    assert order == []

    release_admission.set()
    assert completed.wait(timeout=5)
    assert order == ["admitted", ("completed", -errno.ECONNREFUSED, "ECONNREFUSED")]


def test_background_completion_is_dropped_when_its_admission_was_never_recorded(monkeypatch):
    import concurrent.futures
    from types import SimpleNamespace

    from agency.harness import daemon
    from agency.harness.daemon import _HostSyscallPolicy

    class _InlinePool:
        def submit(self, function, *args):
            future = concurrent.futures.Future()
            future.set_result(function(*args))
            return future

    monkeypatch.setattr(daemon, "_SYSCALL_LOG_POOL", _InlinePool())
    completions = []

    class _FakeHostServices:
        def check_syscall_policy(self, token, syscall, call_id=None):
            raise RuntimeError("host unreachable")

        def complete_syscall_policy(self, token, call_id, return_value, error=None):
            completions.append(call_id)

    policy = _HostSyscallPolicy(_FakeHostServices(), "attempt-token")
    call_id = policy.check(None, SimpleNamespace(syscall="bind"))[2]
    policy.check_completion(None, call_id, 0)

    assert completions == []


def test_host_syscall_policy_short_circuits_to_deny_when_default_to_deny_set():
    from types import SimpleNamespace

    from agency.harness.daemon import _HostSyscallPolicy

    class _FakeHostServices:
        def check_syscall_policy(self, token, syscall):
            raise AssertionError("must not synchronously reach the host")

        def complete_syscall_policy(self, token, call_id, return_value):
            pass

    policy = _HostSyscallPolicy(_FakeHostServices(), "attempt-token", default_to_deny=True)
    event = SimpleNamespace(syscall="open")

    assert policy.check(None, event) == (False, None, None, None, None, None)


def test_host_syscall_policy_logging_failure_never_raises():
    import threading
    from types import SimpleNamespace

    from agency.harness.daemon import _HostSyscallPolicy

    attempted = threading.Event()

    class _FakeHostServices:
        def check_syscall_policy(self, token, syscall, call_id=None):
            attempted.set()
            raise RuntimeError("host unreachable")

    policy = _HostSyscallPolicy(_FakeHostServices(), "attempt-token")
    event = SimpleNamespace(syscall="open")

    allowed, reason, _call_id, env_overrides, gpu_state, hidden_devices = policy.check(None, event)
    assert (allowed, reason, env_overrides, gpu_state, hidden_devices) == (
        True,
        None,
        None,
        None,
        None,
    )
    assert attempted.wait(timeout=5)


@pytest.mark.parametrize("force", [False, True])
def test_cancel_route_reuses_request_scoped_control_and_preserves_force(force):
    from fastapi.testclient import TestClient
    from agency.harness.servers.harness_interaction_server import HarnessInteractionServer

    called = []
    server = HarnessInteractionServer(
        "/tmp/unused-stop-test.sock",
        lambda request: None,
        control_handler=lambda action, **kwargs: called.append((action, kwargs)),
    )
    with TestClient(server.build_app()) as client:
        assert (
            client.post("/control/cancel", json={"request_id": "r", "force": force}).status_code
            == 200
        )
        assert called == [("cancel", {"request_id": "r", "force": force})]
        assert client.post("/control/cancel", json={"force": force}).status_code == 400
        assert (
            client.post("/control/cancel", json={"request_id": "r", "force": "yes"}).status_code
            == 400
        )
        assert len(called) == 1


@pytest.mark.parametrize("late_handle", [False, True])
def test_graceful_cancel_can_escalate_and_never_targets_a_different_request(late_handle):
    from types import SimpleNamespace

    called = []
    manager = HarnessManager.__new__(HarnessManager)
    manager._control_lock = threading.Lock()
    manager._current_request_id = "r"
    manager._current_request_cancelled = False
    manager._current_cancel_force = True
    manager._agent_paused = True
    handle = SimpleNamespace(
        terminate=lambda: called.append("term"), kill=lambda: called.append("kill")
    )
    manager._current_control_handle = None if late_handle else handle
    manager.control("cancel", request_id="other", force=True)
    assert not called and not manager._current_request_cancelled
    manager.control("cancel", request_id="r", force=False)
    assert not manager._agent_paused
    if late_handle:
        manager._register_control_handle(handle)
    assert called == ["term"]
    manager.control("cancel", request_id="r", force=True)
    assert called == ["term", "kill"]
    manager.control("cancel", request_id="r", force=False)
    assert called[-1] == "kill"


# ---------------------------------------------------------------------------
# harness-facing API port selection
# ---------------------------------------------------------------------------


class _NoopBackend:
    def register(self, app, bridge):
        pass


class _NoopBridge:
    def close(self):
        pass


def _start_api_server(port, ports=None):
    server = _HarnessApiServer("/nonexistent/uds", port, _NoopBackend(), ports=ports)
    server._bridge = _NoopBridge()
    server.start()
    return server


def _hold_port(port):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", port))
    sock.listen(1)
    return sock


def test_harness_api_server_binds_a_free_port_from_a_candidate_list():
    held = _hold_port(19400)
    try:
        server = _start_api_server(19400, ports=[19400, 19401, 19402])
    finally:
        held.close()
    try:
        assert server._port == 19401
        assert server.base_url == "http://127.0.0.1:19401"
    finally:
        server.stop()


def test_harness_api_server_raises_when_every_candidate_port_is_taken():
    held_a = _hold_port(19410)
    held_b = _hold_port(19411)
    try:
        with pytest.raises(RuntimeError, match="no harness-facing API port could be bound"):
            _start_api_server(19410, ports=[19410, 19411])
    finally:
        held_a.close()
        held_b.close()


def test_harness_api_server_single_candidate_keeps_bind_or_fail():
    held = _hold_port(19420)
    try:
        with pytest.raises(RuntimeError, match="no harness-facing API port could be bound"):
            _start_api_server(19420, ports=[19420])
    finally:
        held.close()


def test_harness_manager_prefers_an_explicit_port_argument_over_the_config_port_list():
    held = _hold_port(19430)
    config = agconfig()
    config.sandbox.harness_api_ports = [19430, 19431]
    try:
        manager = HarnessManager(
            "/unused/sandbox",
            "/unused/host",
            "agent",
            "claude_code",
            agconfig=config,
            harness_api_port=0,
        )
        manager._harness_api._bridge = _NoopBridge()
        manager._harness_api.start()
    finally:
        held.close()
    try:
        assert manager._harness_api._port not in (19430, 19431)
    finally:
        manager._harness_api.stop()


def test_harness_manager_prefers_an_explicit_port_list_argument_over_the_config_port_list():
    held = _hold_port(19450)
    config = agconfig()
    config.sandbox.harness_api_ports = [19452]
    try:
        manager = HarnessManager(
            "/unused/sandbox",
            "/unused/host",
            "agent",
            "claude_code",
            agconfig=config,
            harness_api_ports=[19450, 19451],
        )
        manager._harness_api._bridge = _NoopBridge()
        manager._harness_api.start()
    finally:
        held.close()
    try:
        assert manager._harness_api._port == 19451
    finally:
        manager._harness_api.stop()


@pytest.mark.parametrize("reserved_port", sorted(RESERVED_PORTS))
def test_harness_manager_rejects_a_system_owned_port_in_the_config_port_list(reserved_port):
    config = agconfig()
    config.sandbox.harness_api_ports = [19460, reserved_port]
    with pytest.raises(ValueError, match="reserved for the system"):
        HarnessManager("/unused/sandbox", "/unused/host", "agent", "claude_code", agconfig=config)


def test_harness_manager_without_any_port_setting_uses_the_default_harness_api_port():
    manager = HarnessManager("/unused/sandbox", "/unused/host", "agent", "claude_code")
    assert manager._harness_api._ports == [DEFAULT_HARNESS_API_PORT]


def test_harness_manager_reads_the_config_port_list_when_no_argument_is_given():
    held = _hold_port(19440)
    config = agconfig()
    config.sandbox.harness_api_ports = [19440, 19441]
    try:
        manager = HarnessManager(
            "/unused/sandbox", "/unused/host", "agent", "claude_code", agconfig=config
        )
        manager._harness_api._bridge = _NoopBridge()
        manager._harness_api.start()
    finally:
        held.close()
    try:
        assert manager._harness_api._port == 19441
    finally:
        manager._harness_api.stop()


@pytest.mark.parametrize("host_available", [True, False])
def test_time_control_events_are_recorded_with_the_host_and_never_raise(
    monkeypatch, host_available
):
    import concurrent.futures

    from agency.harness import daemon
    from agency.harness.daemon import _HostSyscallPolicy

    class _InlinePool:
        def submit(self, function, *args):
            future = concurrent.futures.Future()
            future.set_result(function(*args))
            return future

    monkeypatch.setattr(daemon, "_SYSCALL_LOG_POOL", _InlinePool())
    recorded = []

    class _FakeHostServices:
        def record_time_control_degraded(self, token, payload):
            if not host_available:
                raise RuntimeError("host unreachable")
            recorded.append((token, payload))

    policy = _HostSyscallPolicy(_FakeHostServices(), "attempt-token")
    payload = {"operation": "scratch_mapping", "pid": 7, "reason": "ENOMEM"}
    policy.record_time_control_event(payload)
    assert recorded == ([("attempt-token", payload)] if host_available else [])


def test_connection_outcomes_are_recorded_with_the_host_and_never_raise(monkeypatch):
    import concurrent.futures

    from agency.harness import daemon
    from agency.harness.daemon import _HostSyscallPolicy

    class _InlinePool:
        def submit(self, function, *args):
            future = concurrent.futures.Future()
            future.set_result(function(*args))
            return future

    monkeypatch.setattr(daemon, "_SYSCALL_LOG_POOL", _InlinePool())
    recorded = []

    class _FakeHostServices:
        available = True

        def record_connection_outcome(self, token, payload):
            if not self.available:
                raise RuntimeError("host unreachable")
            recorded.append((token, payload))

    host = _FakeHostServices()
    policy = _HostSyscallPolicy(host, "attempt-token")
    payload = {"call_id": "call-1", "outcome": "ECONNREFUSED"}
    policy.record_connection_outcome(payload)
    host.available = False
    policy.record_connection_outcome(payload)
    assert recorded == [("attempt-token", payload)]


def test_stale_token_outcomes_log_once_then_debug(monkeypatch, caplog):
    """Queued connection-outcome reports drained after the attempt ended hit
    the retired-token guard: one warning names the drop, the rest are
    debug-level, and no traceback is logged (a cancel-time burst once put
    ~262k full tracebacks into one fleet's daemon logs)."""
    import concurrent.futures
    import logging

    from agency.harness import daemon
    from agency.harness.daemon import _HostSyscallPolicy

    class _InlinePool:
        def submit(self, function, *args):
            future = concurrent.futures.Future()
            future.set_result(function(*args))
            return future

    monkeypatch.setattr(daemon, "_SYSCALL_LOG_POOL", _InlinePool())

    class _RetiredTokenHost:
        def record_connection_outcome(self, token, payload):
            raise RuntimeError("unknown or missing bearer token")

    policy = _HostSyscallPolicy(_RetiredTokenHost(), "attempt-token")
    with caplog.at_level(logging.DEBUG, logger="agency.harness.daemon"):
        for index in range(5):
            policy.record_connection_outcome({"call_id": index})
    warnings = [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING and "attempt token is retired" in r.message
    ]
    debugs = [
        r
        for r in caplog.records
        if r.levelno == logging.DEBUG and "attempt token retired" in r.message
    ]
    assert len(warnings) == 1
    assert len(debugs) == 4
    assert not any(r.exc_info for r in caplog.records), "no traceback for a retired token"


def test_stale_token_warning_repeats_for_a_new_policy(monkeypatch, caplog):
    """The once-per-policy warning is per _HostSyscallPolicy object (per
    attempt), not global: the next attempt's first drop warns again."""
    import concurrent.futures
    import logging

    from agency.harness import daemon
    from agency.harness.daemon import _HostSyscallPolicy

    class _InlinePool:
        def submit(self, function, *args):
            future = concurrent.futures.Future()
            future.set_result(function(*args))
            return future

    monkeypatch.setattr(daemon, "_SYSCALL_LOG_POOL", _InlinePool())

    class _RetiredTokenHost:
        def record_connection_outcome(self, token, payload):
            raise RuntimeError("no active upstream attempt token")

    first = _HostSyscallPolicy(_RetiredTokenHost(), "attempt-token")
    second = _HostSyscallPolicy(_RetiredTokenHost(), "attempt-token")
    with caplog.at_level(logging.WARNING, logger="agency.harness.daemon"):
        first.record_connection_outcome({})
        second.record_connection_outcome({})
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 2


def test_unexpected_outcome_errors_still_log_the_traceback(monkeypatch, caplog):
    """Only the retired-token error is quieted: any other failure keeps the
    full traceback (it may name a real defect)."""
    import concurrent.futures
    import logging

    from agency.harness import daemon
    from agency.harness.daemon import _HostSyscallPolicy

    class _InlinePool:
        def submit(self, function, *args):
            future = concurrent.futures.Future()
            future.set_result(function(*args))
            return future

    monkeypatch.setattr(daemon, "_SYSCALL_LOG_POOL", _InlinePool())

    class _BrokenHost:
        def record_connection_outcome(self, token, payload):
            raise KeyError("unexpected")

    policy = _HostSyscallPolicy(_BrokenHost(), "attempt-token")
    with caplog.at_level(logging.WARNING, logger="agency.harness.daemon"):
        policy.record_connection_outcome({})
    records = [r for r in caplog.records if "recording a connection outcome failed" in r.message]
    assert len(records) == 1
    assert records[0].exc_info is not None


# ---------------------------------------------------------------------------
# The CPU cap the host sends for a sandbox with no cgroup CPU controller.
# ---------------------------------------------------------------------------


@pytest.fixture
def cpu_cap(monkeypatch):
    from agency.harness.ptrace.cpu_affinity import CpuAffinityCap

    cap = CpuAffinityCap()
    monkeypatch.setattr(daemon, "cpu_affinity_cap", cap)
    return cap


def test_the_cpu_affinity_control_sets_and_lifts_the_shared_cap(cpu_cap):
    manager = HarnessManager.__new__(HarnessManager)
    assert manager.control("cpu_affinity", cpus=[3, 1]) is None
    assert cpu_cap.allowed() == frozenset({1, 3})
    manager.control("cpu_affinity", cpus=None)
    assert cpu_cap.allowed() is None


def test_the_cpu_affinity_route_passes_the_cpus_to_the_control_handler():
    from fastapi.testclient import TestClient
    from agency.harness.servers.harness_interaction_server import HarnessInteractionServer

    called = []
    server = HarnessInteractionServer(
        "/tmp/unused-cpu-affinity-test.sock",
        lambda request: None,
        control_handler=lambda action, **kwargs: called.append((action, kwargs)),
    )
    with TestClient(server.build_app()) as client:
        assert client.post("/control/cpu_affinity", json={"cpus": [0, 2]}).json() == {"ok": True}
        assert client.post("/control/cpu_affinity", json={"cpus": None}).json() == {"ok": True}
        assert called == [("cpu_affinity", {"cpus": [0, 2]}), ("cpu_affinity", {"cpus": None})]
        for bad in ([], [-1], ["0"], [True], "0-3"):
            assert client.post("/control/cpu_affinity", json={"cpus": bad}).status_code == 400
        assert len(called) == 2


def test_the_client_posts_the_cpus_to_the_cpu_affinity_route():
    import httpx

    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"ok": True})

    client = HarnessInteractionClient("/unused.sock")
    client._client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://x")
    client.set_cpu_affinity([4, 5])
    client.set_cpu_affinity(None)
    assert [(r.url.path, r.content) for r in requests] == [
        ("/control/cpu_affinity", b'{"cpus":[4,5]}'),
        ("/control/cpu_affinity", b'{"cpus":null}'),
    ]


def test_host_syscall_policy_passes_the_hidden_device_nodes_through_from_the_host():
    from types import SimpleNamespace

    from agency.harness.daemon import _HostSyscallPolicy

    class _FakeHostServices:
        def check_syscall_policy(self, token, syscall, idempotency_key=None):
            return (True, None, "call-1", None, "granted", ["/dev/nvidia1"])

        def wait_for_gpus(self, token, pid):
            return ["/dev/nvidia0"]

    policy = _HostSyscallPolicy(_FakeHostServices(), "attempt-token")

    assert policy.check(None, SimpleNamespace(syscall="execve")) == (
        True,
        None,
        "call-1",
        None,
        "granted",
        ["/dev/nvidia1"],
    )
    assert policy.wait_for_gpus(5) == ["/dev/nvidia0"]


def test_shutdown_route_signals_the_daemon_process(monkeypatch):
    """/shutdown SIGTERMs the daemon's own process (its existing signal path
    runs the graceful stop) — the engine's stop button when the daemon runs
    under a per-agent uid the engine has no signal permission over."""
    import os
    import signal as signal_mod

    from fastapi.testclient import TestClient
    from agency.harness.servers.harness_interaction_server import HarnessInteractionServer

    sent = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: sent.append((pid, sig)))
    server = HarnessInteractionServer("/tmp/unused-shutdown-test.sock", lambda request: None)
    with TestClient(server.build_app()) as client:
        response = client.post("/shutdown")
    assert response.status_code == 200
    assert response.json() == {"ok": True}
    assert sent == [(os.getpid(), signal_mod.SIGTERM)]


def test_shutdown_daemon_client_method_returns_false_when_the_daemon_is_gone(tmp_path):
    from agency.engine.clients.harness_interaction_client import HarnessInteractionClient

    client = HarnessInteractionClient(str(tmp_path / "no-such-socket.sock"), timeout_s=2)
    assert client.shutdown_daemon() is False


def test_interaction_server_socket_is_group_and_world_writable_after_start():
    """The chmod after start is what lets the ENGINE connect to a daemon-bound
    socket when the daemon runs under a per-agent uid (connect permission on a
    Unix socket is write permission on the inode). Uses a real uvicorn bind:
    the mode is a property of the bind, not of the app."""
    import stat
    import tempfile
    import threading
    import time

    import uvicorn

    from agency.harness.servers.harness_interaction_server import HarnessInteractionServer
    from agency.utils.serialized_server_construction import build_uvicorn_config

    with tempfile.TemporaryDirectory(dir="/tmp", prefix="ag-sock-") as sock_dir:
        uds = Path(sock_dir) / "daemon.sock"
        server = HarnessInteractionServer(str(uds), lambda request: None)
        uv = uvicorn.Server(
            build_uvicorn_config(server.build_app(), uds=str(uds), log_level="error")
        )
        thread = threading.Thread(target=uv.run, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not uv.started and time.monotonic() < deadline:
                time.sleep(0.02)
            assert uv.started

            assert stat.S_IMODE(uds.stat().st_mode) & 0o666 == 0o666
        finally:
            server.stop()
            thread.join(timeout=5)
        assert not uds.exists()  # stop() unlinks it


def test_unsupervised_imports_do_not_require_pyseccomp_or_ptrace():
    import subprocess
    import sys

    probe = """
import importlib.abc
import sys

class BlockPtraceAndSeccomp(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "pyseccomp" or fullname.startswith("agency.harness.ptrace"):
            raise ImportError(f"blocked in test: {fullname}")
        return None

sys.meta_path.insert(0, BlockPtraceAndSeccomp())

import agency.harness.daemon
import agency.harness._native_hooks
import agency.harness.adapters.pty.cli_mode
import agency.interactive.entry
"""
    run = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr


def test_unsupervised_daemon_control_supports_pause_resume_and_cancel(tmp_path):
    from fastapi.testclient import TestClient

    from agency.configs.agconfig import agentconfig, ptraceconfig
    from agency.harness.servers.harness_interaction_server import HarnessInteractionServer

    cfg = agconfig(agentconfig(cli_mode=True), ptraceconfig(enabled=False, time_control=False))
    manager = HarnessManager(
        str(tmp_path / "sandbox.sock"),
        str(tmp_path / "host.sock"),
        "agent-1",
        "claude_code",
        agconfig=cfg,
        harness_api_port=0,
    )
    calls = []
    manager._current_request_id = "req-1"
    manager._current_control_handle = SimpleNamespace(
        pause=lambda: calls.append("pause"),
        resume=lambda: calls.append("resume"),
        terminate=lambda: calls.append("terminate"),
        kill=lambda: calls.append("kill"),
        _control_snapshot=lambda: {"local_state": "exited"},
    )
    server = HarnessInteractionServer(
        "/unused",
        lambda _: None,
        control_handler=manager.control,
        observation_handler=manager._control_observation,
    )
    with TestClient(server.build_app()) as client:
        for path in ("/control/pause", "/control/resume"):
            resp = client.post(path)
            assert resp.status_code == 200
        aff = client.post("/control/cpu_affinity", json={"cpus": [0]})
        assert aff.status_code == 501
        assert "CPU pinning" in aff.json()["error"]
        cancel = client.post("/control/cancel", json={"request_id": "req-1", "force": False})
        assert cancel.status_code == 200
        assert calls == ["pause", "resume", "terminate"]


def test_interaction_client_raises_not_implemented_on_501():
    import httpx

    client = HarnessInteractionClient("/unused")
    client._client.close()
    client._client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(501, json={"error": "unsupported in this mode"})
        ),
        base_url="http://local",
    )
    try:
        with pytest.raises(NotImplementedError, match="unsupported in this mode"):
            client.pause_harness()
        with pytest.raises(NotImplementedError, match="unsupported in this mode"):
            client.set_cpu_affinity([0])
    finally:
        client.close()


def test_unsupervised_daemon_rejects_syscall_hooks():
    from agency.configs.agconfig import agentconfig, ptraceconfig

    manager = HarnessManager.__new__(HarnessManager)
    manager._agconfig = agconfig(
        agentconfig(cli_mode=True), ptraceconfig(enabled=False, time_control=False)
    )
    manager._unsupervised = True
    manager._current_attempt_token = "attempt-one"
    request = HarnessAttemptRequest(
        prompt=PromptPayload("", ""),
        harness="claude_code",
        attempt_token="attempt-one",
        syscall_hooked_names=["execve"],
    )
    result = manager._run_adapter_request(request)
    assert result.ok is False
    assert "syscall_hooks" in result.error_message


def test_interaction_server_health_tolerates_missing_proc_self_stat(monkeypatch):
    from fastapi.testclient import TestClient

    from agency.harness.servers import harness_interaction_server as srv_mod
    from agency.harness.servers.harness_interaction_server import HarnessInteractionServer

    orig_read_text = srv_mod.Path.read_text

    def fake_read_text(self, *args, **kwargs):
        if str(self) == "/proc/self/stat":
            raise FileNotFoundError("no /proc on macOS")
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(srv_mod.Path, "read_text", fake_read_text)
    server = HarnessInteractionServer("/unused", lambda _: None)
    with TestClient(server.build_app()) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"ready": True}
    assert "X-Agency-Daemon-Pid" in resp.headers
    assert "X-Agency-Daemon-Start-Ticks" not in resp.headers

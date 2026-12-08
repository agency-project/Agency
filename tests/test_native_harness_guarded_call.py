"""Every call the native harness (and the sandbox services that serve it) makes goes through
``guarded_call``: bounded retries, and only for failures that are safe to repeat."""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agency.configs.agconfig import agconfig
from agency.harness.adapters.native import NativeAdapter
from agency.harness.clients import HostServicesClient
from agency.native_harness import guarded_call as guarded
from agency.native_harness import llm_client, mcp_client
from agency.native_harness.bridge_client import BridgeClient


@pytest.fixture
def waits(monkeypatch):
    recorded = []
    monkeypatch.setattr(guarded.time, "sleep", recorded.append)
    monkeypatch.setattr(guarded.random, "uniform", lambda low, high: high)
    return recorded


def _failures_then(result, failures):
    outcomes = list(failures)

    def attempt(_number):
        if outcomes:
            raise outcomes.pop(0)
        return result

    return attempt


def test_a_failure_the_call_site_accepts_is_retried_until_it_succeeds(waits):
    attempt = _failures_then("ok", [httpx.ConnectError("refused")] * 2)
    assert guarded.guarded_call(attempt) == "ok"
    assert waits == [0.5, 1.0]


def test_a_failure_the_call_site_does_not_accept_is_raised_at_once(waits):
    with pytest.raises(httpx.ReadTimeout):
        guarded.guarded_call(_failures_then("ok", [httpx.ReadTimeout("slow")]))
    assert waits == []


def test_attempts_are_bounded_and_the_last_failure_is_raised(waits):
    seen = []

    def attempt(number):
        seen.append(number)
        raise httpx.ConnectError(f"refused {number}")

    with pytest.raises(httpx.ConnectError, match="refused 3"):
        guarded.guarded_call(attempt, max_attempts=4)
    assert seen == [0, 1, 2, 3]
    assert len(waits) == 3


def test_a_wait_that_would_pass_the_deadline_is_not_taken(monkeypatch, waits):
    monkeypatch.setattr(guarded.time, "monotonic", lambda: 100)
    attempt = _failures_then("ok", [guarded.TransientFailure("busy", retry_after_s=50)])
    with pytest.raises(guarded.RetryDeadlineExhausted) as raised:
        guarded.guarded_call(attempt, deadline=120)
    assert raised.value.before_retry is True
    assert str(raised.value.__cause__) == "busy"
    assert waits == []


def test_only_a_failure_to_connect_counts_as_a_request_never_sent():
    assert guarded.request_never_sent(httpx.ConnectError("refused"))
    assert guarded.request_never_sent(httpx.ConnectTimeout("slow"))
    assert not guarded.request_never_sent(httpx.ReadTimeout("slow"))
    assert not guarded.request_never_sent(httpx.RemoteProtocolError("dropped"))


def _status_error(code):
    request = httpx.Request("GET", "http://host/x")
    return httpx.HTTPStatusError("failed", request=request, response=httpx.Response(code))


@pytest.mark.parametrize(
    "failure,repeatable",
    [
        (httpx.ConnectError("refused"), True),
        (httpx.ReadTimeout("slow"), True),
        (httpx.RemoteProtocolError("dropped"), True),
        (_status_error(500), True),
        (_status_error(504), True),
        (_status_error(404), False),
        (httpx.UnsupportedProtocol("bad url"), False),
        (ValueError("bug"), False),
    ],
)
def test_which_failures_a_repeatable_call_retries(failure, repeatable):
    assert guarded.may_be_repeated(failure) is repeatable


def _bridge(handler):
    bridge = BridgeClient("http://bridge", "token")
    bridge._client.close()
    bridge._client = httpx.Client(base_url="http://bridge", transport=httpx.MockTransport(handler))
    return bridge


def _sequence(*outcomes):
    """A handler that answers with each outcome in turn; the calls made are recorded."""
    calls, remaining = [], list(outcomes)

    def handler(request):
        calls.append(request.url.path)
        outcome = remaining.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return handler, calls


def test_context_limit_is_retried_after_a_5xx_answer(waits):
    handler, calls = _sequence(
        httpx.Response(503), httpx.Response(200, json={"context_limit": 200_000})
    )
    assert _bridge(handler).context_limit() == 200_000
    assert len(calls) == 2


def test_context_limit_is_retried_after_a_dropped_connection(waits):
    handler, calls = _sequence(
        httpx.RemoteProtocolError("dropped"), httpx.Response(200, json={"context_limit": 5})
    )
    assert _bridge(handler).context_limit() == 5
    assert len(calls) == 2


def test_context_limit_is_none_once_every_attempt_failed(waits):
    handler, calls = _sequence(*[httpx.Response(502)] * 4)
    assert _bridge(handler).context_limit() is None
    assert len(calls) == 4


def test_context_limit_is_not_retried_after_a_client_error(waits):
    handler, calls = _sequence(httpx.Response(401))
    assert _bridge(handler).context_limit() is None
    assert len(calls) == 1


def test_a_tool_admission_is_retried_only_after_a_failure_to_connect(waits):
    handler, calls = _sequence(
        httpx.ConnectError("refused"), httpx.Response(200, json={"decision": "allow"})
    )
    assert _bridge(handler).check_tool_policy("bash", {}) == {"decision": "allow"}
    assert len(calls) == 2


def test_a_tool_admission_is_not_repeated_once_the_server_may_have_admitted_it(waits):
    handler, calls = _sequence(httpx.ReadTimeout("slow"))
    decision = _bridge(handler).check_tool_policy("bash", {})
    assert decision["decision"] == "deny" and "unreachable" in decision["reason"]
    assert len(calls) == 1

    handler, calls = _sequence(httpx.Response(500))
    assert _bridge(handler).check_tool_policy("bash", {}) == {
        "decision": "deny",
        "reason": "policy bridge returned 500",
    }
    assert len(calls) == 1


def test_a_tool_completion_is_not_repeated_after_a_timeout(waits, capsys):
    handler, calls = _sequence(httpx.ReadTimeout("slow"))
    _bridge(handler).complete_tool_policy("call-1", "result")
    assert len(calls) == 1
    captured = capsys.readouterr()
    assert "complete_tool_policy request failed" in captured.err
    assert captured.out == ""


def test_profiler_settings_are_retried_after_a_5xx_answer(waits):
    handler, calls = _sequence(httpx.Response(503), httpx.Response(200, json={"enabled": True}))
    assert _bridge(handler).profiler_settings() == {"enabled": True}
    assert len(calls) == 2


def test_a_profiler_span_is_not_repeated_after_a_5xx_answer(waits):
    handler, calls = _sequence(httpx.Response(503))
    with pytest.raises(httpx.HTTPStatusError):
        _bridge(handler).record_profiler_span({"name": "span"})
    assert len(calls) == 1


def _model_client(handler):
    client = llm_client.LLMClient("http://bridge", "token")
    client._client.close()
    client._client = httpx.Client(base_url="http://bridge", transport=httpx.MockTransport(handler))
    return client


def _completion():
    chunk = {"choices": [{"delta": {"content": "done"}, "finish_reason": "stop"}]}
    return httpx.Response(200, text="data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n")


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_model_requests_are_retried_after_a_transient_status(waits, status):
    handler, calls = _sequence(httpx.Response(status), _completion())
    result = _model_client(handler).dispatch("m", [{"role": "user", "content": "hi"}])
    assert result["message"]["content"] == "done"
    assert len(calls) == 2


@pytest.mark.parametrize("status", [400, 401, 404])
def test_model_requests_are_not_retried_after_a_client_error(waits, status):
    handler, calls = _sequence(httpx.Response(status))
    assert f"{status}" in _model_client(handler).dispatch("m", [])["error"]
    assert len(calls) == 1


def test_model_requests_are_retried_after_a_dropped_connection(waits):
    handler, calls = _sequence(httpx.RemoteProtocolError("dropped"), _completion())
    assert _model_client(handler).dispatch("m", [])["message"]["content"] == "done"
    assert len(calls) == 2


def test_discovering_tools_is_retried_after_any_failure(monkeypatch, waits):
    answers = [RuntimeError("down"), RuntimeError("still down"), [{"function": {"name": "t"}}]]

    async def list_tools(url, headers):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(mcp_client, "_list_tools_async", list_tools)
    toolset = mcp_client.McpToolset({"mcpServers": {"s": {"type": "http", "url": "http://s/mcp"}}})
    assert toolset.discover() == [{"function": {"name": "t"}}]
    assert answers == []


def _toolset_with_tool(monkeypatch, call_tool):
    monkeypatch.setattr(mcp_client, "_call_tool_async", call_tool)
    toolset = mcp_client.McpToolset(None)
    toolset._tool_owner["t"] = ("http://s/mcp", {})
    return toolset


def test_a_tool_call_is_retried_when_its_session_could_not_be_set_up(monkeypatch, waits):
    attempts = []

    async def call_tool(url, headers, name, arguments, request_sent):
        attempts.append(name)
        if len(attempts) == 1:
            raise ConnectionError("no session")
        request_sent["value"] = True
        return {"ok": True}

    toolset = _toolset_with_tool(monkeypatch, call_tool)
    assert json.loads(toolset.call("t", "{}")) == {"ok": True}
    assert len(attempts) == 2


def test_a_tool_call_is_not_repeated_once_its_request_was_sent(monkeypatch, waits):
    attempts = []

    async def call_tool(url, headers, name, arguments, request_sent):
        attempts.append(name)
        request_sent["value"] = True
        raise ConnectionError("connection lost")

    toolset = _toolset_with_tool(monkeypatch, call_tool)
    assert "connection lost" in json.loads(toolset.call("t", "{}"))["error"]
    assert len(attempts) == 1


def _host_client(handler):
    client = HostServicesClient("/unused/host.sock")
    client.client.close()
    client.client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://host")
    client._attempt_headers = lambda _token: {}
    return client


def test_model_lookup_is_retried_after_a_5xx_answer_and_a_dropped_connection(waits):
    handler, calls = _sequence(
        httpx.Response(503), httpx.ConnectError("refused"), httpx.Response(200, json={"model": "m"})
    )
    assert _host_client(handler).resolve_model("token") == "m"
    assert len(calls) == 3


def test_model_lookup_is_not_retried_after_a_client_error(waits):
    handler, calls = _sequence(httpx.Response(404))
    with pytest.raises(httpx.HTTPStatusError):
        _host_client(handler).resolve_model("token")
    assert len(calls) == 1


def test_host_context_limit_is_retried_then_none_once_every_attempt_failed(waits):
    handler, calls = _sequence(
        httpx.Response(500), httpx.Response(200, json={"context_limit": 128_000})
    )
    assert _host_client(handler).context_limit("token") == 128_000
    assert len(calls) == 2

    handler, calls = _sequence(*[httpx.ConnectError("refused")] * 4)
    assert _host_client(handler).context_limit("token") is None
    assert len(calls) == 4


def _native_route_client(resolve_model):
    router = type(
        "Router",
        (),
        {"validate_token": lambda self, token: True, "resolve_model": staticmethod(resolve_model)},
    )()
    app = FastAPI()
    NativeAdapter(agconfig()).register(app, router)
    return TestClient(app)


def test_the_native_route_answers_503_when_the_model_lookup_keeps_failing():
    def resolve_model(_token):
        raise httpx.ConnectError("refused")

    response = _native_route_client(resolve_model).post(
        "/v1/chat/completions",
        json={"messages": []},
        headers={"Authorization": "Bearer token"},
    )
    assert response.status_code == 503
    assert response.json()["error"]["transient"] is True


def test_the_native_route_does_not_hide_a_permanent_model_lookup_failure():
    def resolve_model(_token):
        raise RuntimeError("unknown or missing bearer token")

    with pytest.raises(RuntimeError, match="unknown or missing bearer token"):
        _native_route_client(resolve_model).post(
            "/v1/chat/completions",
            json={"messages": []},
            headers={"Authorization": "Bearer token"},
        )

from __future__ import annotations

import io
import json
import urllib.error

import pytest

from agency.harness import _harness_permission_hook as hook


class _Response:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self):
        return self._body


def _payload(event="PreToolUse", tool_use_id="tool-1"):
    return {
        "hook_event_name": event,
        "tool_use_id": tool_use_id,
        "tool_name": "Bash",
        "tool_input": {"command": "printf ok"},
    }


def _grok_payload(event="PreToolUse", tool_use_id="grok-call-1"):
    return {
        "hook_event_name": event,
        "toolName": "run_terminal_command",
        "toolInput": {"command": "printf ok"},
        "toolUseId": tool_use_id,
    }


def test_pretooluse_allow_checks_policy_and_persists_call_id(monkeypatch, capsys, tmp_path):
    requests = []

    def urlopen(request, timeout):
        requests.append(request)
        return _Response({"decision": "allow", "reason": "safe", "call_id": "call-abc"})

    monkeypatch.setenv("AGPOLICY_BASE_URL", "http://gateway")
    monkeypatch.setenv("AGPOLICY_TOKEN", "secret-token")
    monkeypatch.setenv("AGPOLICY_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps(_payload())))
    monkeypatch.setattr(hook.urllib.request, "urlopen", urlopen)

    assert hook.main() == 0

    assert [request.full_url for request in requests] == ["http://gateway/agpolicy/check_tool"]
    request = requests[0]
    assert request.get_header("Authorization") == "Bearer secret-token"
    body = json.loads(request.data)
    assert body == {
        "tool_name": "Bash",
        "tool_input": {"command": "printf ok"},
        "model_tool_call_id": "tool-1",
    }
    output = json.loads(capsys.readouterr().out)
    assert output["hookSpecificOutput"]["permissionDecision"] == "allow"

    state_file = tmp_path / ".agpolicy_call_tool-1.json"
    assert json.loads(state_file.read_text()) == {"call_id": "call-abc"}


@pytest.mark.parametrize("camel_case", [False, True])
def test_grok_pretooluse_and_posttooluse_use_canonical_policy_and_shared_call_id(
    monkeypatch, capsys, tmp_path, camel_case
):
    requests = []

    def urlopen(request, timeout):
        requests.append(request)
        if request.full_url.endswith("/agpolicy/check_tool"):
            return _Response({"decision": "allow", "reason": "safe", "call_id": "call-grok"})
        return _Response({"ok": True})

    monkeypatch.setenv("AGPOLICY_BASE_URL", "http://gateway")
    monkeypatch.setenv("AGPOLICY_TOKEN", "secret-token")
    monkeypatch.setenv("AGPOLICY_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(hook.urllib.request, "urlopen", urlopen)
    pre_payload = _grok_payload()
    if camel_case:
        del pre_payload["hook_event_name"]
        pre_payload["hookEventName"] = "pre_tool_use"
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps(pre_payload)))

    assert hook.main() == 0
    assert json.loads(requests[0].data) == {
        "tool_name": "run_terminal_command",
        "tool_input": {"command": "printf ok"},
        "model_tool_call_id": "grok-call-1",
    }
    state_file = tmp_path / ".agpolicy_call_grok-call-1.json"
    assert json.loads(state_file.read_text()) == {"call_id": "call-grok"}
    assert (
        json.loads(capsys.readouterr().out)["hookSpecificOutput"]["permissionDecision"] == "allow"
    )

    post_payload = _grok_payload("PostToolUse")
    if camel_case:
        del post_payload["hook_event_name"]
        post_payload["hookEventName"] = "post_tool_use"
    post_payload["tool_response"] = {"stdout": "ok"}
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps(post_payload)))

    assert hook.main() == 0
    assert [request.full_url for request in requests] == [
        "http://gateway/agpolicy/check_tool",
        "http://gateway/agpolicy/complete_tool",
    ]
    assert json.loads(requests[1].data) == {
        "call_id": "call-grok",
        "result": {"stdout": "ok"},
        "error": None,
    }
    assert not state_file.exists()


def test_denied_pretooluse_persists_no_call_id(monkeypatch, capsys, tmp_path):
    requests = []

    def urlopen(request, timeout):
        requests.append(request)
        return _Response({"decision": "deny", "reason": "blocked"})

    monkeypatch.setenv("AGPOLICY_BASE_URL", "http://gateway")
    monkeypatch.setenv("AGPOLICY_TOKEN", "policy-token")
    monkeypatch.setenv("AGPOLICY_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps(_payload())))
    monkeypatch.setattr(hook.urllib.request, "urlopen", urlopen)

    assert hook.main() == 0

    assert [request.full_url for request in requests] == ["http://gateway/agpolicy/check_tool"]
    output = json.loads(capsys.readouterr().out)
    assert output["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert list(tmp_path.iterdir()) == []


def test_posttooluse_reads_call_id_and_posts_completion(monkeypatch, capsys, tmp_path):
    (tmp_path / ".agpolicy_call_tool-1.json").write_text(json.dumps({"call_id": "call-abc"}))
    requests = []
    payload = _payload("PostToolUse")
    payload["tool_response"] = {"stdout": "ok"}

    def urlopen(request, timeout):
        requests.append(request)
        return _Response({"ok": True})

    monkeypatch.setenv("AGPOLICY_BASE_URL", "http://gateway")
    monkeypatch.setenv("AGPOLICY_TOKEN", "policy-token")
    monkeypatch.setenv("AGPOLICY_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps(payload)))
    monkeypatch.setattr(hook.urllib.request, "urlopen", urlopen)

    assert hook.main() == 0

    assert [request.full_url for request in requests] == ["http://gateway/agpolicy/complete_tool"]
    posted = json.loads(requests[0].data)
    assert posted == {"call_id": "call-abc", "result": {"stdout": "ok"}, "error": None}
    assert requests[0].get_header("Authorization") == "Bearer policy-token"
    assert capsys.readouterr().out == ""
    # The state file is consumed exactly once.
    assert not (tmp_path / ".agpolicy_call_tool-1.json").exists()


def test_posttoolusefailure_forwards_the_error_field(monkeypatch, tmp_path):
    (tmp_path / ".agpolicy_call_tool-1.json").write_text(json.dumps({"call_id": "call-abc"}))
    requests = []
    payload = _payload("PostToolUseFailure")
    payload["error"] = "boom"

    def urlopen(request, timeout):
        requests.append(request)
        return _Response({"ok": True})

    monkeypatch.setenv("AGPOLICY_BASE_URL", "http://gateway")
    monkeypatch.setenv("AGPOLICY_TOKEN", "policy-token")
    monkeypatch.setenv("AGPOLICY_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps(payload)))
    monkeypatch.setattr(hook.urllib.request, "urlopen", urlopen)

    assert hook.main() == 0
    posted = json.loads(requests[0].data)
    assert posted["error"] == "boom"


def test_posttooluse_with_no_matching_admission_is_a_noop(monkeypatch, tmp_path):
    """No PreToolUse ever admitted this tool_use_id (denied, or the hook
    process never got as far as persisting a call_id) -- completion has
    nothing to report and must not guess at one."""
    requests = []
    payload = _payload("PostToolUse")
    payload["tool_response"] = {"stdout": "ok"}

    monkeypatch.setenv("AGPOLICY_BASE_URL", "http://gateway")
    monkeypatch.setenv("AGPOLICY_TOKEN", "policy-token")
    monkeypatch.setenv("AGPOLICY_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps(payload)))
    monkeypatch.setattr(
        hook.urllib.request,
        "urlopen",
        lambda *a, **kw: requests.append(a) or _Response({"ok": True}),
    )

    assert hook.main() == 0
    assert requests == []


def test_posttooluse_without_state_dir_configured_is_a_noop(monkeypatch):
    requests = []
    payload = _payload("PostToolUse")
    payload["tool_response"] = {"stdout": "ok"}

    monkeypatch.delenv("AGPOLICY_STATE_DIR", raising=False)
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps(payload)))
    monkeypatch.setattr(
        hook.urllib.request,
        "urlopen",
        lambda *a, **kw: requests.append(a) or _Response({"ok": True}),
    )

    assert hook.main() == 0
    assert requests == []


def test_missing_tool_use_id_skips_completion_without_blocking(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("AGPOLICY_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps(_payload("PostToolUse", ""))))
    monkeypatch.setattr(
        hook.urllib.request,
        "urlopen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("must not POST")),
    )

    assert hook.main() == 0
    assert "missing tool_use_id" in capsys.readouterr().err


@pytest.fixture
def pretool(monkeypatch, tmp_path):
    monkeypatch.setenv("AGPOLICY_BASE_URL", "http://gateway")
    monkeypatch.setenv("AGPOLICY_TOKEN", "policy-token")
    monkeypatch.setenv("AGPOLICY_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps(_payload())))
    return monkeypatch


def _assert_denied(capsys):
    assert hook.main() == 0
    output = json.loads(capsys.readouterr().out)["hookSpecificOutput"]
    assert output["hookEventName"] == "PreToolUse"
    assert output["permissionDecision"] == "deny"
    assert output["permissionDecisionReason"]


@pytest.mark.parametrize("missing", ["AGPOLICY_BASE_URL", "AGPOLICY_TOKEN"])
def test_missing_policy_configuration_denies(pretool, capsys, missing):
    pretool.delenv(missing)
    requests = []
    pretool.setattr(hook.urllib.request, "urlopen", lambda *a, **kw: requests.append(a))
    _assert_denied(capsys)
    assert requests == []


@pytest.mark.parametrize(
    "failure",
    [
        TimeoutError("timeout"),
        urllib.error.URLError("connection refused"),
        urllib.error.HTTPError("http://gateway", 401, "unauthorized", {}, None),
        urllib.error.HTTPError("http://gateway", 503, "unavailable", {}, None),
    ],
)
def test_policy_transport_failure_denies(pretool, capsys, failure):
    requests = []

    def urlopen(request, timeout):
        requests.append(request.full_url)
        raise failure

    pretool.setattr(hook.urllib.request, "urlopen", urlopen)
    _assert_denied(capsys)
    assert requests == ["http://gateway/agpolicy/check_tool"]


@pytest.mark.parametrize(
    "response",
    [
        None,
        [],
        {},
        {"decision": None},
        {"decision": "rewrite"},
        {"decision": "ask"},
        {"decision": True},
        {"decision": "allow", "reason": {}},
        "invalid-json",
    ],
)
def test_malformed_policy_response_denies(pretool, capsys, response):
    requests = []

    def urlopen(request, timeout):
        requests.append(request.full_url)
        result = _Response(response)
        if response == "invalid-json":
            result._body = b"not JSON"
        return result

    pretool.setattr(hook.urllib.request, "urlopen", urlopen)
    _assert_denied(capsys)
    assert requests == ["http://gateway/agpolicy/check_tool"]


@pytest.mark.parametrize(
    "payload",
    ["not JSON", "null", "[]", "{}", '{"tool_name": 3}', '{"tool_name": "Bash", "tool_input": []}'],
)
def test_malformed_hook_input_denies_before_request(pretool, capsys, payload):
    pretool.setattr(hook.sys, "stdin", io.StringIO(payload))
    requests = []
    pretool.setattr(hook.urllib.request, "urlopen", lambda *a, **kw: requests.append(a))
    _assert_denied(capsys)
    assert requests == []


@pytest.mark.parametrize(
    "payload",
    [
        {"hook_event_name": "PreToolUse", "toolName": 3, "toolInput": {}},
        {"hook_event_name": "PreToolUse", "toolName": "run_terminal_command", "toolInput": []},
        {"hook_event_name": "PreToolUse", "toolInput": {"command": "printf ok"}},
    ],
)
def test_malformed_grok_hook_input_denies_before_request(pretool, capsys, payload):
    pretool.setattr(hook.sys, "stdin", io.StringIO(json.dumps(payload)))
    requests = []
    pretool.setattr(hook.urllib.request, "urlopen", lambda *a, **kw: requests.append(a))
    _assert_denied(capsys)
    assert requests == []


def test_bad_gateway_url_denies_instead_of_crashing(pretool, capsys):
    pretool.setenv("AGPOLICY_BASE_URL", "not-a-url")
    _assert_denied(capsys)


def test_completion_failure_is_swallowed(monkeypatch, capsys, tmp_path):
    (tmp_path / ".agpolicy_call_tool-1.json").write_text(json.dumps({"call_id": "call-abc"}))
    payload = _payload("PostToolUse")
    payload["tool_response"] = {"stdout": "ok"}

    monkeypatch.setenv("AGPOLICY_BASE_URL", "http://gateway")
    monkeypatch.setenv("AGPOLICY_TOKEN", "policy-token")
    monkeypatch.setenv("AGPOLICY_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps(payload)))
    monkeypatch.setattr(
        hook.urllib.request,
        "urlopen",
        lambda *a, **kw: (_ for _ in ()).throw(TimeoutError("gateway down")),
    )

    assert hook.main() == 0
    assert "complete_tool request failed" in capsys.readouterr().err


def _kimi_payload(event="PreToolUse"):
    """Captured from Kimi Code CLI 0.42.0: snake_case like Claude's, but the
    call identity is `tool_call_id` and the result is `tool_output`."""
    return {
        "hook_event_name": event,
        "session_id": "session_abc",
        "client_type": "kimi_code_cli",
        "tool_name": "Read",
        "tool_input": {"path": "hello.txt"},
        "tool_call_id": "toolcall_kimi_1",
    }


def test_kimi_tool_call_id_completes_its_span(monkeypatch, capsys, tmp_path):
    requests = []

    def urlopen(request, timeout):
        requests.append(request)
        return _Response({"decision": "allow", "call_id": "call-kimi"})

    monkeypatch.setenv("AGPOLICY_BASE_URL", "http://gateway")
    monkeypatch.setenv("AGPOLICY_TOKEN", "token")
    monkeypatch.setenv("AGPOLICY_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(hook.urllib.request, "urlopen", urlopen)

    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps(_kimi_payload())))
    assert hook.main() == 0
    assert (
        json.loads(capsys.readouterr().out)["hookSpecificOutput"]["permissionDecision"] == "allow"
    )

    post = _kimi_payload("PostToolUse")
    post["tool_output"] = "1\tfile contents here"
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps(post)))
    assert hook.main() == 0

    assert [request.full_url for request in requests] == [
        "http://gateway/agpolicy/check_tool",
        "http://gateway/agpolicy/complete_tool",
    ]
    assert json.loads(requests[1].data) == {
        "call_id": "call-kimi",
        "result": "1\tfile contents here",
        "error": None,
    }


def test_explicit_null_tool_response_is_not_overridden_by_tool_output(monkeypatch, tmp_path):
    """A harness that reports `tool_response: null` means null, not missing."""
    requests = []

    def urlopen(request, timeout):
        requests.append(request)
        return _Response({"decision": "allow", "call_id": "call-x"})

    monkeypatch.setenv("AGPOLICY_BASE_URL", "http://gateway")
    monkeypatch.setenv("AGPOLICY_TOKEN", "token")
    monkeypatch.setenv("AGPOLICY_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(hook.urllib.request, "urlopen", urlopen)

    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps(_payload())))
    assert hook.main() == 0

    post = _payload("PostToolUse")
    post["tool_response"] = None
    post["tool_output"] = "ignored"
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps(post)))
    assert hook.main() == 0
    assert json.loads(requests[1].data)["result"] is None


def _antigravity_payload(event="PreToolUse"):
    payload = {
        "hookEventName": event,
        "conversationId": "conv-1",
        "toolCall": {"id": "agy-call-1", "name": "run_command", "args": {"CommandLine": "ls"}},
    }
    if event == "PostToolUse":
        payload["error"] = ""
    return payload


def test_antigravity_pretooluse_uses_its_own_decision_form(monkeypatch, capsys, tmp_path):
    requests = []

    def urlopen(request, timeout):
        requests.append(request)
        if request.full_url.endswith("/check_tool"):
            return _Response({"decision": "deny", "reason": "no shell"})
        return _Response({})

    monkeypatch.setenv("AGPOLICY_BASE_URL", "http://gateway")
    monkeypatch.setenv("AGPOLICY_TOKEN", "secret-token")
    monkeypatch.setenv("AGPOLICY_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(hook.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps(_antigravity_payload())))

    assert hook.main() == 0

    assert json.loads(requests[0].data) == {
        "tool_name": "run_command",
        "tool_input": {"CommandLine": "ls"},
        "model_tool_call_id": "agy-call-1",
    }
    assert json.loads(capsys.readouterr().out) == {"decision": "deny", "reason": "no shell"}


def test_antigravity_posttooluse_completes_the_span_and_answers_json(monkeypatch, capsys, tmp_path):
    requests = []

    def urlopen(request, timeout):
        requests.append(request)
        if request.full_url.endswith("/check_tool"):
            return _Response({"decision": "allow", "call_id": "span-7"})
        return _Response({})

    monkeypatch.setenv("AGPOLICY_BASE_URL", "http://gateway")
    monkeypatch.setenv("AGPOLICY_TOKEN", "secret-token")
    monkeypatch.setenv("AGPOLICY_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(hook.urllib.request, "urlopen", urlopen)
    for event in ("PreToolUse", "PostToolUse"):
        monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps(_antigravity_payload(event))))
        assert hook.main() == 0

    pre, post = capsys.readouterr().out.strip().splitlines()
    assert json.loads(pre) == {"decision": "allow"}
    assert json.loads(post) == {}
    assert requests[1].full_url == "http://gateway/agpolicy/complete_tool"
    assert json.loads(requests[1].data) == {"call_id": "span-7", "result": None, "error": None}


def test_antigravity_mcp_calls_are_checked_under_their_mcp_name(monkeypatch, capsys, tmp_path):
    requests = []

    def urlopen(request, timeout):
        requests.append(request)
        return _Response({"decision": "deny", "reason": "blocked"})

    payload = _antigravity_payload()
    payload["toolCall"] = {
        "id": "agy-call-2",
        "name": "call_mcp_tool",
        "args": {"ServerName": "agency", "ToolName": "lookup", "Arguments": {"key": "k"}},
    }
    monkeypatch.setenv("AGPOLICY_BASE_URL", "http://gateway")
    monkeypatch.setenv("AGPOLICY_TOKEN", "secret-token")
    monkeypatch.setattr(hook.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps(payload)))

    assert hook.main() == 0

    body = json.loads(requests[0].data)
    assert body["tool_name"] == "mcp__agency__lookup"
    assert body["tool_input"] == {"key": "k"}
    assert json.loads(capsys.readouterr().out) == {"decision": "deny", "reason": "blocked"}


def test_antigravity_gets_its_own_deny_form_for_input_the_hook_cannot_read(monkeypatch, capsys):
    """Without a readable `toolCall` the payload cannot say whose hook this is;
    the adapter's env does, so the deny is still one agy acts on."""
    monkeypatch.setenv("AGPOLICY_HOOK_DIALECT", "antigravity")
    for stdin in ("not json", "[]", json.dumps({"hookEventName": "PreToolUse"})):
        monkeypatch.setattr(hook.sys, "stdin", io.StringIO(stdin))
        assert hook.main() == 0
        output = json.loads(capsys.readouterr().out)
        assert output["decision"] == "deny" and "hookSpecificOutput" not in output

    monkeypatch.delenv("AGPOLICY_HOOK_DIALECT")
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO("not json"))
    assert hook.main() == 0
    assert "hookSpecificOutput" in json.loads(capsys.readouterr().out)


def test_native_approvals_make_an_allow_silent_but_still_record_the_call(
    monkeypatch, capsys, tmp_path
):
    monkeypatch.setenv("AGPOLICY_BASE_URL", "http://gateway")
    monkeypatch.setenv("AGPOLICY_TOKEN", "secret-token")
    monkeypatch.setenv("AGPOLICY_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("AGPOLICY_NATIVE_APPROVALS", "1")
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps(_payload())))
    monkeypatch.setattr(
        hook.urllib.request,
        "urlopen",
        lambda request, timeout: _Response({"decision": "allow", "call_id": "call-abc"}),
    )

    assert hook.main() == 0

    # No decision is printed, so the CLI's own approval prompt still applies.
    assert capsys.readouterr().out == ""
    assert json.loads((tmp_path / ".agpolicy_call_tool-1.json").read_text()) == {
        "call_id": "call-abc"
    }


def test_native_approvals_do_not_soften_a_denial(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("AGPOLICY_BASE_URL", "http://gateway")
    monkeypatch.setenv("AGPOLICY_TOKEN", "secret-token")
    monkeypatch.setenv("AGPOLICY_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("AGPOLICY_NATIVE_APPROVALS", "1")
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps(_payload())))
    monkeypatch.setattr(
        hook.urllib.request,
        "urlopen",
        lambda request, timeout: _Response({"decision": "deny", "reason": "blocked"}),
    )

    assert hook.main() == 0

    output = json.loads(capsys.readouterr().out)
    assert output["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert output["hookSpecificOutput"]["permissionDecisionReason"] == "blocked"


@pytest.mark.parametrize("event", ["Stop", "Interrupt"])
def test_stop_and_interrupt_sweep_orphaned_pending_calls(monkeypatch, capsys, tmp_path, event):
    (tmp_path / ".agpolicy_call_tool-1.json").write_text(json.dumps({"call_id": "call-1"}))
    (tmp_path / ".agpolicy_call_tool-2.json").write_text(json.dumps({"call_id": "call-2"}))
    (tmp_path / "model_catalog.json").write_text("{}")
    requests = []

    def urlopen(request, timeout):
        requests.append(request)
        return _Response({"ok": True})

    monkeypatch.setenv("AGPOLICY_BASE_URL", "http://gateway")
    monkeypatch.setenv("AGPOLICY_TOKEN", "policy-token")
    monkeypatch.setenv("AGPOLICY_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps({"hook_event_name": event})))
    monkeypatch.setattr(hook.urllib.request, "urlopen", urlopen)

    assert hook.main() == 0

    assert capsys.readouterr().out == ""
    assert [r.full_url for r in requests] == [
        "http://gateway/agpolicy/complete_tool",
        "http://gateway/agpolicy/complete_tool",
    ]
    assert [json.loads(r.data) for r in requests] == [
        {
            "call_id": "call-1",
            "result": None,
            "error": "Tool did not complete (rejected or aborted)",
        },
        {
            "call_id": "call-2",
            "result": None,
            "error": "Tool did not complete (rejected or aborted)",
        },
    ]
    assert not (tmp_path / ".agpolicy_call_tool-1.json").exists()
    assert not (tmp_path / ".agpolicy_call_tool-2.json").exists()
    assert (tmp_path / "model_catalog.json").exists()


def test_stop_sweep_is_noop_when_no_orphans_exist(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("AGPOLICY_BASE_URL", "http://gateway")
    monkeypatch.setenv("AGPOLICY_TOKEN", "policy-token")
    monkeypatch.setenv("AGPOLICY_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps({"hook_event_name": "Stop"})))
    monkeypatch.setattr(
        hook.urllib.request,
        "urlopen",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not POST")),
    )

    assert hook.main() == 0
    assert capsys.readouterr().out == ""


def test_stop_sweep_stops_posting_after_gateway_failure_but_cleans_all_state_files(
    monkeypatch, capsys, tmp_path
):
    (tmp_path / ".agpolicy_call_tool-1.json").write_text(json.dumps({"call_id": "call-1"}))
    (tmp_path / ".agpolicy_call_tool-2.json").write_text(json.dumps({"call_id": "call-2"}))
    attempts = []

    def fail_urlopen(request, timeout):
        attempts.append(request)
        raise urllib.error.URLError("gateway down")

    monkeypatch.setenv("AGPOLICY_BASE_URL", "http://gateway")
    monkeypatch.setenv("AGPOLICY_TOKEN", "policy-token")
    monkeypatch.setenv("AGPOLICY_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(
        hook.sys, "stdin", io.StringIO(json.dumps({"hook_event_name": "Interrupt"}))
    )
    monkeypatch.setattr(hook.urllib.request, "urlopen", fail_urlopen)

    assert hook.main() == 0
    assert capsys.readouterr().out == ""
    assert len(attempts) == 1
    assert not (tmp_path / ".agpolicy_call_tool-1.json").exists()
    assert not (tmp_path / ".agpolicy_call_tool-2.json").exists()


def test_stop_sweep_only_closes_matching_session_id_and_preserves_other_sessions(
    monkeypatch, capsys, tmp_path
):
    requests = []

    def urlopen(request, timeout):
        requests.append(request)
        if request.full_url.endswith("/agpolicy/check_tool"):
            tool_id = json.loads(request.data)["model_tool_call_id"]
            return _Response({"decision": "allow", "call_id": f"call-for-{tool_id}"})
        return _Response({"ok": True})

    monkeypatch.setenv("AGPOLICY_BASE_URL", "http://gateway")
    monkeypatch.setenv("AGPOLICY_TOKEN", "policy-token")
    monkeypatch.setenv("AGPOLICY_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(hook.urllib.request, "urlopen", urlopen)

    # Parent and subagent each have an admitted in-flight tool call.
    parent_pre = {**_payload("PreToolUse", "parent-tool"), "session_id": "sess-parent"}
    subagent_pre = {**_payload("PreToolUse", "sub-tool"), "session_id": "sess-subagent"}
    for payload in (parent_pre, subagent_pre):
        monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps(payload)))
        assert hook.main() == 0
    capsys.readouterr()

    assert json.loads((tmp_path / ".agpolicy_call_parent-tool.json").read_text()) == {
        "call_id": "call-for-parent-tool",
        "session_id": "sess-parent",
    }
    assert json.loads((tmp_path / ".agpolicy_call_sub-tool.json").read_text()) == {
        "call_id": "call-for-sub-tool",
        "session_id": "sess-subagent",
    }

    # Subagent stops: only its orphaned call is swept; parent's state file stays intact.
    subagent_stop = {"hook_event_name": "Stop", "session_id": "sess-subagent"}
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps(subagent_stop)))
    assert hook.main() == 0
    assert capsys.readouterr().out == ""

    assert not (tmp_path / ".agpolicy_call_sub-tool.json").exists()
    assert (tmp_path / ".agpolicy_call_parent-tool.json").exists()
    completions = [
        json.loads(r.data) for r in requests if r.full_url.endswith("/agpolicy/complete_tool")
    ]
    assert completions == [
        {
            "call_id": "call-for-sub-tool",
            "result": None,
            "error": "Tool did not complete (rejected or aborted)",
        }
    ]

    # Parent's PostToolUse later completes its own call normally.
    parent_post = {
        **_payload("PostToolUse", "parent-tool"),
        "session_id": "sess-parent",
        "tool_response": {"stdout": "done"},
    }
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps(parent_post)))
    assert hook.main() == 0
    assert not (tmp_path / ".agpolicy_call_parent-tool.json").exists()
    completions = [
        json.loads(r.data) for r in requests if r.full_url.endswith("/agpolicy/complete_tool")
    ]
    assert completions[-1] == {
        "call_id": "call-for-parent-tool",
        "result": {"stdout": "done"},
        "error": None,
    }


def test_stop_without_session_id_does_not_sweep_session_tagged_calls(monkeypatch, capsys, tmp_path):
    (tmp_path / ".agpolicy_call_tool-1.json").write_text(
        json.dumps({"call_id": "call-1", "session_id": "sess-parent"})
    )
    monkeypatch.setenv("AGPOLICY_BASE_URL", "http://gateway")
    monkeypatch.setenv("AGPOLICY_TOKEN", "policy-token")
    monkeypatch.setenv("AGPOLICY_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(hook.sys, "stdin", io.StringIO(json.dumps({"hook_event_name": "Stop"})))
    monkeypatch.setattr(
        hook.urllib.request,
        "urlopen",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not POST")),
    )

    assert hook.main() == 0
    assert capsys.readouterr().out == ""
    assert (tmp_path / ".agpolicy_call_tool-1.json").exists()

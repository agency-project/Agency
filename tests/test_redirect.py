"""Execution-scoped redirects through the real public API and harness manager."""

import threading
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agency import agdata, agskill
from agency.harness.protocol import HarnessAttemptResult
from fastapi.testclient import TestClient


@pytest.fixture
def runs(process_agent):
    ag = process_agent
    started = {name: threading.Event() for name in ("A", "B", "C")}
    finish = {name: threading.Event() for name in started}
    terminal = {name: threading.Event() for name in started}
    received, contexts, control_handles = [], {}, {}
    delivery_entered, delivery_release = threading.Event(), threading.Event()
    scenario = SimpleNamespace(block_delivery=False, fail_delivery=False)

    def attempt(request):
        import json

        retained, _, inputs = request.prompt.user_content.partition(
            "[HARNESS SYSTEM] New Skill Input:\n"
        )
        name = json.loads(inputs)["name"]
        contexts[name] = retained.strip().split("[USER]\n")[1:]
        manager = ag._test_daemon
        handle = control_handles[name] = MagicMock()
        manager._register_control_handle(handle)

        def redirect(message):
            if scenario.block_delivery:
                delivery_entered.set()
                assert delivery_release.wait(15)
            if scenario.fail_delivery or terminal[name].is_set():
                raise BrokenPipeError("target exited")
            received.append((name, message))
            return True

        manager._register_redirect(redirect)
        started[name].set()
        assert finish[name].wait(20)
        terminal[name].set()
        return HarnessAttemptResult(ok=True, final_text=name)

    ag._test_attempt = attempt
    from agency.agtype import agrawstring

    skill = agskill("redirect-test", "", output_schema=agdata(name=agrawstring))
    state = SimpleNamespace(
        ag=ag,
        skill=skill,
        started=started,
        finish=finish,
        terminal=terminal,
        received=received,
        contexts=contexts,
        controls=control_handles,
        delivery_entered=delivery_entered,
        delivery_release=delivery_release,
        scenario=scenario,
    )
    try:
        yield state
    finally:
        delivery_release.set()
        for event in finish.values():
            event.set()


def submit(runs, name, **data):
    return runs.ag.run(runs.skill, agdata(name=name, **data))


def finish(runs, result, name):
    runs.finish[name].set()
    assert result.wait(timeout=15).name == name


def retained(runs, name):
    return [entry.strip() for entry in runs.contexts[name]]


def test_redirect_active_target_and_sequential_runs_keep_their_identity(runs):
    for name in ("A", "B", "C"):
        result = submit(runs, name)
        assert runs.started[name].wait(15)
        assert runs.ag.redirect(result, f"to {name}") is None
        finish(runs, result, name)
    assert runs.received == [("A", "to A"), ("B", "to B"), ("C", "to C")]
    assert all(retained(runs, name) == [] for name in ("A", "B", "C"))


def test_redirect_before_target_starts_queues_without_waiting(runs):
    dependency = Future()
    result = submit(runs, "A", dependency=agdata(_future=dependency))
    runs.ag.redirect(result, "future context")
    assert not runs.started["A"].is_set()
    dependency.set_result(agdata())
    finish(runs, result, "A")
    later = submit(runs, "B")
    finish(runs, later, "B")
    assert retained(runs, "A") == []
    assert retained(runs, "B") == ["future context"]
    assert runs.received == []


def test_redirect_after_resolved_target_finishes_queues(runs):
    result = submit(runs, "A")
    finish(runs, result, "A")
    assert result.to_dict() == {"name": "A"}  # metadata survives resolution, stays private
    runs.ag.redirect(result, "after A")
    later = submit(runs, "B")
    finish(runs, later, "B")
    assert runs.received == []
    assert retained(runs, "B") == ["after A"]


def test_redirect_fallback_preserves_public_queue_message_override(runs, monkeypatch):
    queued = []
    original = runs.ag.queue_message

    def override(message):
        queued.append(message)
        return original("override: " + message)

    monkeypatch.setattr(runs.ag, "queue_message", override)
    first = submit(runs, "A")
    finish(runs, first, "A")
    assert runs.ag.redirect(first, "after A") is None
    later = submit(runs, "B")
    finish(runs, later, "B")
    assert queued == ["after A"]
    assert retained(runs, "B") == ["override: after A"]


def test_late_redirect_for_a_cannot_interrupt_active_b(runs, monkeypatch):
    first = submit(runs, "A")
    finish(runs, first, "A")
    second = submit(runs, "B")
    assert runs.started["B"].wait(15)
    manager = runs.ag._test_daemon
    rpc = MagicMock(wraps=manager.redirect)
    monkeypatch.setattr(manager._interaction_server, "_redirect_handler", rpc)
    runs.ag.redirect(first, "late A")
    rpc.assert_not_called()
    assert runs.received == []
    assert runs.controls["B"].mock_calls == []
    finish(runs, second, "B")
    third = submit(runs, "C")
    finish(runs, third, "C")
    assert retained(runs, "B") == []
    assert retained(runs, "C") == ["late A"]


@pytest.mark.parametrize("target_exits", [False, True])
def test_redirect_completion_race_delivers_or_queues_once_and_never_reaches_next_run(
    runs, target_exits
):
    first = submit(runs, "A")
    assert runs.started["A"].wait(15)
    runs.scenario.block_delivery = True
    worker = threading.Thread(target=runs.ag.redirect, args=(first, "racing message"))
    worker.start()
    assert runs.delivery_entered.wait(2)
    second = submit(runs, "B")
    if target_exits:
        runs.finish["A"].set()
        assert runs.terminal["A"].wait(2)
    assert not runs.started["B"].is_set()
    runs.delivery_release.set()
    worker.join(3)
    assert not worker.is_alive()
    finish(runs, first, "A")
    finish(runs, second, "B")
    third = submit(runs, "C")
    finish(runs, third, "C")
    assert runs.received == ([] if target_exits else [("A", "racing message")])
    assert retained(runs, "C").count("racing message") == int(target_exits)
    assert len(runs.received) + retained(runs, "C").count("racing message") == 1
    assert runs.controls["B"].mock_calls == []


def test_unsupported_adapter_and_transport_failure_each_queue_once(runs, monkeypatch):
    result = submit(runs, "A")
    assert runs.started["A"].wait(15)
    manager = runs.ag._test_daemon
    manager._redirect_handler = None
    runs.ag.redirect(result, "unsupported")
    monkeypatch.setattr(manager, "_redirect_handler", MagicMock(side_effect=OSError("closed")))
    runs.ag.redirect(result, "failed")
    finish(runs, result, "A")
    later = submit(runs, "B")
    finish(runs, later, "B")
    assert retained(runs, "B") == ["unsupported", "failed"]


def test_redirect_rejects_unrelated_data_without_waiting(runs):
    unresolved = agdata(_future=Future())
    with pytest.raises(ValueError, match="skill result from this agent"):
        runs.ag.redirect(unresolved, "message")
    for bad in ("", "   ", "\n"):
        with pytest.raises(ValueError, match="non-empty"):
            runs.ag.redirect(unresolved, bad)
    with pytest.raises(TypeError, match="string"):
        runs.ag.redirect(unresolved, 123)


def test_daemon_rejects_a_delayed_rpc_for_a_while_b_is_active(runs):
    first = submit(runs, "A")
    finish(runs, first, "A")
    second = submit(runs, "B")
    assert runs.started["B"].wait(15)
    # Bypass the host's completed-request shortcut, simulating an RPC that was
    # already in transit when A finished. The daemon must independently fence it.
    assert (
        runs.ag._test_daemon.redirect(object.__getattribute__(first, "_execution_id"), "stale RPC")
        is False
    )
    assert runs.received == []
    assert runs.controls["B"].mock_calls == []
    finish(runs, second, "B")


def test_delayed_cancel_rpc_cannot_kill_a_successor(runs):
    first = submit(runs, "A")
    finish(runs, first, "A")
    second = submit(runs, "B")
    assert runs.started["B"].wait(15)
    with TestClient(runs.ag._test_daemon._interaction_server.build_app()) as client:
        response = client.post(
            "/control/cancel", json={"request_id": object.__getattribute__(first, "_execution_id")}
        )
    assert response.status_code == 200
    runs.controls["B"].kill.assert_not_called()
    finish(runs, second, "B")


def test_cancel_after_admission_before_process_registration_kills_only_that_attempt(runs):
    first = submit(runs, "A")
    finish(runs, first, "A")
    manager = runs.ag._test_daemon
    manager._current_request_id = "A"
    manager.control("cancel", request_id="A")
    handle = MagicMock()
    manager._register_control_handle(handle)
    handle.kill.assert_called_once_with()
    manager._clear_control_handle()
    result = submit(runs, "B")
    assert runs.started["B"].wait(15)
    runs.controls["B"].kill.assert_not_called()
    finish(runs, result, "B")

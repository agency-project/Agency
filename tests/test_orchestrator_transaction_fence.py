"""Orchestrator integration coverage for the engine completion/commit fence."""

from __future__ import annotations

import threading

import pytest

from agency import agdata, agent, agskill
from agency.configs.agconfig import agconfig, agentconfig, llmconfig
from agency.agcontext import agcontext
from agency.engine.process_controller import ProcessEngine
from agency.orchestrator import get_orchestrator


def _request_for(handle: agdata):
    orchestrator = get_orchestrator()
    future = object.__getattribute__(handle, "_future")
    with orchestrator._event_cond:
        request_id = orchestrator._future_producers[future]
        return orchestrator._requests[request_id]


class _TransactionSandbox:
    """Small sandbox double that exposes deterministic transaction boundaries."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._execution_lock = threading.RLock()
        self._checkpoint_image = None
        self.events: list[str] = []
        self._virtual_gpu_count_requested = 0
        self._real_gpu_ids = []
        self._cpu_acquired = 0
        self._memory_acquired_mb = 0

    def change_config(self, _agconfig) -> None:
        pass

    def commit(self) -> None:
        self.events.append("commit")

    def rm_container(self) -> None:
        self.events.append("discard")

    def _has_pending_background_work(self) -> bool:
        self.events.append("check_background_work")
        return False

    def stop(self) -> None:
        self.events.append("stop")


def _agent(tmp_path, sandbox: _TransactionSandbox) -> agent:
    config = agconfig(
        agentconfig(log_dir=str(tmp_path)),
        llmconfig(api_key="test", model="m"),
    )
    return agent(sandbox=sandbox, agconfig=config)


def _committed_context() -> agcontext:
    return agcontext.from_messages(
        [{"role": "user", "content": "committed transcript"}],
        harness_sessions={"native": {"session_id": "committed-session"}},
        retained_messages=[
            {
                "sequence": 5,
                "type": "message",
                "role": "user",
                "content": "committed retained context",
                "source": "test",
            }
        ],
        harness_message_cursors={"native": 5},
    )


def _worker_proposal(context: agcontext, *, output=None) -> dict:
    proposed = context.copy()
    hashes = proposed.message_store.add_messages(
        [
            *context.get_resolved_transcript(),
            {"role": "assistant", "content": "uncommitted harness transcript"},
        ]
    )
    return {
        "success": True,
        "output": output or {"ok": True},
        "context_changes": proposed.message_state(),
        "message_hashes": hashes,
        "session_update": ("native", "uncommitted-session", "blob", 6),
        "history_sequence": 0,
    }


def test_cancel_after_harness_success_wins_before_commit_and_discards(monkeypatch, tmp_path):
    """A safe-boundary cancel cannot leak harness success into commit."""
    sandbox = _TransactionSandbox()
    ag = _agent(tmp_path, sandbox)
    ag.context = _committed_context()
    harness_succeeded = threading.Event()
    release_harness_return = threading.Event()

    def successful_worker(self, context, *_args):
        proposal = _worker_proposal(context)
        harness_succeeded.set()
        assert release_harness_return.wait(timeout=2)
        return proposal

    monkeypatch.setattr(ProcessEngine, "_run_worker", successful_worker)
    invocation = ag.run(agskill("controlled-transaction", ""), agdata())
    request = _request_for(invocation)
    assert harness_succeeded.wait(timeout=2)

    try:
        ag.cancel(invocation)
    finally:
        release_harness_return.set()

    assert invocation.wait(timeout=2).to_dict() == {"error": "agent invocation cancelled"}
    assert request.cancelled is True
    assert sandbox.events == ["discard"]
    output_context = request.context_future.result(timeout=2)
    assert output_context.get_resolved_transcript() == [
        {"role": "user", "content": "committed transcript"}
    ]
    assert output_context.harness_sessions == {"native": {"session_id": "committed-session"}}
    assert output_context.harness_message_cursors == {"native": 5}
    assert output_context.retained_messages == _committed_context().retained_messages
    assert all(
        entry.get("source") != "context_notice" for entry in output_context.retained_messages
    )


def test_ordinary_failure_discards_and_appends_exactly_one_context_notice(monkeypatch, tmp_path):
    sandbox = _TransactionSandbox()
    ag = _agent(tmp_path, sandbox)
    ag.context = _committed_context()

    def failed_worker(self, context, *_args):
        return {
            **_worker_proposal(context),
            "success": False,
            "output": {"error": "ordinary harness failure"},
        }

    monkeypatch.setattr(ProcessEngine, "_run_worker", failed_worker)
    invocation = ag.run(agskill("ordinary-failure", ""), agdata())
    output_context = ag.context  # the pending agcontext this run settles

    assert invocation.wait(timeout=2).to_dict() == {"error": "ordinary harness failure"}
    assert sandbox.events == ["discard"]
    output_context.resolve_prev_dependencies()
    assert output_context.get_resolved_transcript() == [
        {"role": "user", "content": "committed transcript"}
    ]
    assert output_context.harness_sessions == {"native": {"session_id": "committed-session"}}
    assert output_context.harness_message_cursors == {"native": 5}
    assert len(output_context.retained_messages) == 2
    assert output_context.retained_messages[0] == _committed_context().retained_messages[0]
    notice = output_context.retained_messages[1]
    assert notice["sequence"] == 6
    assert notice["type"] == "message"
    assert notice["role"] == "user"
    assert notice["source"] == "context_notice"
    assert "previous skill call failed" in notice["content"]
    assert "workspace changes have been discarded" in notice["content"]


def test_commit_publishes_the_staged_message_chain_and_session(monkeypatch, tmp_path):
    sandbox = _TransactionSandbox()
    ag = _agent(tmp_path, sandbox)
    ag.context = _committed_context()

    monkeypatch.setattr(
        ProcessEngine, "_run_worker", lambda self, context, *_args: _worker_proposal(context)
    )
    invocation = ag.run(agskill("commit-publishes", ""), agdata())
    output_context = ag.context  # the pending agcontext this run settles

    assert invocation.wait(timeout=2).to_dict() == {"ok": True}
    output_context.resolve_prev_dependencies()
    assert output_context.get_resolved_transcript() == [
        {"role": "user", "content": "committed transcript"},
        {"role": "assistant", "content": "uncommitted harness transcript"},
    ]
    assert output_context.harness_sessions["native"]["session_id"] == "uncommitted-session"
    assert output_context.harness_message_cursors == {"native": 6}


def test_cancel_during_claimed_commit_cannot_discard_the_committed_context(monkeypatch, tmp_path):
    sandbox = _TransactionSandbox()
    ag = _agent(tmp_path, sandbox)
    committing = threading.Event()
    release_commit = threading.Event()

    def commit():
        sandbox.events.append("commit")
        committing.set()
        assert release_commit.wait(2)

    def worker(self, context, *_args):
        proposed = agcontext.from_messages([{"role": "assistant", "content": "committed"}])
        return {
            **_worker_proposal(context, output={"answer": 42}),
            "context_changes": proposed.message_state(),
            "message_hashes": proposed.message_hash_list,
            "session_update": None,
        }

    sandbox.commit = commit
    monkeypatch.setattr(ProcessEngine, "_run_worker", worker)
    result = ag.run(agskill("commit", ""), agdata())
    assert committing.wait(2)
    try:
        ag.cancel(result)
    finally:
        release_commit.set()
    assert result.wait(timeout=2).to_dict() == {"answer": 42}
    assert ag.history.messages == [{"role": "assistant", "content": "committed"}]
    assert "discard" not in sandbox.events


@pytest.mark.parametrize("background_work", [False, True])
def test_parent_commits_the_reserved_sandbox_and_hibernates_only_when_idle(
    monkeypatch, tmp_path, background_work
):
    supplied = _TransactionSandbox()
    owner = _agent(tmp_path, _TransactionSandbox())
    controller = ProcessEngine(owner)

    def propose(context, *_args):
        assert controller._sandbox is supplied
        assert supplied._execution_lock._is_owned()
        return _worker_proposal(context)

    def commit():
        assert supplied._execution_lock._is_owned()
        supplied.events.append("commit")

    monkeypatch.setattr(controller, "_run_worker", propose)
    monkeypatch.setattr(supplied, "commit", commit)
    monkeypatch.setattr(supplied, "_has_pending_background_work", lambda: background_work)
    result = controller.execute(agcontext(), agskill("test", ""), agdata(), None, supplied)

    assert result.ok
    assert not supplied._execution_lock._is_owned()
    assert supplied.events == (["commit"] if background_work else ["commit", "stop"])
    assert owner.sandbox.events == []


@pytest.mark.parametrize("failure_stage", ["worker", "commit", "discard"])
def test_parent_releases_the_sandbox_reservation_when_execution_fails(
    monkeypatch, tmp_path, failure_stage
):
    sandbox = _TransactionSandbox()
    controller = ProcessEngine(_agent(tmp_path, sandbox))
    context = _committed_context()

    def fail(*_args):
        raise RuntimeError(f"{failure_stage} failed")

    def propose(context, *_args):
        proposal = _worker_proposal(context)
        if failure_stage == "discard":
            return {**proposal, "success": False, "output": {"error": "harness failed"}}
        return proposal

    monkeypatch.setattr(controller, "_run_worker", fail if failure_stage == "worker" else propose)
    if failure_stage == "commit":
        monkeypatch.setattr(sandbox, "commit", fail)
    if failure_stage == "discard":
        monkeypatch.setattr(sandbox, "rm_container", fail)
        with pytest.raises(RuntimeError, match="discard failed"):
            controller.execute(context, agskill("test", ""), agdata(), None, sandbox)
        assert sandbox._execution_cleanup_error == "discard failed"
    else:
        result = controller.execute(context, agskill("test", ""), agdata(), None, sandbox)
        assert f"{failure_stage} failed" in result.error
        assert sandbox.events == ["discard"]
    assert not sandbox._execution_lock._is_owned()
    assert context.harness_sessions == _committed_context().harness_sessions


def test_cancelled_controller_never_launches_a_worker(monkeypatch, tmp_path):
    sandbox = _TransactionSandbox()
    controller = ProcessEngine(_agent(tmp_path, sandbox))
    monkeypatch.setattr(controller, "_run_worker", lambda *_args: pytest.fail("worker launched"))
    result = controller.execute(
        agcontext(), agskill("test", ""), agdata(), None, sandbox, is_cancelled=lambda: True
    )
    assert result.error == "agent invocation cancelled"
    assert not sandbox.events


def test_fork_retries_when_context_advances_while_waiting_for_sandbox(tmp_path):
    waiting = threading.Event()
    lock = threading.RLock()

    class SnapshotLock:
        def __enter__(self):
            if threading.current_thread().name == "fork-caller":
                waiting.set()
            lock.acquire()

        def __exit__(self, *args):
            lock.release()

    class SnapshotSandbox(_TransactionSandbox):
        def __init__(self, version):
            super().__init__()
            self.version = version
            self._lock = SnapshotLock()

        def fork(self, *args, **kwargs):
            with self._lock:
                return SnapshotSandbox(self.version)

    sandbox = SnapshotSandbox("old")
    source = _agent(tmp_path, sandbox)
    source.context = agcontext.from_messages([{"version": "old"}])
    children = []
    worker = threading.Thread(
        target=lambda: children.append(agent.fork(source)), name="fork-caller"
    )
    with sandbox._lock:
        worker.start()
        assert waiting.wait(2)
        with source._orchestrator._event_cond:
            source.context = agcontext.from_messages([{"version": "new"}])
            sandbox.version = "new"
    worker.join(2)
    assert not worker.is_alive()
    assert children[0].sandbox.version == "new"
    assert children[0].history.messages == [{"version": "new"}]

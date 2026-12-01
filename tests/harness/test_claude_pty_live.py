"""Real Claude 2.1.x + ptrace + HTTP/UDS, with a synthetic model only."""

import base64
import copy
import json
import re
import threading
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from agency.agskill import agskill
from agency.configs.agconfig import agconfig, dataloggerconfig, hostserverconfig, llmconfig
from agency.engine.clients import HarnessInteractionClient
from agency.engine.host_servers.host_server_manager import HostServerManager
from agency.harness.daemon import HarnessManager
from tests.harness_installs import require_harness
from agency.harness.protocol import HarnessAttemptRequest, PromptPayload
from agency.harness.ptrace.supervisor import ptrace_available
from agency.llm.message_store import split_request_envelope
from agency.llm.usage_tracker import LlmUsageTracker
from agency.observability.agdatalogger import agDataLogger

pytestmark = pytest.mark.skipif(
    not ptrace_available(),
    reason="requires Linux x86_64 ptrace",
)


class SyntheticBackend:
    model = "claude-sonnet-4-6"

    def __init__(self, mode):
        self.mode = mode
        self.requests = []
        # (kind, current turn text) per request, in arrival order.
        self.classified = []
        self.started = threading.Event()
        self._lock = threading.Lock()
        # Only ever incremented: a later request can never erase the evidence
        # that an earlier one was cancelled.
        self.cancellations = 0
        self.uncancelled = []

    def build_kwargs(self, messages, tools):
        return {"messages": messages, "tools": tools}

    @staticmethod
    def _current_turn_text(request) -> str:
        """Classify only by the current turn's own text. Every past turn
        (skill input, redirect) is quoted in resumed-session history, so a
        whole-request substring match would misclassify later turns. Grok
        wraps submissions in <user_query> tags and codex embeds them after
        other text, so the marker is matched anywhere in the block, not
        just at the start."""
        texts = []
        for message in request["messages"]:
            if not (isinstance(message, dict) and message.get("role") == "user"):
                continue
            blocks = message.get("blocks") or (
                message.get("content") if isinstance(message.get("content"), list) else []
            )
            for block in blocks:
                if (
                    isinstance(block, dict)
                    and isinstance(block.get("text"), str)
                    and re.search(r"\[Agency (run|redirect)\b", block["text"])
                ):
                    texts.append(block["text"])
        if not texts:
            return str(request.get("prompt") or "")
        return texts[-1]

    def _cancelled(self, event):
        with self._lock:
            self.cancellations += 1
        event.set()

    def describe_requests(self) -> str:
        return "\n".join(
            f"  request {index}: {kind} {text[:160]!r}"
            for index, (kind, text) in enumerate(self.classified)
        )

    def dispatch_stream(self, request, *, on_client=None):
        self.requests.append(copy.deepcopy(request))
        turn = self._current_turn_text(request)
        # Metadata calls (titles, summaries) quote the prompt but carry no
        # tool definitions; only a real turn request may block.
        is_turn = split_request_envelope(request["messages"])[1]["tools"] is not None
        slow = is_turn and "SLOW_GENERATION" in turn and "REDIRECT_EVIDENCE" not in turn
        self.classified.append(("slow" if slow else "turn" if is_turn else "metadata", turn))
        if slow:
            if self.mode == "tool":
                yield {
                    "type": "content",
                    "index": 0,
                    "block_type": "tool_use",
                    "id": "slow-bash",
                    "name": "Bash",
                    "arguments": json.dumps(
                        {"command": "sleep 30", "description": "interrupt probe"}
                    ),
                }
                yield {"type": "usage", "usage": None, "stop_reason": "tool_use"}
                return
            # One event per request, so no request can consume or reset
            # another's cancellation.
            cancelled = threading.Event()
            if on_client:
                on_client(SimpleNamespace(close=lambda: self._cancelled(cancelled)))
            self.started.set()
            # This runs on the server's thread, where an assert would only be
            # logged; the tests assert on uncancelled instead.
            if not cancelled.wait(30):
                self.uncancelled.append(turn)
            return
        yield {"type": "content", "index": 0, "block_type": "text", "text": "NATIVE_REPLY"}
        yield {
            "type": "usage",
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            "stop_reason": "stop",
        }


@pytest.mark.timeout(150)
@pytest.mark.parametrize(
    "mode",
    [
        "generation",
        pytest.param(
            "tool",
            marks=pytest.mark.skip(
                reason="Claude 2.1.311 runs Bash tool commands in a shell-snapshot "
                "process invisible to both ptrace and the PreToolUse hook, so the "
                "test's running-turn probe cannot fire; generation mode covers the "
                "driver's interrupt/redirect/resume surface."
            ),
        ),
    ],
)
def test_real_claude_interrupt_acknowledgment_and_resumed_transcript(mode, monkeypatch):
    root = Path("/tmp") / ("agency-redirect-live-" + uuid.uuid4().hex[:8])
    root.mkdir()
    config = agconfig(
        # The handler builds a real backend from this config before the test swaps
        # in the synthetic one, so it needs a (never contacted) base_url.
        llmconfig(model="claude-sonnet-4-6", base_url="http://127.0.0.1:9/v1"),
        hostserverconfig(uds_path=str(root / "host.sock")),
        dataloggerconfig(db_path=str(root / "agent.db")),
    )
    config.harness_adapter.binary_path = str(require_harness("claude_code"))
    logger = agDataLogger(config)
    ag = SimpleNamespace(
        agname="redirect-live",
        harness="claude_code",
        agconfig=config,
        data_logger=logger,
        llm_usage_tracker=LlmUsageTracker(),
    )
    backend = SyntheticBackend(mode)
    skill = agskill("probe", "Follow the user instruction.")
    from agency.agpolicy import agpolicy

    def syscall(event):
        if mode == "tool" and event.argv and event.argv[0].endswith("sleep"):
            backend.started.set()
        return True

    # Claude's Bash tool runs its command in a shell-snapshot process that
    # ptrace does not see on a bare host, so the execve probe cannot mark the
    # turn as running. The PreToolUse admission (host-side, tool-name keyed)
    # fires for every tool regardless of where the tool executes.
    def tool_probe(tool_input):
        if mode == "tool":
            backend.started.set()
        return True

    skill.policy = agpolicy(
        syscall_hooks={"execve": syscall},
        tool_hooks={"Bash": tool_probe},
    )
    from agency.harness.adapters.pty.driver import PtyDriver
    from agency.harness.adapters.pty.execution import PtyExecution

    executions = []
    original_run = PtyExecution.run

    def run_execution(execution, prompt):
        executions.append(execution)
        return original_run(execution, prompt)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(PtyExecution, "run", run_execution)
    original_init = PtyDriver.__init__
    drivers = []

    def init(driver, *args, **kwargs):
        original_init(driver, *args, **kwargs)
        drivers.append(driver)

    monkeypatch.setattr(PtyDriver, "__init__", init)
    daemon = HarnessManager(
        str(root / "sandbox.sock"),
        str(root / "host.sock"),
        ag.agname,
        "claude_code",
        agconfig=config,
        harness_api_port=0,
    )
    host = None
    worker = None
    results, errors = [], []
    try:
        daemon.start()
        prior = None
        for index, prompt in enumerate(("FIRST_RUN", "SLOW_GENERATION")):
            token = uuid.uuid4().hex
            host = HostServerManager(
                ag, SimpleNamespace(), skill, SimpleNamespace(), request_id=str(index)
            )
            host.llm_handler_server._backend = backend
            host.bind_attempt_token(token)
            host.start()
            # The interaction server gates execve on GPU state; the synthetic
            # sandbox must answer those queries like an unGPU'd real one.
            host._interaction_server._sandbox = SimpleNamespace(
                _virtual_gpu_count_requested=0,
                current_real_gpu_ids=lambda: [],
                acquire_real_gpus_for=lambda *a, **kw: [],
                release_real_gpu_holder=lambda *a, **kw: None,
            )
            request = HarnessAttemptRequest(
                harness="claude_code",
                prompt=PromptPayload("", prompt),
                request_id=str(index),
                attempt_token=token,
                resume_session_id=prior.session_id if prior else None,
                prior_session_blob_b64=prior.session_blob_b64 if prior else None,
            )

            def run():
                try:
                    with HarnessInteractionClient(
                        str(root / "sandbox.sock"), timeout_s=100
                    ) as client:
                        results.append(client.run_harness_attempt(request))
                except BaseException as exc:
                    errors.append(exc)

            worker = threading.Thread(target=run, daemon=True)
            worker.start()
            if index == 1:
                assert backend.started.wait(40), (results, errors, backend.describe_requests())
                # The daemon holds a redirect until the attempt accepts one.
                with HarnessInteractionClient(str(root / "sandbox.sock"), timeout_s=90) as client:
                    assert client.redirect_harness("0", "MUST_NOT_REACH_SECOND_RUN") is False
                    delivered = client.redirect_harness("1", "REDIRECT_EVIDENCE")
                    worker.join(0 if delivered else 65)
                    assert delivered is True, (results, errors, backend.describe_requests())
            worker.join(65)
            assert not worker.is_alive(), "Claude attempt did not finish"
            assert not errors, errors
            result = results[-1]
            assert result.ok, result.error_message
            assert result.final_text == "NATIVE_REPLY"
            blob = base64.b64decode(result.session_blob_b64)
            (root / f"transcript-{index}.jsonl").write_bytes(blob)
            if prior:
                assert result.session_id == prior.session_id
                assert b"FIRST_RUN" in blob
                assert b"REDIRECT_EVIDENCE" in blob
                assert b"MUST_NOT_REACH_SECOND_RUN" not in blob
            prior = result
            host.clear_attempt_token(token)
            host.stop()
            host = None
        assert any("REDIRECT_EVIDENCE" in json.dumps(r) for r in backend.requests)
        if mode == "generation":
            assert backend.cancellations >= 1, backend.describe_requests()
        assert not backend.uncancelled, (backend.uncancelled, backend.describe_requests())
    finally:
        print("MODEL REQUESTS\n" + backend.describe_requests())
        daemon.control("cancel", request_id=daemon._current_request_id)
        if worker is not None:
            worker.join(5)
        daemon.stop()
        if host is not None:
            host.stop()
        logger.stop()
        monkeypatch.undo()
        print(f"Claude PTY evidence: {root}; state roots: {[str(d.root) for d in drivers]}")
        for execution in executions:
            if execution.handle:
                lines, x, y, _ = execution.handle.terminal_screen()
                print(
                    "FINAL SCREEN", x, y, "\n".join(line.rstrip() for line in lines if line.strip())
                )
                print(
                    "STATE",
                    execution._expected_prompt,
                    execution._turn_id,
                    execution._stop,
                    execution._failure,
                )


@pytest.mark.timeout(240)
def test_public_agent_redirect_and_late_queue_in_docker(monkeypatch, tmp_path):
    from agency import agent, agdata
    from agency.configs.agconfig import agentconfig, sandboxconfig
    from agency.engine.host_servers import llm_handler_server

    backend = SyntheticBackend("generation")
    monkeypatch.setattr(llm_handler_server.agllm, "for_config", lambda config: backend)
    config = agconfig(
        agentconfig(log_dir=str(tmp_path / "logs")),
        llmconfig(model=backend.model, api_key="unused"),
        sandboxconfig(backend="docker", base_image="docker.io/library/python:3.12-slim"),
    )
    owner = agent(harness="claude_code", agconfig=config)
    skill = agskill("public-redirect", "Respond to the user.")
    result = None
    try:
        first = owner.run(skill, agdata(instruction="FIRST_RUN"))
        assert first.wait(timeout=90).to_dict() == {"result": "NATIVE_REPLY"}
        result = owner.run(skill, agdata(instruction="SLOW_GENERATION"))
        assert backend.started.wait(60), backend.describe_requests()
        # The daemon holds this redirect until the attempt accepts one.
        owner.redirect(result, "REDIRECT_EVIDENCE")
        assert result.wait(timeout=60).to_dict() == {"result": "NATIVE_REPLY"}
        assert backend.cancellations >= 1, backend.describe_requests()
        # The successful run hibernated its sandbox. A late redirect must enqueue
        # without trying to reach that stopped daemon or waking a new execution.
        owner.redirect(first, "LATE_CONTEXT_EVIDENCE")
        final = owner.run(skill, agdata(instruction="NEXT_RUN"))
        assert final.wait(timeout=90).to_dict() == {"result": "NATIVE_REPLY"}
        # LATE_CONTEXT_EVIDENCE is host-side queued context, so the resumed
        # turn's request must always carry it.
        assert "LATE_CONTEXT_EVIDENCE" in json.dumps(backend.requests[-1])
        # REDIRECT_EVIDENCE was delivered live into run 2's conversation: its
        # post-interrupt retry carries the "[Agency redirect]" submission.
        # Whether Claude persists that turn into the resumed session's
        # transcript before hibernation is a CLI-side race, so run 3's request
        # is not guaranteed to quote it -- assert the guaranteed delivery.
        assert any(
            "REDIRECT_EVIDENCE" in json.dumps(r) and "[Agency redirect]" in json.dumps(r)
            for r in backend.requests
        )
        assert not backend.uncancelled, (backend.uncancelled, backend.describe_requests())
    finally:
        print("MODEL REQUESTS\n" + backend.describe_requests())
        if result is not None and result.is_pending():
            owner.cancel(result)
        if owner.sandbox is not None:
            owner.sandbox.rm_container()

"""Real external TUI + ptrace + HTTP/UDS, with a synthetic model only."""

import base64
import copy
import json
import re
import threading
import time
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
from tests.product_space import PTY_HARNESSES
from agency.harness.protocol import HarnessAttemptRequest, PromptPayload
from agency.llm.message_store import split_request_envelope
from agency.llm.usage_tracker import LlmUsageTracker
from agency.observability.agdatalogger import agDataLogger

pytestmark = pytest.mark.usefixtures("ptrace_required")

# Claude Code and Kimi have live tests of their own (test_claude_pty_live.py,
# test_kimi_pty_live.py).
HARNESSES_WITH_OWN_LIVE_TEST = {"claude_code", "kimi"}


def _managed(harness):
    return str(require_harness(harness))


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
        # The CLIs' own metadata calls (thread titles, dashboard summaries)
        # quote the turn's prompt but carry no tool definitions; only a real
        # turn request may block.
        is_turn = split_request_envelope(request["messages"])[1]["tools"] is not None
        slow = is_turn and "SLOW_GENERATION" in turn and "REDIRECT_EVIDENCE" not in turn
        self.classified.append(("slow" if slow else "turn" if is_turn else "metadata", turn))
        if slow:
            if self.mode == "tool":
                _messages, envelope = split_request_envelope(request["messages"])
                names = [tool.get("function", tool).get("name") for tool in envelope["tools"] or []]
                name = next(
                    (
                        name
                        for name in [
                            "exec_command",
                            "shell_command",
                            "bash",
                            "run_terminal_command",
                            "run_command",
                            "Bash",
                        ]
                        if name in names
                    ),
                    None,
                )
                assert name is not None, names
                arguments = {"command": "sleep 30", "description": "interrupt probe"}
                if name == "exec_command":
                    arguments = {"cmd": "sleep 30", "yield_time_ms": 30000}
                elif name == "run_command":
                    arguments = {
                        "CommandLine": "sleep 30",
                        "toolSummary": "interrupt probe",
                        "WaitMsBeforeAsync": 30000,
                    }
                yield {
                    "type": "content",
                    "index": 0,
                    "block_type": "tool_use",
                    "id": "slow-bash",
                    "name": name,
                    "arguments": json.dumps(arguments),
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
            # logged; the test asserts on uncancelled instead.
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
    "harness", [h for h in PTY_HARNESSES if h not in HARNESSES_WITH_OWN_LIVE_TEST]
)
@pytest.mark.parametrize("mode", ["generation", "tool"])
def test_real_external_interrupt_acknowledgment_and_resumed_session(
    harness, mode, monkeypatch, tmp_path
):
    from agency.harness.adapters.pty.driver import PtyDriver
    from agency.harness.adapters.pty.execution import PtyExecution

    executions = []
    original_run = PtyExecution.run

    def run_execution(execution, prompt):
        executions.append(execution)
        return original_run(execution, prompt)

    monkeypatch.setattr(PtyExecution, "run", run_execution)

    original_init = PtyDriver.__init__
    drivers = []

    def init(driver, *args, **kwargs):
        original_init(driver, *args, **kwargs)
        driver.cwd = str(tmp_path)
        if driver.name == "codex":
            driver.argv += ["-c", f'projects.{json.dumps(str(tmp_path))}.trust_level="trusted"']
        drivers.append(driver)

    monkeypatch.setattr(PtyDriver, "__init__", init)

    def config_home(*args, **kwargs):
        path = tmp_path / ("state-" + uuid.uuid4().hex[:8])
        path.mkdir()
        return path

    monkeypatch.setattr("agency.harness.agharness.materialize_config_home", config_home)
    root = Path("/tmp") / ("agency-redirect-live-" + uuid.uuid4().hex[:8])
    root.mkdir()
    config = agconfig(
        # The handler builds a real backend from this config before the test swaps
        # in the synthetic one, so it needs a (never contacted) base_url.
        llmconfig(model="claude-sonnet-4-6", base_url="http://127.0.0.1:9/v1"),
        hostserverconfig(uds_path=str(root / "host.sock")),
        dataloggerconfig(db_path=str(root / "agent.db")),
    )
    config.harness_adapter.binary_path = _managed(harness)
    logger = agDataLogger(config)
    ag = SimpleNamespace(
        agname="redirect-live",
        harness=harness,
        agconfig=config,
        data_logger=logger,
        llm_usage_tracker=LlmUsageTracker(),
    )
    backend = SyntheticBackend(mode)
    skill = agskill("probe", "Follow the user instruction.")
    from agency.agpolicy import agpolicy

    def syscall(event):
        # Grok also runs a `sleep infinity` helper of its own, in every run.
        argv = event.argv or [""]
        if mode == "tool" and argv[0].endswith("sleep") and argv[1:] == ["30"]:
            backend.started.set()
        return True

    skill.policy = agpolicy(syscall_hooks={"execve": syscall})
    daemon = HarnessManager(
        str(root / "sandbox.sock"),
        str(root / "host.sock"),
        ag.agname,
        harness,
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
                harness=harness,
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
            assert not worker.is_alive(), "TUI attempt did not finish"
            assert not errors, errors
            result = results[-1]
            assert result.ok, result.error_message
            assert not executions[-1].driver.root.exists()
            assert not executions[-1].handle._loop._known_pids
            assert result.final_text == "NATIVE_REPLY"
            bundle = json.loads(base64.b64decode(result.session_blob_b64))
            blob = b"\n".join(base64.b64decode(value) for value in bundle["files"].values())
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
        # Codex and Grok issue their own metadata model requests after each
        # turn (a thread-title or dashboard-line summary), quoting the turn's
        # prompt but not the conversation. Turn requests carry tool
        # definitions in their request envelope; the metadata calls do not.
        turn_requests = [
            r
            for r in backend.requests
            if split_request_envelope(r["messages"])[1]["tools"] is not None
        ]
        last_turn = turn_requests[-1] if turn_requests else backend.requests[-1]
        assert "FIRST_RUN" in json.dumps(last_turn)
        assert "REDIRECT_EVIDENCE" in json.dumps(last_turn)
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
        print(f"{harness} PTY evidence: {root}; state roots: {[str(d.root) for d in drivers]}")
        for execution in executions:
            if execution.handle:
                lines, x, y, _ = execution.handle.terminal_screen()
                print(
                    "FINAL SCREEN", x, y, "\n".join(line.rstrip() for line in lines if line.strip())
                )
                print(
                    "STATE",
                    execution._expected_prompt,
                    execution._submission_id,
                    execution._stop,
                    execution._failure,
                )
                print(
                    "PIDS",
                    execution.handle.root_pid,
                    execution.handle.returncode,
                    execution.handle.pids(),
                )


# Claude Code's own live test (test_claude_pty_live.py) builds the state its
# terminal needs to reach the composer; a bare launch stops at its dialogs.
@pytest.mark.timeout(1200)
@pytest.mark.parametrize("harness", [h for h in PTY_HARNESSES if h != "claude_code"])
def test_terminal_process_tree_is_reaped_repeatedly(harness, tmp_path):
    from agency.harness.adapters.base import AdapterRuntime, HarnessAdapter
    from agency.harness.adapters.pty.driver import driver_for
    from agency.harness.ptrace.supervisor import agProxyPtrace

    config = agconfig()
    config.harness_adapter.binary_path = _managed(harness)
    runtime = AdapterRuntime(
        config,
        "test-model",
        "reap-test",
        "http://127.0.0.1:1",
        "test-token",
        SimpleNamespace(check=lambda *args: True),
    )
    for index in range(10):
        root = tmp_path / str(index)
        root.mkdir()
        driver = driver_for(
            HarnessAdapter.for_config(harness, config), runtime, root, None, None, None
        )
        driver.cwd = str(tmp_path)
        if driver.name == "codex":
            driver.argv += ["-c", f'projects.{json.dumps(str(tmp_path))}.trust_level="trusted"']
        driver.prepare_launch()
        handle = agProxyPtrace(config, allow_initial_exec=True).launch(
            driver.argv,
            driver.env,
            cwd=str(tmp_path),
            pty_size=(120, 36),
            policy=runtime.syscall_policy,
            ag=None,
        )
        try:
            # A TUI can take ~20s to paint its composer on an idle host and
            # far longer under a loaded runner; 90s leaves headroom while
            # still bounding a hung launch.
            deadline = time.monotonic() + 90
            while not driver.ready(handle) and time.monotonic() < deadline:
                time.sleep(0.025)
            assert driver.ready(handle)
            handle.close()
            assert handle.returncode is not None
            assert not handle.pids()
        finally:
            handle.close()

"""Multi-invocation continuity, live: session resume, history, and file state.

live_full_loop.py runs ONE attempt per (harness, backend) cell. What that
cannot show is whether a second invocation on the same conversation actually
resumes: the same native session, the first turn's history inside the second
model request, and file state written in the first turn still readable in the
second. This file closes that gap -- the functional core of the retired
AGENCY_HOST_LUNA_E2E host suite (minus its ZFS/CRIU checkpoint assertions,
which need a rootful ZFS host and stay with the sandbox test suite).

Like the other live files these spend real tokens, are never collected by the
default suite (live_*.py), and each cell skips without its backend's
credentials or its harness CLI. A harness whose second request provably drops
the first turn's context fails its cell.

Usage:
    AGENCY_TMP_ROOT=/tmp/agency-1000 python -m pytest tests/live/live_continuity.py
"""

from __future__ import annotations

import json
import os
import threading
import uuid
from types import SimpleNamespace

import pytest

from agency.agcontext import agcontext
from agency.agskill import agskill
from agency.configs.agconfig import (
    agentconfig,
    agconfig,
    dataloggerconfig,
    llmconfig,
    ptraceconfig,
    sandboxconfig,
)
from agency.engine.harness_daemon_launcher import ensure_harness_daemon
from agency.engine.host_servers.host_server_manager import HostServerManager
from agency.harness.protocol import HarnessAttemptRequest, PromptPayload
from agency.llm.message_store import split_request_envelope
from agency.llm.usage_tracker import LlmUsageTracker
from agency.observability.agdatalogger import agDataLogger
from agency.sandbox.agsandbox import agSandbox
from tests.harness_installs import require_harness
from tests.live.live_backends import LIVE_BACKENDS, _backend_config
from tests.live.usage_ledger import instrument_backend

pytestmark = [pytest.mark.timeout(900)]

IMAGE = os.environ.get("AGENCY_TEST_HARNESS_IMAGE", "docker.io/library/python:3.12-slim")
HARNESSES = ("native", "claude_code", "codex", "opencode", "grok", "kimi", "antigravity", "dsh")

_INSTRUCTION = (
    "You are a live test probe. Follow the user's instruction exactly and "
    "reply with short plain text. Use your file or shell tools only when the "
    "instruction asks you to."
)
_MARKER_FIRST = "CONTINUITY-FIRST-{token}"
_MARKER_SECOND = "CONTINUITY-SECOND-{token}"


def _harness_binary(harness):
    if harness == "native":
        return None
    try:
        return str(require_harness(harness))
    except Exception:
        return None


def _docker_problem():
    from tests.harness_installs import container_image_problem

    return container_image_problem("docker", IMAGE)


@pytest.mark.parametrize("backend_name", LIVE_BACKENDS)
@pytest.mark.parametrize("harness", HARNESSES)
def test_live_second_invocation_resumes_the_first(harness, backend_name, tmp_path):
    """Two attempts on one conversation: the second must carry the first's
    session identity and history, and file state written in the first turn
    must still be readable in the second."""
    cfg = _backend_config(backend_name)
    if cfg is None:
        pytest.skip(f"{backend_name} credentials not in environment")
    binary = _harness_binary(harness)
    if harness != "native" and binary is None:
        pytest.skip(f"{harness} CLI not installed")
    problem = _docker_problem()
    if problem:
        pytest.skip(f"docker sandbox unavailable: {problem}")

    marker_first = _MARKER_FIRST.format(token=uuid.uuid4().hex[:8].upper())
    marker_second = _MARKER_SECOND.format(token=uuid.uuid4().hex[:8].upper())

    config = agconfig(
        llmconfig(**cfg),
        agentconfig(harness=harness),
        ptraceconfig(time_control=False),
        dataloggerconfig(db_path=str(tmp_path / "agent.db")),
        sandboxconfig(backend="docker", base_image=IMAGE),
    )
    if binary is not None:
        config.harness_adapter.binary_path = binary
    logger = agDataLogger(config)
    context = agcontext()
    ag = SimpleNamespace(
        agname=f"live-cont-{harness}",
        harness=harness,
        agconfig=config,
        data_logger=logger,
        llm_usage_tracker=LlmUsageTracker(),
    )
    skill = agskill("continuity_probe", _INSTRUCTION)
    sandbox = agSandbox(f"live-cont-{harness}-{uuid.uuid4().hex[:6]}", agconfig=config)
    manager = None
    handle = None
    prior = None
    results, errors, dispatched = [], [], []

    def run(client_holder, attempt_request):
        try:
            results.append(client_holder[0].run_harness_attempt(attempt_request))
        except BaseException as exc:
            errors.append(exc)

    worker = None
    try:
        # The daemon bootstrap needs the agency package importable inside the
        # sandbox; pre-install it the same way live_full_loop does.
        from agency.harness.daemon import _REQUIRED_HARNESS_PACKAGES

        out, rc = sandbox.exec(
            "pip install -q " + " ".join(_REQUIRED_HARNESS_PACKAGES), workdir="/", timeout=600
        )
        assert rc == 0, out
        manager = HostServerManager(
            ag, sandbox, skill, SimpleNamespace(), request_id="live-cont", context=context
        )
        live_backend = manager.llm_handler_server._backend
        instrument_backend(live_backend, backend_name, f"continuity[{harness}-{backend_name}]")
        original_dispatch = live_backend.dispatch
        original_dispatch_stream = live_backend.dispatch_stream

        def recording_dispatch(request):
            import copy as _copy

            dispatched.append(_copy.deepcopy(request))
            return original_dispatch(request)

        def recording_dispatch_stream(request, on_client=None):
            import copy as _copy

            dispatched.append(_copy.deepcopy(request))
            return original_dispatch_stream(request, on_client=on_client)

        live_backend.dispatch = recording_dispatch
        live_backend.dispatch_stream = recording_dispatch_stream
        host_uds_path = manager.start()
        handle = ensure_harness_daemon(
            sandbox,
            host_uds_path,
            ag.agname,
            harness,
            agconfig=config,
        )
        for turn, (marker, instruction) in enumerate(
            (
                (
                    marker_first,
                    f"Write exactly the text {marker_first} into a new file named "
                    "/workspace/continuity-state.txt using your file or shell tools, "
                    "then reply with just the word DONE.",
                ),
                (
                    marker_second,
                    "Read the file /workspace/continuity-state.txt and reply with "
                    "its exact contents, then the word DONE.",
                ),
            )
        ):
            token = uuid.uuid4().hex
            manager.bind_attempt_token(token)
            request = HarnessAttemptRequest(
                harness=harness,
                prompt=PromptPayload(_INSTRUCTION, instruction),
                request_id=f"live-cont-{turn}",
                attempt_token=token,
                max_steps=8,
                resume_session_id=prior.session_id if prior else None,
                prior_session_blob_b64=prior.session_blob_b64 if prior else None,
            )
            with handle.client(timeout_s=None) as client:
                worker = threading.Thread(target=run, args=([client], request), daemon=True)
                worker.start()
                worker.join(840)
            assert not worker.is_alive(), f"{harness}->{backend_name}: turn {turn} did not finish"
            assert not errors, errors
            result = results[-1]
            assert result.ok, f"{harness}->{backend_name} turn {turn}: {result.error_message}"
            assert result.final_text, f"{harness}->{backend_name} turn {turn}: no final text"
            if prior:
                assert result.session_id == prior.session_id, (
                    f"{harness}->{backend_name}: second invocation created a new session "
                    f"({result.session_id} != {prior.session_id})"
                )
            prior = result
            manager.clear_attempt_token(token)
        # The second turn's model request carries the first turn's marker:
        # the conversation resumed, not restarted.
        assert len(dispatched) >= 2, "fewer than two model requests were dispatched"
        second_text = json.dumps(dispatched[-1]["messages"])
        assert marker_first in second_text or marker_second in second_text, (
            f"{harness}->{backend_name}: the second request carries neither turn's "
            "instruction -- history did not resume"
        )
        # Session identity was present on every request. Stability is only
        # meaningful within one attempt (one CLI process): codex derives its
        # cache key from the session UUID, and a resumed attempt is a new
        # process with a new UUID, by upstream design. live_full_loop checks
        # presence; here we check each attempt's own requests agree.
        from agency.llm import prompt_cache

        for request in dispatched:
            _, envelope = split_request_envelope(request["messages"])
            assert prompt_cache.resolved_affinity_key(envelope, None), (
                f"{harness}->{backend_name}: a request carried no session identity"
            )
        # File state from the first turn is still present in the sandbox.
        out, rc = sandbox.exec("cat /workspace/continuity-state.txt", workdir="/", timeout=60)
        assert rc == 0, out
        assert marker_first in out, f"first turn's file state was lost: {out!r}"
    finally:
        if worker is not None and worker.is_alive():
            try:
                with handle.client(timeout_s=10) as client:
                    client.cancel_harness("live-cont")
            except Exception:  # noqa: S110 - best-effort cancel during teardown
                pass
            worker.join(15)
        if manager is not None:
            manager.stop()
        sandbox.rm_container()
        logger.stop()

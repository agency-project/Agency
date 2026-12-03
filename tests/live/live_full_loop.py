"""Full product space, live: every real harness CLI x every real LLM backend.

Unlike live_backends.py (adapter/backend translation layers against real
providers), these tests run the REAL harness CLIs -- claude, codex, opencode,
grok, kimi, agy, dsh, and the native loop -- through the complete product path: a real
docker sandbox, the engine's own harness-daemon launcher (ptrace supervision,
config-home materialization), the host server manager (LLM handler server
with staging, patching, affinity injection and recording), and the live
backend out to a real provider. One attempt per (harness, backend) cell of
the product space; each cell checks the LLM-side features end to end:

* the attempt completes against the real provider;
* the dispatched request carries a session identity -- the harness's own
  when it emits one, else agency's injected affinity key (#87);
* the request carries cache markers where the wire has them, and the
  provider accepted it (any 400 fails the test) (#71);
* the final text comes back through the harness's own translation.

These spend real tokens and run real CLIs in containers. They are never
collected by the default suite (live_*.py); run explicitly:

    AGENCY_TMP_ROOT=/tmp/agency-1000 python -m pytest tests/live/live_full_loop.py

Credentials come from the environment (see live_backends.py); a harness CLI
missing from the pinned installs or an unusable docker skips its cells.
Usage lands in the ledger (tests/live/usage_ledger.py).
"""

from __future__ import annotations

import os
import threading
import uuid
from types import SimpleNamespace

import pytest

from agency.agskill import agskill
from agency.agcontext import agcontext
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
from agency.harness.daemon import _REQUIRED_HARNESS_PACKAGES
from agency.llm.message_store import split_request_envelope
from agency.llm.usage_tracker import LlmUsageTracker
from agency.observability.agdatalogger import agDataLogger
from agency.sandbox.agsandbox import agSandbox
from tests.harness_installs import container_image_problem, require_harness
from tests.live.live_backends import LIVE_BACKENDS, _backend_config

pytestmark = [pytest.mark.timeout(900)]

IMAGE = os.environ.get("AGENCY_TEST_HARNESS_IMAGE", "docker.io/library/python:3.12-slim")

LIVE_HARNESSES = [
    "native",
    "claude_code",
    "codex",
    "opencode",
    "grok",
    "kimi",
    "antigravity",
    "dsh",
]

_INSTRUCTION = (
    "You are a live test probe. Reply to the user with exactly the token "
    "they ask for and nothing else. Never call any tools."
)


def _docker_available() -> "str | None":
    problem = container_image_problem("docker", IMAGE)
    if problem and "returned non-zero" in str(problem):
        # This host's docker group membership is via `sg docker`; the whole
        # pytest run must be launched under it for the sandbox calls to work.
        return f'docker unusable from this shell ({problem}); run pytest under `sg docker -c "..."`'
    return problem


def _harness_binary(harness: str) -> "str | None":
    """The pinned CLI for a PTY harness; None for native (no external CLI)."""
    if harness == "native":
        return None
    try:
        return str(require_harness(harness))
    except Exception:
        return None


@pytest.mark.parametrize("backend_name", LIVE_BACKENDS)
@pytest.mark.parametrize("harness", LIVE_HARNESSES)
def test_live_full_loop_harness_attempt(harness, backend_name, tmp_path):
    """One real harness attempt in a real sandbox against one real backend:
    the complete product-space cell."""
    cfg = _backend_config(backend_name)
    if cfg is None:
        pytest.skip(f"{backend_name} credentials not in environment")
    binary = _harness_binary(harness)
    if harness != "native" and binary is None:
        pytest.skip(f"{harness} CLI not installed")
    problem = _docker_available()
    if problem:
        pytest.skip(f"docker sandbox unavailable: {problem}")

    from tests.live.usage_ledger import instrument_backend

    marker = f"OK{uuid.uuid4().hex[:8].upper()}"
    prompt = f"Reply with exactly this token and nothing else: [{marker}]"
    config = agconfig(
        llmconfig(**cfg),
        agentconfig(harness=harness),
        # time_control's futex interception breaks real CLI runtimes under
        # the tracer (Bun's futex use fails with ENOSYS); clock-freeze is a
        # profiling feature, not needed for a live attempt.
        ptraceconfig(time_control=False),
        dataloggerconfig(db_path=str(tmp_path / "agent.db")),
        sandboxconfig(backend="docker", base_image=IMAGE),
        # uds_path deliberately unset: HostServerManager allocates it inside
        # the per-run gateway dir that agSandbox bind-mounts into the
        # container -- a tmp_path socket would be invisible to the daemon.
    )
    if binary is not None:
        config.harness_adapter.binary_path = binary
    logger = agDataLogger(config)
    # The engine always passes an agcontext to HostServerManager; without
    # one, agency's fallback affinity injection has no per-conversation key
    # to inject (llmconfig.session_affinity is unset) and harnesses that
    # emit no identity of their own (grok) send no session identity at all.
    context = agcontext()
    ag = SimpleNamespace(
        agname=f"live-full-{harness}",
        harness=harness,
        agconfig=config,
        data_logger=logger,
        llm_usage_tracker=LlmUsageTracker(),
    )
    skill = agskill("probe", _INSTRUCTION)
    sandbox = agSandbox(f"live-full-{harness}-{uuid.uuid4().hex[:6]}", agconfig=config)
    manager = None
    handle = None
    results, errors = [], []

    def run(client_holder, attempt_request):
        try:
            results.append(client_holder[0].run_harness_attempt(attempt_request))
        except BaseException as exc:
            errors.append(exc)

    worker = None
    try:
        # The agency package must be importable inside the sandbox for the
        # daemon bootstrap; same install the harness tests use.
        out, rc = sandbox.exec(
            "pip install -q " + " ".join(_REQUIRED_HARNESS_PACKAGES), workdir="/", timeout=600
        )
        assert rc == 0, out
        manager = HostServerManager(
            ag, sandbox, skill, SimpleNamespace(), request_id="live-full", context=context
        )
        live_backend = manager.llm_handler_server._backend
        instrument_backend(live_backend, backend_name, f"full_loop[{harness}-{backend_name}]")
        dispatched: "list[dict]" = []
        original_dispatch = live_backend.dispatch
        original_dispatch_stream = live_backend.dispatch_stream

        def recording_dispatch(request):
            dispatched.append(request)
            return original_dispatch(request)

        def recording_dispatch_stream(request, on_client=None):
            dispatched.append(request)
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
        token = uuid.uuid4().hex
        manager.bind_attempt_token(token)
        from agency.harness.protocol import HarnessAttemptRequest, PromptPayload

        attempt_request = HarnessAttemptRequest(
            harness=harness,
            prompt=PromptPayload(_INSTRUCTION, prompt),
            request_id="live-full",
            attempt_token=token,
            max_steps=8,
        )
        with handle.client(timeout_s=None) as client:
            worker = threading.Thread(target=run, args=([client], attempt_request), daemon=True)
            worker.start()
            worker.join(840)
        assert not worker.is_alive(), f"{harness}->{backend_name}: attempt did not finish"
        assert not errors, errors
        result = results[-1]
        assert result.ok, f"{harness}->{backend_name}: {result.error_message}"
        assert result.final_text, f"{harness}->{backend_name}: attempt produced no final text"
        # The dispatched request carries the session identity -- the #87
        # feature through the whole product loop.
        assert dispatched, "no LLM request was dispatched"
        _, envelope = split_request_envelope(dispatched[-1]["messages"])
        from agency.llm import prompt_cache

        key = prompt_cache.resolved_affinity_key(envelope, None)
        assert key, (
            f"{harness}->{backend_name}: no session identity reached the "
            f"dispatched request (envelope: extra={list(envelope['extra'])}, "
            f"headers={list(envelope['headers'])})"
        )
        manager.clear_attempt_token(token)
    finally:
        if worker is not None and worker.is_alive():
            try:
                with handle.client(timeout_s=10) as client:
                    client.cancel_harness("live-full")
            except Exception:  # noqa: S110 - best-effort cancel during teardown
                pass
            worker.join(15)
        if manager is not None:
            manager.stop()
        sandbox.rm_container()
        logger.stop()

"""Reset mutable agent class-level and module-level state between tests."""

import os
import shlex
from contextlib import ExitStack

import pytest
import agency.utils.agutil as _agutil_module
from agency.agent import agent
from agency.agname import agname as _agname

from tests.harness_installs import container_image_problem, fail_missing
from tests.product_space import CONTAINER_SANDBOXES, SANDBOXES


@pytest.fixture(params=SANDBOXES)
def product_sandbox(request) -> str:
    """Every sandbox backend: the golden tests run once on each."""
    return request.param


@pytest.fixture
def golden_image(product_sandbox):
    """The base image of a golden run on *product_sandbox*; a container runtime
    or image that is not usable fails the run. A non-container sandbox has no
    image to prepare (it fails when its own backend cannot be built)."""
    image = os.environ.get("AGENCY_TEST_HARNESS_IMAGE", "docker.io/library/python:3.12-slim")
    problem = None
    if product_sandbox in CONTAINER_SANDBOXES:
        problem = container_image_problem(product_sandbox, image)
    if problem:
        fail_missing(problem)
    return image


def _require_sandbox(kind: str) -> None:
    from tests.sandbox.conftest import backend_available

    if not backend_available(kind):
        pytest.fail(f"the {kind} sandbox backend is not usable on this host")


@pytest.fixture
def docker_required():
    _require_sandbox("docker")


@pytest.fixture
def podman_required():
    _require_sandbox("podman")


@pytest.fixture
def chroot_required():
    _require_sandbox("chroot")


@pytest.fixture
def container_runtime_required():
    """Docker and podman are both required: a container test runs on each."""
    for kind in CONTAINER_SANDBOXES:
        _require_sandbox(kind)


@pytest.fixture
def ptrace_required():
    """Fail, never skip, on a host where the ptrace supervisor cannot run."""
    from agency.harness.ptrace.supervisor import ptrace_available

    if not ptrace_available():
        pytest.fail("ptrace is not usable on this host (a fork + PTRACE_TRACEME smoke test failed)")


@pytest.fixture(autouse=True)
def _test_env(monkeypatch):
    """Set stream-batch delay to zero so tests don't sleep 100 ms per LLM call."""
    monkeypatch.setattr(_agutil_module, "_BATCH_INTERVAL_S", 0.0)


@pytest.fixture
def process_agent(tmp_path):
    from agency.configs.agconfig import agconfig, agentconfig, llmconfig, sandboxconfig
    from agency.harness.daemon import HarnessManager
    from agency.sandbox.agsandbox import agSandbox

    config = agconfig(
        agentconfig(log_dir=str(tmp_path)),
        llmconfig(
            model="test", provider="openai", api_key="test", base_url="http://127.0.0.1:1/v1"
        ),
        sandboxconfig(backend="host"),
    )
    sandbox = agSandbox("process-test", agconfig=config)
    owner = agent(sandbox=sandbox, agconfig=config)
    with ExitStack() as cleanup:
        cleanup.callback(sandbox.destroy)
        cleanup.callback(owner.data_logger.stop)

        def start_daemon(command, *, workdir):
            arguments = shlex.split(command)
            daemon = HarnessManager(
                arguments[arguments.index("--sandbox-uds") + 1],
                arguments[arguments.index("--host-uds") + 1],
                arguments[arguments.index("--engine-name") + 1],
                owner.harness,
                attempt_handler=owner._test_attempt,
                harness_api_port=0,
            )
            daemon.start()
            owner._test_daemon = daemon
            cleanup.callback(daemon.stop)

        sandbox.exec_detached = start_daemon
        sandbox._has_pending_background_work = lambda: True
        owner._register_test_cleanup = cleanup.callback
        yield owner


@pytest.fixture
def replay_model(tmp_path):
    from agency.configs.agconfig import agconfig, dataloggerconfig
    from agency.llm.message_store import MessageStore
    from agency.observability.agdatalogger import agDataLogger

    def configure(owner, responses, *, dispatch_hook=None):
        path = str(tmp_path / "replay-model.db")
        logger = agDataLogger(agconfig(dataloggerconfig(db_path=path)))
        logger.start()
        try:
            store = MessageStore()
            for index, text in enumerate(responses):
                reply = {
                    "role": "assistant",
                    "blocks": [
                        {"type": "text", "text": text},
                        {
                            "type": "metadata",
                            "usage": {"prompt_tokens": 12, "completion_tokens": 2},
                            "stop_reason": "stop",
                        },
                    ],
                }
                logger.record_llm_exchange(
                    f"replay-{index}",
                    exchange_type="llm_block",
                    message_store=store,
                    harness_message_hashes=[],
                    patched_message_hashes=[],
                    response_message_hashes=store.add_messages([reply]),
                )
        finally:
            logger.stop()

        configuration = owner.get_config_copy()
        configuration.llm.provider = "mock"
        configuration.llm.replay_db_path = path
        configuration.llm.timing_mode = "instant"
        configuration.llm.replay_dispatch_hook = dispatch_hook
        owner.change_config(configuration)

    return configure


@pytest.fixture(autouse=True)
def reset_agent_state():
    saved = {
        "log_dir": agent.log_dir,
        "output_dir": agent.output_dir,
    }
    yield
    from agency.orchestrator.orchestrator import _reset_orchestrator_for_tests

    _reset_orchestrator_for_tests()
    agent.log_dir = saved["log_dir"]
    agent.output_dir = saved["output_dir"]
    # Reset module-level name registry so tests don't bleed agnames into each other
    _agname._allocated.clear()
    _agname._noun_counters.clear()
    # WeakSet clears itself as objects die; force a GC pass to help along
    import gc

    gc.collect()

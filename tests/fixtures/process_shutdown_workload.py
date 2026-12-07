"""Run real Agency agents and subprocesses with local model replay."""

import os
import shlex
import sys
from concurrent.futures import Future
from pathlib import Path
from threading import Event

from agency import Agent, agconfig, agdata, agDataLogger, agskill, get_orchestrator
from agency.configs.agconfig import dataloggerconfig, llmconfig, orchestratorconfig, sandboxconfig
from agency.observability.agwebui import agwebui
from tests.exchange_helpers import record_exchange


def run_host_daemon(arguments):
    from agency.harness import agharness, daemon
    from agency.harness.ptrace.supervisor import agProxyPtrace
    from agency.utils import agutil

    # Translate the native adapter's container paths for the host sandbox.
    agutil.AGENCY_PACKAGE_CONTAINER_MOUNT = str(agutil.agency_package_dir())
    agharness.materialize_config_home_in_container = lambda agent, *_: str(
        agharness.materialize_config_home(agent)
    )
    original_launch = agProxyPtrace.launch

    def launch_in_workspace(self, argv, envp, *, cwd, **kwargs):
        return original_launch(self, argv, envp, cwd=os.getcwd(), **kwargs)

    agProxyPtrace.launch = launch_in_workspace
    daemon.main(arguments)


def run_workload(ready_fd, dashboard_port):
    from agency.sandbox.host import _HostBackend

    original_exec_detached = _HostBackend._container_exec_detached

    def start_host_daemon(self, command, **kwargs):
        entry_point = f"-m {shlex.quote(__spec__.name)} daemon"
        original_exec_detached(
            self, command.replace("-m agency.harness.daemon", entry_point), **kwargs
        )

    _HostBackend._container_exec_detached = start_host_daemon
    recording = Path.cwd() / "replay.sqlite3"
    logger = agDataLogger(agconfig(dataloggerconfig(db_path=str(recording))))
    logger.start()
    try:
        record_exchange(
            logger,
            "answer",
            response=[
                {
                    "role": "assistant",
                    "blocks": [
                        {"type": "text", "text": "done"},
                        {"type": "metadata", "stop_reason": "stop"},
                    ],
                }
            ],
        )
    finally:
        logger.stop()

    entered_model = Event()
    release_model = Event()

    def block_model_response(request):
        entered_model.set()
        if not release_model.wait(60):
            raise TimeoutError("the test never released the model response")

    def workload():
        config = agconfig(
            llmconfig(
                provider="mock",
                model="test-model",
                replay_db_path=str(recording),
                timing_mode="instant",
            ),
            sandboxconfig(backend="host", gpu_passthrough=False),
            orchestratorconfig(max_concurrent_engines=1),
        )
        # Dashboard startup may have initialized the global scheduler first.
        get_orchestrator().change_config(config)
        completed_agent = Agent("completed", agconfig=config)
        active_config = config.clone()
        active_config.llm.replay_dispatch_hook = block_model_response
        active_agent = Agent("in_model", agconfig=active_config)
        queued_agent = Agent("queued", agconfig=config)
        blocked_agent = Agent("blocked", agconfig=config)
        skill = agskill("finish", "Return a short answer.")
        dependency = Future()
        result = completed_agent.run(skill, agdata()).wait(timeout=30)
        assert result.to_dict() == {"result": "done"}, result

        active = queued = blocked = None
        try:
            active = active_agent.run(skill, agdata())
            assert entered_model.wait(30), active
            queued = queued_agent.run(skill, agdata())
            blocked = blocked_agent.run(skill, agdata(dependency=agdata(_future=dependency)))
            snapshot = get_orchestrator().snapshot()
            assert (snapshot.running_count, snapshot.ready_count, snapshot.blocked_count) == (
                1,
                1,
                1,
            ), snapshot
            os.write(ready_fd, b"R")
            Event().wait()
        finally:
            try:
                queued_agent.stop(force=True)
                blocked_agent.stop(force=True)
                active_agent.stop(force=True)
            finally:
                release_model.set()
                dependency.set_result(agdata())
            get_orchestrator().shutdown(timeout_s=10)
            for invocation in (active, queued, blocked):
                if invocation is not None:
                    assert invocation.to_dict() == {"error": "agent invocation cancelled"}
            os.write(ready_fd, b"D")

    agwebui.run(workload, port=dashboard_port, host="127.0.0.1", linger=False)


if __name__ == "__main__":
    if sys.argv[1] == "daemon":
        run_host_daemon(sys.argv[2:])
    else:
        run_workload(int(sys.argv[1]), int(sys.argv[2]))

"""Commands the host runs in the sandbox, through the harness daemon and around it, on every real
sandbox: what each run of the product records, what happens when the daemon cannot be reached or
loses a response, and that a process the daemon traces cannot reach the daemon's exec socket."""

from __future__ import annotations

import json
import textwrap
import time

import pytest

from agency.engine.host_servers.host_interaction_server import HostInteractionServer
from agency.harness.daemon_exec import SANDBOX_EXEC_EVENT_TYPE, TRANSPORT_HARNESS_DAEMON
from agency.plugin_infra import Plugin, observe_event, sandbox_engine_start
from agency.sandbox.daemon_exec import container_exec_only
from agency.sandbox.gpu_scope import every_gpu_device_path
from tests.arrival_waits import Arrivals
from tests.plugins.end_to_end.real_run import (
    FINAL_ANSWER,
    ScriptedModel,
    logged_events,
    make_skill,
    real_agent,
    run_to_completion,
    run_tool,
    say,
    tool_result_for,
)
from tests.product_space import CONTAINER_SANDBOXES

REPORT_DEADLINE_S = 60
CUT_MARKER = "[output cut:"
COMMAND_BEFORE_DAEMON = "echo before_the_daemon_exists; exit 4"
COMMAND_AFTER_DAEMON = "echo after_the_daemon_started; exit 3"
COMMAND_WITH_LONG_OUTPUT = "head -c 20000 /dev/zero | tr '\\0' x"
LOST_RESPONSE_LOG = "/tmp/sandbox_exec_lost_response.log"
COMMAND_WITH_LOST_RESPONSE = f"echo ran >> {LOST_RESPONSE_LOG}; echo visible_in_the_report"
COMMAND_TO_READ_LOST_RESPONSE_LOG = f"cat {LOST_RESPONSE_LOG}"
COMMAND_WITH_FAILING_REPORT = "echo report_will_fail; exit 6"
COMMAND_LEAVING_A_PROCESS = "sleep 300 & echo $! > /tmp/left_running; echo went_on"
COMMAND_CHECKING_THE_PROCESS = (
    "kill -0 $(cat /tmp/left_running) && echo still_running; kill $(cat /tmp/left_running)"
)
COMMAND_THROUGH_DAEMON = "echo through_the_daemon"
COMMAND_PRINTING_ENVIRONMENT = "env | sort"
DAEMON_OUTPUT_CAP_BYTES = 8192


def fallback_transport_of(sandbox: str) -> str:
    return f"{sandbox}_exec" if sandbox in CONTAINER_SANDBOXES else "chroot_jail"


def daemon_serves_host_commands(sandbox: str) -> bool:
    """A chroot jail on a host with GPU device nodes gives each host command a jail of its own,
    scoped to its GPUs, so the harness daemon does not run them."""
    return not (sandbox == "chroot" and every_gpu_device_path())


def transport_once_the_daemon_is_up(sandbox: str) -> str:
    return (
        TRANSPORT_HARNESS_DAEMON
        if daemon_serves_host_commands(sandbox)
        else fallback_transport_of(sandbox)
    )


@pytest.fixture
def daemon_serving_sandbox(product_sandbox):
    if not daemon_serves_host_commands(product_sandbox):
        pytest.skip("host commands do not go through the harness daemon on a chroot with GPU nodes")
    return product_sandbox


def one_turn_then_answer(index, request):
    return run_tool("bash", {"command": "true"}, "call_1") if index == 0 else say(FINAL_ANSWER)


@pytest.fixture
def host_reports(monkeypatch):
    """The commands the host's report route was given, as they arrive."""
    arrivals = Arrivals()
    original = HostInteractionServer.record_sandbox_exec

    def counting(self, report):
        recorded = original(self, report)
        arrivals.append(report["command"])
        return recorded

    monkeypatch.setattr(HostInteractionServer, "record_sandbox_exec", counting)
    return arrivals


@pytest.fixture
def refused_report_tokens(monkeypatch):
    """The exec tokens the host's report route refused, as they arrive."""
    refusals = Arrivals()
    original = HostInteractionServer.exec_token_matches

    def counting(self, candidate):
        matched = original(self, candidate)
        if not matched:
            refusals.append(candidate)
        return matched

    monkeypatch.setattr(HostInteractionServer, "exec_token_matches", counting)
    return refusals


class HostCommands(Plugin):
    """Runs host-side commands in the sandbox: one before the daemon exists, and the others at the
    first turn, once the daemon is up. ``results`` keeps what each returned."""

    name = "host_commands"

    def __init__(self, before=(), at_first_turn=(), *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.before = list(before)
        self.at_first_turn = list(at_first_turn)
        self.results: "dict[str, tuple[str, int]]" = {}
        self.failures: "list[BaseException]" = []
        self._turn_done = False

    @sandbox_engine_start()
    def run_before_the_daemon(self, context):
        for command in self.before:
            self.results[command] = context.run_command(command, workdir="/", timeout=60)

    @observe_event("turn_start")
    def run_at_the_first_turn(self, context):
        if self._turn_done:
            return
        self._turn_done = True
        try:
            for step in self.at_first_turn:
                step(self, context)
        except BaseException as error:  # noqa: BLE001 - re-raised by the test after the run
            self.failures.append(error)


def without_trailing_newlines(result):
    """A returned ``(output, status)`` with the output's trailing newlines removed: the container
    sandboxes strip them from what they return, a chroot jail returns the output as it was."""
    output, returncode = result
    return output.rstrip("\n"), returncode


def exec_during_the_run(sandbox, command, **keywords):
    """Run a host command from a thread other than the engine's: the engine holds the sandbox
    object's lock for the whole run, so the call goes to its backend."""
    return sandbox._backend.exec(command, **keywords)


def run_plain(command):
    def step(plugin, context):
        plugin.results[command] = exec_during_the_run(
            context.run.sandbox, command, workdir="/", timeout=60
        )

    return step


def run_plain_and_wait_for_the_report(command, host_reports, sandbox):
    def step(plugin, context):
        run_plain(command)(plugin, context)
        if daemon_serves_host_commands(sandbox):
            assert host_reports.wait_for_match(
                lambda reported: reported == command, REPORT_DEADLINE_S
            )

    return step


def exec_rows(agent):
    return logged_events(agent, SANDBOX_EXEC_EVENT_TYPE)


def rows_of(agent, command):
    return [row for row in exec_rows(agent) if row["command"] == command]


@pytest.mark.timeout(600)
def test_every_host_command_is_recorded_once_with_the_transport_that_ran_it(
    tmp_path, monkeypatch, product_sandbox, golden_image, host_reports
):
    model = ScriptedModel(one_turn_then_answer)
    plugin = HostCommands(
        before=[COMMAND_BEFORE_DAEMON],
        at_first_turn=[
            run_plain_and_wait_for_the_report(COMMAND_AFTER_DAEMON, host_reports, product_sandbox),
            run_plain_and_wait_for_the_report(
                COMMAND_WITH_LONG_OUTPUT, host_reports, product_sandbox
            ),
        ],
    )
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        result = run_to_completion(agent, make_skill(plugins=[plugin]))
        assert result.to_dict() == {"answer": FINAL_ANSWER}
        assert plugin.failures == []
        fallback = fallback_transport_of(product_sandbox)
        serving = transport_once_the_daemon_is_up(product_sandbox)

        # The returned output has its trailing newlines stripped; the recorded one is the raw output.
        assert without_trailing_newlines(plugin.results[COMMAND_BEFORE_DAEMON]) == (
            "before_the_daemon_exists",
            4,
        )
        (before,) = rows_of(agent, COMMAND_BEFORE_DAEMON)
        assert before["transport"] == fallback
        assert before["returncode"] == 4 and before["output"] == "before_the_daemon_exists\n"
        assert before["workdir"] == "/" and before["duration_s"] >= 0

        assert without_trailing_newlines(plugin.results[COMMAND_AFTER_DAEMON]) == (
            "after_the_daemon_started",
            3,
        )
        (after,) = rows_of(agent, COMMAND_AFTER_DAEMON)
        assert after["transport"] == serving
        assert after["returncode"] == 3 and after["output"] == "after_the_daemon_started\n"

        assert len(plugin.results[COMMAND_WITH_LONG_OUTPUT][0]) == 20000
        (long_output,) = rows_of(agent, COMMAND_WITH_LONG_OUTPUT)
        assert long_output["transport"] == serving
        assert long_output["output_total_bytes"] == 20000
        assert long_output["output_truncated_bytes"] == 20000 - DAEMON_OUTPUT_CAP_BYTES
        assert CUT_MARKER in long_output["output"]
        assert long_output["output"].startswith("x" * DAEMON_OUTPUT_CAP_BYTES)

        rows = exec_rows(agent)
        assert len({row["exec_id"] for row in rows}) == len(rows)
        counts = agent.sandbox.exec_transport.counts
        assert counts.get(fallback, 0) >= 1
        if serving == TRANSPORT_HARNESS_DAEMON:
            assert counts.get(TRANSPORT_HARNESS_DAEMON, 0) >= 2
        assert {row["transport"] for row in rows} <= {fallback, TRANSPORT_HARNESS_DAEMON}


def run_and_time(command, durations):
    def step(plugin, context):
        started = time.monotonic()
        run_plain(command)(plugin, context)
        durations[command] = time.monotonic() - started

    return step


@pytest.mark.timeout(600)
def test_a_process_left_in_the_background_neither_holds_the_command_nor_is_killed_with_it(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    durations: "dict[str, float]" = {}
    steps = [run_and_time(COMMAND_LEAVING_A_PROCESS, durations)]
    if product_sandbox in CONTAINER_SANDBOXES:
        # A chroot jail's commands do not share a view of each other's process ids.
        steps.append(run_plain(COMMAND_CHECKING_THE_PROCESS))
    plugin = HostCommands(at_first_turn=steps)
    model = ScriptedModel(one_turn_then_answer)
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        run_to_completion(agent, make_skill(plugins=[plugin]))
        assert plugin.failures == []
        left = without_trailing_newlines(plugin.results[COMMAND_LEAVING_A_PROCESS])
        assert left == ("went_on", 0)
        assert durations[COMMAND_LEAVING_A_PROCESS] < 30
        if len(steps) > 1:
            output, _status = plugin.results[COMMAND_CHECKING_THE_PROCESS]
            assert output.startswith("still_running")
        (row,) = rows_of(agent, COMMAND_LEAVING_A_PROCESS)
        assert row["transport"] == transport_once_the_daemon_is_up(product_sandbox)


def lose_the_next_response(host_reports):
    def step(plugin, context):
        sandbox = context.run.sandbox
        transport = sandbox.exec_transport
        client = transport._client(transport._usable_handle())
        post = client.post

        def lossy(*arguments, **keywords):
            post(*arguments, **keywords)
            raise ConnectionResetError("the response was lost")

        client.post = lossy
        try:
            plugin.results[COMMAND_WITH_LOST_RESPONSE] = exec_during_the_run(
                sandbox, COMMAND_WITH_LOST_RESPONSE, workdir="/", timeout=60
            )
        finally:
            client.post = post
        assert host_reports.wait_for_match(
            lambda reported: reported == COMMAND_WITH_LOST_RESPONSE, REPORT_DEADLINE_S
        )
        plugin.results[COMMAND_TO_READ_LOST_RESPONSE_LOG] = exec_during_the_run(
            sandbox, COMMAND_TO_READ_LOST_RESPONSE_LOG, workdir="/", timeout=60
        )

    return step


@pytest.mark.timeout(600)
def test_a_lost_response_is_an_error_and_the_daemons_report_is_the_only_record(
    tmp_path, monkeypatch, daemon_serving_sandbox, golden_image, host_reports
):
    model = ScriptedModel(one_turn_then_answer)
    plugin = HostCommands(at_first_turn=[lose_the_next_response(host_reports)])
    with real_agent(tmp_path, monkeypatch, daemon_serving_sandbox, golden_image, model) as agent:
        run_to_completion(agent, make_skill(plugins=[plugin]))
        assert plugin.failures == []
        output, returncode = plugin.results[COMMAND_WITH_LOST_RESPONSE]
        assert returncode == -1 and "lost its response" in output

        (row,) = rows_of(agent, COMMAND_WITH_LOST_RESPONSE)
        assert row["transport"] == TRANSPORT_HARNESS_DAEMON
        assert row["returncode"] == 0 and row["output"] == "visible_in_the_report\n"

        # The command was run once: the host did not run it again after the response was lost.
        assert without_trailing_newlines(plugin.results[COMMAND_TO_READ_LOST_RESPONSE_LOG]) == (
            "ran",
            0,
        )


def break_the_reports(refused_report_tokens):
    def step(plugin, context):
        server = context.run.engine.host_server_manager.interaction_server
        with server._exec_reports_lock:
            kept = set(server._exec_tokens)
            server._exec_tokens.clear()
        try:
            run_plain(COMMAND_WITH_FAILING_REPORT)(plugin, context)
            assert refused_report_tokens.wait_for_count(3, REPORT_DEADLINE_S)
        finally:
            with server._exec_reports_lock:
                server._exec_tokens.update(kept)

    return step


@pytest.mark.timeout(600)
def test_a_report_the_host_refuses_does_not_change_the_result_of_the_command(
    tmp_path, monkeypatch, daemon_serving_sandbox, golden_image, refused_report_tokens
):
    model = ScriptedModel(one_turn_then_answer)
    plugin = HostCommands(at_first_turn=[break_the_reports(refused_report_tokens)])
    with real_agent(tmp_path, monkeypatch, daemon_serving_sandbox, golden_image, model) as agent:
        run_to_completion(agent, make_skill(plugins=[plugin]))
        assert plugin.failures == []
        assert without_trailing_newlines(plugin.results[COMMAND_WITH_FAILING_REPORT]) == (
            "report_will_fail",
            6,
        )
        assert rows_of(agent, COMMAND_WITH_FAILING_REPORT) == []


def run_through_the_daemon(plugin, context):
    sandbox = context.run.sandbox
    counts = sandbox.exec_transport.counts
    before = counts.get(TRANSPORT_HARNESS_DAEMON, 0)
    plugin.results[COMMAND_THROUGH_DAEMON] = exec_during_the_run(
        sandbox, COMMAND_THROUGH_DAEMON, timeout=60
    )
    assert counts[TRANSPORT_HARNESS_DAEMON] == before + 1


def stop_the_daemon_if_it_is_still_up(sandbox):
    """Kill the harness daemon unless it is already gone: a container's daemon ends with the run,
    a chroot jail's lives until the sandbox is destroyed."""
    (handle,) = sandbox._backend._agency_harness_daemon_handles.values()
    try:
        with handle.client(timeout_s=10) as client:
            identity = client.daemon_identity()
    except Exception:  # noqa: BLE001 - an unreachable daemon is the case this is not needed for
        return
    assert identity is not None
    pid, _start_ticks = identity
    with container_exec_only():
        killed = sandbox.exec(f"kill -9 {pid}; tail --pid={pid} -f /dev/null; echo gone")
    assert without_trailing_newlines(killed)[0].endswith("gone"), killed


@pytest.mark.timeout(600)
def test_commands_use_the_daemon_during_the_run_and_fall_back_once_it_has_stopped(
    tmp_path, monkeypatch, daemon_serving_sandbox, golden_image
):
    model = ScriptedModel(one_turn_then_answer)
    plugin = HostCommands(
        before=["echo before_the_daemon_exists"], at_first_turn=[run_through_the_daemon]
    )
    with real_agent(tmp_path, monkeypatch, daemon_serving_sandbox, golden_image, model) as agent:
        run_to_completion(agent, make_skill(plugins=[plugin]))
        assert plugin.failures == []
        sandbox = agent.sandbox
        counts = sandbox.exec_transport.counts
        fallback = fallback_transport_of(daemon_serving_sandbox)
        assert counts.get(fallback, 0) >= 1, "the commands before the daemon started fell back"
        assert without_trailing_newlines(plugin.results[COMMAND_THROUGH_DAEMON]) == (
            "through_the_daemon",
            0,
        )

        stop_the_daemon_if_it_is_still_up(sandbox)
        daemon_before, fallback_before = counts[TRANSPORT_HARNESS_DAEMON], counts[fallback]
        assert without_trailing_newlines(sandbox.exec("echo after_the_daemon_stopped")) == (
            "after_the_daemon_stopped",
            0,
        )
        assert counts[fallback] == fallback_before + 1
        assert counts[TRANSPORT_HARNESS_DAEMON] == daemon_before


HOST_PROCESS_CHAIN_VARIABLES = ("SHLVL=", "INVOCATION_ID=", "LC_CTYPE=", "AGENCY_EXEC_ID=")


def without_host_process_chain(environment: str) -> "list[str]":
    """The lines of an ``env`` listing, less the variables that describe the process chain that
    started the command, which differ between the daemon's and the host's chains, and the locale
    variable Python adds to a process that starts in the C locale (the daemon is one)."""
    return [
        line
        for line in environment.splitlines()
        if not line.startswith(HOST_PROCESS_CHAIN_VARIABLES)
    ]


def compare_environments(plugin, context):
    sandbox = context.run.sandbox
    plugin.results["through the daemon"] = exec_during_the_run(
        sandbox, COMMAND_PRINTING_ENVIRONMENT, timeout=60
    )
    with container_exec_only():
        plugin.results["through the runtime"] = exec_during_the_run(
            sandbox, COMMAND_PRINTING_ENVIRONMENT, timeout=60
        )


@pytest.mark.timeout(600)
def test_a_command_sees_the_same_environment_through_the_daemon_as_through_the_runtime(
    tmp_path, monkeypatch, daemon_serving_sandbox, golden_image
):
    model = ScriptedModel(one_turn_then_answer)
    plugin = HostCommands(at_first_turn=[compare_environments])
    with real_agent(tmp_path, monkeypatch, daemon_serving_sandbox, golden_image, model) as agent:
        run_to_completion(agent, make_skill(plugins=[plugin]))
        assert plugin.failures == []
        through_the_daemon, daemon_returncode = plugin.results["through the daemon"]
        through_the_runtime, runtime_returncode = plugin.results["through the runtime"]
        assert daemon_returncode == runtime_returncode == 0
        assert without_host_process_chain(through_the_daemon) == without_host_process_chain(
            through_the_runtime
        )
        counts = agent.sandbox.exec_transport.counts
        assert (
            counts[TRANSPORT_HARNESS_DAEMON] >= 1
            and counts[fallback_transport_of(daemon_serving_sandbox)] >= 1
        )


SOCKET_PROBE = textwrap.dedent(
    """
    import os, socket, sys

    def attempt(path):
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        probe.settimeout(10)
        try:
            probe.connect(path)
            return "connected"
        except OSError as error:
            return "refused errno=%s" % error.errno
        finally:
            probe.close()

    exec_socket = sys.argv[1]
    control = "/tmp/socket_probe_control.sock"
    if os.path.exists(control):
        os.unlink(control)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(control)
    server.listen(1)
    print("control: " + attempt(control))
    print("exec socket: " + attempt(exec_socket))
    link = "/tmp/socket_probe_link.sock"
    if os.path.lexists(link):
        os.unlink(link)
    os.symlink(exec_socket, link)
    print("symbolic link: " + attempt(link))
    os.chdir(os.path.dirname(exec_socket))
    print("relative path: " + attempt(os.path.basename(exec_socket)))
    """
)


def printed_by_the_bash_tool(result_text: str) -> str:
    """The text the bash tool's command printed, from the JSON result the tool returns."""
    return json.loads(result_text)["output"]


@pytest.mark.timeout(600)
def test_a_traced_process_cannot_reach_the_exec_socket_while_host_commands_still_work(
    tmp_path, monkeypatch, product_sandbox, golden_image
):
    observed = {}
    holder = {}

    def script(index, request):
        sandbox = holder["agent"].sandbox
        if index == 0:
            (handle,) = sandbox._backend._agency_harness_daemon_handles.values()
            path = handle.container_sandbox_uds_path
            observed["socket_path"] = path
            probe = f"python3 - {path} <<'PROBE_END'\n{SOCKET_PROBE}\nPROBE_END"
            return run_tool("bash", {"command": probe}, "call_1")
        observed["host_command"] = exec_during_the_run(sandbox, "echo host_side_still_works")
        return say(FINAL_ANSWER)

    model = ScriptedModel(script)
    with real_agent(tmp_path, monkeypatch, product_sandbox, golden_image, model) as agent:
        holder["agent"] = agent
        result = run_to_completion(agent, make_skill())
        assert result.to_dict() == {"answer": FINAL_ANSWER}
        report = printed_by_the_bash_tool(tool_result_for(model.requests[1], "call_1"))
        lines = dict(line.split(": ", 1) for line in report.splitlines() if ": " in line)
        assert lines.get("control") == "connected", report
        for name in ("exec socket", "symbolic link", "relative path"):
            assert lines.get(name, "").startswith("refused"), report
        assert without_trailing_newlines(observed["host_command"]) == ("host_side_still_works", 0)

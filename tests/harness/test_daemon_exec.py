"""Exec through the harness daemon: the command runner, the service with its reports, the route
on the daemon's socket, and the check that keeps a traced process from reaching that socket."""

from __future__ import annotations

import base64
import os
import signal
import socket
import threading
import time
import uuid
from pathlib import Path

import httpx
import pytest

from agency.harness import daemon
from agency.harness.daemon_exec import (
    EXEC_TOKEN_HEADER,
    ORIGINAL_PATH_VARIABLE,
    ORIGINAL_PYTHONPATH_VARIABLE,
    ExecService,
    ProtectedUnixSockets,
    bounded_output,
    build_exec_record,
    exec_environment,
    output_before_marker,
    run_command,
)
from agency.harness._syscall_event import agsyscallevent
from agency.harness.servers.harness_interaction_server import HarnessInteractionServer
from tests.arrival_waits import Arrivals

ENVIRONMENT = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/root"}


def run(command, *, workdir="/", shell="bash", timeout=10, stdin=None, environment=ENVIRONMENT):
    return run_command(command, workdir, shell, timeout, stdin, environment)


# -- the bound on recorded output ---------------------------------------------------------------


def test_output_within_the_bound_is_kept_whole_with_no_marker():
    bounded = bounded_output(b"hello", 100)
    assert bounded == {"output": "hello", "output_total_bytes": 5, "output_truncated_bytes": 0}


def test_output_over_the_bound_is_cut_and_says_how_much_and_of_how_much():
    bounded = bounded_output(b"a" * 100, 10)
    assert bounded["output"].startswith("a" * 10 + "\n")
    assert "90 of 100 bytes" in bounded["output"]
    assert bounded["output_total_bytes"] == 100 and bounded["output_truncated_bytes"] == 90


def test_a_bound_of_zero_records_only_the_marker():
    bounded = bounded_output(b"abc", 0)
    assert bounded["output"].startswith("\n[output cut: 3 of 3 bytes")
    assert bounded["output_truncated_bytes"] == 3


def test_a_cut_in_the_middle_of_a_character_does_not_break_the_record():
    assert bounded_output("é".encode() * 4, 3)["output_truncated_bytes"] == 5


def test_the_record_has_every_field_and_counts_input_without_keeping_it():
    record = build_exec_record(
        exec_id="e1",
        command="echo hi",
        workdir="/w",
        shell="sh",
        returncode=3,
        started_at=12.5,
        duration_s=0.25,
        transport="harness_daemon",
        output=b"hi\n",
        maximum_output_bytes=100,
        stdin_bytes=7,
        timeout_s=9,
    )
    assert record == {
        "exec_id": "e1",
        "command": "echo hi",
        "command_total_bytes": 7,
        "workdir": "/w",
        "shell": "sh",
        "returncode": 3,
        "started_at": 12.5,
        "duration_s": 0.25,
        "transport": "harness_daemon",
        "stdin_bytes": 7,
        "timeout_s": 9,
        "output": "hi\n",
        "output_total_bytes": 3,
        "output_truncated_bytes": 0,
    }


def test_a_long_command_is_bounded_like_the_output():
    record = build_exec_record(
        exec_id="e",
        command="x" * 50,
        workdir="/",
        shell="sh",
        returncode=0,
        started_at=0,
        duration_s=0,
        transport="t",
        output=b"",
        maximum_output_bytes=10,
        stdin_bytes=0,
        timeout_s=1,
    )
    assert record["command_total_bytes"] == 50
    assert "40 of 50 bytes" in record["command"]


# -- the environment a command runs in ------------------------------------------------------------


def test_the_environment_is_the_one_before_the_launch_changed_path_and_pythonpath():
    launched = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "PYTHONPATH": "/agency",
        ORIGINAL_PATH_VARIABLE: "/opt/bin:/usr/bin",
        ORIGINAL_PYTHONPATH_VARIABLE: "/image/lib",
        "HOME": "/root",
    }
    assert exec_environment(launched) == {
        "PATH": "/opt/bin:/usr/bin",
        "PYTHONPATH": "/image/lib",
        "HOME": "/root",
    }


def test_a_pythonpath_the_image_did_not_set_is_removed():
    launched = {
        "PATH": "/usr/bin",
        "PYTHONPATH": "/agency",
        ORIGINAL_PATH_VARIABLE: "/opt/bin",
        "HOME": "/root",
    }
    assert exec_environment(launched) == {"PATH": "/opt/bin", "HOME": "/root"}


def test_an_environment_without_the_launch_record_is_left_as_it_is():
    assert exec_environment({"PATH": "/a", "PYTHONPATH": "/b"}) == {
        "PATH": "/a",
        "PYTHONPATH": "/b",
    }


# -- running a command ----------------------------------------------------------------------------


def test_a_command_returns_its_stdout_then_its_stderr_and_its_status():
    outcome = run("echo out; echo err >&2; exit 4")
    assert outcome.output == b"out\nerr\n" and outcome.returncode == 4


def test_a_command_runs_in_its_workdir(tmp_path):
    assert run("pwd", workdir=str(tmp_path)).output == f"{tmp_path}\n".encode()


def test_a_command_reads_the_input_it_is_given():
    assert run("cat", stdin=b"fed in").output == b"fed in"


def test_a_command_given_no_input_sees_it_closed():
    assert run("cat; echo done").output == b"done\n"


def test_the_shell_is_the_one_asked_for():
    assert run("echo $0", shell="sh").output == b"sh\n"


def test_a_command_sees_exactly_the_environment_it_is_given():
    outcome = run("echo $A:$HOME", environment={**ENVIRONMENT, "A": "1"})
    assert outcome.output == b"1:/root\n"


def test_a_command_over_its_timeout_is_killed_with_its_group_and_reports_the_usual_message():
    started = time.monotonic()
    outcome = run("sleep 30 & sleep 30", timeout=1)
    assert outcome.output == b"Command timed out after 1s" and outcome.returncode == -1
    assert time.monotonic() - started < 10
    assert outcome.process_group is not None


def test_a_background_process_does_not_hold_the_command_open_and_is_left_running(tmp_path):
    beats = tmp_path / "beats"
    started = time.monotonic()
    outcome = run(
        f"echo before; (while :; do echo beat >> {beats}; echo noise; sleep 0.05; done) & echo $!",
        timeout=20,
    )
    try:
        assert time.monotonic() - started < 5
        assert outcome.returncode == 0
        assert outcome.output.startswith(b"before\n")
        seen = len(beats.read_text()) if beats.exists() else 0
        # It still writes to the output it inherited, so a closed pipe would kill it.
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if beats.exists() and len(beats.read_text()) >= seen + 50:
                break
            time.sleep(0.05)
        else:
            pytest.fail("the background process stopped once the command returned")
    finally:
        os.killpg(outcome.process_group, signal.SIGKILL)


def test_a_background_process_that_never_stops_writing_does_not_hold_the_command_open():
    started = time.monotonic()
    outcome = run("yes & echo done >&2", timeout=20)
    try:
        assert time.monotonic() - started < 10
        assert outcome.returncode == 0 and outcome.output.endswith(b"done\n")
        assert len(outcome.output) < 50_000_000
    finally:
        os.killpg(outcome.process_group, signal.SIGKILL)


def test_output_and_input_larger_than_a_pipe_go_through_whole():
    data = os.urandom(3_000_000)
    outcome = run("cat; head -c 2000000 /dev/zero >&2", stdin=data, timeout=30)
    assert outcome.returncode == 0
    assert outcome.output == data + bytes(2_000_000)


def test_input_the_command_does_not_read_is_no_error():
    outcome = run("exit 3", stdin=b"x" * 1_000_000)
    assert outcome.returncode == 3 and outcome.output == b""


def test_a_workdir_that_does_not_exist_is_a_failure_to_start_not_an_exception():
    outcome = run("true", workdir="/no/such/directory")
    assert outcome.returncode == 126 and b"/no/such/directory" in outcome.output


def test_the_command_reports_the_process_group_it_ran_in():
    outcome = run("true")
    assert isinstance(outcome.process_group, int) and outcome.process_group > 0


# -- the service ----------------------------------------------------------------------------------


def make_service(reports, **keywords):
    return ExecService(
        "secret",
        reports.append if reports is not None else None,
        maximum_output_bytes=keywords.pop("maximum_output_bytes", 1000),
        environment=lambda: ENVIRONMENT,
        **keywords,
    )


def request(command="echo hi", **fields):
    return {
        "command": command,
        "workdir": "/",
        "shell": "bash",
        "timeout_s": 10,
        "stdin_b64": None,
        **fields,
    }


def test_the_service_checks_the_token_in_constant_time_and_rejects_anything_else():
    service = make_service([])
    assert service.token_matches("secret")
    assert not service.token_matches("secre")
    assert not service.token_matches("")
    assert not service.token_matches(None)
    assert not service.token_matches("sécret")


def test_the_response_has_the_output_the_status_and_the_group():
    service = make_service([])
    body = service.run(request("echo hi; exit 2"))
    assert base64.b64decode(body["output_b64"]) == b"hi\n"
    assert body["returncode"] == 2 and isinstance(body["process_group"], int)


def test_every_command_is_reported_once_with_what_the_host_asked_to_show():
    reports = Arrivals()
    service = make_service(reports)
    service.run(
        request(
            "printf 'abc' | wc -c",
            exec_id="x1",
            report_command="the user's command",
            report_workdir="/shown",
            stdin_b64=base64.b64encode(b"12345").decode(),
        )
    )
    assert reports.wait_for_count(1)
    report = reports[0]
    assert report["exec_id"] == "x1"
    assert report["command"] == "the user's command" and report["workdir"] == "/shown"
    assert report["transport"] == "harness_daemon" and report["returncode"] == 0
    assert report["output"].strip() == "3" and report["stdin_bytes"] == 5
    assert report["duration_s"] >= 0 and abs(report["started_at"] - time.time()) < 60


def test_the_report_ends_where_the_hosts_end_marker_starts_and_the_response_keeps_it():
    reports = Arrivals()
    service = make_service(reports)
    body = service.run(
        request("echo own_output; printf '\\n__END__:1 2'", report_output_end_marker="\n__END__")
    )
    assert base64.b64decode(body["output_b64"]) == b"own_output\n\n__END__:1 2"
    assert reports.wait_for_count(1)
    assert reports[0]["output"] == "own_output\n"
    assert reports[0]["output_total_bytes"] == len(b"own_output\n")


def test_an_end_marker_the_output_does_not_contain_leaves_the_report_whole():
    assert output_before_marker(b"abc\n", "\n__END__") == b"abc\n"
    assert output_before_marker(b"abc\n", None) == b"abc\n"
    assert output_before_marker(b"abc\n", "") == b"abc\n"


def test_the_last_end_marker_is_the_one_that_counts():
    assert output_before_marker(b"a\n__END__b\n__END__:7", "\n__END__") == b"a\n__END__b"


def test_a_long_output_is_cut_in_the_report_but_not_in_the_response():
    reports = Arrivals()
    service = make_service(reports, maximum_output_bytes=20)
    body = service.run(request("head -c 500 /dev/zero | tr '\\0' x"))
    assert len(base64.b64decode(body["output_b64"])) == 500
    assert reports.wait_for_count(1)
    assert reports[0]["output_total_bytes"] == 500 and reports[0]["output_truncated_bytes"] == 480
    assert "480 of 500 bytes" in reports[0]["output"]


def test_a_report_that_always_fails_does_not_change_the_result_and_is_tried_a_few_times():
    attempts = Arrivals()

    def failing(record):
        attempts.append(record["exec_id"])
        raise ConnectionRefusedError("host gone")

    service = ExecService(
        "secret", failing, maximum_output_bytes=100, environment=lambda: ENVIRONMENT
    )
    body = service.run(request("echo kept", exec_id="x2"))
    assert base64.b64decode(body["output_b64"]) == b"kept\n" and body["returncode"] == 0
    assert attempts.wait_for_count(3)
    assert attempts == ["x2"] * 3


def test_a_report_that_fails_once_is_delivered_by_the_next_try():
    delivered = Arrivals()
    failures = []

    def flaky(record):
        if not failures:
            failures.append(record["exec_id"])
            raise ConnectionRefusedError("once")
        delivered.append(record["exec_id"])

    service = ExecService(
        "secret", flaky, maximum_output_bytes=100, environment=lambda: ENVIRONMENT
    )
    service.run(request("true", exec_id="x3"))
    assert delivered.wait_for_count(1) and delivered == ["x3"]


def test_a_service_with_no_reporter_still_runs_commands():
    assert base64.b64decode(make_service(None).run(request("echo ok"))["output_b64"]) == b"ok\n"


def test_commands_run_at_the_same_time_each_on_a_worker_of_its_own():
    service = make_service([])
    started = time.monotonic()
    futures = [service.workers.submit(service.run, request("sleep 1")) for _ in range(4)]
    for future in futures:
        future.result(timeout=20)
    assert time.monotonic() - started < 3.5


# -- the route ------------------------------------------------------------------------------------


@pytest.fixture
def socket_path():
    path = f"/tmp/dxt_{uuid.uuid4().hex[:10]}.sock"
    yield path
    Path(path).unlink(missing_ok=True)


class Gate:
    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def __call__(self, _request):
        self.entered.set()
        assert self.release.wait(30)
        raise AssertionError("an attempt is not run in these tests")


def serve(socket_path, service, attempt_handler=None):
    server = HarnessInteractionServer(
        socket_path, attempt_handler or (lambda _request: None), exec_service=service
    )
    server.start()
    client = httpx.Client(
        transport=httpx.HTTPTransport(uds=socket_path), base_url="http://agency-sandbox"
    )
    return server, client


def post(client, body, token="secret"):
    headers = {EXEC_TOKEN_HEADER: token} if token is not None else {}
    return client.post("/exec", json=body, headers=headers)


def test_the_route_runs_a_command_for_a_caller_with_the_token(socket_path):
    server, client = serve(socket_path, make_service([]))
    try:
        response = post(client, request("echo routed"))
        assert response.status_code == 200
        assert base64.b64decode(response.json()["output_b64"]) == b"routed\n"
    finally:
        client.close()
        server.stop()


def test_the_route_refuses_a_missing_or_wrong_token_without_running_anything(socket_path, tmp_path):
    marker = tmp_path / "ran"
    server, client = serve(socket_path, make_service([]))
    try:
        assert post(client, request(f"touch {marker}"), token=None).status_code == 401
        assert post(client, request(f"touch {marker}"), token="wrong").status_code == 401
        assert not marker.exists()
    finally:
        client.close()
        server.stop()


def test_a_daemon_with_no_exec_service_answers_unavailable(socket_path):
    server, client = serve(socket_path, None)
    try:
        assert post(client, request()).status_code == 503
    finally:
        client.close()
        server.stop()


@pytest.mark.parametrize(
    "field, value",
    [
        ("command", ""),
        ("command", 5),
        ("workdir", None),
        ("shell", ""),
        ("timeout_s", 0),
        ("timeout_s", "10"),
        ("timeout_s", True),
        ("stdin_b64", 5),
        ("report_output_end_marker", 5),
    ],
)
def test_the_route_rejects_a_malformed_request_with_a_400(socket_path, field, value):
    server, client = serve(socket_path, make_service([]))
    try:
        assert post(client, {**request(), field: value}).status_code == 400
    finally:
        client.close()
        server.stop()


def test_the_route_does_not_wait_for_the_attempt_that_is_running(socket_path):
    gate = Gate()
    server, client = serve(socket_path, make_service([]), attempt_handler=gate)
    attempt_client = httpx.Client(
        transport=httpx.HTTPTransport(uds=socket_path),
        base_url="http://agency-sandbox",
        timeout=60,
    )
    body = {"prompt": {"system_instruction": "", "user_content": ""}, "harness": "native"}
    attempt = threading.Thread(
        target=lambda: attempt_client.post("/harness_attempt", json=body), daemon=True
    )
    try:
        attempt.start()
        assert gate.entered.wait(10)
        assert post(client, request("echo during")).status_code == 200
    finally:
        gate.release.set()
        attempt.join(10)
        client.close()
        attempt_client.close()
        server.stop()


def test_a_long_running_command_does_not_hold_up_the_control_routes(socket_path):
    class Control:
        def __call__(self, action, **_keywords):
            return {"id": "0" * 32, "state": action}

    server = HarnessInteractionServer(
        socket_path, lambda _r: None, control_handler=Control(), exec_service=make_service([])
    )
    server.start()
    slow_client = httpx.Client(
        transport=httpx.HTTPTransport(uds=socket_path),
        base_url="http://agency-sandbox",
        timeout=30,
    )
    fast_client = httpx.Client(
        transport=httpx.HTTPTransport(uds=socket_path), base_url="http://agency-sandbox"
    )
    slow = threading.Thread(target=lambda: post(slow_client, request("sleep 3")), daemon=True)
    try:
        slow.start()
        started = time.monotonic()
        assert fast_client.post("/control/resume").status_code == 200
        assert time.monotonic() - started < 2
        slow.join(30)
    finally:
        slow_client.close()
        fast_client.close()
        server.stop()


# -- keeping a traced process from the socket -----------------------------------------------------


@pytest.fixture
def listening_socket(tmp_path):
    path = f"/tmp/dxp_{uuid.uuid4().hex[:10]}.sock"
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(path)
    listener.listen(1)
    yield path
    listener.close()
    Path(path).unlink(missing_ok=True)


def test_the_protected_socket_is_matched_by_path_and_by_identity(listening_socket, tmp_path):
    protected = ProtectedUnixSockets([listening_socket])
    pid = os.getpid()
    assert protected.covers(pid, listening_socket)
    assert protected.covers(pid, listening_socket.replace("/tmp/", "/tmp//"))
    link = tmp_path / "alias.sock"
    link.symlink_to(listening_socket)
    assert protected.covers(pid, str(link))
    directory = os.path.dirname(listening_socket)
    assert protected.covers(pid, os.path.relpath(listening_socket, directory)) is False
    previous = os.getcwd()
    os.chdir(directory)
    try:
        assert protected.covers(pid, os.path.basename(listening_socket))
        assert protected.covers(pid, "./" + os.path.basename(listening_socket))
    finally:
        os.chdir(previous)


def test_other_paths_and_abstract_names_are_not_matched(listening_socket, tmp_path):
    protected = ProtectedUnixSockets([listening_socket])
    pid = os.getpid()
    other = tmp_path / "other.sock"
    other.touch()
    assert not protected.covers(pid, str(other))
    assert not protected.covers(pid, "/no/such/socket")
    assert not protected.covers(pid, "@abstract")
    assert not protected.covers(pid, None)
    assert not protected.covers(pid, "")


def syscall(name, path=None, pid=None):
    return agsyscallevent(
        syscall=name,
        pid=pid or os.getpid(),
        tid=pid or os.getpid(),
        argv=None,
        envp=None,
        path=path,
        timestamp=time.time(),
    )


class HostThatMustNotBeAsked:
    def check_syscall_policy(self, *_a, **_k):
        raise AssertionError("the host was asked about a connect that is denied here")

    def validate_token(self, _token):
        return True


def test_a_traced_process_connecting_to_the_protected_socket_is_denied_without_asking_the_host(
    listening_socket,
):
    policy = daemon._HostSyscallPolicy(
        HostThatMustNotBeAsked(),
        "attempt",
        hooked_syscalls=frozenset({"connect"}),
        protected_sockets=ProtectedUnixSockets([listening_socket]),
    )
    allowed, reason, call_id, *_ = policy.check(None, syscall("connect", listening_socket))
    assert allowed is False and "daemon" in reason and call_id is None


def test_a_connect_elsewhere_still_goes_through_the_policy_as_before(listening_socket):
    answered = []

    class Host:
        def check_syscall_policy(self, token, event, key=None, call_id=None):
            answered.append(event.path)
            return True, None, "call", None, None, None

        def validate_token(self, _token):
            return True

    policy = daemon._HostSyscallPolicy(
        Host(),
        "attempt",
        hooked_syscalls=frozenset({"connect"}),
        protected_sockets=ProtectedUnixSockets([listening_socket]),
    )
    allowed, *_ = policy.check(None, syscall("connect", "/tmp/unrelated.sock"))
    assert allowed is True and answered == ["/tmp/unrelated.sock"]


def test_a_policy_with_no_protected_socket_behaves_as_it_did(listening_socket):
    class Host:
        def check_syscall_policy(self, token, event, key=None, call_id=None):
            return True, None, "call", None, None, None

        def validate_token(self, _token):
            return True

    policy = daemon._HostSyscallPolicy(Host(), "attempt", hooked_syscalls=frozenset({"connect"}))
    assert policy.check(None, syscall("connect", listening_socket))[0] is True

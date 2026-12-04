"""The tracer records where a unix-socket connect goes and how a started connect turned out."""

from __future__ import annotations

import os
import socket
import struct
import sys

import pytest

from agency.configs.agconfig import agconfig
from agency.harness.ptrace import _ctypes_defs as pt
from agency.harness.ptrace._tracer_loop import SeccompStop
from agency.harness.ptrace.supervisor import _ConnectionsInProgress, agProxyPtrace


def _stop(syscall, pid=100, **fields):
    return SeccompStop(
        pid=pid,
        syscall=syscall,
        syscall_nr=0,
        argv=None,
        envp=None,
        path=fields.pop("path", None),
        timestamp=fields.pop("timestamp", 10.0),
        **fields,
    )


def _error_read(fd, value, **fields):
    return _stop(
        "getsockopt",
        socket_fd=fd,
        socket_option=(1, 4, 0x1000),
        socket_option_value=value,
        **fields,
    )


def test_a_started_connect_is_reported_with_the_error_the_program_reads_later(monkeypatch):
    monkeypatch.setattr("agency.harness.ptrace.supervisor._thread_group_of", lambda pid: 1)
    tracker = _ConnectionsInProgress()
    connect = _stop("connect", socket_fd=7, address="10.0.0.1", port=443)
    assert tracker.outcome(connect, "call-1", -115) is None
    outcome = tracker.outcome(_error_read(7, 111, pid=101, timestamp=10.25), None, 0)
    assert outcome == {
        "call_id": "call-1",
        "syscall": "connect",
        "address": "10.0.0.1",
        "port": 443,
        "path": None,
        "outcome": "ECONNREFUSED",
        "seconds_to_outcome": 0.25,
    }
    assert tracker.outcome(_error_read(7, 111), None, 0) is None  # reported once


def test_a_zero_socket_error_means_connected(monkeypatch):
    monkeypatch.setattr("agency.harness.ptrace.supervisor._thread_group_of", lambda pid: 1)
    tracker = _ConnectionsInProgress()
    tracker.outcome(_stop("connect", socket_fd=7, address="10.0.0.1", port=443), "call-1", -115)
    assert tracker.outcome(_error_read(7, 0), None, 0)["outcome"] == "connected"


def test_a_socket_error_that_still_says_in_progress_is_not_an_outcome(monkeypatch):
    monkeypatch.setattr("agency.harness.ptrace.supervisor._thread_group_of", lambda pid: 1)
    tracker = _ConnectionsInProgress()
    tracker.outcome(_stop("connect", socket_fd=7, address="10.0.0.1", port=443), "call-1", -115)
    assert tracker.outcome(_error_read(7, 115), None, 0) is None
    assert tracker.outcome(_error_read(7, 110), None, 0)["outcome"] == "ETIMEDOUT"


def test_a_connect_that_finished_at_once_or_an_unrelated_socket_is_not_reported(monkeypatch):
    monkeypatch.setattr("agency.harness.ptrace.supervisor._thread_group_of", lambda pid: 1)
    tracker = _ConnectionsInProgress()
    assert (
        tracker.outcome(_stop("connect", socket_fd=7, address="10.0.0.1", port=1), "c", 0) is None
    )
    assert tracker.outcome(_error_read(7, 0), None, 0) is None
    tracker.outcome(_stop("connect", socket_fd=8, address="10.0.0.1", port=1), "c", -115)
    assert tracker.outcome(_error_read(9, 0), None, 0) is None
    other_option = _stop(
        "getsockopt", socket_fd=8, socket_option=(1, 2, 0x1000), socket_option_value=0
    )
    assert tracker.outcome(other_option, None, 0) is None


def test_the_unix_socket_path_is_decoded_from_the_address(monkeypatch):
    def address(raw):
        monkeypatch.setattr(pt, "read_bytes", lambda pid, addr, size: raw[:size])
        return pt.read_unix_socket_path(1, 0x1000, len(raw))

    assert address(struct.pack("<H", socket.AF_UNIX) + b"/run/host.sock\0") == "/run/host.sock"
    assert address(struct.pack("<H", socket.AF_UNIX) + b"\0hidden") == "@hidden"
    assert address(struct.pack("<H", socket.AF_INET) + b"\0\x50\x7f\0\0\x01" + bytes(8)) is None
    assert address(struct.pack("<H", socket.AF_UNIX)) is None


_PROGRAM = r"""
import os, select, socket, sys
refused_port, accepted_port, unix_path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
def started_connect(target):
    s = socket.socket(); s.setblocking(False)
    s.connect_ex(target)
    select.select([], [s], [], 5)
    return s.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
print("accepted", started_connect(("127.0.0.1", accepted_port)))
print("refused", started_connect(("127.0.0.1", refused_port)))
u = socket.socket(socket.AF_UNIX); u.connect(unix_path)
print("unix connected")
"""


class _RecordingPolicy:
    def __init__(self):
        self.events = []
        self.outcomes = []

    def check(self, _agent, event):
        self.events.append(event)
        return True

    def record_connection_outcome(self, payload):
        self.outcomes.append(payload)


@pytest.mark.usefixtures("ptrace_required")
@pytest.mark.timeout(120)
def test_a_real_process_has_its_connection_outcomes_and_unix_path_recorded(tmp_path):
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    accepted_port = listener.getsockname()[1]
    closed = socket.socket()
    closed.bind(("127.0.0.1", 0))
    refused_port = closed.getsockname()[1]
    closed.close()
    unix_path = str(tmp_path / "service.sock")
    unix_listener = socket.socket(socket.AF_UNIX)
    unix_listener.bind(unix_path)
    unix_listener.listen()
    policy = _RecordingPolicy()
    handle = agProxyPtrace(agconfig(), allow_initial_exec=True).launch(
        [
            sys.executable,
            "-c",
            _PROGRAM,
            str(refused_port),
            str(accepted_port),
            unix_path,
        ],
        dict(os.environ),
        policy=policy,
    )
    try:
        stdout, stderr, returncode = handle.wait(timeout=60)
    finally:
        handle.close()
        for sock in (listener, unix_listener):
            sock.close()
    assert returncode == 0, stderr
    assert "accepted 0" in stdout and "refused 111" in stdout and "unix connected" in stdout
    by_port = {o["port"]: o["outcome"] for o in policy.outcomes if o["port"] is not None}
    assert by_port == {accepted_port: "connected", refused_port: "ECONNREFUSED"}
    assert any(e.syscall == "connect" and e.path == unix_path for e in policy.events)
    assert not any(e.syscall == "getsockopt" for e in policy.events)

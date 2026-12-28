"""Shutdown status lines reach a launcher's sink and are dropped without one."""

from __future__ import annotations

import pytest

from agency.interactive import shutdown_notices


@pytest.fixture(autouse=True)
def _no_sink_left_installed():
    yield
    shutdown_notices.set_shutdown_notice_sink(None)


def test_an_announcement_without_a_sink_is_dropped():
    shutdown_notices.announce_shutdown("Dashboard", "stopped")


def test_an_installed_sink_receives_each_announcement_in_order():
    received = []
    shutdown_notices.set_shutdown_notice_sink(
        lambda component, status: received.append((component, status))
    )
    shutdown_notices.announce_shutdown("CLI", "exited with status 0")
    shutdown_notices.announce_shutdown("Dashboard", "stopped")
    assert received == [("CLI", "exited with status 0"), ("Dashboard", "stopped")]


def test_removing_the_sink_stops_delivery():
    received = []
    shutdown_notices.set_shutdown_notice_sink(lambda component, status: received.append(component))
    shutdown_notices.set_shutdown_notice_sink(None)
    shutdown_notices.announce_shutdown("CLI", "exited with status 0")
    assert received == []


def test_a_sink_that_raises_never_breaks_the_shutdown():
    def failing_sink(component, status):
        raise OSError("terminal went away")

    shutdown_notices.set_shutdown_notice_sink(failing_sink)
    shutdown_notices.announce_shutdown("CLI", "exited with status 0")


@pytest.mark.parametrize(
    ("exit_code", "description"),
    [
        (0, "exited with status 0"),
        (3, "exited with status 3"),
        (-9, "killed by SIGKILL"),
        (-15, "killed by SIGTERM"),
        (-1000, "killed by signal 1000"),
    ],
)
def test_how_a_process_ended_is_described_from_its_exit_code(exit_code, description):
    assert shutdown_notices.describe_process_exit(exit_code) == description

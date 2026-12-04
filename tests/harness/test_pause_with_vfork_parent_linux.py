"""A pause counts a vfork parent as stopped while its child has not yet exec'd or exited."""

from __future__ import annotations

import os
import select
import shutil
import subprocess

import pytest

from agency.configs.agconfig import agconfig, ptraceconfig
from agency.harness.ptrace._tracer_loop import StopDecision, TracerLoop
from agency.harness.ptrace.supervisor import agProxyPtrace


def _loop_with_paused_tasks(*, parked: "set[int]", vfork_parent_by_child: "dict[int, int]"):
    """A loop that has requested a pause for tasks 1 (a parent) and 2 (its child)."""
    loop = TracerLoop((), lambda stop: StopDecision(kind="allow"))
    loop._known_pids = {1, 2}
    loop._held_pids = {1, 2}
    loop._pause_requested = True
    loop._parked_pids = set(parked)
    loop._vfork_blocked_parents = dict(vfork_parent_by_child)
    return loop


def test_a_vfork_parent_whose_child_is_parked_counts_as_stopped():
    loop = _loop_with_paused_tasks(parked={2}, vfork_parent_by_child={2: 1})
    assert loop._stopped_tasks() == {1, 2}
    assert loop.wait_paused(0.1)
    assert loop._control_snapshot()["local_state"] == "suspended"


def test_a_task_that_is_neither_parked_nor_a_vfork_parent_is_not_stopped():
    loop = _loop_with_paused_tasks(parked={2}, vfork_parent_by_child={})
    assert loop._stopped_tasks() == {2}
    assert not loop.wait_paused(0.1)
    assert loop._control_snapshot()["local_state"] == "pending"


def test_a_vfork_child_that_is_not_yet_parked_is_not_stopped_even_though_its_parent_is():
    loop = _loop_with_paused_tasks(parked=set(), vfork_parent_by_child={2: 1})
    assert not loop.wait_paused(0.1)
    assert loop._control_snapshot()["local_state"] == "pending"


# The vfork child blocks reading a pipe before it exits, so a pause reaches it first.
_VFORK_HELD_CHILD_PROGRAM = r"""
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>

int main(int argc, char **argv) {
    int ready_fd = atoi(argv[1]);
    int release_fd = atoi(argv[2]);
    pid_t child = vfork();
    if (child == 0) {
        char byte = 'c';
        write(ready_fd, &byte, 1);
        read(release_fd, &byte, 1);
        _exit(0);
    }
    int status;
    waitpid(child, &status, 0);
    printf("parent_resumed child_status=%d\n", WEXITSTATUS(status));
    return 0;
}
"""


@pytest.mark.usefixtures("ptrace_required")
@pytest.mark.timeout(120)
def test_pausing_a_tree_whose_vfork_child_has_not_exec_d_completes_and_resumes(tmp_path):
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("no C compiler is installed")
    source = tmp_path / "vfork_held_child.c"
    source.write_text(_VFORK_HELD_CHILD_PROGRAM)
    binary = tmp_path / "vfork_held_child"
    subprocess.run([compiler, "-O0", "-o", str(binary), str(source)], check=True)

    ready_read, ready_write = os.pipe()
    release_read, release_write = os.pipe()
    os.set_inheritable(ready_write, True)
    os.set_inheritable(release_read, True)
    handle = agProxyPtrace(agconfig(ptraceconfig()), allow_initial_exec=True).launch(
        [str(binary), str(ready_write), str(release_read)],
        dict(os.environ),
        policy=type("AllowAll", (), {"check": lambda self, _agent, _event: True})(),
    )
    try:
        assert select.select([ready_read], [], [], 30)[0], "the vfork child never started"
        handle.pause()
        assert handle.wait_paused(15), "the vfork parent was never counted as stopped"
        snapshot = handle._control_snapshot()
        assert snapshot["local_state"] == "suspended"
        assert snapshot["task_count"] == 2 and snapshot["parked_count"] == 1
        handle.resume()
        os.write(release_write, b"x")
        stdout, stderr, returncode = handle.wait(timeout=60)
    finally:
        handle.close()
        for descriptor in (ready_read, ready_write, release_read, release_write):
            os.close(descriptor)
    assert returncode == 0, stderr
    assert "parent_resumed child_status=0" in stdout, stdout

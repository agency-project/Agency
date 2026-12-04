"""Real-process test: freezing time never writes into memory its tasks do not own."""

from __future__ import annotations

import os
import select
import shutil
import subprocess
import threading

import pytest

from agency.configs.agconfig import agconfig, ptraceconfig
from agency.harness.ptrace.supervisor import agProxyPtrace

pytestmark = [
    pytest.mark.usefixtures("ptrace_required"),
    pytest.mark.timeout(120),
]

FREEZE_CYCLES = 30

# Each child is a process of its own, so the freeze picks it as the task to run timer
# syscalls in. It spins on a stack of 2048 bytes, below which sits a 64 KB guard region.
_SMALL_STACK_CHILDREN_PROGRAM = r"""
#define _GNU_SOURCE
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#define CHILDREN 3
#define STACK_BYTES 2048
#define GUARD_BYTES (1 << 16)
#define CANARY 0xA5

static volatile int stop_requested;

static int spin(void *unused) {
    while (!stop_requested) {
    }
    return 0;
}

int main(int argc, char **argv) {
    int ready_fd = atoi(argv[1]);
    int release_fd = atoi(argv[2]);
    size_t region_bytes = GUARD_BYTES + STACK_BYTES;
    unsigned char *arena = malloc(CHILDREN * region_bytes);
    memset(arena, CANARY, CHILDREN * region_bytes);
    pid_t children[CHILDREN];
    for (int index = 0; index < CHILDREN; index++) {
        unsigned char *stack = arena + index * region_bytes + GUARD_BYTES;
        children[index] = clone(spin, stack + STACK_BYTES, CLONE_VM | SIGCHLD, NULL);
    }
    char byte = 'r';
    write(ready_fd, &byte, 1);
    read(release_fd, &byte, 1);
    stop_requested = 1;
    for (int index = 0; index < CHILDREN; index++) waitpid(children[index], NULL, 0);
    size_t modified = 0;
    for (int index = 0; index < CHILDREN; index++)
        for (size_t offset = 0; offset < GUARD_BYTES; offset++)
            modified += arena[index * region_bytes + offset] != CANARY;
    printf("canary_bytes_modified=%zu\n", modified);
    return 0;
}
"""


def test_freezing_never_writes_below_the_stack_of_a_task_with_a_small_stack(tmp_path):
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("no C compiler is installed")
    source = tmp_path / "small_stack_children.c"
    source.write_text(_SMALL_STACK_CHILDREN_PROGRAM)
    binary = tmp_path / "small_stack_children"
    subprocess.run([compiler, "-O0", "-o", str(binary), str(source)], check=True)

    ready_read, ready_write = os.pipe()
    release_read, release_write = os.pipe()
    os.set_inheritable(ready_write, True)
    os.set_inheritable(release_read, True)
    handle = agProxyPtrace(
        agconfig(ptraceconfig(time_control=True)), allow_initial_exec=True
    ).launch(
        [str(binary), str(ready_write), str(release_read)],
        dict(os.environ),
        policy=type("AllowAll", (), {"check": lambda self, _agent, _event: True})(),
    )
    try:
        assert select.select([ready_read], [], [], 30)[0], "the children never started"
        os.read(ready_read, 1)
        # Each cycle must reach the freeze before it resumes; the tracer takes it on its own thread.
        time_controller = handle._loop._time
        freeze = time_controller.freeze
        frozen = threading.Event()

        def freeze_and_signal(injectable_pids):
            freeze(injectable_pids)
            frozen.set()

        time_controller.freeze = freeze_and_signal
        for _ in range(FREEZE_CYCLES):
            frozen.clear()
            handle.pause()
            assert handle.wait_paused(15)
            assert frozen.wait(15), "the tree was parked but the clock was never frozen"
            handle.resume()
        os.write(release_write, b"x")
        stdout, stderr, returncode = handle.wait(timeout=60)
    finally:
        handle.close()
        for descriptor in (ready_read, ready_write, release_read, release_write):
            os.close(descriptor)
    assert returncode == 0, stderr
    assert "canary_bytes_modified=0" in stdout, stdout


def test_a_process_whose_scratch_mapping_fails_is_killed(monkeypatch):
    """Without its scratch mapping the image would run with timers that are not virtualized."""
    import sys

    from agency.harness.ptrace.time_ctrl import ScratchMappingError, TimeController

    def failing_mapping(self, pid):
        raise ScratchMappingError(f"the injected mmap failed in pid {pid}: ENOMEM")

    monkeypatch.setattr(TimeController, "_map_scratch", failing_mapping)
    handle = agProxyPtrace(
        agconfig(ptraceconfig(time_control=True)), allow_initial_exec=True
    ).launch(
        [sys.executable, "-c", "import time; time.sleep(120)"],
        dict(os.environ),
        policy=type("AllowAll", (), {"check": lambda self, _agent, _event: True})(),
    )
    try:
        _, _, returncode = handle.wait(timeout=60)
    finally:
        handle.close()
    assert returncode == -9

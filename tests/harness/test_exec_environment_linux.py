"""Real-process tests: environment overrides reach a new image without touching memory it shares."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap

import pytest

from agency.configs.agconfig import agconfig, ptraceconfig
from agency.harness.ptrace.supervisor import agProxyPtrace

pytestmark = [
    pytest.mark.usefixtures("ptrace_required"),
    pytest.mark.timeout(120),
]

# An exec is overridden when its argv carries this word; spelled in two parts so
# the launching program's own command line never contains it.
_MARKER = "scoped" + "-child"
_OVERRIDDEN = "CUDA_VISIBLE_DEVICES"


class _OverridePolicy:
    """Allows everything; an exec whose argv carries the marker gets *overrides*."""

    def __init__(self, overrides: "dict[str, str]") -> None:
        self.overrides = overrides

    def check(self, _agent, event):
        if event.syscall in ("execve", "execveat") and any(
            _MARKER in part for part in event.argv or []
        ):
            return True, None, None, dict(self.overrides), None
        return True


def _run(
    argv: "list[str]", overrides: "dict[str, str]", environment: "dict[str, str] | None" = None
):
    handle = agProxyPtrace(agconfig(ptraceconfig()), allow_initial_exec=True).launch(
        argv,
        dict(os.environ) if environment is None else environment,
        policy=_OverridePolicy(overrides),
    )
    try:
        stdout, stderr, returncode = handle.wait(timeout=60)
    finally:
        handle.close()
    assert returncode == 0, stderr
    return stdout


def _python_program(source: str) -> "list[str]":
    return [sys.executable, "-u", "-c", textwrap.dedent(source)]


_SHOW_VALUE = "echo " + _MARKER + '; echo "value=$' + _OVERRIDDEN + '"'


def _values(stdout: str) -> "list[str]":
    return [
        line.removeprefix("value=") for line in stdout.splitlines() if line.startswith("value=")
    ]


@pytest.mark.parametrize(
    "override", ["7", "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21"]
)
def test_an_inherited_variable_is_replaced_whatever_the_length_of_the_new_value(override):
    program = _python_program(
        f"""
        import subprocess
        print(subprocess.run(["/bin/sh", "-c", {_SHOW_VALUE!r}], capture_output=True, text=True).stdout)
        """
    )
    environment = {**os.environ, _OVERRIDDEN: "inherited"}
    assert _values(_run(program, {_OVERRIDDEN: override}, environment)) == [override]


def test_a_variable_the_command_cleared_is_added_back():
    program = _python_program(
        f"""
        import subprocess
        command = ["/usr/bin/env", "-i", "/bin/sh", "-c", {_SHOW_VALUE!r}]
        print(subprocess.run(command, capture_output=True, text=True).stdout)
        """
    )
    assert _values(_run(program, {_OVERRIDDEN: "7"})) == ["7"]


def test_a_statically_linked_program_sees_the_override():
    busybox = shutil.which("busybox")
    if (
        busybox is None
        or b"statically linked"
        not in subprocess.run(["file", "-L", busybox], capture_output=True).stdout
    ):
        pytest.skip("a statically linked busybox is not installed")
    program = _python_program(
        f"""
        import subprocess
        command = [{busybox!r}, "sh", "-c", {_SHOW_VALUE!r}]
        print(subprocess.run(command, capture_output=True, text=True).stdout)
        """
    )
    assert _values(_run(program, {_OVERRIDDEN: "7"})) == ["7"]


def test_every_duplicate_of_the_variable_in_the_original_environment_is_replaced():
    program = _python_program(
        f"""
        import ctypes, subprocess
        child = '''
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        argv = (ctypes.c_char_p * 4)(b"sh", b"-c", {_SHOW_VALUE!r}.encode() + b"; env", None)
        entries = [b"{_OVERRIDDEN}=first", b"PATH=/usr/bin:/bin", b"{_OVERRIDDEN}=second"]
        envp = (ctypes.c_char_p * 4)(*entries, None)
        libc.execve(b"/bin/sh", argv, envp)
        '''
        print(subprocess.run(["{sys.executable}", "-c", child], capture_output=True, text=True).stdout)
        """
    )
    stdout = _run(program, {_OVERRIDDEN: "7"})
    assert _values(stdout) == ["7"]
    assert [line for line in stdout.splitlines() if line.startswith(_OVERRIDDEN + "=")] == [
        _OVERRIDDEN + "=7"
    ]


def test_a_failed_exec_leaves_no_override_behind_for_the_next_exec():
    program = _python_program(
        f"""
        import subprocess
        try:
            subprocess.run(["/nonexistent/{_MARKER}", "{_MARKER}"])
        except FileNotFoundError:
            pass
        print("value=" + subprocess.run(
            ["/bin/sh", "-c", "echo $" + "{_OVERRIDDEN}"], capture_output=True, text=True
        ).stdout.strip())
        """
    )
    environment = {**os.environ, _OVERRIDDEN: "inherited"}
    assert _values(_run(program, {_OVERRIDDEN: "7"}, environment)) == ["inherited"]


_SHARED_STACK_PROGRAM = r"""
#define _GNU_SOURCE
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#define GUARD_BYTES (1 << 16)
#define STACK_BYTES 4096
#define CANARY 0xA5

static int child(void *unused) {
    char *argv[] = {"env", "MARKER", NULL};
    char *envp[] = {"KEEP=1", NULL};
    execve("/usr/bin/env", argv, envp);
    _exit(127);
}

int main(void) {
    unsigned char *arena = malloc(2 * GUARD_BYTES + STACK_BYTES);
    memset(arena, CANARY, 2 * GUARD_BYTES + STACK_BYTES);
    unsigned char *stack = arena + GUARD_BYTES;
    fflush(stdout);
    pid_t pid = clone(child, stack + STACK_BYTES, CLONE_VM | CLONE_VFORK | SIGCHLD, NULL);
    int status = 0;
    waitpid(pid, &status, 0);
    size_t modified = 0;
    for (size_t i = 0; i < GUARD_BYTES; i++) modified += arena[i] != CANARY;
    for (size_t i = GUARD_BYTES + STACK_BYTES; i < 2 * GUARD_BYTES + STACK_BYTES; i++)
        modified += arena[i] != CANARY;
    printf("canary_bytes_modified=%zu child_status=%d\n", modified, WEXITSTATUS(status));
    return 0;
}
"""


def test_the_override_never_writes_into_memory_a_vfork_child_shares_with_its_parent(tmp_path):
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        pytest.skip("no C compiler is installed")
    source = tmp_path / "shared_stack.c"
    source.write_text(_SHARED_STACK_PROGRAM.replace("MARKER", "MARK=" + _MARKER))
    binary = tmp_path / "shared_stack"
    subprocess.run([compiler, "-O0", "-o", str(binary), str(source)], check=True)
    stdout = _run([str(binary)], {_OVERRIDDEN: "7"})
    assert "canary_bytes_modified=0 child_status=0" in stdout
    assert f"{_OVERRIDDEN}=7" in stdout.splitlines()
    assert "KEEP=1" in stdout.splitlines()

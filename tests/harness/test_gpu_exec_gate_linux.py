"""Real-process tests for the exec gate: an exec that needs GPUs waits with the tree frozen."""

from __future__ import annotations

import errno
import os
import re
import shutil
import subprocess
import sys
import time

import pytest

from agency.configs.agconfig import agconfig, ptraceconfig
from agency.harness.ptrace.supervisor import agProxyPtrace

pytestmark = [
    pytest.mark.usefixtures("ptrace_required"),
    pytest.mark.timeout(120),
]

_SCOPED_CHILD_PROGRAM = """
import ctypes, os, stat, subprocess, sys
# The marker is only here so the policy can recognise this exec by its arguments.
MARKER = "gpu-child"
nodes = os.environ["FAKE_GPU_NODES"].split(",")

def view(path):
    status = os.stat(path)
    hidden = stat.S_ISCHR(status.st_mode) and (os.major(status.st_rdev), os.minor(status.st_rdev)) == (1, 3)
    return "hidden" if hidden else "visible"

print(MARKER, *[view(node) for node in nodes])
libc = ctypes.CDLL(None, use_errno=True)
unmounted = libc.umount2(nodes[0].encode(), 0)
print("unmount-errno", ctypes.get_errno() if unmounted else 0)
print("uid", os.getuid())
print("effective-capabilities", next(l.split()[1] for l in open("/proc/self/status") if l.startswith("CapEff")))
if os.environ.get("RUN_GRANDCHILD"):
    grandchild = subprocess.run(
        [sys.executable, "-c", "import os, stat; print('gpu-grandchild', *[('hidden' if stat.S_ISCHR(os.stat(n).st_mode) else 'visible') for n in os.environ['FAKE_GPU_NODES'].split(',')])"],
        capture_output=True, text=True,
    )
    print(grandchild.stdout.strip() or ("grandchild-exit %d" % grandchild.returncode))
"""

_GRANDCHILD_PROGRAM_START = "import os, stat; print('gpu-grandchild'"

_PARENT_PROGRAM = (
    """
import subprocess, sys, time
start = time.monotonic()
CHILD = %r
try:
    child = subprocess.run(
        [sys.executable, "-c", CHILD], capture_output=True, text=True,
    )
    print(child.stdout.strip() or ("child-exit %%d" %% child.returncode))
except PermissionError:
    print("denied")
print("perceived=%%.2f" %% (time.monotonic() - start))
"""
    % _SCOPED_CHILD_PROGRAM
)


class _GpuPolicy:
    """Allows everything; the exec of the scoped child program gets *gpu_state*.

    *hidden_devices* is what a granted exec must not see; a pending one is told by
    *wait_result* once its wait is over."""

    def __init__(self, gpu_state, wait_result=None, wait_seconds=0.0, hidden_devices=None):
        self.gpu_state = gpu_state
        self.wait_result = wait_result
        self.wait_seconds = wait_seconds
        self.hidden_devices = hidden_devices
        self.waited_pids = []
        self.exited_holder_pids = []

    def check(self, _agent, event):
        needs_scope = any(
            part == _SCOPED_CHILD_PROGRAM or part.startswith(_GRANDCHILD_PROGRAM_START)
            for part in event.argv or []
        )
        if event.syscall == "execve" and needs_scope:
            hidden = self.hidden_devices if self.gpu_state == "granted" else None
            return True, None, None, None, self.gpu_state, hidden
        return True

    def wait_for_gpus(self, pid):
        self.waited_pids.append(pid)
        time.sleep(self.wait_seconds)
        return self.wait_result

    def gpu_holder_exited(self, pid):
        self.exited_holder_pids.append(pid)


def _user_namespaces_work() -> bool:
    unshare = shutil.which("unshare")
    return (
        unshare is not None
        and subprocess.run([unshare, "--user", "--map-root-user", "true"]).returncode == 0
    )


@pytest.fixture
def fake_gpu_nodes(tmp_path, monkeypatch):
    """Two plain files standing in for per-GPU device nodes; hiding one makes it /dev/null."""
    nodes = []
    for index in range(2):
        node = tmp_path / f"fake_gpu{index}"
        node.write_text("")
        nodes.append(str(node))
    monkeypatch.setenv("FAKE_GPU_NODES", ",".join(nodes))
    return nodes


def _run(
    policy, *, time_control: bool = True, in_user_namespace: bool = True
) -> "tuple[str, float]":
    """Run the parent program, by default as root of a user namespace (as in a chroot jail
    or container), where an exec can be given a mount namespace of its own."""
    if in_user_namespace and not _user_namespaces_work():
        pytest.skip("unprivileged user namespaces are unavailable")
    command = [sys.executable, "-u", "-c", _PARENT_PROGRAM]
    if in_user_namespace:
        command = [shutil.which("unshare"), "--user", "--map-root-user", "--", *command]
    handle = agProxyPtrace(
        agconfig(ptraceconfig(time_control=time_control)), allow_initial_exec=True
    ).launch(command, dict(os.environ), policy=policy)
    started = time.monotonic()
    try:
        stdout, stderr, returncode = handle.wait(timeout=60)
    finally:
        handle.close()
    assert returncode == 0, stderr
    return stdout, time.monotonic() - started


def test_exec_waiting_for_gpus_freezes_the_tree_and_hides_the_nodes_on_grant(fake_gpu_nodes):
    policy = _GpuPolicy("pending", [fake_gpu_nodes[0]], wait_seconds=3.0)
    stdout, wall_seconds = _run(policy)
    assert "gpu-child hidden visible" in stdout
    assert float(re.search(r"perceived=([\d.]+)", stdout)[1]) < 2.5  # the 3s wait is not counted
    assert wall_seconds > 3
    assert len(policy.waited_pids) == 1
    assert policy.exited_holder_pids == policy.waited_pids


def test_exec_with_a_free_gpu_proceeds_without_waiting_and_is_reported_when_it_exits(
    fake_gpu_nodes,
):
    policy = _GpuPolicy("granted", hidden_devices=[fake_gpu_nodes[1]])
    stdout, _ = _run(policy)
    assert "gpu-child visible hidden" in stdout
    assert policy.waited_pids == []
    assert len(policy.exited_holder_pids) == 1


def test_exec_is_denied_when_the_wait_for_gpus_is_cancelled(fake_gpu_nodes):
    policy = _GpuPolicy("pending", None)
    stdout, _ = _run(policy)
    assert "denied" in stdout
    assert policy.exited_holder_pids == []


def test_exec_gate_without_time_control_still_waits_and_hides_the_nodes(fake_gpu_nodes):
    policy = _GpuPolicy("pending", [fake_gpu_nodes[0]], wait_seconds=3.0)
    stdout, _ = _run(policy, time_control=False)
    assert "gpu-child hidden visible" in stdout
    assert float(re.search(r"perceived=([\d.]+)", stdout)[1]) > 2.9  # nothing hides the wait


def test_a_scoped_exec_cannot_unmount_what_was_hidden_from_it(fake_gpu_nodes):
    policy = _GpuPolicy("granted", hidden_devices=[fake_gpu_nodes[0]])
    stdout, _ = _run(policy)
    assert f"unmount-errno {errno.EPERM}" in stdout


def test_an_exec_that_hides_every_node_hides_each_of_them(fake_gpu_nodes):
    policy = _GpuPolicy("granted", hidden_devices=list(fake_gpu_nodes))
    stdout, _ = _run(policy)
    assert "gpu-child hidden hidden" in stdout


def test_an_exec_with_nothing_to_hide_sees_every_node(fake_gpu_nodes):
    policy = _GpuPolicy("granted", hidden_devices=[])
    stdout, _ = _run(policy)
    assert "gpu-child visible visible" in stdout


def test_a_node_that_does_not_exist_is_skipped(fake_gpu_nodes, tmp_path):
    policy = _GpuPolicy("granted", hidden_devices=[fake_gpu_nodes[1], str(tmp_path / "absent")])
    stdout, _ = _run(policy)
    assert "gpu-child visible hidden" in stdout


def test_a_process_started_by_a_scoped_one_keeps_the_nodes_hidden(fake_gpu_nodes, monkeypatch):
    monkeypatch.setenv("RUN_GRANDCHILD", "1")
    policy = _GpuPolicy("granted", hidden_devices=[fake_gpu_nodes[0]])
    stdout, _ = _run(policy)
    assert "gpu-grandchild hidden visible" in stdout


def test_an_exec_with_no_capabilities_is_scoped_in_a_user_namespace_of_its_own(fake_gpu_nodes):
    if not _user_namespaces_work():
        pytest.skip("unprivileged user namespaces are unavailable")
    policy = _GpuPolicy("granted", hidden_devices=[fake_gpu_nodes[0]])
    stdout, _ = _run(policy, in_user_namespace=False)  # no CAP_SYS_ADMIN anywhere
    assert "gpu-child hidden visible" in stdout
    assert f"unmount-errno {errno.EPERM}" in stdout
    assert f"uid {os.getuid()}" in stdout
    assert "effective-capabilities 0000000000000000" in stdout

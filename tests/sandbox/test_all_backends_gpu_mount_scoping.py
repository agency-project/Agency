"""A process sees a GPU only if its device node is visible to it, on every backend.

Each test runs on chroot, docker and podman and needs no real GPU: ``fake_gpu_nodes`` makes
/dev/zero GPU 0's node and /dev/full GPU 1's. Hiding a node means a container overmounts it
with /dev/null, in a mount namespace private to the command, and a chroot jail never binds
it. Tests marked ``real_gpu`` use the host's real per-GPU nodes and need a GPU."""

from __future__ import annotations

import functools
import shutil
import subprocess
import pytest

from agency.orchestrator.agresources import agResourcePool
from agency.sandbox import gpu_scope
from agency.utils.agutil import AGENCY_PACKAGE_CONTAINER_MOUNT
from tests.sandbox.conftest import CONTAINER_BACKENDS, split_chroot_copy_kind
from tests.sandbox.test_all_backends_common import (  # noqa: F401
    _NODE_VIEW_COMMAND,
    box,
    fake_gpu_nodes,
    gpu_node_views,
    ok,
    parse_gpu_node_views,
    wait_until,
)

_CAP_SYS_ADMIN_BIT = 1 << 21
_NO_GPU_USABLE = {0: "hidden", 1: "hidden"}
_BOTH_GPUS_USABLE = {0: "usable", 1: "usable"}


def _effective_capabilities(sandbox, process: str = "self") -> int:
    return int(ok(sandbox, f"grep CapEff /proc/{process}/status").split()[1], 16)


def _pool_of(*gpu_ids: int) -> agResourcePool:
    """A pool holding only these GPUs, so a lease from it is exactly them."""
    return agResourcePool(gpus=list(gpu_ids), idle_cpus=1.0, idle_memory="1024m")


@pytest.fixture
def pool():
    return _pool_of(0, 1)


@pytest.fixture
def gpu_sandbox(box, fake_gpu_nodes):
    """A sandbox with GPU passthrough on, built after the fake nodes exist."""
    return box.sandbox(agconfig=box.config(gpu=True))


def _reserve(sandbox, pool, count: int = 1) -> None:
    sandbox._virtual_gpu_count_requested = count
    sandbox._real_gpu_acquire_fn = functools.partial(pool.acquire_real_gpus, sandbox)
    sandbox._real_gpu_release_fn = functools.partial(pool.release_real_gpus, sandbox)


class TestExecIsScopedToItsLease:
    def test_only_the_leased_gpu_is_visible(self, gpu_sandbox, pool):
        _reserve(gpu_sandbox, pool)
        assert gpu_node_views(gpu_sandbox) == {0: "usable", 1: "hidden"}

    def test_the_other_gpu_is_visible_when_it_is_the_one_leased(self, gpu_sandbox):
        _reserve(gpu_sandbox, _pool_of(1))
        assert gpu_node_views(gpu_sandbox) == {0: "hidden", 1: "usable"}

    def test_every_leased_gpu_is_visible(self, gpu_sandbox, pool):
        _reserve(gpu_sandbox, pool, count=2)
        assert gpu_node_views(gpu_sandbox) == _BOTH_GPUS_USABLE

    def test_no_gpu_is_visible_without_a_reservation(self, gpu_sandbox):
        assert gpu_node_views(gpu_sandbox) == _NO_GPU_USABLE

    def test_a_lease_that_changes_between_execs_changes_what_is_visible(self, gpu_sandbox):
        _reserve(gpu_sandbox, _pool_of(0))
        assert gpu_node_views(gpu_sandbox) == {0: "usable", 1: "hidden"}
        assert gpu_sandbox._real_gpu_ids == []
        _reserve(gpu_sandbox, _pool_of(1))
        assert gpu_node_views(gpu_sandbox) == {0: "hidden", 1: "usable"}

    def test_a_background_process_keeps_the_scope_it_started_with(self, gpu_sandbox, pool):
        _reserve(gpu_sandbox, pool)
        ok(gpu_sandbox, f"({_NODE_VIEW_COMMAND}) > /workspace/background_views.txt & wait")
        views = parse_gpu_node_views(ok(gpu_sandbox, "cat /workspace/background_views.txt"))
        assert views == {0: "usable", 1: "hidden"}

    def test_scoping_does_not_use_the_visible_devices_variables(self, gpu_sandbox, pool):
        _reserve(gpu_sandbox, pool)
        assert ok(gpu_sandbox, "echo [$CUDA_VISIBLE_DEVICES][$HIP_VISIBLE_DEVICES]") == "[][]"

    def test_a_command_can_set_the_visible_devices_variables_itself(self, gpu_sandbox):
        _reserve(gpu_sandbox, _pool_of(0))
        assert ok(gpu_sandbox, "CUDA_VISIBLE_DEVICES=1 sh -c 'echo $CUDA_VISIBLE_DEVICES'") == "1"
        assert gpu_node_views(gpu_sandbox) == {0: "usable", 1: "hidden"}

    def test_the_command_still_runs_in_its_working_directory_with_its_output_and_status(
        self, gpu_sandbox, pool
    ):
        _reserve(gpu_sandbox, pool)
        gpu_sandbox.exec("mkdir -p /workspace/inner")
        assert ok(gpu_sandbox, "pwd", workdir="/workspace/inner") == "/workspace/inner"
        output, status = gpu_sandbox.exec("echo out; echo err >&2; exit 7")
        assert status == 7
        assert "out" in output and "err" in output


class TestNothingInTheSandboxCanUndoTheScope:
    @pytest.fixture(autouse=True)
    def _containers_only(self, sandbox_kind):
        # A chroot jail is not given the hidden nodes at all, so there is nothing to undo.
        if split_chroot_copy_kind(sandbox_kind)[0] not in CONTAINER_BACKENDS:
            pytest.skip("a chroot jail never has the hidden nodes")

    def test_the_hidden_node_is_the_null_device(self, gpu_sandbox, pool):
        _reserve(gpu_sandbox, pool)
        assert ok(gpu_sandbox, "stat -c %t:%T /dev/full") == "1:3"

    def test_the_command_cannot_unmount_it(self, gpu_sandbox, pool):
        _reserve(gpu_sandbox, pool)
        output = ok(gpu_sandbox, "umount /dev/full 2>&1; stat -c %t:%T /dev/full")
        assert output.splitlines()[-1] == "1:3"
        assert "umount" in output  # refused, not silently done

    def test_the_command_cannot_mount_the_real_device_back(self, gpu_sandbox, pool):
        _reserve(gpu_sandbox, pool)
        output = ok(gpu_sandbox, "mount --bind /dev/zero /dev/full 2>&1; stat -c %t:%T /dev/full")
        assert output.splitlines()[-1] == "1:3"

    def test_the_command_has_given_up_sys_admin(self, gpu_sandbox, pool):
        _reserve(gpu_sandbox, pool)
        assert _effective_capabilities(gpu_sandbox) & _CAP_SYS_ADMIN_BIT == 0

    def test_the_sandbox_keeps_sys_admin_only_for_its_own_processes(self, gpu_sandbox, pool):
        _reserve(gpu_sandbox, pool)
        gpu_sandbox.exec("true")
        assert _effective_capabilities(gpu_sandbox, "1") & _CAP_SYS_ADMIN_BIT

    def test_a_node_that_cannot_be_hidden_fails_the_command_instead_of_running_it_unscoped(
        self, gpu_sandbox, pool, monkeypatch
    ):
        # A directory cannot be overmounted by a device, so hiding GPU 1's "node" fails.
        monkeypatch.setattr(
            gpu_scope, "_per_gpu_device_paths", lambda all_paths: ["/dev/zero", "/etc"]
        )
        _reserve(gpu_sandbox, pool)
        output, status = gpu_sandbox.exec("echo the-command-ran")
        assert status == 97
        assert "the-command-ran" not in output
        assert "agency GPU scoping failed" in output


class TestChrootJailBindsOnlyWhatItIsLeased:
    @pytest.fixture(autouse=True)
    def _chroot_only(self, sandbox_kind):
        if split_chroot_copy_kind(sandbox_kind)[0] != "chroot":
            pytest.skip("only a chroot jail is assembled node by node")

    def test_an_unleased_node_is_absent_not_replaced(self, gpu_sandbox, pool):
        _reserve(gpu_sandbox, pool)
        assert ok(gpu_sandbox, "ls /dev/full 2>&1 | head -1").endswith("No such file or directory")

    def test_a_node_left_by_an_earlier_lease_does_not_linger(self, gpu_sandbox):
        _reserve(gpu_sandbox, _pool_of(1))
        assert gpu_node_views(gpu_sandbox) == {0: "hidden", 1: "usable"}
        gpu_sandbox._virtual_gpu_count_requested = 0
        assert "No such file" in ok(gpu_sandbox, "ls /dev/zero /dev/full 2>&1; true")
        assert gpu_node_views(gpu_sandbox) == _NO_GPU_USABLE

    def test_a_detached_process_is_given_every_node(self, gpu_sandbox, pool):
        gpu_sandbox.exec_detached(f"({_NODE_VIEW_COMMAND}) > /workspace/detached_views.txt")
        assert wait_until(
            lambda: gpu_sandbox.exec("cat /workspace/detached_views.txt")[0].strip(), timeout=60
        )
        views = parse_gpu_node_views(ok(gpu_sandbox, "cat /workspace/detached_views.txt"))
        assert views == _BOTH_GPUS_USABLE


class TestContainerIsCreatedAbleToScope:
    @pytest.fixture(autouse=True)
    def _containers_only(self, sandbox_kind):
        if split_chroot_copy_kind(sandbox_kind)[0] not in CONTAINER_BACKENDS:
            pytest.skip("a chroot jail needs no extra privilege")

    def test_the_container_has_sys_admin_when_the_host_has_per_gpu_nodes(self, gpu_sandbox):
        assert _effective_capabilities(gpu_sandbox, "1") & _CAP_SYS_ADMIN_BIT

    def test_the_container_does_not_when_the_host_has_none(self, box, monkeypatch):
        monkeypatch.setattr(gpu_scope, "_all_gpu_device_paths", lambda: [])
        sandbox = box.sandbox(agconfig=box.config(gpu=True))
        assert _effective_capabilities(sandbox, "1") & _CAP_SYS_ADMIN_BIT == 0

    def test_the_container_does_not_when_gpu_passthrough_is_off(self, box, fake_gpu_nodes):
        sandbox = box.sandbox(agconfig=box.config(gpu=False))
        assert _effective_capabilities(sandbox, "1") & _CAP_SYS_ADMIN_BIT == 0


# The harness daemon's tracer, run inside the sandbox on its own with a policy that names the
# nodes to hide: it must reach the sandbox's mount and capability layout, which differs by backend.
_TRACED_EXEC_PROGRAM = """
import os, subprocess, sys
sys.path.insert(0, %(package)r)
from agency.configs.agconfig import agconfig, ptraceconfig
from agency.harness.ptrace.supervisor import agProxyPtrace

SCOPED = "agency-scoped-exec"


class Policy:
    def check(self, _agent, event):
        if event.syscall == "execve" and SCOPED in (event.argv or []):
            return True, None, None, None, "granted", %(hidden)r
        return True

    def gpu_holder_exited(self, pid):
        pass


def probe(label):
    return ("echo %%s; " %% label) + %(views)r + "; grep CapEff /proc/self/status"


root = "import subprocess, sys; subprocess.run(['/bin/sh', '-c', sys.argv[1]]); " \\
       "subprocess.run(['/bin/sh', '-c', sys.argv[2], 'agency-scoped-exec'])"
handle = agProxyPtrace(
    agconfig(ptraceconfig(time_control=False)), allow_initial_exec=True
).launch([sys.executable, "-c", root, probe("unscoped"), probe("scoped")], dict(os.environ), policy=Policy())
stdout, stderr, returncode = handle.wait(timeout=60)
handle.close()
print(stdout)
print("tracer-returncode", returncode, stderr)
"""


def _traced_views(output: str) -> "dict[str, dict[int, str]]":
    """The node views of each labelled section of the traced program's output."""
    sections: "dict[str, list[str]]" = {}
    label = None
    for line in output.splitlines():
        if line in ("unscoped", "scoped"):
            label = line
            sections[label] = []
        elif label is not None:
            sections[label].append(line)
    return {name: parse_gpu_node_views("\n".join(lines)) for name, lines in sections.items()}


class TestTracedExecIsScoped:
    """A traced exec in the harness daemon is scoped the same way, from the tracer."""

    @pytest.fixture
    def traced_output(self, box, fake_gpu_nodes):
        sandbox = box.sandbox(agconfig=box.config(gpu=True))
        # Both GPUs leased, so both nodes are in the sandbox for the tracer to hide one of.
        _reserve(sandbox, _pool_of(0, 1), count=2)
        program = _TRACED_EXEC_PROGRAM % {
            "package": AGENCY_PACKAGE_CONTAINER_MOUNT,
            "hidden": ["/dev/full"],
            "views": _NODE_VIEW_COMMAND,
        }
        ok(
            sandbox,
            f"cat > /workspace/traced_exec_program.py <<'END_OF_PROGRAM'\n{program}\nEND_OF_PROGRAM",
        )
        output, status = sandbox.exec("python3 /workspace/traced_exec_program.py", timeout=100)
        assert status == 0, output
        return output

    def test_the_scoped_exec_cannot_see_the_hidden_node_and_an_unscoped_one_can(
        self, traced_output
    ):
        views = _traced_views(traced_output)
        assert views["unscoped"] == _BOTH_GPUS_USABLE, traced_output
        assert views["scoped"] == {0: "usable", 1: "hidden"}, traced_output

    def test_the_scoped_exec_has_given_up_sys_admin(self, traced_output):
        scoped = traced_output.split("\nscoped\n", 1)[1]
        capabilities = int(
            next(line for line in scoped.splitlines() if line.startswith("CapEff")).split()[1], 16
        )
        assert capabilities & _CAP_SYS_ADMIN_BIT == 0, traced_output

    def test_the_tracer_ended_cleanly(self, traced_output):
        assert "tracer-returncode 0" in traced_output


def _real_per_gpu_nodes() -> "list[str]":
    return gpu_scope._per_gpu_device_paths(gpu_scope._all_gpu_device_paths())


def _host_gpu_uuid(gpu_id: int) -> str:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    rows = [line.split(",") for line in result.stdout.splitlines()]
    return next(uuid.strip() for index, uuid in rows if int(index) == gpu_id)


real_gpus = pytest.mark.skipif(
    len(_real_per_gpu_nodes()) < 2, reason="needs a host with at least two GPUs"
)


@real_gpus
class TestRealGpuNodes:
    """The host's real per-GPU device nodes, no fakes: a lease of GPU 1 leaves only its node."""

    @staticmethod
    def _usable_nodes(sandbox) -> "list[str]":
        nodes = _real_per_gpu_nodes()
        command = "; ".join(
            f'if [ -e {node} ] && [ "$(stat -c %t:%T {node})" != 1:3 ]; then echo {node}; fi'
            for node in nodes
        )
        return ok(sandbox, command + "; true").split()

    def test_only_the_leased_gpus_node_is_usable(self, box):
        sandbox = box.sandbox(agconfig=box.config(gpu=True))
        _reserve(sandbox, _pool_of(1))
        assert self._usable_nodes(sandbox) == [_real_per_gpu_nodes()[1]]

    def test_every_node_is_hidden_without_a_reservation(self, box):
        sandbox = box.sandbox(agconfig=box.config(gpu=True))
        assert self._usable_nodes(sandbox) == []

    def test_the_driver_enumerates_only_the_leased_gpu(self, box):
        if shutil.which("nvidia-smi") is None:
            pytest.skip("needs an NVIDIA driver on the host")
        sandbox = box.sandbox(agconfig=box.config(gpu=True))
        _reserve(sandbox, _pool_of(1))
        if sandbox.exec("command -v nvidia-smi")[1] != 0:
            pytest.skip("the sandbox has no nvidia-smi")
        listing = ok(sandbox, "nvidia-smi --query-gpu=uuid --format=csv,noheader")
        assert listing.split() == [_host_gpu_uuid(1)]

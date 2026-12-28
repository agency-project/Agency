"""Tier 3: the sandbox-wide ``agSandbox`` contract, run on every backend
(resource limits, GPU leasing, concurrency, networking, ptrace, pause/resume).

Split from the original single file for CI wall time, then split again so
this half and test_all_backends_checkpoints.py run on separate CI runners; the shared harness
(_Box, fixtures, helpers) lives in test_all_backends_common.py. Each test
is parametrized over ``sandbox_kind`` (chroot in both filesystem layouts --
the host-probe default overlay and the forced ``chroot-copy`` full copy --
plus docker and podman) and only
uses the public ``agSandbox`` facade, so the same assertion holds for all
backends. A backend that is not usable on the host skips itself. Where a
backend genuinely cannot honour part of the contract the test calls
``box.requires("<capability>")`` so a backend without it asserts its absence
instead of the test being dropped.
"""

from tests.sandbox.test_all_backends_common import (  # noqa: F401
    _HEARTBEAT_LOOP,
    _Box,
    backend_view,
    average_cpus_used as average_cpus_used_by,
    box,
    effective_limits,
    fake_gpu_nodes,
    gpu_node_views,
    heartbeat_advances,
    ok,
    read_heartbeat,
    require_enforced,
    sb,
    sha256,
    wait_until,
)

import contextlib  # noqa: F401
import functools  # noqa: F401
import hashlib  # noqa: F401
import os  # noqa: F401
import pickle  # noqa: F401
import socket  # noqa: F401
import subprocess  # noqa: F401
import sys  # noqa: F401
import threading  # noqa: F401
import time  # noqa: F401
import uuid  # noqa: F401
from concurrent.futures import ThreadPoolExecutor  # noqa: F401
from pathlib import Path  # noqa: F401
from unittest.mock import MagicMock  # noqa: F401

import pytest  # noqa: F401

from agency.orchestrator.agresources import (  # noqa: F401
    MIN_CPUS,
    MIN_MEMORY_MB,
    agResourcePool,
)
from tests.sandbox.conftest import (  # noqa: F401
    BACKEND_CAPABILITIES,
    CAPABILITY_DESCRIPTIONS,
    CONTAINER_BACKENDS,
    backend_class,  # noqa: F401
    checkpoint_exists,  # noqa: F401
    make_backend,  # noqa: F401
    make_sandbox,  # noqa: F401
    requires,  # noqa: F401
)

# ---------------------------------------------------------------------------
# resource handling
# ---------------------------------------------------------------------------


_HOST_CPUS = os.cpu_count() or 1
_HOST_MEMORY_MIB = (
    int(open("/proc/meminfo", encoding="utf-8").readline().split()[1]) // 1024  # kB -> MiB
)
# Caps from the smallest a sandbox takes up to everything the host has, so the
# tests use as much CPU and memory as the machine provides.
HOST_CPU_CAPS = sorted({0.5, 1, max(1, _HOST_CPUS // 2), _HOST_CPUS})
HOST_MEMORY_CAPS = [
    pytest.param(f"{mib}m", mib * 2**20, id=f"{mib}MiB")
    for mib in sorted({512, _HOST_MEMORY_MIB // 4, _HOST_MEMORY_MIB // 2, _HOST_MEMORY_MIB})
]


class TestResourceLimits:
    def test_update_limits_cpu_before_start(self, sb):
        sb.update_limits(cpus=2.0)

    def test_update_limits_on_a_running_sandbox(self, sb):
        ok(sb, "true")
        sb.update_limits(cpus=2.0)
        sb.update_limits(memory="256m")
        sb.update_limits(cpus=1.0, memory="128m")
        assert ok(sb, "echo still-works") == "still-works"

    def test_update_limits_with_nothing_to_change(self, sb):
        ok(sb, "true")
        sb.update_limits()

    def test_resources_config_is_accepted_and_the_sandbox_runs(self, box):
        sb = box.sandbox(agconfig=box.config(idle_cpus=1, idle_memory="512m"))
        assert ok(sb, "echo configured") == "configured"

    @pytest.mark.parametrize("cpu_cap", HOST_CPU_CAPS, ids=lambda cap: f"{cap}cpus")
    def test_cpu_cap_is_applied_and_enforced(self, box, cpu_cap):
        box.requires("cgroup_limits")
        sb = box.sandbox(agconfig=box.config(idle_cpus=cpu_cap))
        require_enforced(box, sb, "cpu")
        ok(sb, "true")
        assert effective_limits(sb, box.kind)[0] == cpu_cap

        average_cpus_used = average_cpus_used_by(sb, box.kind)
        assert cpu_cap * 0.3 < average_cpus_used <= cpu_cap * 1.15  # busy, yet never above the cap

    def test_update_limits_reaches_the_cgroup_cpu_quota(self, box, sb):
        box.requires("cgroup_limits")
        require_enforced(box, sb, "cpu")
        ok(sb, "true")
        sb.update_limits(cpus=1.0)
        assert effective_limits(sb, box.kind)[0] == min(1.0, os.cpu_count() or 1)

    def test_update_limits_reaches_the_cgroup_memory_limit(self, box, sb):
        box.requires("cgroup_limits")
        require_enforced(box, sb, "memory")
        ok(sb, "true")
        sb.update_limits(memory="256m")
        assert effective_limits(sb, box.kind)[1] == 256 * 2**20

    def test_update_limits_none_leaves_the_other_limit_alone(self, box):
        box.requires("cgroup_limits")
        sb = box.sandbox(agconfig=box.config(idle_cpus=2, idle_memory="512m"))
        require_enforced(box, sb, "cpu")
        require_enforced(box, sb, "memory")
        ok(sb, "true")
        sb.update_limits(memory="256m")
        assert effective_limits(sb, box.kind) == (2, 256 * 2**20)
        sb.update_limits(cpus=1.0)
        assert effective_limits(sb, box.kind) == (1.0, 256 * 2**20)

    @pytest.mark.parametrize(("memory", "expected_bytes"), HOST_MEMORY_CAPS)
    def test_memory_cap_is_applied(self, box, memory, expected_bytes):
        box.requires("cgroup_limits")
        sb = box.sandbox(agconfig=box.config(idle_memory=memory))
        require_enforced(box, sb, "memory")
        ok(sb, "true")
        assert effective_limits(sb, box.kind)[1] == expected_bytes

    def test_cpu_cap_above_the_host_cpu_count_is_not_clamped(self, box):
        box.requires("cgroup_limits")
        cap = (os.cpu_count() or 1) + 4  # above physical capacity: nonbinding
        sb = box.sandbox(agconfig=box.config(idle_cpus=cap))
        require_enforced(box, sb, "cpu")
        ok(sb, "true")
        assert effective_limits(sb, box.kind)[0] == cap

    def test_cpu_and_memory_bookkeeping_through_the_pool(self, sb):
        pool = agResourcePool(gpus=[0], idle_cpus=1.0, idle_memory="1024m")
        ok(sb, "true")
        pool.acquire_cpu_mem(sb, 2.0, 256)
        assert sb._cpu_acquired == max(2.0, MIN_CPUS)
        assert sb._memory_acquired_mb == max(256, MIN_MEMORY_MB)
        pool.release_cpu_mem(sb, cpu=True, memory=True)
        assert sb._cpu_acquired == 0.0
        assert sb._memory_acquired_mb == 0
        assert ok(sb, "echo fine") == "fine"

    def test_reservations_add_up_in_the_enforced_limits(self, box):
        box.requires("cgroup_limits")
        sb = box.sandbox(agconfig=box.config(idle_cpus=3, idle_memory="4096m"))
        require_enforced(box, sb, "cpu")
        require_enforced(box, sb, "memory")
        pool = agResourcePool(
            gpus=[], total_cpus=8, total_memory_mb=8192, idle_cpus=3, idle_memory="4096m"
        )
        ok(sb, "true")
        pool.acquire_cpu_mem(sb, 1.0, 1024)  # counts from zero, so below the idle limits
        assert effective_limits(sb, box.kind) == (1.0, 1024 * 1024**2)
        pool.acquire_cpu_mem(sb, 1.5, 1024)
        assert effective_limits(sb, box.kind) == (2.5, 2048 * 1024**2)
        pool.release_cpu_mem(sb, cpu=True, memory=True)
        assert effective_limits(sb, box.kind) == (3.0, 4096 * 1024**2)

    def test_release_resources_without_a_pool_does_not_raise(self, sb):
        sb.release_virtual_and_real_resources(None)

    def test_release_resources_returns_a_leased_gpu_to_the_pool(self, box):
        sb = box.sandbox(agconfig=box.config(gpu=True))
        pool = agResourcePool(gpus=[0])
        pool.acquire_real_gpus(sb, 1)
        sb._virtual_gpu_count_requested = 1
        assert pool._gpus_acquired == 1
        sb.release_virtual_and_real_resources(pool)
        assert sb._real_gpu_ids == []
        assert sb._virtual_gpu_count_requested == 0
        assert pool._gpus_acquired == 0

    def test_release_resources_without_a_reservation_does_not_raise(self, box):
        sb = box.sandbox(agconfig=box.config(gpu=True))
        pool = agResourcePool(gpus=[0, 1])
        sb.release_virtual_and_real_resources(pool)
        assert sb._virtual_gpu_count_requested == 0
        assert sb._real_gpu_ids == []

    def test_cpu_only_sandbox_forbids_gpu_reservation(self, sb):
        with pytest.raises(RuntimeError, match="CPU-only"):
            sb._virtual_gpu_count_requested = 1
        assert sb._virtual_gpu_count_requested == 0


# Starts busy loops for a few seconds and prints the CPU time the container's cgroup used meanwhile.
@pytest.mark.usefixtures("fake_gpu_nodes")
class TestGpuLeasing:
    """Physical-GPU leasing through the facade, against a fake pool (no real
    GPU needed: only the lease bookkeeping and which device nodes a command
    can see are observable; see ``fake_gpu_nodes``)."""

    @pytest.fixture
    def pool(self):
        return agResourcePool(gpus=[0, 1], idle_cpus=1.0, idle_memory="1024m")

    @pytest.fixture
    def gsb(self, box):
        """A sandbox with GPU passthrough enabled (the default config)."""
        return box.sandbox(agconfig=box.config(gpu=True))

    @staticmethod
    def reserve(sandbox, pool, count: int = 1) -> "list[list[int]]":
        """A virtual-only reservation, no physical GPU claimed yet -- the same
        thing agskill._reserve_virtual_resource does. Returns the GPU ids of each
        lease the sandbox later takes from *pool*, in order."""
        leases: "list[list[int]]" = []

        def acquire(requested):
            gpu_ids = pool.acquire_real_gpus(sandbox, requested)
            leases.append(list(gpu_ids))
            return gpu_ids

        sandbox._virtual_gpu_count_requested = count
        sandbox._real_gpu_acquire_fn = acquire
        sandbox._real_gpu_release_fn = functools.partial(pool.release_real_gpus, sandbox)
        return leases

    @staticmethod
    def views_for(gpu_ids) -> "dict[int, str]":
        return {gpu_id: "usable" if gpu_id in gpu_ids else "hidden" for gpu_id in (0, 1)}

    def test_exec_leases_a_physical_gpu_when_requested(self, gsb, pool):
        leases = self.reserve(gsb, pool)
        assert pool._gpus_acquired == 0
        views = gpu_node_views(gsb)
        assert len(leases) == 1 and len(leases[0]) == 1
        assert views == self.views_for(leases[0])

    def test_exec_does_not_set_the_visible_devices_variables(self, gsb, pool):
        self.reserve(gsb, pool)
        assert ok(gsb, "echo [$CUDA_VISIBLE_DEVICES][$HIP_VISIBLE_DEVICES]") == "[][]"

    def test_exec_lists_every_leased_gpu(self, gsb, pool):
        self.reserve(gsb, pool, count=2)
        assert gpu_node_views(gsb) == self.views_for([0, 1])

    def test_foreground_exec_releases_the_physical_gpu_when_it_ends(self, gsb, pool):
        self.reserve(gsb, pool)
        gsb.exec("echo hello")
        assert gsb._real_gpu_ids == []
        assert pool._gpus_acquired == 0
        assert gsb._virtual_gpu_count_requested > 0

    def test_consecutive_foreground_execs_each_lease_and_release(self, gsb, pool):
        leases = self.reserve(gsb, pool)
        for lease_count in range(1, 4):
            views = gpu_node_views(gsb)
            assert len(leases) == lease_count
            assert views == self.views_for(leases[-1])
            assert gsb._real_gpu_ids == []
            assert pool._gpus_acquired == 0

    def test_virtual_reservation_persists_across_execs(self, gsb, pool):
        leases = self.reserve(gsb, pool)
        gsb.exec("echo first")
        assert gsb._virtual_gpu_count_requested > 0
        assert gsb._real_gpu_ids == []
        assert gpu_node_views(gsb) == self.views_for(leases[-1])

    def test_physical_gpu_is_held_while_a_background_process_runs(self, gsb, pool):
        self.reserve(gsb, pool)
        gsb.exec("sleep 30 &")
        assert len(gsb.get_live_pids()) > 0
        assert gsb._real_gpu_ids
        assert pool._gpus_acquired == 1

    def test_the_same_gpu_serves_later_execs_during_a_background_process(self, gsb, pool):
        self.reserve(gsb, pool)
        gsb.exec("sleep 30 &")
        gsb.get_live_pids()
        first_gpu_ids = list(gsb._real_gpu_ids)
        assert first_gpu_ids
        gsb.exec("echo checking")
        assert gsb._real_gpu_ids == first_gpu_ids  # same physical GPU, not re-acquired

    def test_physical_gpu_is_released_after_the_background_process_finishes(self, gsb, pool):
        gsb.exec("true")
        self.reserve(gsb, pool)
        gsb.exec("sleep 15 >/dev/null 2>&1 &")
        assert gsb._real_gpu_ids
        assert wait_until(lambda: not gsb._real_gpu_ids, timeout=90, interval=0.5)
        assert gsb._real_gpu_ids == []
        assert pool._gpus_acquired == 0
        assert gsb._virtual_gpu_count_requested > 0

    def test_exec_blocks_until_a_pool_gpu_is_freed(self, box):
        pool = agResourcePool(gpus=[0])
        holder = MagicMock()
        holder._name = "holder"
        holder._real_gpu_ids = []
        pool.acquire_real_gpus(holder, 1)  # exhaust the only GPU

        sb2 = box.sandbox(agconfig=box.config(gpu=True))
        self.reserve(sb2, pool)
        exec_done = threading.Event()

        def _run():
            sb2.exec("echo hello")  # blocks inside exec() until a GPU is freed
            exec_done.set()

        worker = threading.Thread(target=_run, daemon=True)
        worker.start()
        time.sleep(1.0)
        assert not exec_done.is_set()  # still waiting
        pool.release_real_gpus(holder, [0])
        assert exec_done.wait(timeout=90), "exec() never unblocked after the GPU was freed"
        worker.join(timeout=10)

    def test_release_resources_clears_the_flag_and_returns_a_held_gpu(self, gsb, pool):
        self.reserve(gsb, pool)
        gsb.exec("sleep 30 &")
        gsb.get_live_pids()
        assert gsb._real_gpu_ids
        gsb.release_virtual_and_real_resources(pool)
        assert gsb._virtual_gpu_count_requested == 0
        assert gsb._real_gpu_ids == []
        assert pool._gpus_acquired == 0

    def test_stop_returns_a_held_gpu_to_the_pool(self, gsb, pool):
        self.reserve(gsb, pool)
        gsb.exec("sleep 30 &")
        gsb.get_live_pids()
        assert pool._gpus_acquired == 1
        gsb.stop()
        assert pool._gpus_acquired == 0
        assert gsb._real_gpu_ids == []

    def test_destroy_returns_a_held_gpu_to_the_pool(self, gsb, pool):
        self.reserve(gsb, pool)
        gsb.exec("sleep 30 &")
        gsb.get_live_pids()
        assert pool._gpus_acquired == 1
        gsb.destroy()
        assert pool._gpus_acquired == 0


# ---------------------------------------------------------------------------
# concurrency
# ---------------------------------------------------------------------------


class TestConcurrency:
    def test_concurrent_sandboxes_do_not_interfere(self, box):
        sandboxes = [box.sandbox() for _ in range(4)]

        def work(index_and_sb):
            index, sandbox = index_and_sb
            sandbox.write_file("/workspace/id.txt", f"sandbox-{index}\n")
            time.sleep(0.2)
            return index, sandbox.read_file("/workspace/id.txt"), ok(sandbox, "ls /workspace")

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(work, enumerate(sandboxes)))
        for index, content, listing in results:
            assert content == f"sandbox-{index}\n"
            assert listing == "id.txt"

    def test_concurrent_execs_on_one_sandbox_all_complete_correctly(self, sb):
        ok(sb, "true")

        def run(i):
            return ok(sb, f"echo job-{i}")

        with ThreadPoolExecutor(max_workers=6) as pool:
            outputs = list(pool.map(run, range(12)))
        assert outputs == [f"job-{i}" for i in range(12)]

    def test_concurrent_file_writes_on_one_sandbox(self, sb):
        ok(sb, "true")

        def write(i):
            sb.write_file(f"/workspace/concurrent/{i}.txt", f"{i}\n")

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(write, range(12)))
        for i in range(12):
            assert sb.read_file(f"/workspace/concurrent/{i}.txt") == f"{i}\n"

    def test_concurrent_commits_of_different_sandboxes(self, box):
        sandboxes = [box.sandbox() for _ in range(3)]
        tags = [box.tag() for _ in sandboxes]
        for index, sandbox in enumerate(sandboxes):
            sandbox.write_file("/workspace/x.txt", f"{index}\n")
        with ThreadPoolExecutor(max_workers=3) as pool:
            committed = list(pool.map(lambda pair: pair[0].commit(pair[1]), zip(sandboxes, tags)))
        assert committed == [True, True, True]
        for index, tag in enumerate(tags):
            assert box.sandbox(checkpoint_image=tag).read_file("/workspace/x.txt") == f"{index}\n"


# ---------------------------------------------------------------------------
# network
# ---------------------------------------------------------------------------

_LOOPBACK_ROUNDTRIP = """python3 - <<'PY'
import socket
server = socket.socket()
server.bind(("127.0.0.1", 0))
server.listen(1)
client = socket.create_connection(("127.0.0.1", server.getsockname()[1]), timeout=5)
peer, _ = server.accept()
client.sendall(b"ping")
print(peer.recv(4).decode())
PY"""


class TestNetwork:
    def test_loopback_works_inside_the_sandbox(self, sb):
        assert ok(sb, _LOOPBACK_ROUNDTRIP) == "ping"

    def test_two_sandboxes_each_have_a_working_loopback(self, box):
        sb1, sb2 = box.sandbox(), box.sandbox()
        assert ok(sb1, _LOOPBACK_ROUNDTRIP) == "ping"
        assert ok(sb2, _LOOPBACK_ROUNDTRIP) == "ping"

    def test_host_loopback_services_are_unreachable_from_the_sandbox(self, box):
        box.requires("network_namespace")
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            port = listener.getsockname()[1]
            sb = box.sandbox()
            _, rc = sb.exec(
                'python3 -c "import socket; '
                f"socket.create_connection(('127.0.0.1', {port}), timeout=3)\""
            )
        assert rc != 0, "the sandbox reached a service listening on the host's loopback"

    def test_a_sandbox_loopback_service_is_unreachable_from_the_host(self, box):
        box.requires("network_namespace")
        port = 18000 + uuid.uuid4().int % 2000
        sb = box.sandbox()
        sb.exec_detached(
            'python3 -c "import socket, time; s = socket.socket(); '
            f"s.bind(('127.0.0.1', {port})); s.listen(1); time.sleep(60)\""
        )
        # Wait until the listener is really up inside the sandbox, then probe from the host.
        up = wait_until(
            lambda: (
                sb.exec(
                    'python3 -c "import socket; '
                    f"socket.create_connection(('127.0.0.1', {port}), timeout=1)\""
                )[1]
                == 0
            ),
            timeout=30,
        )
        assert up, "the in-sandbox listener never came up"
        with pytest.raises(OSError), socket.create_connection(("127.0.0.1", port), timeout=2):
            pass


# ---------------------------------------------------------------------------
# ptrace inside the sandbox (what agency's agproxy_ptrace relies on)
# ---------------------------------------------------------------------------

# agproxy_ptrace (agency/harness/ptrace) runs inside the sandbox next to the
# harness it supervises. It needs: PTRACE_TRACEME in a forked child, attaching
# to a child, seccomp filters returning SECCOMP_RET_TRACE with
# PTRACE_O_TRACESECCOMP stops (also how clock reads are trapped for
# time_control), and PTRACE_GETSIGMASK. This probe exercises exactly those with
# ctypes only, so it needs nothing but python3 in the sandbox. x86_64 only,
# like the supervisor itself.
_PTRACE_PROBE = r"""
import ctypes, os, platform, signal, struct, sys
if platform.machine() != "x86_64":
    sys.exit(77)
libc = ctypes.CDLL(None, use_errno=True)
libc.ptrace.restype = ctypes.c_long
libc.ptrace.argtypes = [ctypes.c_long, ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p]
TRACEME, CONT, ATTACH, DETACH, SETOPTIONS, GETSIGMASK = 0, 7, 16, 17, 0x4200, 0x420A
O_TRACESECCOMP, EVENT_SECCOMP = 0x80, 7
mode = sys.argv[1]

def fail(what):
    print("FAIL %s errno=%s" % (what, os.strerror(ctypes.get_errno())))
    sys.exit(1)

def install_trace_filter(nr):
    code = b"".join(struct.pack("HBBI", *ins) for ins in [
        (0x20, 0, 0, 0),            # load syscall number
        (0x15, 0, 1, nr),           # if nr == target: fallthrough, else skip one
        (0x06, 0, 0, 0x7FF00000),   # SECCOMP_RET_TRACE
        (0x06, 0, 0, 0x7FFF0000),   # SECCOMP_RET_ALLOW
    ])
    buf = ctypes.create_string_buffer(code)
    class Prog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]
    prog = Prog(4, ctypes.addressof(buf))
    if libc.prctl(38, 1, 0, 0, 0) != 0:
        fail("PR_SET_NO_NEW_PRIVS")
    if libc.prctl(22, 2, ctypes.byref(prog), 0, 0) != 0:
        fail("seccomp filter install")

def spawn_traced(child_body):
    pid = os.fork()
    if pid == 0:
        if libc.ptrace(TRACEME, 0, None, None) != 0:
            os._exit(2)
        os.kill(os.getpid(), signal.SIGSTOP)
        child_body()
        os._exit(7)
    _, status = os.waitpid(pid, 0)
    if not os.WIFSTOPPED(status):
        fail("child did not stop after PTRACE_TRACEME+SIGSTOP")
    return pid

def finish(pid):
    if libc.ptrace(CONT, pid, None, None) != 0:
        fail("PTRACE_CONT")
    _, status = os.waitpid(pid, 0)
    if not (os.WIFEXITED(status) and os.WEXITSTATUS(status) == 7):
        fail("child did not exit cleanly, status=%#x" % status)

if mode == "traceme":
    finish(spawn_traced(lambda: None))
elif mode == "getsigmask":
    pid = spawn_traced(lambda: None)
    mask = ctypes.c_ulong(0)
    if libc.ptrace(GETSIGMASK, pid, 8, ctypes.byref(mask)) != 0:
        fail("PTRACE_GETSIGMASK")
    finish(pid)
elif mode == "attach":
    child = os.fork()
    if child == 0:
        signal.pause()
        os._exit(0)
    if libc.ptrace(ATTACH, child, None, None) != 0:
        os.kill(child, signal.SIGKILL)
        fail("PTRACE_ATTACH to own child")
    _, status = os.waitpid(child, 0)
    if not os.WIFSTOPPED(status):
        fail("attached child did not stop")
    if libc.ptrace(DETACH, child, None, None) != 0:
        fail("PTRACE_DETACH")
    os.kill(child, signal.SIGKILL)
    os.waitpid(child, 0)
elif mode.startswith("seccomp:"):
    nr = int(mode.split(":")[1])
    buf = ctypes.create_string_buffer(16)
    def body():
        install_trace_filter(nr)
        libc.syscall(nr, 1, buf) if nr == 228 else libc.syscall(nr)
    pid = spawn_traced(body)
    if libc.ptrace(SETOPTIONS, pid, None, O_TRACESECCOMP) != 0:
        fail("PTRACE_SETOPTIONS TRACESECCOMP")
    if libc.ptrace(CONT, pid, None, None) != 0:
        fail("PTRACE_CONT")
    _, status = os.waitpid(pid, 0)
    if not (os.WIFSTOPPED(status) and status >> 16 == EVENT_SECCOMP):
        fail("no SECCOMP event stop, status=%#x" % status)
    finish(pid)
else:
    sys.exit(2)
print("ptrace-ok")
"""


class TestPtraceInSandbox:
    """The ptrace/seccomp primitives agproxy_ptrace needs must work inside the
    sandbox: docker/podman seccomp profiles and capabilities, or the chroot's
    user namespace plus Yama, must not block them."""

    def _probe(self, sb, mode: str) -> None:
        sb.write_file("/workspace/ptrace_probe.py", _PTRACE_PROBE)
        out, rc = sb.exec(f"python3 /workspace/ptrace_probe.py {mode}")
        assert rc == 0 and "ptrace-ok" in out, f"ptrace probe {mode!r} failed (rc={rc}): {out}"

    def test_a_forked_child_can_ptrace_traceme(self, sb):
        self._probe(sb, "traceme")

    def test_a_process_can_attach_to_its_own_child(self, sb):
        self._probe(sb, "attach")

    def test_ptrace_getsigmask_works(self, sb):
        self._probe(sb, "getsigmask")

    def test_seccomp_ret_trace_stops_are_delivered_to_the_tracer(self, sb):
        self._probe(sb, "seccomp:110")  # getppid

    def test_clock_gettime_can_be_trapped_the_way_time_control_does(self, sb):
        self._probe(sb, "seccomp:228")  # clock_gettime


# ---------------------------------------------------------------------------
# pause and resume (SIGSTOP/SIGCONT; time freezing)
# ---------------------------------------------------------------------------


class TestPauseAndResume:
    """A paused agent tree is a SIGSTOPped process tree. The ptrace supervisor's
    time_control / time_realtime freezing needs the seccomp and ptrace
    primitives probed in TestPtraceInSandbox (clock_gettime trapping); driving
    the full supervisor needs agency's own dependencies, which a bare sandbox
    image does not carry, so that part stays host-side
    (tests/harness/test_time_ctrl_linux.py, test_pause_ack.py)."""

    def test_a_running_process_can_be_stopped_and_continued(self, sb):
        sb.exec_detached("echo $$ > /workspace/loop.pid; " + _HEARTBEAT_LOOP.format(name="hb"))
        pid = wait_until(lambda: sb.exec("cat /workspace/loop.pid")[0].strip(), timeout=20)
        assert pid.isdigit()
        assert heartbeat_advances(sb)
        ok(sb, f"kill -STOP {pid}")
        time.sleep(0.6)  # let an iteration already in flight finish
        assert not heartbeat_advances(sb), "process kept running after SIGSTOP"
        ok(sb, f"kill -CONT {pid}")
        assert heartbeat_advances(sb), "process did not resume after SIGCONT"

    def test_a_stopped_process_can_still_be_killed(self, sb):
        sb.exec_detached("echo $$ > /workspace/loop.pid; " + _HEARTBEAT_LOOP.format(name="hb"))
        pid = wait_until(lambda: sb.exec("cat /workspace/loop.pid")[0].strip(), timeout=20)
        assert pid.isdigit()
        ok(sb, f"kill -STOP {pid}")
        sb.stop()
        assert not heartbeat_advances(sb), "stopped process survived stop()"

    def test_the_time_control_config_flags_exist_with_their_documented_defaults(self):
        from agency.configs.agconfig import ptraceconfig

        cfg = ptraceconfig()
        assert cfg.time_control is None  # on for managed runs, off in CLI mode
        assert cfg.time_realtime is False

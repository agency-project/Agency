"""Shared harness for the tier-3 sandbox-wide ``agSandbox`` contract tests.

The contract tests live in test_all_backends.py,
test_all_backends_lifecycle.py, test_all_backends_checkpoints.py,
test_all_backends_ptrace_ingest_daemons_sockets.py and
test_all_backends_resources.py (split for CI wall time); all five import this module's ``_Box`` factory,
fixtures, and helpers so they exercise identical setup. Each test is parametrized over ``sandbox_kind``
(chroot, docker, podman) and only uses the public ``agSandbox`` facade.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from tests.sandbox.conftest import (
    CAPABILITY_DESCRIPTIONS,
    backend_class,
    has_capability,
    make_sandbox,
    requires,
    split_chroot_copy_kind,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# A busy loop that stamps the time into a file: lets a test observe, from
# inside the sandbox only, whether a background process is still running. Each
# stamp is renamed into place, so a kill mid-write never leaves the file empty.
_HEARTBEAT_LOOP = (
    "while true; do date +%s%N > /workspace/{name}.writing"
    " && mv /workspace/{name}.writing /workspace/{name}; sleep 0.2; done"
)


class _Box:
    """Per-test factory: builds sandboxes forced onto one backend and removes
    every sandbox and checkpoint tag it handed out, even when the test fails."""

    def __init__(self, kind: str) -> None:
        # requested_kind keeps the fixture's synthetic kind (chroot-copy);
        # kind is the real backend name every kind check reads
        self.requested_kind = kind
        self.kind = split_chroot_copy_kind(kind)[0]
        self._sandboxes: list = []
        self._tags: list[str] = []

    def requires(self, *capabilities: str) -> None:
        """Return when the backend has every capability. For one it lacks,
        assert that it really lacks it, then end the test as a pass."""
        for capability in capabilities:
            if not has_capability(self.kind, capability):
                ABSENCE_PROBES[capability](self)
        requires(self.kind, *capabilities)

    def config(self, *mounts, gpu: bool = False, **resources):
        """An agconfig with ``(name, host_path, container_path, mode)`` mounts,
        optional GPU passthrough and ``resources`` overrides (idle_cpus...)."""
        from agency.configs.agconfig import agconfig as agconfig_cls

        cfg = agconfig_cls()
        cfg.sandbox.gpu_passthrough = gpu
        for name, host, container, mode in mounts:
            cfg.sandbox.add_mount(name, host, container, mode)
        for key, value in resources.items():
            setattr(cfg.resources, key, value)
        return cfg

    def sandbox(self, *, agconfig=None, **kwargs):
        sb = make_sandbox(self.requested_kind, agconfig=agconfig, **kwargs)
        self._sandboxes.append(sb)
        return sb

    def adopt(self, sb):
        """Take ownership of a sandbox built elsewhere (e.g. by ``fork()``)."""
        self._sandboxes.append(sb)
        return sb

    def tag(self, prefix: str = "ckpt") -> str:
        tag = f"agency/test-{prefix}-{uuid.uuid4().hex[:12]}"
        self._tags.append(tag)
        return tag

    def close(self) -> None:
        for sb in reversed(self._sandboxes):
            with contextlib.suppress(Exception):
                sb.destroy()
        for tag in self._tags:
            with contextlib.suppress(Exception):
                backend_class(self.kind).delete_image(tag, force=True)


@pytest.fixture
def box(sandbox_kind):
    factory = _Box(sandbox_kind)
    yield factory
    factory.close()


@pytest.fixture
def sb(box):
    """A default sandbox on the backend under test (CPU-only, no mounts)."""
    return box.sandbox()


@pytest.fixture
def fake_gpu_nodes(monkeypatch):
    """Make /dev/zero GPU 0's per-GPU device node and /dev/full GPU 1's, on any host.

    Both exist in every sandbox, so hiding one is observable without a real GPU:
    a container overmounts it with /dev/null, a chroot jail never binds it. The
    chroot's always-bound device files are cut down so these two are bound by
    lease only. Returns the node paths in GPU id order."""
    from agency.sandbox import chroot, gpu_scope

    nodes = ["/dev/zero", "/dev/full"]
    monkeypatch.setattr(gpu_scope, "_all_gpu_device_paths", lambda: list(nodes))
    monkeypatch.setattr(gpu_scope, "_per_gpu_device_paths", lambda all_paths: list(nodes))
    monkeypatch.setattr(chroot, "_CHROOT_DEV_FILES", ("null", "random", "urandom", "tty"))
    return nodes


_NULL_DEVICE_NUMBERS = "1:3"
_NODE_VIEW_COMMAND = (
    "for node in zero full; do if [ -e /dev/$node ]; then"
    ' echo "$node $(stat -c %t:%T /dev/$node)"; else echo "$node absent"; fi; done'
)


def parse_gpu_node_views(output: str) -> "dict[int, str]":
    """The ``fake_gpu_nodes`` views in the output of ``_NODE_VIEW_COMMAND``, by GPU id."""
    views = {}
    for line in output.splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[0] in ("zero", "full"):
            hidden = fields[1] in ("absent", _NULL_DEVICE_NUMBERS)
            views[("zero", "full").index(fields[0])] = "hidden" if hidden else "usable"
    return views


def gpu_node_views(sandbox) -> "dict[int, str]":
    """What a command in *sandbox* sees of the two ``fake_gpu_nodes``, by GPU id: "usable",
    or "hidden" for a node that is absent or has been replaced by /dev/null."""
    return parse_gpu_node_views(ok(sandbox, _NODE_VIEW_COMMAND))


def ok(sandbox, cmd: str, **kwargs) -> str:
    """Run *cmd*, require exit 0, return stripped output. (chroot keeps the
    trailing newline of the output, containers strip it, so callers compare
    stripped text.)"""
    out, rc = sandbox.exec(cmd, **kwargs)
    assert rc == 0, f"{cmd!r} exited {rc}: {out}"
    return out.strip()


def wait_until(predicate, *, timeout: float = 30.0, interval: float = 0.25):
    """Poll *predicate* until truthy or *timeout*; return its last value."""
    deadline = time.monotonic() + timeout
    while True:
        value = predicate()
        if value or time.monotonic() >= deadline:
            return value
        time.sleep(interval)


# ---------------------------------------------------------------------------
# What a backend without a capability does instead
# ---------------------------------------------------------------------------
#
# Each probe runs only on a backend that lacks the capability and asserts the
# behavior that lacking it means, so a backend that gains a capability fails
# until BACKEND_CAPABILITIES says so.

_SETSID_MARKER_SECONDS = 6173


def _absent_network_namespace(box):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        _, rc = box.sandbox().exec(
            'python3 -c "import socket; '
            f"socket.create_connection(('127.0.0.1', {port}), timeout=3)\""
        )
    assert rc == 0, "the sandbox cannot reach the host's loopback, yet lacks a network namespace"


def _absent_pid_namespace(box):
    marker = f"agencyhostproc{uuid.uuid4().hex}"
    host_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)", marker])
    try:
        out, _ = box.sandbox().exec(f"grep -la '[a]{marker[1:]}' /proc/[0-9]*/cmdline; true")
        assert out.strip(), "the sandbox cannot see a host process, yet lacks a PID namespace"
    finally:
        host_proc.kill()


def _absent_env_isolation(box):
    os.environ["AGENCY_TEST_HOST_SECRET"] = "s3cret-value"
    try:
        out, _ = box.sandbox().exec("echo [$AGENCY_TEST_HOST_SECRET]")
    finally:
        del os.environ["AGENCY_TEST_HOST_SECRET"]
    assert out.strip() == "[s3cret-value]", "the host environment is not inherited"


def _absent_cgroup_limits(box):
    from agency.sandbox._chroot_cgroup import select_cgroup_factory

    assert select_cgroup_factory() is None
    sandbox = box.sandbox()
    assert ok(sandbox, "true") == ""
    sandbox.update_limits(cpus=1.0, memory="256m")  # a no-op, not an error
    assert ok(sandbox, "echo still-runs") == "still-runs"


def _absent_checkpoint_handle(box):
    sandbox = box.sandbox()
    sandbox.write_file("/workspace/kept.txt", "kept\n")
    with pytest.raises(AttributeError):
        sandbox.checkpoint()
    assert sandbox.commit(box.tag()) is not False  # the snapshot API it does have


def _absent_ptrace_ingest(box):
    sandbox = box.sandbox()
    sandbox._backend.ingest_ptrace_pids(spawned={999001})
    assert 999001 not in sandbox.get_live_pids()


def _absent_pid_elapsed_summary(box):
    sandbox = box.sandbox()
    sandbox.exec("sleep 30 &")
    summary = sandbox.pid_status_summary()
    assert "PID" in summary and "running" not in summary


def _absent_detached_pid_tracking(box):
    sandbox = box.sandbox()
    sandbox.exec_detached("sleep 60")
    assert sandbox.get_live_pids() == set()


def _absent_session_escape_tracking(box):
    sandbox = box.sandbox()
    sandbox.exec(f"setsid sleep {_SETSID_MARKER_SECONDS} >/dev/null 2>&1 &")
    try:
        assert sandbox.get_live_pids() == set(), "a setsid process is tracked"
    finally:
        subprocess.run(["pkill", "-f", f"sleep {_SETSID_MARKER_SECONDS}"], check=False)


ABSENCE_PROBES = {
    "network_namespace": _absent_network_namespace,
    "pid_namespace": _absent_pid_namespace,
    "env_isolation": _absent_env_isolation,
    "cgroup_limits": _absent_cgroup_limits,
    "checkpoint_handle": _absent_checkpoint_handle,
    "ptrace_ingest": _absent_ptrace_ingest,
    "pid_elapsed_summary": _absent_pid_elapsed_summary,
    "detached_pid_tracking": _absent_detached_pid_tracking,
    "session_escape_tracking": _absent_session_escape_tracking,
}
assert set(ABSENCE_PROBES) == set(CAPABILITY_DESCRIPTIONS)


def effective_limits(sandbox, kind: str) -> "tuple[float | None, int | None]":
    """``(cpus, memory_bytes)`` actually in force for *sandbox* (None =
    unlimited). Containers expose their cgroup inside the sandbox; a chroot
    jail has no /sys, so its limits are read back from its cgroup from outside."""
    if split_chroot_copy_kind(kind)[0] == "chroot":
        driver = sandbox._backend._cgroup_driver()
        limits = driver.read_limits()
        return limits["cpus"], limits["memory_bytes"]
    quota, period = ok(sandbox, "cat /sys/fs/cgroup/cpu.max").split()
    memory = ok(sandbox, "cat /sys/fs/cgroup/memory.max")
    return (
        None if quota == "max" else int(quota) / int(period),
        None if memory == "max" else int(memory),
    )


def require_enforced(box, sandbox, controller: str) -> None:
    """Fail unless this host can enforce *controller* ("cpu"/"memory") for
    the backend under test."""
    if box.kind == "chroot":
        driver = sandbox._backend._cgroup_driver()
        if driver is None or controller not in driver.enforces:
            pytest.fail(f"no cgroup {controller} controller usable for the chroot backend here")
    elif controller == "cpu" and not backend_class(box.kind)._cfs_supported():
        pytest.fail("kernel cannot enforce a CPU quota here (no cgroup cpu controller)")


# (box.kind is already normalized: chroot-copy reads as chroot here)


# Eight 4s busy loops; prints the average number of CPUs they consumed. A
# container reads its own cgroup's accounting; a jail has no /sys, so it uses
# the shell's `times` (CPU of waited-for children) instead.
BURN_AND_MEASURE_CGROUP = r"""
usage_usec() { awk '/^usage_usec/ {print $2}' /sys/fs/cgroup/cpu.stat; }
before=$(usage_usec)
for _ in $(seq 8); do timeout 4 sh -c 'while :; do :; done' & done
wait
after=$(usage_usec)
echo "average_cpus_used=$(awk -v b=$before -v a=$after 'BEGIN {printf "%.2f", (a-b)/4000000}')"
"""
BURN_AND_MEASURE_TIMES = r"""
for _ in $(seq 8); do timeout 4 sh -c 'while :; do :; done' & done
wait
times > /tmp/.agency_times  # not piped: a subshell would have no children
tail -1 /tmp/.agency_times | awk '{ n = split($1, u, /[ms]/); m = split($2, k, /[ms]/);
  printf "average_cpus_used=%.2f\n", ((u[1]*60 + u[2]) + (k[1]*60 + k[2])) / 4 }'
"""


def average_cpus_used(sandbox, kind: str) -> float:
    script = (
        BURN_AND_MEASURE_TIMES
        if split_chroot_copy_kind(kind)[0] == "chroot"
        else BURN_AND_MEASURE_CGROUP
    )
    return float(ok(sandbox, script).split("average_cpus_used=")[1].split()[0])


def read_heartbeat(sandbox, name: str = "hb") -> str:
    out, rc = sandbox.exec(f"cat /workspace/{name}")
    return out.strip() if rc == 0 else ""


def heartbeat_advances(sandbox, name: str = "hb") -> bool:
    """True if the heartbeat file changes over ~1s (its writer is alive)."""
    before = wait_until(lambda: read_heartbeat(sandbox, name), timeout=15)
    assert before, f"heartbeat file {name} was never written"
    time.sleep(1.0)
    return read_heartbeat(sandbox, name) != before


def backend_view(sandbox):
    """A second backend object with the SAME identity as *sandbox*'s own, the
    way a worker-process copy of it looks. Built with ``for_config()`` rather
    than another agSandbox(...): the facade de-duplicates agnames on every
    construction, so it would produce a different identity instead."""
    from agency.sandbox import agsandbox_backend

    return agsandbox_backend.for_config(
        sandbox.agconfig,
        agname=sandbox._backend._agname,
        name=sandbox._backend._name,
        checkpoint_image=None,
        base_image=sandbox.agconfig.sandbox.base_image,
        mounts={},
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

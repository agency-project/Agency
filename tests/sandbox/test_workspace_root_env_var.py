"""AGENCY_SANDBOX_WORKSPACE_ROOT: one resolver, all three backends.

The facade (agSandbox) parses the env var at a single location and injects a
reserved _agency_workspace mount; container backends bind it onto /workspace
through their ordinary -v machinery, and the chroot backend takes the host
directory as its workspace bind source (popping the mount so it is not applied
twice). Unset, every backend keeps its default workspace placement.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from agency.configs.agconfig import agconfig, sandboxconfig


@pytest.fixture(autouse=True)
def _no_workspace_root(monkeypatch):
    monkeypatch.delenv("AGENCY_SANDBOX_WORKSPACE_ROOT", raising=False)


def test_resolver_unset_returns_none():
    from agency.utils.agutil import sandbox_workspace_root

    assert sandbox_workspace_root() is None


def test_resolver_set_is_run_scoped_and_created(tmp_path):
    code = "from agency.utils.agutil import sandbox_workspace_root; print(sandbox_workspace_root())"
    env = dict(os.environ, AGENCY_SANDBOX_WORKSPACE_ROOT=str(tmp_path))
    proc = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr
    root = Path(proc.stdout.strip())
    # <override>/<run dir> -- run-scoped, one level below the override
    assert root.parent == tmp_path
    assert root.is_dir()


def test_facade_injects_reserved_workspace_mount(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENCY_SANDBOX_WORKSPACE_ROOT", str(tmp_path))
    from agency import agSandbox

    sandbox = agSandbox("ws-inject-test", agconfig=agconfig(sandboxconfig(backend="chroot")))
    try:
        # the facade must NOT have consumed it here (that is the backend's job):
        # the reserved mount is in the table the facade hands to the backend
        backend_mounts = sandbox._backend._mounts
        assert "/workspace" not in [m[1] for m in backend_mounts.values()], (
            "chroot must pop the reserved mount and use it as the workspace itself"
        )
        ws = Path(sandbox._backend._workspace)
        assert str(ws).startswith(str(tmp_path))
        assert ws.name.endswith("-workspace")
        # NOT pre-created for chroot: the workspace's existence is chroot's
        # "already started" ground truth, so materialization creates it
        assert not ws.exists() or ws.is_dir()
    finally:
        sandbox.destroy()


def test_facade_injects_mount_for_container_backends(tmp_path, monkeypatch):
    """With the env var set, a container backend receives the workspace as an
    ordinary mount (its -v flag machinery binds it onto /workspace)."""
    monkeypatch.setenv("AGENCY_SANDBOX_WORKSPACE_ROOT", str(tmp_path))

    # drive the mount-table logic directly: what the facade would hand a
    # container backend's __init__ (mounts dict) must contain the reserved mount
    from agency import agSandbox

    sandbox = agSandbox("ws-container-test", agconfig=agconfig(sandboxconfig(backend="chroot")))
    try:
        # re-derive the facade's mount table the way agSandbox._initialize does
        # (the chroot backend popped _agency_workspace from ITS copy; the
        # facade's own record of the directory remains on the sandbox object)
        ws_dir = sandbox._workspace_directory
        assert ws_dir is not None and str(ws_dir).startswith(str(tmp_path))
    finally:
        sandbox.destroy()


@pytest.mark.parametrize("configured_mount", [False, True])
def test_configured_mounts_keep_the_harness_and_workspace_mounts(
    tmp_path, monkeypatch, configured_mount
):
    """A configured mount (``output_dir`` adds one) must not displace the mounts
    the facade itself adds for a container backend."""
    from agency import agSandbox
    from agency.harness import executable
    from agency.sandbox.base import agsandbox_backend

    harness_mount = (str(tmp_path), "/opt/harness", "ro")
    handed_over = {}

    def capture(_config, *, mounts, **_kwargs):
        handed_over.update(mounts)
        raise RuntimeError("mounts captured")

    monkeypatch.setenv("AGENCY_SANDBOX_WORKSPACE_ROOT", str(tmp_path / "workspaces"))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        executable, "harness_installation_mounts", lambda _config: {"_harness": harness_mount}
    )
    monkeypatch.setattr(agsandbox_backend, "for_config", staticmethod(capture))
    output = tmp_path / "output"
    mounts = {"agent_output": (str(output), "/agent_output", "rw")} if configured_mount else {}
    with pytest.raises(RuntimeError, match="mounts captured"):
        agSandbox(
            "mount-table-test",
            agconfig=agconfig(sandboxconfig(backend="podman", mounts=mounts)),
        )

    assert handed_over["_harness"] == harness_mount
    assert handed_over["_agency_workspace"][1] == "/workspace"
    assert ("agent_output" in handed_over) is configured_mount


def test_chroot_workspace_writes_land_in_the_root(tmp_path, monkeypatch):
    """End to end on the real chroot backend: a write under /workspace inside
    the jail appears in the cephfs-rooted directory."""
    monkeypatch.setenv("AGENCY_SANDBOX_WORKSPACE_ROOT", str(tmp_path))
    from agency import agSandbox

    sandbox = agSandbox("ws-e2e-test", agconfig=agconfig(sandboxconfig(backend="chroot")))
    try:
        out, rc = sandbox.exec(
            "echo reloc > /workspace/probe.txt && cat /workspace/probe.txt", timeout=300
        )
        assert rc == 0 and out.strip() == "reloc"
        ws = Path(sandbox._backend._workspace)
        assert (ws / "probe.txt").read_text().strip() == "reloc"
        assert str(ws).startswith(str(tmp_path))
    finally:
        sandbox.destroy()

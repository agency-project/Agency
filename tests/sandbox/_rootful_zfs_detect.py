"""Auto-detection for the rootful ZFS/CRIU sandbox tests.

These tests need a host that GitHub runners do not have: root, a ZFS pool,
and CRIU in a rootful container runtime. They therefore skip with a clear
reason when any prerequisite is missing and run automatically when the host
has them -- no opt-in environment variable.

The ZFS parent dataset is discovered, in order:

1. an ``agency_host`` pool created by ``agency setup-host``
   (host/setup.py provisions it at a fixed name);
2. the first dataset tagged with the setup ownership property
   ``org.agency:setup-id``.
"""

from __future__ import annotations

import os
import shutil
import subprocess


def _docker_data_root_dataset() -> "str | None":
    """The ZFS dataset mounted at the Docker daemon's data root, or None."""
    info = subprocess.run(
        ["docker", "info", "--format", "{{.DockerRootDir}}"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if info.returncode != 0:
        return None
    datasets = subprocess.run(
        ["zfs", "list", "-H", "-o", "name,mountpoint"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    for line in datasets.stdout.splitlines():
        name, _, mountpoint = line.partition("\t")
        if mountpoint == info.stdout.strip():
            return name
    return None


def zfs_parent(runtime: str = "podman") -> "str | None":
    """An existing ZFS dataset usable as a checkpoint parent, or None.

    Docker's parent must be the dataset mounted at the daemon's data root.
    """
    if shutil.which("zfs") is None:
        return None
    if runtime == "docker":
        return _docker_data_root_dataset()
    # The dataset agency setup-host provisions for its docker runtime.
    for candidate in ("agency_host/d", "agency_host"):
        probe = subprocess.run(
            ["zfs", "list", "-H", "-o", "name", candidate],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if probe.returncode == 0 and probe.stdout.strip() == candidate:
            return candidate
    # Any setup-owned dataset on any pool.
    listing = subprocess.run(
        ["zfs", "list", "-H", "-o", "name", "-d", "0"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if listing.returncode != 0:
        return None
    owned = subprocess.run(
        [
            "zfs",
            "get",
            "-H",
            "-o",
            "value",
            "-s",
            "local,inherited",
            "org.agency:setup-id",
        ]
        + [line.strip() for line in listing.stdout.splitlines() if line.strip()],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if owned.returncode == 0:
        for line in owned.stdout.splitlines():
            if line.strip() and line.strip() != "-":
                return line.split()[0]
    return None


def rootful_linux() -> bool:
    import platform

    return platform.system() == "Linux" and os.geteuid() == 0


def runtime_available(runtime: str) -> bool:
    probe = subprocess.run([runtime, "info"], capture_output=True, timeout=30)
    return probe.returncode == 0


def criu_available(runtime: str) -> bool:
    """Whether the rootful runtime can checkpoint/restore containers."""
    if not runtime_available(runtime):
        return False
    if runtime == "docker":
        # Moby exposes CRIU through the experimental flag.
        info = subprocess.run(
            ["docker", "info", "--format", "{{.ExperimentalBuild}}"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        return info.returncode == 0 and info.stdout.strip() == "true"
    # Podman needs the criu binary on the host.
    return shutil.which("criu") is not None

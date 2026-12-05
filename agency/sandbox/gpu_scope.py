"""Which GPUs a process can see is decided by which per-GPU device nodes exist for it.

A sandbox has every GPU's device nodes (containers get them all when they start); a
process is scoped to its leased GPUs by hiding the per-GPU node of every other GPU:
the node is overmounted with ``/dev/null`` inside a mount namespace private to the
process, and the process gives up ``CAP_SYS_ADMIN`` so it cannot undo that. Shared
control nodes (``nvidiactl``, ``nvidia-uvm``, ``/dev/kfd``) stay, since every GPU needs
them. Drivers then enumerate only the nodes that remain, so ``nvidia-smi``, NVML and the
CUDA driver agree with the lease, which an environment variable cannot guarantee.

This module only decides *which* paths to hide; the three places that hide them are the
container exec wrapper (``_gpu_scope_exec.py``), the chroot jail setup (which simply
does not bind them), and the harness daemon's tracer, which hides them in a traced
exec's new image (``harness/ptrace/_gpu_scope.py``)."""

from __future__ import annotations

import os
import re
import shutil
import threading
from pathlib import Path

from ..utils.agutil import amd_render_node_paths_by_pci_bus, detect_gpus

# A per-GPU NVIDIA compute node ("nvidia0", "nvidia7"), never a shared one: "nvidiactl",
# "nvidia-uvm", "nvidia-fs0" and "nvidia-nvswitch0" all have a non-digit right after "nvidia".
_NVIDIA_INDEXED_DEV_RE = re.compile(r"^nvidia(\d+)$")
_AMD_RENDER_NODE_RE = re.compile(r"^renderD(\d+)$")

_device_paths_cache: "list[str] | None" = None
_device_paths_lock = threading.Lock()


def _all_gpu_device_paths() -> "list[str]":
    """Every GPU-related device path on the host, shared control nodes and per-GPU nodes alike.

    Cached for the life of the process. Unscoped: ``gpu_device_paths`` is what callers use."""
    global _device_paths_cache
    if _device_paths_cache is not None:
        return _device_paths_cache
    with _device_paths_lock:
        if _device_paths_cache is None:
            _device_paths_cache = _detect_gpu_device_paths()
        return _device_paths_cache


def _detect_gpu_device_paths() -> "list[str]":
    if not detect_gpus():
        return []
    if shutil.which("nvidia-smi"):
        return sorted(str(p) for p in Path("/dev").glob("nvidia*") if p.is_char_device())
    paths = []
    if os.path.exists("/dev/kfd"):
        paths.append("/dev/kfd")
    dri = Path("/dev/dri")
    if dri.is_dir():
        paths.extend(str(p) for p in sorted(dri.iterdir()) if p.is_char_device())
    return paths


def _per_gpu_device_paths(all_paths: "list[str]") -> "list[str]":
    """The per-GPU node of each GPU, indexed by GPU id; shared control nodes are not in it."""
    if shutil.which("nvidia-smi"):
        return sorted(
            (p for p in all_paths if _NVIDIA_INDEXED_DEV_RE.match(os.path.basename(p))),
            key=lambda p: int(_NVIDIA_INDEXED_DEV_RE.match(os.path.basename(p)).group(1)),
        )
    # Each AMD GPU's node is /dev/dri/renderD<128+N>, matched to its id by PCI bus rather
    # than by enumeration order: sorted order does not follow GPU index on multi-GPU hosts
    # (each GPU also exposes sibling render nodes for its compute partitions).
    naive_render_nodes = sorted(
        p for p in all_paths if _AMD_RENDER_NODE_RE.match(os.path.basename(p))
    )
    render_nodes = (
        amd_render_node_paths_by_pci_bus(naive_render_nodes) if naive_render_nodes else None
    )
    return render_nodes if render_nodes is not None else naive_render_nodes


def _shared_control_device_paths(all_paths: "list[str]") -> "list[str]":
    per_gpu = set(_per_gpu_device_paths(all_paths))
    if shutil.which("nvidia-smi"):
        return [p for p in all_paths if p not in per_gpu]
    return [p for p in all_paths if os.path.basename(p) == "kfd"]


def gpu_device_paths(gpu_ids: "list[int]") -> "list[str]":
    """The device paths a process needs to use *gpu_ids*: their own nodes and the shared ones."""
    if not gpu_ids:
        return []
    all_paths = _all_gpu_device_paths()
    if not all_paths:
        return []
    per_gpu = _per_gpu_device_paths(all_paths)
    return _shared_control_device_paths(all_paths) + [
        per_gpu[g] for g in gpu_ids if g < len(per_gpu)
    ]


def every_gpu_device_path() -> "list[str]":
    """Every GPU device path on the host: what a long-lived process that serves many leases is given."""
    return list(_all_gpu_device_paths())


def hidden_gpu_device_paths(gpu_ids: "list[int]") -> "list[str]":
    """The per-GPU nodes of every GPU not in *gpu_ids*, in GPU id order; none on a host without GPUs."""
    all_paths = _all_gpu_device_paths()
    if not all_paths:
        return []
    per_gpu = _per_gpu_device_paths(all_paths)
    return [path for gpu_id, path in enumerate(per_gpu) if gpu_id not in set(gpu_ids)]


def gpu_scoping_applies() -> bool:
    """Whether this host has per-GPU nodes to scope; a sandbox is given the means to scope only then."""
    return bool(_per_gpu_device_paths(_all_gpu_device_paths()))


__all__ = [
    "every_gpu_device_path",
    "gpu_device_paths",
    "gpu_scoping_applies",
    "hidden_gpu_device_paths",
]

"""Shared fixtures for the three tiers of sandbox tests.

Tier 1 -- backend-specific:   test_docker_backend.py, test_podman_backend.py,
                              test_chroot_backend.py (mechanisms and arguments
                              that exist in exactly one backend).
Tier 2 -- family-specific:    test_container_backends.py (docker + podman,
                              everything in ``_ContainerBackendBase``) and the
                              non-container family (chroot, the only member,
                              so its behaviors live in test_chroot_backend.py).
Tier 3 -- sandbox-wide:       test_all_backends.py (the ``agSandbox`` contract:
                              exec, file I/O, mounts, isolation, checkpoints,
                              process tracking, resources...). Runs on every
                              backend available on the host.

Fixtures
--------
``sandbox_kind``      every registered backend, with chroot run twice (the
                      host-probe default layout and the forced copy layout
                      via ``chroot-copy``). Real-backend runs fail when that
                      backend is unusable on this host.
``container_kind``    every container backend, failing the same way.
``container_runtime`` docker | podman and NEVER skips: for mock-based tier-2
                      tests that never touch a daemon.
``backend_kind``      chroot | docker | podman and NEVER skips: for mock-based
                      tests of base-class logic that must hold for every
                      backend (test_base*.py).

Helpers (import from ``tests.sandbox.conftest``)
------------------------------------------------
``backend_available(kind)``  cached live availability probe.
``make_sandbox(kind, ...)``  real ``agSandbox`` forced onto ``kind``.
``make_backend(kind, ...)``  bare backend object, no daemon probe, for mocks.
``backend_class(kind)``      the backend class itself (static image helpers).
``checkpoint_exists(kind, tag)``  does a committed checkpoint *tag* still exist?
``started_run_cmd(backend)``  drive ``_ensure_started`` with every external
                             call mocked; returns the ``run`` argv.
``requires(kind, *caps)``    end the test as a pass when *kind* lacks a
                             capability; ``box.requires`` asserts the absence
                             first (see ``BACKEND_CAPABILITIES``).
"""

from __future__ import annotations

import functools
import shutil
import subprocess
import uuid
from contextlib import ExitStack
from unittest.mock import patch

import pytest

from tests.product_space import CONTAINER_SANDBOXES, SANDBOXES, sandbox_class

# The sandbox backends come from the product's registry (tests/product_space.py).
ALL_BACKENDS = SANDBOXES
CONTAINER_BACKENDS = CONTAINER_SANDBOXES

# The chroot backend has two filesystem layouts -- an overlay over the shared
# template (the host-probe default) and a full copy of it (the
# ``chroot_copy_filesystem_template`` flag) -- with genuinely different
# behavior (mount assembly, state persistence across execs, the merged root's
# visibility from the host). The tier-3 fixtures run the chroot leg twice
# under this synthetic kind: the suffix selects the copy layout, and every
# kind-keyed helper strips it before touching the product registry, so tests
# see plain ``chroot`` either way and container backends are unaffected.
CHROOT_COPY_KIND = "chroot-copy"


def split_chroot_copy_kind(kind: str) -> "tuple[str, bool]":
    """(backend kind, copy-the-template flag) for a fixture kind; the
    ``chroot-copy`` synthetic kind maps to chroot with the flag set."""
    if kind == CHROOT_COPY_KIND:
        return "chroot", True
    return kind, False


# What each backend can honour. A tier-3 test whose contract only some
# backends can satisfy calls ``requires(kind, "<capability>")`` so the gap
# is asserted instead: the test passes only when the backend really lacks the
# capability (ABSENCE_PROBES), so a backend gaining or losing one fails.
CAPABILITY_DESCRIPTIONS = {
    "network_namespace": "own network namespace (host loopback unreachable from the sandbox)",
    "pid_namespace": "own PID namespace (host processes invisible to the sandbox)",
    "cgroup_limits": "cgroup CPU/memory limits that update_limits()/resources config enforce",
    "checkpoint_handle": "checkpoint()/delete_checkpoint() handle API (not just commit()/restore())",
    "ptrace_ingest": "ingest_ptrace_pids() feeds get_live_pids()",
    "pid_elapsed_summary": "pid_status_summary() reports per-PID elapsed time",
    "detached_pid_tracking": "exec_detached() daemons show up in get_live_pids()",
    "session_escape_tracking": (
        "processes that setsid()/double-fork away from the sandbox's process group "
        "still show up in get_live_pids() and are killed by stop()"
    ),
    "env_isolation": "host environment variables are not inherited by sandboxed commands",
}
BACKEND_CAPABILITIES: "dict[str, frozenset[str]]" = {
    # chroot: shares the host network and PID namespaces, tracks background
    # work by process group only unless a cgroup mechanism is usable (then
    # cgroup_limits and session_escape_tracking are granted dynamically by
    # has_capability()), so, unlike the containers, it does see exec_detached
    # daemons; it inherits the host environment and only has the
    # commit()/restore() snapshot API.
    "chroot": frozenset({"detached_pid_tracking"}),
    "docker": frozenset(CAPABILITY_DESCRIPTIONS) - {"detached_pid_tracking"},
    "podman": frozenset(CAPABILITY_DESCRIPTIONS) - {"detached_pid_tracking"},
}


# Capabilities chroot has only when this host offers a usable cgroup mechanism
# (delegated cgroup v2, a systemd user manager, or writable v1 controllers).
_CHROOT_CGROUP_CAPABILITIES = frozenset({"cgroup_limits", "session_escape_tracking"})


def has_capability(kind: str, capability: str) -> bool:
    if capability not in CAPABILITY_DESCRIPTIONS:
        raise KeyError(f"unknown capability {capability!r}")
    kind, _copy = split_chroot_copy_kind(kind)
    if kind == "chroot" and capability in _CHROOT_CGROUP_CAPABILITIES:
        from agency.sandbox._chroot_cgroup import select_cgroup_factory

        return select_cgroup_factory() is not None
    return capability in BACKEND_CAPABILITIES[kind]


class CapabilityAbsent(Exception):
    """*kind* lacks a capability the running test exercises. The test has
    already asserted the absence (see ABSENCE_PROBES), so it passes."""


def requires(kind: str, *capabilities: str) -> None:
    """Gate a test body on capabilities: return when *kind* has them all,
    else raise CapabilityAbsent, which ends the test as a pass. Callers that
    have a sandbox factory use ``box.requires``, which first asserts that the
    capability really is absent."""
    for capability in capabilities:
        if not has_capability(kind, capability):
            raise CapabilityAbsent(
                f"{kind} backend lacks capability {capability!r}: "
                f"{CAPABILITY_DESCRIPTIONS[capability]}"
            )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    if call.excinfo is not None and call.excinfo.errisinstance(CapabilityAbsent):
        report = outcome.get_result()
        report.outcome = "passed"
        report.longrepr = None


@functools.lru_cache(maxsize=None)
def backend_available(kind: str) -> bool:
    """True if *kind* can actually run a sandbox on this host."""
    kind, _copy = split_chroot_copy_kind(kind)
    if kind == "chroot":
        from agency.sandbox.chroot import chroot_available

        return chroot_available()
    if kind in CONTAINER_BACKENDS:
        if shutil.which(kind) is None:
            return False
        try:
            return subprocess.run([kind, "info"], capture_output=True, timeout=10).returncode == 0
        except Exception:
            return False
    raise ValueError(f"unknown sandbox backend {kind!r}")


def _require_available(kind: str) -> None:
    """Fail, never skip, when *kind* cannot run a sandbox on this host."""
    if not backend_available(kind):
        pytest.fail(f"the {kind} sandbox backend is not usable on this host")


def make_sandbox(kind: str, *, agconfig=None, probe: bool = True, **kwargs):
    """Build a real ``agSandbox`` forced onto backend *kind*.

    ``probe=False`` skips the live-daemon check done at backend selection, for
    configuration-only tests that never run a command. ``gpu_passthrough`` is
    off unless the caller's config says otherwise: filesystem, lifecycle and
    process tests do not need GPU device setup. The ``chroot-copy`` synthetic
    kind builds chroot with ``chroot_copy_filesystem_template`` enabled.
    """
    from agency.configs.agconfig import agconfig as agconfig_cls
    from agency.sandbox.agsandbox import agSandbox

    kind, chroot_copy = split_chroot_copy_kind(kind)
    cfg = agconfig.clone() if agconfig is not None else agconfig_cls()
    if agconfig is None:
        cfg.sandbox.gpu_passthrough = False
    if chroot_copy:
        cfg.sandbox.chroot_copy_filesystem_template = True
    cfg.sandbox.backend = kind
    sandbox_id = str(uuid.uuid4())
    if probe or kind == "chroot":
        return agSandbox(sandbox_id, agconfig=cfg, **kwargs)
    with patch("agency.sandbox.base.shutil.which", return_value=f"/usr/bin/{kind}"):
        with patch("agency.sandbox.container._runtime_works", return_value=True):
            return agSandbox(sandbox_id, agconfig=cfg, **kwargs)


def make_backend(kind: str, **kwargs):
    """Build a bare backend object directly, bypassing ``for_config()``'s live
    daemon check. For unit tests that mock ``_run``/``_container_running``/
    etc. and never issue a real ``docker``/``podman`` call. The ``chroot-copy``
    synthetic kind builds chroot with ``chroot_copy_filesystem_template``
    enabled."""
    kind, chroot_copy = split_chroot_copy_kind(kind)
    name = f"{kind}-test-{uuid.uuid4().hex[:8]}"
    defaults = dict(agname=name, name=name, checkpoint_image=None, mounts={}, agconfig=None)
    if kind in CONTAINER_BACKENDS:
        defaults["base_image"] = "docker.io/library/python:3.12-slim"
    defaults.update(kwargs)
    backend = sandbox_class(kind)(defaults.pop("agname"), **defaults)
    if chroot_copy:
        backend._agconfig.sandbox.chroot_copy_filesystem_template = True
    return backend


def backend_class(kind: str):
    """The backend class for *kind* (for its static image helpers). The
    chroot-copy synthetic kind reads as chroot: static image/snapshot helpers
    are mode-blind."""
    return sandbox_class(split_chroot_copy_kind(kind)[0])


def checkpoint_exists(kind: str, tag: str) -> bool:
    """True if a checkpoint committed under *tag* still exists on this host
    (an image for docker/podman, a snapshot directory for chroot)."""
    kind, _copy = split_chroot_copy_kind(kind)
    if kind == "chroot":
        from agency.sandbox.chroot import _CHROOT_SNAPSHOTS_DIR, _sanitize_tag

        return (_CHROOT_SNAPSHOTS_DIR / _sanitize_tag(tag)).is_dir()
    proc = subprocess.run([kind, "image", "inspect", tag], capture_output=True, timeout=60)
    return proc.returncode == 0


def started_run_cmd(sb, *, status=(False, ""), extra=(), cfs=False, cpu_count=None):
    """Drive a container backend's ``_ensure_started`` with every external call
    mocked and return the ``run`` argv it asked ``_run_with_conflict_retry`` to
    execute."""
    import agency.sandbox.container as _container

    with ExitStack() as stack:
        stack.enter_context(patch.object(sb, "_inspect_container_state", return_value=status))
        stack.enter_context(patch.object(sb, "_acquire_runtime_slot"))
        stack.enter_context(patch.object(sb, "_release_runtime_slot"))
        stack.enter_context(patch.object(sb, "_cfs_supported", return_value=cfs))
        stack.enter_context(patch.object(sb, "_snapshot_pids_started", return_value=set()))
        stack.enter_context(patch.object(sb, "_run"))
        stack.enter_context(patch.object(_container, "_gpu_flags", return_value=[]))
        if cpu_count is not None:
            stack.enter_context(patch.object(_container.os, "cpu_count", return_value=cpu_count))
        for cm in extra:
            stack.enter_context(cm)
        retry = stack.enter_context(patch.object(sb, "_run_with_conflict_retry"))
        sb._ensure_started()
    assert retry.call_count == 1, "expected exactly one run invocation"
    return retry.call_args.args[0]


# The tier-3 fixture axis: every real backend plus the chroot-copy synthetic
# kind, so the chroot contract runs in both filesystem layouts (the host-probe
# default overlay and the forced full copy).
SANDBOX_TEST_KINDS = (*ALL_BACKENDS, CHROOT_COPY_KIND)


@pytest.fixture(params=SANDBOX_TEST_KINDS)
def sandbox_kind(request) -> str:
    """Every sandbox backend, with chroot run twice (default layout and the
    forced copy layout via ``chroot-copy``); one that is unusable on this host
    fails."""
    _require_available(request.param)
    return request.param


@pytest.fixture(params=CONTAINER_BACKENDS)
def container_kind(request) -> str:
    """Every container backend; one that is unusable on this host fails."""
    _require_available(request.param)
    return request.param


@pytest.fixture(params=ALL_BACKENDS)
def backend_kind(request) -> str:
    """chroot, docker and podman, never skipped -- for mock-based tests of logic
    every backend inherits from the base class."""
    return request.param


@pytest.fixture(params=CONTAINER_BACKENDS)
def container_runtime(request) -> str:
    """docker and podman, never skipped -- for mock-based tests that do not
    need a daemon."""
    return request.param


@pytest.fixture(autouse=True)
def _clean_chroot_state_root():
    """Chroot jails and snapshots live under one per-run directory; remove it
    around every sandbox test so runs never see each other's state."""
    from agency.sandbox.chroot import _CHROOT_STATE_ROOT

    shutil.rmtree(_CHROOT_STATE_ROOT, ignore_errors=True)
    yield
    shutil.rmtree(_CHROOT_STATE_ROOT, ignore_errors=True)

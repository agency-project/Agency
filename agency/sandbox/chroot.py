"""Chroot backend -- no daemon, no image format: isolation is a per-agent
directory chrooted into via an unprivileged user+mount namespace
(`unshare --user --map-root-user --mount`, entered with `pivot_root`, transparently wrapped in
`rootlesskit --net=none` on hosts that deny it to bare `unshare` -- see
`_unshare_prefix_candidates()`), needing no root/sudo/setcap.

What this gets you: each agent runs in its own complete root filesystem,
an overlay over one shared read-only template (see `chroot_template.py`), so it
owns its system directories and can write anywhere inside its jail. The jail's
own directory holds only what the agent writes outside /workspace (the overlay's
upper layer); everything it only reads comes from the single shared template, so
a jail costs no per-file copy. Where an overlay cannot be mounted in an
unprivileged namespace (probed once, see `_overlay_mount_options()`), or when
`sandbox.chroot_copy_filesystem_template` is set, the jail holds a full copy of
the template instead. /workspace is a separate host
directory bound onto the jail's /workspace, in both cases. The agent cannot read
or write anything on the host outside that, apart from the host's /proc, the
device files and the caller-configured mounts bound in by `_setup_lines()`.
"Committing"/"restoring" is a plain directory copy of /workspace
(`cp -a --reflink=auto`, so it's a true point-in-time copy, not a hardlink
clone that a later in-place write would silently corrupt) instead of an
image layer; restoring also gives the jail a fresh, empty upper layer.
A copy-mode jail's system directories are streamed from the template through
a tar pipe (see `_copy_filesystem_template`) rather than walked file-by-file.

Each `exec()` is its own mount namespace, so each mounts its own overlay over
the jail's shared upper layer. A long-lived process (the harness daemon) and a
later `exec()` can therefore see a lower-layer file differently if one of them
copied it up after the other first read it; /workspace and the configured mounts,
which are plain host directories, are always seen consistently.

What this does NOT get you, matching the scope this backend was built for
(filesystem containment + independent per-agent installs, not defense
against adversarial code): no network namespace (the jailed process shares
the host's network stack), no PID namespace (background-process tracking
works against the REAL host /proc rather than a jailed one -- see below --
which means the jailed process can see -- though not touch, since real
permission checks still key off the unprivileged host uid the mapped
"root" resolves to -- every host process), CPU/memory limits only
where a cgroup mechanism is usable (per-jail cgroup v2/systemd/v1, probed once
-- see `_chroot_cgroup.py`; where none can enforce a CPU limit it is applied as a cap
on the number of CPUs instead, by pinning the harness daemon's traced processes -- see
`_chroot_cpu_pinning.py`; where none can enforce a memory limit it is applied as a
per-task RLIMIT_AS cap the tracer injects at each exec -- see `harness/ptrace/memory_cap.py`:
per-task, not a jail-wide total, so it stops a single runaway allocation but not a
fork bomb), and only GPU device scoping by device-node
visibility (see `gpu_scope.py`): a jail binds only the per-GPU nodes of the GPUs leased to
it, plus the shared control devices every GPU needs, so processes inside enumerate exactly
those GPUs. A long-lived daemon's jail binds every GPU's nodes, since one lease does not
outlast it, and the harness daemon's tracer hides the unleased nodes per traced exec. There
is still no per-GPU cgroup device filter, so a process that could reach the host's device
directory by some other route would not be restricted.

NVIDIA GPUs specifically may not be usable inside the jail AT ALL regardless
of the above: confirmed empirically (H100, recent driver) that `nvidia-smi`
fails with "GPU access blocked by the operating system" the moment the
calling process has `chroot`'d -- even with every relevant device node
correctly bind-mounted in and reachable, and even though the exact same
process calling nvidia-smi from a bare `unshare --user --mount` (same
namespaces, no chroot) works fine. This is the NVIDIA driver's own
chroot-detection refusing access, not a mount/permission/namespace issue
this backend's code can route around -- nothing short of not chrooting at
all (defeating the entire point of this backend) fixes it. Untested against
AMD/ROCm, which may not carry the same restriction.

(The module's notes below on /proc: a fresh procfs and a plain bind of the host's
are refused, but `mount --rbind /proc` works, so the jail does see the host's
/proc; see `_setup_lines()`.)

Background-process tracking is PGID-only here -- there is no baseline-diff
or before/after BGPIDS mechanism the way docker/podman (and an earlier
version of this backend) use. Reading a jailed `/proc` at all has its own
problem first: mounting a FRESH procfs instance inside the jail
(`mount -t proc`) requires the caller's user namespace to own the target
PID namespace, and BIND-mounting the host's existing `/proc` is refused for
the identical reason (confirmed empirically via strace: `EINVAL` on
`mount(2)` either way) -- since this jail's `unshare` only creates a
user+mount namespace, never a PID namespace of its own, the process stays
in the HOST's PID namespace, which is owned by the *initial* user
namespace, not this jail's freshly created one. Instead, `_read_proc_table()`
reads `/proc` directly against the real host mount, from OUTSIDE the
chroot (reading an already-mounted procfs needs no new mount() call at all,
so the same-userns-must-own-the-pidns restriction never applies), while the
user's own command still runs chrooted for filesystem containment.

That fixes VISIBILITY (background jobs are detected at all, where before
this backend's tracking was permanently empty) but reading the WHOLE host
/proc raises a different problem: distinguishing this sandbox's own work
from every other process on a busy shared host. A per-PID ownership check
via `/proc/<pid>/root` (does this PID's root match our jail's?) was tried
and rejected: reading another process's `/proc/<pid>/root` requires being
its ptrace-eligible ancestor (Yama `ptrace_scope=1`, the Ubuntu/Debian
default), and a backgrounded job gets reparented away from any ancestor
relationship to whichever later, separate call tries to check on it --
confirmed empirically. A real per-process ownership check would need a
persistent per-jail process that never leaves its own PID namespace and
relays later commands to it over IPC (roughly what Podman's `conmon` does)
-- also confirmed empirically NOT achievable as a lighter-weight
`nsenter`-from-a-separate-process trick: joining an existing unprivileged
user namespace from outside it is refused by the kernel (`nsenter --user`
from an unrelated process fails with EPERM even for the namespace's own
creator) unless that later process is a descendant of the one that created
the namespace, which -- given this backend deliberately runs each call as
its own fresh `unshare` invocation, no persistent daemon -- it never is.

A "one-time startup baseline, anything not in it is ours" scan (the
approach docker/podman use safely, scoped to their own isolated PID
namespace) was tried here too and abandoned: on a host with any background
churn, that scan could see literally everything as "not yet clear," making
`_has_pending_background_work()` never resolve to "done" quickly in the
common case -- confirmed empirically on at least one real dev host. It also
could never verify a candidate pid's ownership well enough to justify
`_kill_all_sandbox_processes()` SIGKILLing it.

Fixed via process-group (PGID) matching, and PGID matching ALONE: each
`exec()` call's underlying `unshare` invocation is started as its own new
process-group leader (see `_run_unshared()`), and that group id is recorded
into `_invocation_pgids`. `_live_pgid_matched_pids()` is the one shared
scan-and-match this all runs through -- it backs `get_live_pids()`,
`_has_pending_background_work()`, and (via `_kill_all_sandbox_processes()`)
actual teardown, all from the exact same /proc read. Reading another
process's process-group id (unlike its `/proc/<pid>/root`) needs no ptrace
permission at all, and PGID membership is a real, kernel-tracked
relationship established once at spawn time, immune to however much
unrelated churn a busy host generates, and
confirmed empirically to survive reparenting (a child that outlives its
exited parent keeps the same pgid) as well as to catch a child spawned
*after* the `exec()` call that backgrounded its parent already returned --
something a before/after diff limited to that one call's own window could
never see. It's also a relationship `_kill_all_sandbox_processes()` can
safely act on destructively via `os.killpg()`, since PGID membership is an
independently kernel-verified relationship for each candidate pid, not
merely inferred.

`get_live_pids()` cannot report how long an individual PID has been
running -- there is no per-PID capture timestamp to report one from --
so `pid_status_summary()` here lists matched PIDs without an elapsed-time
figure, unlike docker/podman's version. A per-PID timestamp would only
ever be approximately attributable to a specific PID's true spawn time
for any child discovered late, so this is a small, honest precision loss
in exchange for one mechanism that serves both purposes (fine-grained-
but-blind-to-later-children vs. coarse-but-complete) instead of needing
two.

WHEN A CGROUP MECHANISM IS ACTIVE (see `_chroot_cgroup.py`), none of the
PGID machinery above is used for tracking: `get_live_pids()` /
`_has_pending_background_work()` read the jail cgroup's members instead
(`_live_cgroup_pids()`). Membership is kernel-enforced and inherited by every
descendant, so `setsid()`/`setpgid()` daemons, double forks and reparented
orphans are all tracked, no host-wide /proc scan is needed, and the state
lives in the kernel -- a serialized copy of the backend sees the same
processes. The paragraphs below describe the fallback used on hosts with no
usable cgroup mechanism; the "accepted trade-off" and the "KNOWN, SEPARATE
LIMITATION" apply to that fallback only.

The accepted trade-off: a process that calls `setsid()`/`setpgid()` to
detach into its own new group -- a common, legitimate daemonizing idiom
(`nohup`, `setsid`, `disown`, many "daemonize" library patterns) --
escapes `_invocation_pgids` tracking entirely. Confirmed empirically:
`setsid sleep & echo $!` inside a tracked invocation produces a child with
its OWN distinct pgid, not the invocation's. Chroot sandboxes that spawn
genuinely daemonizing background work are simply not tracked past that
point -- accepted as out of scope for what this backend is for (filesystem
containment + independent per-agent installs, not adversarial isolation),
same as the broader "no persistent daemon" limitation above.

KNOWN, SEPARATE LIMITATION -- `_invocation_pgids` is a plain in-memory
attribute, so it does not survive if a caller explicitly serializes the
backend and executes it in another process. A background job spawned through
that detached copy is invisible to
`_has_pending_background_work()` when checked from the orchestrator's
copy, exactly the scenario `_ensure_started()`'s own docstring already
documents needing disk-based (not in-memory) ground truth for. Not yet
fixed -- would need persisting recorded PGIDs to disk, mirroring how
`_ensure_started()` treats `self._workspace.is_dir()` as ground truth,
rather than anything in this attribute.

GPU release itself does NOT need any of this: `stop()`/`destroy()` always
run their own kill step (`_kill_all_sandbox_processes()`) synchronously
BEFORE calling `release_gpu()`, and that ordering -- not a separate
"is it actually clear yet" check -- is the confirmation the sandbox has
exited (see `agresources.agResourcePool.release_gpu()`'s docstring). An
earlier version of this threaded an `is_clear` predicate through release_gpu()
for exactly that re-check; removed as redundant with the kill step that
already ran, for both this backend and the container one.

`/dev` has the identical mount restriction (devtmpfs bind-mounting is
refused for the same reason procfs is), so it is populated with individual
per-file bind mounts of the handful of device files most programs assume
exist (`null`, `zero`, `random`, `urandom`, `tty`, `full`), directly onto a
plain `mkdir`ed directory -- NOT an intermediate `tmpfs`. A tmpfs mount
inside a nested unprivileged user namespace gets `nodev` forced on it,
which then blocks opening ANY device special file bind-mounted underneath
it (confirmed empirically: a world-writable `/dev/null` bind-mounted into
a tmpfs still EACCES'd on open, but opened fine bind-mounted directly onto
a plain directory, which was never itself a fresh mount and so was never
nodev-flagged). Bind-mounting a single FILE doesn't cross the
whole-filesystem-instance boundary the devtmpfs restriction applies to.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import uuid as _uuid
from pathlib import Path
from typing import Callable

from ..configs.agconfig import DAEMON_UID_ALLOCATE, agconfig as agconfig_cls
from ..utils.agutil import (
    _ensure_owned_by_us,
    agency_package_dir as _agency_package_dir,
    agency_run_dir_name,
    agency_tmp_dir,
)
from . import _chroot_acl
from ._chroot_cgroup import CgroupDriver, parse_memory_bytes, select_cgroup_factory
from ._chroot_cpu_pinning import cpu_pin_planner, parse_cpu_list
from .base import (
    AgSandboxBackendFields,
    agsandbox_backend,
    run_with_unkillable_child_grace,
)
from .chroot_template import chroot_template_is_shareable
from .gpu_scope import every_gpu_device_path, gpu_device_paths

# Marks "no CPU set delivered yet" apart from a delivered None (no pinning).
_NOTHING_DELIVERED = object()

_chroot_available_cache: "bool | None" = None
_chroot_available_lock = threading.Lock()
# The invocation prefix chroot_available() found actually creates a user+
# mount namespace on this host -- plain ["unshare"] on most hosts, or
# ["rootlesskit", "--net=none", "unshare"] on ones where bare unshare is
# denied. Populated as a side effect of _probe_chroot_available() (see there
# for why rootlesskit is needed at all), under the same lock.
_chroot_unshare_prefix_cache: "list[str] | None" = None


def _engine_subuid_range() -> "tuple[int, int]":
    """The engine user's subuid range from /etc/subuid as (base, count).
    Returns (100000, 65536) as a harmless fallback when no entry exists
    (the supervisor's map write then fails loudly with exit 97)."""
    try:
        with open("/etc/subuid") as handle:
            for line in handle:
                name, base, count = line.split(":")
                if name == _engine_user_name():
                    return int(base), int(count)
    except (OSError, ValueError):
        pass
    return 100000, 65536


def _engine_user_name() -> str:
    try:
        import pwd

        return pwd.getpwuid(os.geteuid()).pw_name
    except (ImportError, KeyError):
        return ""


def chroot_host_requirements(daemon_uid_requested: bool = False) -> "list[str]":
    """The chroot backend's missing host-side requirements.

    Every entry names one host-level tool or privilege the backend needs
    outside the jail, so a fleet never starts into a mid-run failure:

    - unshare + pivot_root: the namespace and jail entry binaries.
    - chroot: builds the filesystem template.
    - debootstrap: builds the one-time shared filesystem template.
    - passwordless sudo: the engine's root access for the template build,
      the per-agent chown and ACL grants, and the teardown/checkpoint fallbacks.
    - setfacl, nsenter and setpriv: required ONLY when a per-agent daemon uid is
      configured -- the ACL grants and the jail launch under that uid.
    """
    required = ["unshare", "pivot_root", "chroot", "debootstrap"]
    if daemon_uid_requested:
        required += ["setfacl", "nsenter", "setpriv"]
    path = os.environ.get("PATH", os.defpath) + ":/usr/sbin:/sbin"
    missing = [tool for tool in required if shutil.which(tool, path=path) is None]
    if not missing:
        # only a live probe settles usability, not presence
        if not chroot_available():
            missing.append("unshare/chroot (user namespaces not usable)")
    # passwordless sudo: sudo -n true is the direct test
    if subprocess.run(["sudo", "-n", "true"], capture_output=True, timeout=30).returncode != 0:
        missing.append("passwordless sudo")
    return missing


def chroot_available() -> bool:
    """True if unprivileged user namespaces + chroot are usable on this
    host, cached for the process lifetime. Checks the sysctl gate (when
    present) plus a live `unshare --user --map-root-user` probe, since
    AppArmor/seccomp can block user namespaces even when the sysctl
    allows them."""
    global _chroot_available_cache
    if _chroot_available_cache is not None:
        return _chroot_available_cache
    with _chroot_available_lock:
        if _chroot_available_cache is None:
            _chroot_available_cache = _probe_chroot_available()
        return _chroot_available_cache


def _unshare_prefix_candidates() -> "list[list[str]]":
    """Candidate prefixes for creating an unprivileged user+mount namespace,
    tried in order: plain `unshare` first, then `rootlesskit`-wrapped for
    distros that deny CLONE_NEWUSER to unconfined binaries but exempt
    rootlesskit's own AppArmor profile."""
    candidates = [["unshare"]]
    if shutil.which("rootlesskit") is not None:
        candidates.append(["rootlesskit", "--net=none", "unshare"])
    return candidates


def _probe_chroot_available() -> bool:
    global _chroot_unshare_prefix_cache
    if shutil.which("unshare") is None or shutil.which("chroot") is None:
        return False
    try:
        sysctl_path = Path("/proc/sys/kernel/unprivileged_userns_clone")
        if sysctl_path.exists() and sysctl_path.read_text().strip() == "0":
            return False
    except OSError:
        # Ignore sysctl read errors and fall back to the live probe(s)
        # below, which are the authoritative capability check.
        pass
    for prefix in _unshare_prefix_candidates():
        try:
            proc = subprocess.run(
                [*prefix, "--user", "--map-root-user", "--mount", "true"],
                capture_output=True,
                timeout=agconfig_cls().sandbox.inspect_timeout_s,
            )
        except Exception as _e:
            # This candidate prefix isn't usable (missing binary, exec
            # failure, timeout) -- try the next one rather than treating a
            # single candidate's failure as fatal to capability detection.
            # Runs at most once per candidate, cached after the first
            # success, so this print is not a per-call cost.
            # DATACOLLECTOR: append -- process-level (runs before any agname exists), routine candidate-probe failure.
            print(f"[agsandbox_backend] chroot capability probe {prefix} failed: {_e}")
            continue
        if proc.returncode == 0:
            _chroot_unshare_prefix_cache = prefix
            return True
    return False


def _chroot_unshare_prefix() -> "list[str]":
    """The unshare prefix that actually works on this host, as found by
    `chroot_available()` (called here to guarantee the cache is populated)."""
    chroot_available()
    return _chroot_unshare_prefix_cache or ["unshare"]


# Under agency_tmp_dir()'s per-run directory, not tempfile.gettempdir():
# gettempdir() honours $TMPDIR, which is exactly the aggressive-cleanup-sweep
# hazard agency_tmp_dir() is deliberately hardcoded to avoid (see its
# docstring) -- a chroot jail is as live as a UDS socket and just as
# unsafe to have swept out from under a running sandbox.
#
# AGENCY_SANDBOX_JAIL_ROOT relocates ONLY this state (jails, snapshots, overlay
# probes) to another filesystem -- e.g. a large persistent volume -- while the
# gateway sockets and the filesystem template stay under agency_tmp_dir() on a
# short local path (a Unix socket path must fit UDS_SUN_PATH_MAX, which a deep
# persistent-volume path cannot). The override is still run-scoped: the per-run
# directory name is appended, so concurrent runs never share jail state, and a
# fleet's cleanup stays one directory removal. The gateway/scratch/config homes
# keep their sweep-safe local location regardless.
# AGENCY_CHROOT_STATE_ROOT is the former name, still honored (deprecated).
def _chroot_state_root() -> Path:
    override = os.environ.get("AGENCY_SANDBOX_JAIL_ROOT") or os.environ.get(
        "AGENCY_CHROOT_STATE_ROOT"
    )
    if not override:
        return agency_tmp_dir() / agency_run_dir_name() / "sandboxes"
    root = (Path(override) / agency_run_dir_name() / "sandboxes").resolve()
    root.mkdir(parents=True, exist_ok=True)
    _ensure_owned_by_us(root)
    return root


_CHROOT_STATE_ROOT = _chroot_state_root()
_CHROOT_JAILS_DIR = _CHROOT_STATE_ROOT / "jails"
_CHROOT_SNAPSHOTS_DIR = _CHROOT_STATE_ROOT / "snapshots"

# Host trees that receive no per-agent ACL grant: a mount of exactly such a path is
# not granted, and a grant on an enclosing tree skips it. A separate mount of a path
# below it is still granted. The agent reads an exempt tree through its own modes.
GRANT_EXEMPT_DEFAULTS: "list[str]" = [
    str(_agency_package_dir()),
]


def _grant_exempt_prefixes(agconfig: "agconfig_cls | None") -> "list[str]":
    """The absolute host paths exempt from ACL grants: the defaults plus the sandbox
    config's chroot_grant_exempt_paths, resolved and de-duplicated."""
    raw = list(GRANT_EXEMPT_DEFAULTS)
    if agconfig is not None:
        raw.extend(agconfig.sandbox.chroot_grant_exempt_paths)
    resolved: "list[str]" = []
    for entry in raw:
        path = str(Path(entry).expanduser().resolve())
        if path not in resolved:
            resolved.append(path)
    return resolved


def _is_grant_exempt(path: "str | Path", exempt: "list[str]") -> bool:
    return str(Path(path).expanduser().resolve()) in exempt


# /dev cannot be bind-mounted as a whole directory (devtmpfs bind-mounting
# is refused from a nested unprivileged user namespace -- see module
# docstring), so the jail gets individual per-file bind mounts of just these
# device files instead, directly on a plain mkdir'd directory (NOT a tmpfs --
# see module docstring for why that would break device access). Read-write,
# unscoped (see module docstring), matching what most programs assume
# /dev/null, /dev/urandom etc. to be.
_CHROOT_DEV_FILES = ("null", "zero", "random", "urandom", "tty", "full")

_MAX_JAIL_SYMLINK_HOPS = 40


def _layered_symlink_target(layers: "tuple[Path, ...]", relative: "list[str]") -> "str | None":
    """The target of *relative* if the topmost layer holding it holds a symlink."""
    for layer in layers:
        entry = layer.joinpath(*relative)
        if entry.is_symlink():
            return os.readlink(entry)
        if os.path.lexists(entry):
            return None
    return None


def _jail_host_path(
    root: Path, container_path: str, layers: "tuple[Path, ...] | None" = None
) -> str:
    """Host path of *container_path* as the jail itself resolves it: a symlink
    inside the jail (an absolute `/var/run -> /run`, say) is followed from the
    jail's root, not the host's.

    A jail's root is only assembled inside its namespace when it is an overlay, so
    its host-side *layers* (upper first) are searched in order instead of *root*."""
    layers = (root,) if layers is None else layers
    pending = [part for part in container_path.split("/") if part]
    resolved: "list[str]" = []
    hops = 0
    while pending:
        part = pending.pop(0)
        if part == ".":
            continue
        if part == "..":
            if resolved:
                resolved.pop()
            continue
        target = (
            _layered_symlink_target(layers, [*resolved, part])
            if hops < _MAX_JAIL_SYMLINK_HOPS
            else None
        )
        if target is not None:
            hops += 1
            if target.startswith("/"):
                resolved = []
            pending = [p for p in target.split("/") if p] + pending
            continue
        resolved.append(part)
    return str(root.joinpath(*resolved))


# What the overlay mount options probe found for this host, wrapped so a
# "not usable" answer (None) is cached too.
_overlay_options_cache: "tuple[str | None] | None" = None
_overlay_options_lock = threading.Lock()
# Tried in order. userxattr is required for an unprivileged mount on newer kernels
# and unknown to older ones; index=off lets every exec mount the one upper layer.
_OVERLAY_OPTION_CANDIDATES = ("userxattr,index=off", "index=off")


def _overlay_path_is_mountable(path: "Path | str") -> bool:
    """Whether *path* can appear in overlay mount options, which have no escaping."""
    return not any(char in str(path) for char in ",:\\")


def _engine_sudo(*command: str, timeout: int = 120) -> "subprocess.CompletedProcess[str]":
    """Run one filesystem command as root through passwordless sudo. Used by
    the engine-side jail operations that must operate on trees owned by a
    per-agent daemon uid (the whole jail directory is agent-owned when
    agconfig.sandbox.daemon_uid is set): removals of agent-owned files,
    ownership-preserving copies, and the ownership handover itself."""
    return subprocess.run(["sudo", "-n", *command], capture_output=True, text=True, timeout=timeout)


def _remove_jail_directory(jail_dir: Path) -> None:
    """Delete a jail's directory, including an overlay work directory, whose own
    inner directory is created with mode 0 and cannot be listed. With a
    per-agent daemon uid the tree is agent-owned, so the engine-side removal
    falls back to sudo when the plain rmtree cannot."""
    overlay_work = jail_dir / "work" / "work"
    if overlay_work.is_dir():
        try:
            overlay_work.chmod(0o700)
        except OSError:
            _engine_sudo("chmod", "0700", str(overlay_work))
    shutil.rmtree(jail_dir, ignore_errors=True)
    if jail_dir.exists():
        # agent-owned files: the engine could not remove them as itself
        result = _engine_sudo("rm", "-rf", "--", str(jail_dir))
        if result.returncode != 0 and jail_dir.exists():
            print(
                f"[agsandbox_backend] WARNING: sudo removal of {jail_dir} failed: "
                f"{result.stderr.strip()[:200]}",
                file=__import__("sys").stderr,
            )


def _remove_directory_agent_owned(path: Path) -> None:
    """Delete a directory that a per-agent daemon uid may own (the live
    workspace under the engine uid, or an agent-owned workspace relocated by
    AGENCY_SANDBOX_WORKSPACE_ROOT): plain rmtree first, sudo fallback."""
    shutil.rmtree(path, ignore_errors=True)
    if path.exists():
        result = _engine_sudo("rm", "-rf", "--", str(path))
        if result.returncode != 0 and path.exists():
            print(
                f"[agsandbox_backend] WARNING: sudo removal of {path} failed: "
                f"{result.stderr.strip()[:200]}",
                file=__import__("sys").stderr,
            )


def _copy_tree_preserving_owner(source: Path, destination: Path) -> None:
    """cp -a one directory tree (ownership and modes preserved), falling back
    to sudo when the source is agent-owned and the engine cannot read every
    file as itself. Used by the checkpoint commit and image tag paths."""
    result = subprocess.run(
        ["cp", "-a", "--reflink=auto", str(source), str(destination)],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return
    _engine_sudo("rm", "-rf", "--", str(destination), timeout=600)
    sudo_result = _engine_sudo(
        "cp", "-a", "--reflink=auto", str(source), str(destination), timeout=600
    )
    if sudo_result.returncode != 0:
        raise RuntimeError(
            f"could not copy {source} to {destination}: {sudo_result.stderr.strip()[:200]}"
        )


def _copy_filesystem_template(template: Path, root: Path) -> None:
    """Fill the jail's *root* with a full copy of *template* by streaming a
    tar pipe: one sequential pass over the shared template's files instead of
    a per-file tree walk, so many concurrent jail copies do not each churn
    through the same directory metadata. Preserves what ``cp -a`` would
    (modes via ``-p``, timestamps, symlinks, hard links); ``--no-same-owner``
    is exact rather than a downgrade, because the template is already chowned
    to the sandbox user (see `chroot_template._make_template_shareable`).
    ``set -o pipefail`` so a failure of the reading tar is an error too."""
    stream = (
        "set -o pipefail; "
        f"tar -C {shlex.quote(str(template))} --numeric-owner -cf - ."
        f" | tar -C {shlex.quote(str(root))} --numeric-owner --no-same-owner -xpf -"
    )
    result = subprocess.run(["bash", "-c", stream], capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"tar-stream copy of the filesystem template {template} into {root} "
            f"failed (exit {result.returncode}): "
            f"{result.stderr.decode('utf-8', errors='replace')[-2000:]}"
        )


def _probe_overlay_mount_options() -> "str | None":
    """The overlay options that mount and copy a directory up in this host's jail
    namespaces, or None when none does."""
    if not chroot_available():
        return None
    probe = _CHROOT_STATE_ROOT / f"overlay_probe-{_uuid.uuid4().hex[:8]}"
    if not _overlay_path_is_mountable(probe):
        return None
    try:
        for name in ("lower/dir", "upper", "work", "merged"):
            (probe / name).mkdir(parents=True)
        (probe / "lower" / "dir" / "kept").write_text("x")
        for options in _OVERLAY_OPTION_CANDIDATES:
            layers = f"lowerdir={probe}/lower,upperdir={probe}/upper,workdir={probe}/work,{options}"
            script = (
                f"mount -t overlay overlay -o {shlex.quote(layers)} {probe}/merged && "
                f"touch {probe}/merged/dir/new && rm {probe}/merged/dir/kept"
            )
            proc = subprocess.run(
                [*_chroot_unshare_prefix(), "--user", "--map-root-user", "--mount"]
                + ["--", "sh", "-c", script],
                capture_output=True,
                timeout=agconfig_cls().sandbox.inspect_timeout_s,
            )
            if proc.returncode == 0:
                return options
        return None
    except Exception as e:
        print(f"[agsandbox_backend] chroot overlay probe failed: {e}")
        return None
    finally:
        _remove_jail_directory(probe)


def _overlay_mount_options() -> "str | None":
    """The overlay options usable for jails on this host, probed once per process."""
    global _overlay_options_cache
    with _overlay_options_lock:
        if _overlay_options_cache is None:
            _overlay_options_cache = (_probe_overlay_mount_options(),)
        return _overlay_options_cache[0]


def _sanitize_tag(tag: str) -> str:
    """Turn a checkpoint tag (e.g. "agency/lifecycle-name") into a single
    filesystem-safe path segment for use under _CHROOT_SNAPSHOTS_DIR."""
    return tag.replace("/", "__").replace(":", "__")


# A jailed command starts from this environment alone: no host variable reaches it.
# Config env_vars are exported on top of it.
_JAIL_ENVIRONMENT = (
    "env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/root TERM=xterm"
)


# A command reaches the jail's shell on an inherited descriptor, so it is never quoted or
# passed as an argument, and reading it takes no permission on any file.
_LOAD_COMMAND = '__agency_command=$(cat <&9); exec 9<&-; eval "$__agency_command"'


def _command_on_descriptor(command: str) -> str:
    end = f"AGENCY_COMMAND_{_uuid.uuid4().hex}"
    return f"exec 9<<'{end}'\n{command}\n{end}"


def _write_launch_script(script: str) -> str:
    """Put *script* in a file of the engine's own, outside every jail: it runs with the
    engine's identity, so no jail may be able to change it."""
    directory = _CHROOT_STATE_ROOT / "launch_scripts"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    descriptor, path = tempfile.mkstemp(dir=directory)
    with os.fdopen(descriptor, "w") as handle:
        handle.write(script)
    return path


def _launched_processes(launcher: int) -> "list[int]":
    """The live processes of one launch: the members of the launcher's session and its
    descendants. Empty unless *launcher* is a child of this process."""
    table: "dict[int, tuple[int, int, str]]" = {}
    for entry in Path("/proc").glob("[0-9]*"):
        try:
            fields = (entry / "stat").read_text().rpartition(")")[2].split()
        except OSError:
            continue
        table[int(entry.name)] = (int(fields[1]), int(fields[3]), fields[0])
    if table.get(launcher, (None,))[0] != os.getpid():
        return []
    found = {pid for pid, (_, session, _state) in table.items() if session == launcher}
    while True:
        more = {pid for pid, (parent, _, _state) in table.items() if parent in found} - found
        if not more:
            break
        found |= more
    return [pid for pid in found if table[pid][2] != "Z"]


def _kill_launched_processes(launcher: int, *, as_root: bool) -> None:
    """SIGKILL every process of one launch, as root when they run under other uids."""
    pids = _launched_processes(launcher)
    attempts = 0
    while pids and attempts < 5:  # a process may fork while the others are being killed
        attempts += 1
        if as_root:
            subprocess.run(
                ["sudo", "-n", "kill", "-KILL", *map(str, pids)], capture_output=True, timeout=30
            )
        else:
            for pid in pids:
                try:
                    os.kill(pid, 9)
                except (ProcessLookupError, PermissionError):
                    pass
        pids = _launched_processes(launcher)


class _ChrootBackend(agsandbox_backend):
    """Manages a single chroot jail for one agent.

    All filesystem operations run inside a fresh
    ``unshare --user --map-root-user --mount`` + ``chroot`` invocation per
    call (see ``_chroot_unshare_prefix()`` for the ``rootlesskit`` fallback
    some hosts need to make that ``unshare`` call succeed at all) -- there is
    no long-lived daemon process to exec into (unlike docker/podman), so
    "starting" a sandbox is just making sure its jail
    directory exists on disk; the directory itself is the persistent state.
    """

    IMAGE_KIND = "chroot"

    # Host /proc is shared with every other process on the machine. Adopting
    # newly discovered non-baseline PIDs in get_live_pids() would let an
    # unrelated long-lived host process latch into _watched_pids and stall
    # skill wait / GPU release. Only BGPIDS from our own exec() may watch.
    _adopt_unwatched_live_pids = False

    def __init__(
        self,
        agname: str,
        *,
        name: str,
        checkpoint_image: "str | None",
        mounts: "dict[str, tuple[str, str, str]]",
        agconfig: "agconfig_cls | None",
    ) -> None:
        self._agname = agname
        self._real_gpu_ids: list[int] = []
        self._virtual_gpu_count_requested: int = 0
        self._real_gpu_acquire_fn = None
        self._real_gpu_release_fn = None
        self._real_gpu_holders: set[str] = set()
        self._real_gpu_lock = threading.RLock()
        self._limits_lock = threading.RLock()
        self._real_gpu_idle_thread: "threading.Thread | None" = None
        self._cpu_acquired: float = 0.0
        self._memory_acquired_mb: int = 0
        # Never populated -- chroot tracks background work purely via
        # _invocation_pgids (see module docstring). Kept only because
        # agsandbox_backend.exec()'s shared BGPIDS-marker handling and
        # release_daemon() reference self._watched_pids unconditionally.
        self._watched_pids: dict[int, float] = {}
        self._daemon_pids: set[int] = set()
        self._ptrace_managed_pids: set[int] = set()  # see ingest_ptrace_pids() in base.py
        # Read by shared base-class code; None means no baseline was captured,
        # which is always the case here (tracking is by process group).
        self._baseline_pids: "set[int] | None" = None
        self._started = False
        # Process-group ids captured from _exec_with_pid_tracking()'s own
        # invocations (see _run_unshared()) -- backs _has_pending_background_work()
        # and _kill_all_sandbox_processes(). See this module's docstring for
        # the full rationale, the accepted setsid/daemonizing blind spot,
        # and the separate cross-process (worker) limitation.
        self._invocation_pgids: set[int] = set()
        self._destroyed = False
        self._cgroup: "CgroupDriver | None" = None
        # Idle limits are applied once per jail, not whenever a driver object
        # is (re)created -- a serialized copy re-attaching to the jail's
        # existing cgroup must not reset limits acquire_cpu_mem() raised.
        self._cgroup_limits_applied = False
        self._cgroup_lock = threading.Lock()
        # Where no cgroup CPU controller exists the CPU limit is applied by pinning; the
        # sink delivers the pinned CPUs to the jail's daemon (see set_cpu_pin_sink()).
        self._cpu_limit: "float | None" = None
        self._cpu_limit_requested = False
        self._cpu_pin_sink = None
        self._cpu_pin_delivered: "object" = _NOTHING_DELIVERED
        self._cpu_pin_lock = threading.Lock()
        # Where no cgroup memory controller exists the memory limit is applied as a
        # per-task RLIMIT_AS cap in the traced trees (see set_memory_cap_sink()).
        self._memory_limit: "str | None" = None
        self._memory_limit_requested = False
        self._memory_cap_sink: "Callable[[int | None], None] | None" = None
        self._memory_cap_delivered: "int | None | object" = _NOTHING_DELIVERED
        self._checkpoint_image: str | None = checkpoint_image
        self._agconfig = agconfig if agconfig is not None else agconfig_cls()
        self._validate_config(self._agconfig)
        # Per-agent sandbox uid, on by default: when the config leaves daemon_uid at
        # DAEMON_UID_ALLOCATE, this jail gets its own subuid, released in destroy().
        # The config is left unchanged so that a clone of it allocates its own uid.
        self._daemon_uid_allocated: "int | None" = None
        self._daemon_uid: "int | None" = None
        self._grants_applied = False
        self._uid_is_automatic = False
        configured = self._agconfig.sandbox.daemon_uid
        if configured is DAEMON_UID_ALLOCATE:
            try:
                from ..utils.subuid import allocate as _subuid_allocate

                # keyed by the jail's name: every object for one jail gets the same uid
                self._daemon_uid_allocated = _subuid_allocate(owner=name)
                self._daemon_uid = self._daemon_uid_allocated
                self._uid_is_automatic = True
            except Exception as _e:
                print(
                    f"[agsandbox_backend] WARNING: per-agent sandbox uid allocation "
                    f"failed for {name}; running at the engine uid: {_e}",
                    file=sys.stderr,
                    flush=True,
                )
        else:
            self._daemon_uid = configured
        self._name = name
        self._mounts = mounts
        self._jail_dir = _CHROOT_JAILS_DIR / name
        # The chroot's root: a full copy, or an empty mount point the overlay is
        # mounted onto inside each exec's namespace.
        self._root = self._jail_dir / "root"
        # The workspace is a PLAIN HOST DIRECTORY bind-mounted onto the jail's
        # /workspace (see _setup_lines) — it does not need to sit inside the jail
        # dir. AGENCY_SANDBOX_WORKSPACE_ROOT relocates it to another filesystem
        # (e.g. a large persistent volume), so everything a jailed process writes
        # under /workspace consumes that filesystem instead of the small local
        # one holding the jails; the jail root/overlay stay local (fast template
        # mounts). Overrides are run-scoped: the per-run directory is appended.
        self._workspace = self._workspace_path()
        self._overlay_upper = self._jail_dir / "upper"
        self._overlay_work = self._jail_dir / "work"
        # Present exactly when the jail's root is an overlay; holds its mount options.
        self._overlay_options_file = self._jail_dir / "overlay_mount_options"
        from .chroot_template import start_chroot_template_build

        start_chroot_template_build()

    def __getstate__(self) -> dict:
        # The cgroup driver and its lock are process-local; a re-created copy
        # re-attaches to the jail's existing cgroup lazily on first use.
        state = super().__getstate__()
        state["_cgroup"] = None
        state.pop("_cgroup_lock", None)
        state.pop("_cpu_pin_lock", None)
        state["_cpu_pin_sink"] = None
        state["_cpu_pin_delivered"] = _NOTHING_DELIVERED
        state["_memory_cap_sink"] = None
        state["_memory_cap_delivered"] = _NOTHING_DELIVERED
        return state

    def __setstate__(self, state: dict) -> None:
        super().__setstate__(state)
        self._cgroup_lock = threading.Lock()
        self._cpu_pin_lock = threading.Lock()
        self._memory_cap_sink = None
        self._memory_cap_delivered = _NOTHING_DELIVERED

    @property
    def daemon_uid(self) -> "int | None":
        """The host uid this jail's processes run under; None for the engine uid."""
        return self._daemon_uid

    def prepare_daemon_log_file(self, path: "Path") -> None:
        """As the base class; under its own uid the jail alone is granted the log."""
        if self._daemon_uid is None:
            super().prepare_daemon_log_file(path)
            return
        path.chmod(0o600)
        _chroot_acl.grant_path(path, self._daemon_uid, "rw")

    def allow_sandbox_access(self, path: "str | Path", perms: str) -> None:
        """Give this jail's uid *perms* on one host file; no-op at the engine uid."""
        if self._daemon_uid is not None:
            _chroot_acl.grant_path(path, self._daemon_uid, perms)

    def _uid_was_released(self) -> bool:
        """Whether another object for this jail already released the allocated uid, which
        may belong to a different sandbox by now."""
        if self._daemon_uid_allocated is None:
            return False
        from ..utils.subuid import holds

        return not holds(self._daemon_uid_allocated, self._name)

    def _claim_uid_again(self) -> None:
        """Take a uid for this jail again if the one it had was released by a destroy()."""
        if not self._uid_is_automatic:
            return
        from ..utils.subuid import allocate, holds

        if self._daemon_uid is not None and holds(self._daemon_uid, self._name):
            return
        self._daemon_uid = self._daemon_uid_allocated = allocate(owner=self._name)
        self._grants_applied = False

    def _grant_mounts(self) -> None:
        """Give this jail's uid access to each configured mount: read-write mounts rwX,
        read-only mounts rX, and the shared log directory traversal only."""
        uid = self._daemon_uid
        if uid is None or self._grants_applied:
            return
        exempt = _grant_exempt_prefixes(self._agconfig)
        if self._daemon_uid_allocated is not None:
            from ..utils.subuid import record_granted_paths

            # recorded first, so that a partly applied grant is also removed
            record_granted_paths(
                uid, self._name, [(str(h), m) for h, _c, m in self._mounts.values()]
            )
        for name, (host, _container, mode) in self._mounts.items():
            Path(host).mkdir(parents=True, exist_ok=True)
            if _is_grant_exempt(host, exempt):
                continue
            if name == "_agency_logs":
                _chroot_acl.grant_path(host, uid, "--x")
                continue
            if mode == "ro":
                _chroot_acl.grant_tree(host, {uid: "rX"}, {uid: "rX"}, exempt)
            else:
                # the engine entry covers files that the agent creates
                _chroot_acl.grant_tree(
                    host, {uid: "rwX"}, {uid: "rwX", os.geteuid(): "rwX"}, exempt
                )
        self._grants_applied = True

    def _revoke_mounts(self) -> None:
        """Remove this jail's uid from its mounts, and hand the files that the uid created
        there back to the engine user."""
        uid = self._daemon_uid
        if uid is None:
            return
        granted: "set[tuple[str, str]]" = set()
        if self._grants_applied:
            granted = {(str(host), mode) for host, _container, mode in self._mounts.values()}
        if self._daemon_uid_allocated is not None:
            from ..utils.subuid import granted_paths

            granted |= set(granted_paths(uid, self._name))
        exempt = _grant_exempt_prefixes(self._agconfig)
        for host, mode in sorted(granted):
            if not Path(host).exists() or _is_grant_exempt(host, exempt):
                continue
            _chroot_acl.revoke_tree(host, uid, exempt)
            if mode != "ro":
                _chroot_acl.return_ownership(host, uid, os.geteuid(), os.getegid())
        self._grants_applied = False

    def _hand_private_trees_to_agent(self) -> None:
        """Make this jail's uid the owner of the jail directory and the workspace, with an
        ACL entry for the engine user; other users get no access to either tree."""
        uid = self._daemon_uid
        if uid is None:
            return
        # the workspace may live outside the jail dir (AGENCY_SANDBOX_WORKSPACE_ROOT)
        trees = [str(self._jail_dir), str(self._workspace)]
        # listed before the chown: the engine cannot look inside the trees again until
        # it has its ACL entry
        roots = [str(p) for p in (self._root, self._overlay_upper) if p.is_dir()]
        result = _engine_sudo("chown", "-R", f"{uid}:{uid}", *trees, timeout=600)
        if result.returncode != 0:
            raise RuntimeError(
                f"could not chown the jail directory and workspace to uid {uid}: "
                f"{result.stderr.strip()[:200]}"
            )
        # modes before the grant: a later chmod would narrow the ACL mask
        for mode, paths in (("0750", trees), ("0755", roots)):
            result = _engine_sudo("chmod", mode, *paths)
            if result.returncode != 0:
                raise RuntimeError(f"could not chmod {paths}: {result.stderr.strip()[:200]}")
        entries = {uid: "rwX", os.geteuid(): "rwX"}
        exempt = _grant_exempt_prefixes(self._agconfig)
        for tree in trees:
            if not _is_grant_exempt(tree, exempt):
                _chroot_acl.grant_tree(tree, entries, entries, exempt)

    def _cgroup_driver(self) -> "CgroupDriver | None":
        """This jail's cgroup, created (with the idle limits the container
        backends apply at creation) on first use; None when no mechanism is
        usable or the jail was destroyed."""
        with self._cgroup_lock:
            if self._cgroup is None and not self._destroyed:
                factory = select_cgroup_factory()
                if factory is None:
                    return None
                try:
                    driver = factory.for_jail(self._name)
                    if not self._cgroup_limits_applied:
                        res = self._agconfig.resources
                        driver.set_limits(cpus=res.effective_idle_cpus(), memory=res.idle_memory)
                        driver.set_cpuset(
                            self._agconfig.sandbox.cpuset_cpus, self._agconfig.sandbox.cpuset_mems
                        )
                        self._cgroup_limits_applied = True
                except Exception as _e:
                    print(
                        f"[agsandbox_backend] WARNING: cgroup setup failed for {self._name}; "
                        f"running without CPU/memory limits: {_e}"
                    )
                    return None
                self._cgroup = driver
            return self._cgroup

    def change_config(self, agconfig: "agconfig_cls | None") -> None:
        self._agconfig = agconfig if agconfig is not None else agconfig_cls()
        self._validate_config(self._agconfig)

    def get_config_copy(self) -> "agconfig_cls":
        return self._agconfig.clone()

    def _lifecycle_tag(self) -> str:
        return f"agency/lifecycle-{self._name}".lower()

    def _own_host_pids(self) -> "set[int]":
        """Chroot processes run directly on the host (no PID namespace) --
        same underlying scan as get_live_pids()."""
        return self.get_live_pids()

    def get_live_pids(self) -> "set[int]":
        """Every live process belonging to this jail: its cgroup's members
        when a cgroup mechanism is active (see `_live_cgroup_pids()`), else
        every PID sharing one of its tracked `_invocation_pgids` (see module
        docstring)."""
        cgroup = self._cgroup_driver()
        if cgroup is not None:
            return self._live_cgroup_pids(cgroup)
        return self._live_pgid_matched_pids()

    def pid_status_summary(self) -> str:
        """Same purpose as `agsandbox_backend.pid_status_summary()`, but
        without a per-PID elapsed-time figure (no per-PID capture
        timestamp here). Never needs the base version's "not individually
        trackable" fallback, since get_live_pids()/
        _has_pending_background_work() share one scan."""
        live = self.get_live_pids()
        if not live:
            return "no background processes running"
        return ", ".join(f"PID {pid}" for pid in sorted(live))

    def _has_pending_background_work(self) -> bool:
        """Whether any tracked process is still running (see the base
        class's docstring for why `_watched_pids` alone isn't safe here)."""
        return bool(self.get_live_pids())

    @staticmethod
    def _cgroup_proc_info(pids: "set[int]") -> "dict[int, tuple[int, str]]":
        """``{pid: (ppid, state)}`` for *pids*, read straight from the host's
        /proc (no subprocess, no host-wide scan). Processes that exit while
        being read are simply absent."""
        info: "dict[int, tuple[int, str]]" = {}
        for pid in pids:
            try:
                raw = Path(f"/proc/{pid}/stat").read_text()
            except OSError:
                continue
            # "pid (comm) state ppid ..." -- comm may itself contain ")".
            fields = raw.rpartition(")")[2].split()
            if len(fields) >= 2:
                try:
                    info[pid] = (int(fields[1]), fields[0])
                except ValueError:
                    continue
        return info

    def _live_cgroup_pids(self, cgroup: "CgroupDriver") -> "set[int]":
        """Live, non-released members of the jail's cgroup.

        Kernel-enforced membership replaces process-group matching: every
        descendant of a jailed command inherits its cgroup, so there is no
        way to leave it by `setsid()`/`setpgid()`, double-forking or
        reparenting, and no host-wide /proc scan is needed. It also lives in
        the kernel rather than in this object, so a serialized copy of the
        backend (e.g. in a worker process) sees the same processes. Zombies
        are excluded; explicitly released daemons and their descendants (by
        parent links among members) are too."""
        info = self._cgroup_proc_info(cgroup.pids())
        daemons = set(self._daemon_pids)
        changed = True
        while changed:
            changed = False
            for pid, (ppid, _) in info.items():
                if pid not in daemons and ppid in daemons:
                    daemons.add(pid)
                    changed = True
        return {pid for pid, (_, state) in info.items() if state != "Z" and pid not in daemons}

    def release_daemon(self, pid: int) -> None:
        """As the base class, but also release every process of the jail
        already descended from *pid*: once an intermediate parent exits, a
        grandchild is reparented to init and the parent links the live-pid
        scan relies on are gone, so they are captured now."""
        super().release_daemon(pid)
        cgroup = self._cgroup
        if cgroup is not None:
            info = self._cgroup_proc_info(cgroup.pids())
            released = {pid}
            changed = True
            while changed:
                changed = False
                for child, (ppid, _) in info.items():
                    if child not in released and ppid in released:
                        released.add(child)
                        changed = True
            self._daemon_pids |= released

    def _live_pgid_matched_pids(self) -> "set[int]":
        """Every PID sharing one of this jail's tracked `_invocation_pgids`
        (see `_run_unshared()`/`_exec_with_pid_tracking()`) that's still
        alive, excluding explicitly-released daemons and their descendants
        (see `release_daemon()`) -- the one scan backing `get_live_pids()`,
        `_has_pending_background_work()`, and (via
        `_kill_all_sandbox_processes()`) actual teardown.

        PGID membership is a real, kernel-tracked relationship established
        once at spawn time and never renumbered, so it can't be confused
        with unrelated churn elsewhere on a busy shared host regardless of
        how much of it there is. It also matters for
        `_kill_all_sandbox_processes()`: a PGID match is a verified,
        kernel-checked relationship, safe to act on destructively via
        `os.killpg()` precisely because it doesn't depend on guessing a
        candidate pid's ownership.

        The accepted trade-off (see this module's docstring for the full
        rationale): a process that calls `setsid()`/`setpgid()` to detach
        into its own new group -- a common, legitimate daemonizing idiom
        (`nohup`, `setsid`, `disown`, many "daemonize" library patterns) --
        escapes this check entirely. Chosen deliberately over reverting to
        the baseline scan, which traded that same blind spot for a *worse*
        one: systematically treating a busy host as never-clear, which
        would defeat the whole point of `_has_pending_background_work()`
        resolving quickly in the common case.

        Also prunes `_invocation_pgids` of any group confirmed (by this
        same scan) to have no surviving members -- bounding it across a
        long sandbox lifetime. Safe to prune here: removing an entry we've
        just confirmed is dead cannot mistakenly adopt anything new, it
        only forgets something that's genuinely, permanently gone (a
        process group ceases to exist once its last member exits).
        """
        if not self._invocation_pgids:
            return set()
        # Pure shell builtins only (read/parameter-expansion/case) -- NOT
        # awk/cat per entry. Forking 2-3 subprocesses per /proc entry across
        # thousands of entries on a busy host was confirmed empirically to
        # take 8+ seconds, which defeats the purpose of a "quick safety
        # check": a short-lived process could exit before the scan even
        # reaches it. Reading /proc/<pid>/status line-by-line via the `read`
        # builtin and /proc/<pid>/stat via a single `read` (no subprocess at
        # all) is dramatically faster since nothing forks per entry.
        script = (
            "for __d in /proc/[0-9]*; do\n"
            '  [ -f "$__d/status" ] || continue\n'
            "  __p=${__d##*/}\n"
            "  __ppid=''\n"
            "  __st=''\n"
            "  while IFS= read -r __line; do\n"
            '    case "$__line" in\n'
            "      PPid:*) set -- ${__line#PPid:}; __ppid=$1 ;;\n"
            "      State:*) set -- ${__line#State:}; __st=$1 ;;\n"
            "    esac\n"
            '  done < "$__d/status"\n'
            '  IFS= read -r __statline < "$__d/stat" 2>/dev/null\n'
            "  __rest=${__statline##*\\)}\n"
            "  set -- $__rest\n"
            "  __pgid=$3\n"
            '  echo "$__p $__ppid $__pgid $__st"\n'
            "done"
        )
        output, _ = self._read_proc_table(script, timeout=self._agconfig.sandbox.inspect_timeout_s)

        proc_info: "dict[int, tuple[int, int, str]]" = {}
        for line in output.splitlines():
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                pid, ppid, pgid, state = int(parts[0]), int(parts[1]), int(parts[2]), parts[3]
            except ValueError:
                continue
            proc_info[pid] = (ppid, pgid, state)

        # Snapshot-local daemon-descendant propagation (never written back to
        # self._daemon_pids) so an explicitly-released daemon's later
        # children are also excluded.
        daemon_pids = set(self._daemon_pids)
        changed = True
        while changed:
            changed = False
            for pid, (ppid, _, _) in proc_info.items():
                if pid not in daemon_pids and ppid in daemon_pids:
                    daemon_pids.add(pid)
                    changed = True

        alive_pids: "set[int]" = set()
        alive_pgids: "set[int]" = set()
        for pid, (_, pgid, state) in proc_info.items():
            if pid in daemon_pids or state == "Z":
                continue
            if pgid in self._invocation_pgids:
                alive_pids.add(pid)
                alive_pgids.add(pgid)

        self._invocation_pgids = alive_pgids
        return alive_pids

    def _kill_all_sandbox_processes(self) -> None:
        """SIGKILL every process group in `_invocation_pgids` (safe to act
        on destructively per `_live_pgid_matched_pids()`'s docstring).
        Best-effort; called from `stop()`/`destroy()`/`restore()` before
        tearing down or overwriting the workspace. Reaches processes
        directly via `os.killpg()`, since chroot has no cgroup/namespace
        boundary to guarantee termination otherwise.

        With a per-agent daemon uid (agconfig.sandbox.daemon_uid) the engine
        has no signal permission over the jail's processes: the graceful path
        is the daemon's /shutdown socket RPC, and the root fallback is
        `sudo pkill -UID`. Both run here before killpg, which still works
        whenever the daemon runs at the engine uid."""
        import signal

        daemon_uid = self._daemon_uid
        if daemon_uid is not None and not self._uid_was_released():
            # 1. graceful: the daemon's own socket, then its SIGTERM path.
            handles = getattr(self, "_agency_harness_daemon_handles", {}) or {}
            for handle in handles.values():
                try:
                    handle.client(timeout_s=5.0).shutdown_daemon()
                except Exception as exc:
                    print(
                        f"[agsandbox_backend] WARNING: shutdown RPC to {self._name} daemon failed: {exc}"
                    )
            # 2. root fallback: SIGKILL everything of that uid (no-op when the
            # daemon already exited).
            subprocess.run(
                ["sudo", "-n", "pkill", "-KILL", "-u", str(daemon_uid)],
                capture_output=True,
                timeout=30,
            )
        for pgid in list(self._invocation_pgids):
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except Exception as _e:
                # DATACOLLECTOR: append, agname=self._name -- best-effort courtesy signal, low priority.
                print(
                    f"[agsandbox_backend] WARNING: failed to kill process group {pgid} in {self._name}: {_e}"
                )
        # The cgroup also catches setsid()/daemonized descendants that left
        # their process group.
        cgroup = self._cgroup_driver()
        if cgroup is not None:
            try:
                cgroup.kill()
            except Exception as _e:
                print(f"[agsandbox_backend] WARNING: cgroup kill failed for {self._name}: {_e}")

    def _ensure_started(self) -> None:
        """Create the jail's own filesystem on first use (restoring from
        `_checkpoint_image` if given); ground truth is the workspace's
        existence on disk, not a cached flag. The jail's system directories
        come from the shared filesystem template -- an overlay over it, or a
        full copy -- not host bind mounts, so the sandbox owns its tools and
        can write anywhere inside its root."""
        self._claim_uid_again()
        daemon_uid = self._daemon_uid
        if daemon_uid is not None and not getattr(self, "_host_requirements_checked", False):
            # fail the start with the full list instead of dying mid-run at the uid drop
            missing = chroot_host_requirements(daemon_uid_requested=True)
            self._host_requirements_checked = True
            if missing:
                raise RuntimeError(
                    f"the chroot sandbox backend is missing host requirements: "
                    f"{', '.join(missing)}. Install them before launching a fleet "
                    f"with per-agent sandbox uids."
                )
        # Materialize on a missing JAIL ROOT (the real ground truth for "the
        # jail has no filesystem"): the workspace alone is not it - a caller
        # may pre-create workspace mountpoints (a mount nested under
        # /workspace) before start, which used to skip the template copy and
        # left the jail root empty (bash missing).
        #
        # An overlay jail's merged root is a mountpoint that exists only
        # inside each exec's transient mount namespace: from the host the
        # directory is always empty between execs, so an empty root there
        # is NOT evidence of a missing filesystem. The overlay options file
        # distinguishes the two empty-root states: a missing file means no
        # filesystem was ever laid (materialize); a present file means the
        # template and the upper/work pair exist and the next exec mounts
        # them (skip). Re-materializing with the file present would wipe
        # the upper layer, discarding every earlier exec's writes. A
        # vanished workspace still materializes in both layouts: it is the
        # rm_container()/restore() contract (the workspace comes back from
        # the checkpoint).
        if self._overlay_options_file.is_file() and self._workspace.is_dir():
            pass
        elif (
            not self._workspace.is_dir()
            or not self._root.is_dir()
            or not any(self._root.iterdir() if self._root.is_dir() else [])
        ):
            self._materialize_workspace(self._checkpoint_image)
        self._grant_mounts()

    def _overlay_options_for(self, template: Path) -> "str | None":
        """The mount options for a jail overlay over *template*, or None when this
        host or this template cannot be shared and the jail must hold a copy."""
        if self._agconfig.sandbox.chroot_copy_filesystem_template:
            return None
        options = _overlay_mount_options()
        if options is None or not chroot_template_is_shareable(template):
            return None
        paths = (template, self._overlay_upper, self._overlay_work, self._root)
        if not all(_overlay_path_is_mountable(path) for path in paths):
            return None
        return (
            f"lowerdir={template},upperdir={self._overlay_upper},"
            f"workdir={self._overlay_work},{options}"
        )

    def _jail_overlay_options(self) -> "str | None":
        """The mount options of this jail's overlay root; None when its root is a copy."""
        try:
            return self._overlay_options_file.read_text().strip() or None
        except OSError:
            return None

    def _jail_layers(self, overlay_options: "str | None") -> "tuple[Path, ...] | None":
        """The host-side directories a jail's root is assembled from, upper first."""
        if overlay_options is None:
            return None
        (lower,) = [
            Path(option.removeprefix("lowerdir="))
            for option in overlay_options.split(",")
            if option.startswith("lowerdir=")
        ]
        return (self._overlay_upper, lower)

    def _workspace_path(self) -> Path:
        """This jail's workspace directory. The facade injects a reserved
        _agency_workspace mount when AGENCY_SANDBOX_WORKSPACE_ROOT is set (the
        same mechanism docker/podman use); the chroot backend takes that host
        directory as its workspace bind source instead of mounting it over
        itself, and pops it from the mount table so it is not applied twice.
        Otherwise the workspace lives in the jail dir as before."""
        for name, (host, container, _mode) in list(self._mounts.items()):
            if name == "_agency_workspace" and container == "/workspace":
                self._mounts.pop(name)
                return Path(host)
        return self._jail_dir / "workspace"

    def _materialize_workspace(self, tag: "str | None") -> None:
        """Build the jail's filesystem: an overlay over the shared template (a
        complete root filesystem with the basic tool set) or, where an overlay
        cannot be mounted, a copy of it; then lay *tag*'s workspace snapshot into
        the workspace, or start with an empty workspace."""
        from .chroot_template import chroot_template_dir

        template = chroot_template_dir()
        if template is None:
            raise RuntimeError(
                "The chroot filesystem template is not available on this host: "
                "debootstrap is missing, or passwordless sudo is unavailable to "
                "run it as a non-root process. Install debootstrap (and enable "
                "passwordless sudo for the sandbox user) so the one-time "
                "template can be built, or use a container backend instead."
            )
        if self._jail_dir.is_dir() and any(self._jail_dir.iterdir()):
            # preserve the whole workspace when it lives inside the jail dir:
            # an existing workspace is never overwritten by a re-materialization
            # (the snapshot contract), and a caller's pre-created mountpoint
            # dirs survive the same way. With a tag whose snapshot EXISTS the
            # snapshot is the source of truth (restore replaces the workspace),
            # so nothing is preserved; a tag with no snapshot dir (an
            # ensure_started checkpoint label) preserves like the no-tag case.
            workspace_inside = self._workspace.resolve() != self._jail_dir.resolve() and (
                str(self._workspace.resolve()) + "/"
            ).startswith(str(self._jail_dir.resolve()) + "/")
            has_snapshot = bool(tag) and (_CHROOT_SNAPSHOTS_DIR / _sanitize_tag(tag)).is_dir()
            preserved = None
            if (
                workspace_inside
                and not has_snapshot
                and self._workspace.is_dir()
                and any(self._workspace.iterdir())
            ):
                import tempfile

                preserved = Path(tempfile.mkdtemp(prefix="agency_ws_preserve_"))
                for entry in list(self._workspace.iterdir()):
                    result = _engine_sudo(
                        "mv", str(entry), str(preserved / entry.name), timeout=600
                    )
                    if result.returncode != 0:
                        if "No such file or directory" in result.stderr:
                            continue  # a concurrent writer removed it first
                        raise RuntimeError(
                            f"could not preserve the workspace entry {entry}: "
                            f"{result.stderr.strip()[:200]}"
                        )
            _remove_jail_directory(self._jail_dir)
            if self._jail_dir.exists() and any(self._jail_dir.iterdir()):
                raise RuntimeError(
                    f"could not clear the previous jail directory {self._jail_dir} "
                    "(an agent-owned tree the engine and root both failed to remove)"
                )
            if preserved is not None:
                self._workspace.mkdir(parents=True, exist_ok=True)
                for entry in list(preserved.iterdir()):
                    result = _engine_sudo(
                        "mv", str(entry), str(self._workspace / entry.name), timeout=600
                    )
                    if result.returncode != 0:
                        raise RuntimeError(
                            f"could not restore the workspace entry {entry}: "
                            f"{result.stderr.strip()[:200]}"
                        )
                import shutil as _shutil

                _shutil.rmtree(preserved, ignore_errors=True)
        self._root.mkdir(parents=True, exist_ok=True)
        overlay_options = self._overlay_options_for(template)
        if overlay_options is not None:
            if self._daemon_uid is not None:
                from ..utils.subuid import shared_jail_group

                # the template shows through the overlay with its own permissions
                _chroot_acl.share_tree_with_group(template, shared_jail_group())
            self._overlay_upper.mkdir()
            self._overlay_work.mkdir()
            self._overlay_options_file.write_text(overlay_options + "\n")
        else:
            print(
                f"[agsandbox] Copying the sandbox filesystem template into the jail {self._name}...",
                file=__import__("sys").stderr,
                flush=True,
            )
            _copy_filesystem_template(template, self._root)
        self._workspace.mkdir(parents=True, exist_ok=True)
        daemon_uid = self._daemon_uid
        if daemon_uid is not None:
            # every configured mount's jail-side mountpoint must exist before the chown
            # hands the trees to the agent uid
            for name, (host, container, _mode) in list(self._mounts.items()):
                if name == "_agency_workspace":
                    continue
                container = str(container)
                if container.startswith("/workspace"):
                    relative = container[len("/workspace") :].lstrip("/")
                    mountpoint = (self._workspace / relative) if relative else self._workspace
                else:
                    relative = container.lstrip("/")
                    mountpoint = self._root / relative if relative else self._root
                if not mountpoint.exists():
                    try:
                        mountpoint.mkdir(parents=True, exist_ok=True)
                    except PermissionError:
                        # a rematerialization after the tree was already
                        # handed to the agent uid: root can still prepare it
                        result = _engine_sudo("mkdir", "-p", "--", str(mountpoint), timeout=60)
                        if result.returncode != 0:
                            raise
        snapshot_dir = _CHROOT_SNAPSHOTS_DIR / _sanitize_tag(tag) if tag else None
        if snapshot_dir is not None and snapshot_dir.is_dir():
            for entry in snapshot_dir.iterdir():
                # the workspace may already be agent-owned (the chown above
                # ran first): the snapshot restore copies as root so it can
                # write into the agent's tree, preserving the snapshot's own
                # recorded ownership
                result = _engine_sudo(
                    "cp",
                    "-a",
                    "--reflink=auto",
                    str(entry),
                    str(self._workspace / entry.name),
                    timeout=600,
                )
                if result.returncode != 0:
                    raise RuntimeError(
                        f"could not restore the workspace snapshot {entry}: "
                        f"{result.stderr.strip()[:200]}"
                    )
        self._hand_private_trees_to_agent()

    def _setup_lines(self, *, every_gpu: bool = False) -> "list[str]":
        """Shell lines that bind the outside world into the jail, run
        unprivileged inside the `unshare --user --map-root-user --mount`
        namespace before anything else (chroot, /proc reads) happens.
        Shared by `_build_jail_script()` and `_exec_with_pid_tracking()` so
        the two entry points into a jail agree on what it looks like.

        The jail's own filesystem comes from the shared template (overlaid or
        copied at start by `_materialize_workspace`), so nothing from the host
        system directories is mounted -- only the workspace, device files, the
        caller-configured mounts, and the fixed directory skeleton below.

        The GPU device nodes are those of the leased GPUs, or every GPU's with
        *every_gpu*, for a jail whose processes are scoped one by one afterwards.

        /proc is the host's, mounted with --rbind: a fresh procfs, or a plain
        --bind of the host's, is refused in a namespace that owns no PID
        namespace, but a recursive bind is allowed. PID tracking still reads the
        host's /proc from outside the jail (`_read_proc_table()`/
        `_exec_with_pid_tracking()`).
        """
        root = str(self._root)
        lines: "list[str]" = []
        overlay_options = self._jail_overlay_options()
        if overlay_options is not None:
            lines.append(
                self._checked_mount_line(
                    f"mount -t overlay overlay -o {shlex.quote(overlay_options)} {shlex.quote(root)}",
                    "overlay",
                    root,
                )
            )
        # Before anything else, so a configured mount under /workspace is not shadowed.
        lines.append(f"mkdir -p {shlex.quote(root + '/workspace')}")
        lines.append(
            self._checked_mount_line(
                f"mount --rbind {shlex.quote(str(self._workspace))} "
                f"{shlex.quote(root + '/workspace')}",
                str(self._workspace),
                root + "/workspace",
            )
        )
        # /dev: individual per-file bind mounts of the device files most
        # programs assume exist, directly on a plain mkdir -- NOT inside an
        # intermediate tmpfs. A freshly created mount (tmpfs included) gets
        # `nodev` forced on it in a nested unprivileged user namespace, and
        # that restriction is enforced per mountpoint-of-access: a device
        # special file bind-mounted onto a path under that nodev mount is
        # blocked from ever being opened as a device (confirmed empirically
        # -- world-writable /dev/null still EACCES'd through a tmpfs, but
        # opened fine through a bind directly onto a plain directory, which
        # isn't itself a fresh mount and so was never nodev-flagged).
        dev_jail_path = f"{root}/dev"
        lines.append(f"mkdir -p {shlex.quote(dev_jail_path)}")
        # Python's multiprocessing semaphores use /dev/shm even when no
        # subprocess is spawned. Keep their files private to this jail.
        lines.append(f"mkdir -p {shlex.quote(dev_jail_path + '/shm')}")
        lines.append(f"chmod 1777 {shlex.quote(dev_jail_path + '/shm')}")
        # Interactive harnesses need a private PTY allocator, not the host's
        # terminal devices. devpts can be mounted in our user/mount namespace.
        pts_path = dev_jail_path + "/pts"
        lines.append(f"mkdir -p {shlex.quote(pts_path)}")
        lines.append(
            f"mount -t devpts -o newinstance,ptmxmode=0666,mode=0620 devpts {shlex.quote(pts_path)}"
        )
        lines.append(f"ln -sfn pts/ptmx {shlex.quote(dev_jail_path + '/ptmx')}")
        gpu_paths = every_gpu_device_path() if every_gpu else gpu_device_paths(self._real_gpu_ids)
        base_dev_paths = [f"/dev/{name}" for name in _CHROOT_DEV_FILES]
        dev_host_paths = base_dev_paths + gpu_paths
        # The placeholder a bind mount of an earlier lease left in the jail's own layer would
        # otherwise show up as a plain file where this exec has no such device.
        for unleased in every_gpu_device_path():
            if unleased not in dev_host_paths and unleased not in base_dev_paths:
                lines.append(
                    f"rm -f {shlex.quote(dev_jail_path + '/' + os.path.relpath(unleased, '/dev'))}"
                )
        for host_dev in dev_host_paths:
            if not os.path.exists(host_dev):
                continue
            rel = os.path.relpath(host_dev, "/dev")  # e.g. "nvidia0" or "dri/card0"
            jail_dev = f"{dev_jail_path}/{rel}"
            jail_dev_dir = os.path.dirname(jail_dev)
            if jail_dev_dir != dev_jail_path:
                lines.append(f"mkdir -p {shlex.quote(jail_dev_dir)}")
            lines.append(f"touch {shlex.quote(jail_dev)}")
            lines.append(f"mount --bind {shlex.quote(host_dev)} {shlex.quote(jail_dev)}")
        for host, container, mode in self._mounts.values():
            jail_path = _jail_host_path(self._root, container, self._jail_layers(overlay_options))
            lines.append(f"mkdir -p {shlex.quote(jail_path)}")
            lines.append(f"mkdir -p {shlex.quote(host)}")
            # A configured mount that fails is fatal: running on without it
            # lets processes write into the bare jail directory instead.
            lines.append(
                self._checked_mount_line(
                    f"mount --rbind {shlex.quote(host)} {shlex.quote(jail_path)}", host, jail_path
                )
            )
            if mode == "ro":
                lines.append(
                    self._checked_mount_line(
                        f"mount -o remount,bind,ro {shlex.quote(jail_path)}", host, jail_path
                    )
                )
        # The host's /proc, since there is no PID namespace to own a fresh one.
        # Runtimes read /proc/self/exe (Bun aborts without it, Node and Codex
        # warn), and the harness daemon reads its own /proc/self/stat.
        lines.append(f"mkdir -p {shlex.quote(root + '/proc')}")
        lines.append(f"mount --rbind /proc {shlex.quote(root + '/proc')}")
        lines.append(f"mkdir -p {shlex.quote(root + '/tmp')}")
        return lines

    @staticmethod
    def _checked_mount_line(mount_command: str, what: str, target: str) -> str:
        """A mount whose failure aborts the jail setup (exit 97) and is reported on fd 3."""
        return (
            f"__mount_err=$({mount_command} 2>&1)"
            f" || {{ printf 'agency jail setup: mount %s onto %s failed: %s\\n'"
            f' {shlex.quote(what)} {shlex.quote(target)} "$__mount_err" >&3; exit 97; }}'
        )

    def _setup_script(self, *, every_gpu: bool = False) -> str:
        """The setup lines as one silenced group. Its output must never reach
        the caller (read_file() parses captured output as raw base64); only a
        fatal configured-mount failure is reported, on the saved stderr (fd 3)."""
        lines = self._setup_lines(every_gpu=every_gpu)
        return "exec 3>&2\n{ " + "; ".join(lines) + "; } >/dev/null 2>&1\nexec 3>&-"

    def _jail_umask(self) -> str:
        # 007 keeps a socket that the agent binds connectable through its ACL mask
        return "007" if self._daemon_uid is not None else "022"

    def _as_agent(self, inner_cmd: str) -> str:
        """*inner_cmd*, run inside the jail under this jail's uid. The namespace's uid map
        (written by _chroot_uid_supervisor) maps inner uid 1 + (daemon_uid - subuid_base)
        to the per-agent uid."""
        daemon_uid = self._daemon_uid
        if daemon_uid is None:
            return inner_cmd
        subuid_base, subuid_count = _engine_subuid_range()
        if not subuid_base <= daemon_uid < subuid_base + subuid_count:
            return inner_cmd
        inner_uid = 1 + (daemon_uid - subuid_base)
        # the last mapped id is the group that the shared template is open to
        drop = f"setpriv --reuid {inner_uid} --regid {inner_uid} --groups {subuid_count}"
        drop += " --"
        return (
            f"if {drop} true 2>/dev/null; then exec {drop} bash -c {shlex.quote(inner_cmd)}; "
            f"else echo '[agsandbox_backend] WARNING: per-agent uid drop unavailable; "
            f"running at the engine uid' >&2; bash -c {shlex.quote(inner_cmd)}; fi"
        )

    def _enter_jail(self, shell: str, inner_cmd: str) -> str:
        """A shell command that runs *inner_cmd* with the jail as its root, in a mount
        namespace of its own, so that the calling script keeps the host's root.

        pivot_root rather than chroot: a chrooted process cannot create a user namespace,
        which hiding GPU device nodes from a command without capabilities takes."""
        root = shlex.quote(str(self._root))
        pivot = (
            # pivot_root accepts only a mount point as the new root
            f"mount --rbind {root} {root} && cd {root} && "
            'PATH="$PATH:/usr/sbin:/sbin" pivot_root . . && umount -l . && cd / && '
            f'exec {_JAIL_ENVIRONMENT} {shell} -c "$1"'
        )
        # an argument of its own: quoting it into the script again would more than double it
        return f"unshare --mount sh -c {shlex.quote(pivot)} sh {shlex.quote(inner_cmd)}"

    def _build_jail_script(self, sh_cmd: str, *, workdir: str, shell: str) -> str:
        setup = self._setup_script()
        command = f"umask {self._jail_umask()}; cd {shlex.quote(workdir)} 2>/dev/null; {sh_cmd}"
        inner_cmd = _LOAD_COMMAND
        if self._daemon_uid is not None:
            inner_cmd = self._as_agent(f"exec {shell} -c {shlex.quote(inner_cmd)}")
        exec_line = f"exec {self._enter_jail(shell, inner_cmd)}"
        return f"{setup}\n{_command_on_descriptor(command)}\n{exec_line}"

    def _per_agent_uid_launch(self, script_path: str, daemon_uid: int) -> "list[str]":
        """The per-agent-uid form of the jail launch: the root supervisor
        module (agency.sandbox._chroot_uid_supervisor, run through
        passwordless sudo) creates the namespace child, writes the full
        uid/gid maps in one write each, and enters the namespace to run the
        script as inner root.

        Inner uid 0 maps to the engine uid (mount assembly can traverse every
        bind source), and inner uids 1..N map to the engine user's subuid
        range (the jailed command drops to the per-agent uid with setpriv
        inside the namespace). The engine cannot write the multi-line maps
        itself: the kernel seals a map after its first write, and the subuid
        range needs root or the newuidmap helper.
        """
        from pathlib import Path

        engine_uid = os.geteuid()
        subuid_base, subuid_count = _engine_subuid_range()
        # the supervisor runs by file path: -m would import the whole agency
        # package, whose uid-ownership guard rejects the root supervisor
        supervisor_path = str(Path(__file__).with_name("_chroot_uid_supervisor.py"))
        return [
            "sudo",
            "-n",
            sys.executable,
            supervisor_path,
            str(engine_uid),
            str(subuid_base),
            str(subuid_count),
            "--",
            "bash",
            script_path,
        ]

    def _run_unshared(
        self, script: str, *, stdin: "bytes | None" = None, timeout: int
    ) -> "tuple[str, int, int | None]":
        """Run *script* from a file with ``bash`` inside a fresh ``unshare
        --user --map-root-user --mount`` namespace (see
        `_chroot_unshare_prefix()`), returning ``(output, rc, pgid)``.

        The lowest-level primitive shared by `_container_exec()` (which
        further wraps *script* in `_build_jail_script()`'s chroot, and
        discards *pgid*) and `_exec_with_pid_tracking()` (which builds its
        own script that only chroots the user's command, not the
        surrounding /proc reads, and records *pgid* into
        `_invocation_pgids`).

        *pgid* is the top-level `unshare` process's own process group id:
        it's started via `start_new_session=True` (`setsid()` before exec),
        making it a session AND process-group leader of a brand new group
        -- so its pgid equals its own pid, known synchronously at spawn
        time, before waiting for it to finish. Anything it or its
        descendants spawn inherits this same pgid by default (confirmed
        empirically, including after the original leader has exited and a
        descendant has been reparented to host init), UNLESS that
        descendant explicitly calls `setsid()`/`setpgid()` itself -- see
        `_live_pgid_matched_pids()`'s docstring for why that
        (deliberately) escapes the tracking built on top of this.
        """
        # Under a per-agent uid a root supervisor writes the uid maps, and the script drops
        # to that uid with setpriv inside the namespace (see _exec_in_jail).
        daemon_uid = self._daemon_uid
        other_uids = daemon_uid is not None and shutil.which("nsenter") is not None
        script_path = _write_launch_script(script)
        if other_uids:
            launch = self._per_agent_uid_launch(script_path, daemon_uid)
        else:
            launch = [
                *_chroot_unshare_prefix(),
                "--user",
                "--map-root-user",
                "--mount",
                "--",
                "bash",
                script_path,
            ]
        # added last, so that every way of launching a jail joins its cgroup
        cgroup = self._cgroup_driver()
        args = [*(cgroup.command_prefix() if cgroup else []), *launch]
        pgid_holder: "list[int]" = []

        def _call() -> "subprocess.CompletedProcess[bytes]":
            proc = subprocess.Popen(
                args,
                stdin=subprocess.PIPE if stdin is not None else None,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            pgid_holder.append(proc.pid)
            try:
                out, err = proc.communicate(input=stdin, timeout=timeout)
            except subprocess.TimeoutExpired:
                _kill_launched_processes(proc.pid, as_root=other_uids)
                proc.kill()
                out, err = proc.communicate()
                raise
            return subprocess.CompletedProcess(args, proc.returncode, out, err)

        try:
            # run_with_unkillable_child_grace() bounds this call even against
            # a child stuck in uninterruptible kernel sleep (e.g. a wedged
            # mount/overlayfs syscall) that a plain subprocess.run(timeout=...)
            # would hang on forever -- see its docstring.
            proc = run_with_unkillable_child_grace(
                _call,
                args=args,
                timeout=timeout,
                grace_s=self._agconfig.sandbox.unkillable_child_grace_s,
            )
            output = (proc.stdout + proc.stderr).decode("utf-8", errors="replace")
            return output, proc.returncode, (pgid_holder[0] if pgid_holder else None)
        except subprocess.TimeoutExpired:
            return (
                f"Command timed out after {timeout}s",
                -1,
                (pgid_holder[0] if pgid_holder else None),
            )
        except Exception as e:
            return str(e), -1, (pgid_holder[0] if pgid_holder else None)
        finally:
            Path(script_path).unlink(missing_ok=True)

    def _container_exec(
        self,
        sh_cmd: str,
        workdir: str = "/workspace",
        timeout: int = AgSandboxBackendFields.DEFAULT_EXEC_TIMEOUT_S,
        stdin: bytes | None = None,
        shell: str = "bash",
        *,
        record_command: "str | None" = None,
        record_output_end_marker: "str | None" = None,
    ) -> tuple[str, int]:
        """Run a raw shell command inside the chroot jail: through the harness daemon, which
        already runs in the jail, when it can be reached, else in a jail of its own."""

        def in_a_new_jail() -> tuple[str, int]:
            self._ensure_started()
            script = self._build_jail_script(sh_cmd, workdir=workdir, shell=shell)
            output, rc, _pgid = self._run_unshared(script, stdin=stdin, timeout=timeout)
            return output, rc

        return self.exec_transport.run(
            sh_cmd,
            workdir,
            timeout,
            stdin,
            shell,
            fallback=in_a_new_jail,
            fallback_transport="chroot_jail",
            # The jail script ignores a missing workdir; so does the daemon's copy of it.
            daemon_command=f"cd {shlex.quote(workdir)} 2>/dev/null; {sh_cmd}",
            daemon_workdir="/",
            record_command=record_command,
            record_output_end_marker=record_output_end_marker,
        )

    def _container_exec_detached(
        self,
        sh_cmd: str,
        workdir: str = "/workspace",
        shell: str = "bash",
    ) -> None:
        """Start a daemon in the jail without waiting for its lifetime.

        Use the tracked execution path so the background child retains an
        owned process group and stop/destroy can terminate it. Redirect all
        descriptors before backgrounding so it cannot hold the launch open.
        Daemon readiness and later failures are checked by the caller.
        """
        command = (
            f"nohup {shlex.quote(shell)} -c {shlex.quote(sh_cmd)} </dev/null >/dev/null 2>&1 &"
        )
        # Config-supplied env vars reach detached commands too, so every
        # process in the jail sees the same fixed values as the exec() path.
        output, rc = self._exec_in_jail(
            self._config_env_export(),
            command,
            workdir,
            self._agconfig.sandbox.exec_quick_timeout_s,
            every_gpu=True,
        )
        if rc != 0:
            raise RuntimeError(f"Could not launch detached chroot command: {output}")

    def _read_proc_table(self, script: str, timeout: int) -> "tuple[str, int]":
        """Run a pure /proc-reading *script* directly against the real host
        /proc, unchrooted -- see module docstring for why the jail has no
        procfs of its own to exec into, and why this needs no `unshare`/
        `chroot` at all: it's the same host PID namespace either way, no
        namespace boundary to cross, no new mount() call needed to read it.
        """
        self._ensure_started()
        try:
            proc = run_with_unkillable_child_grace(
                lambda: subprocess.run(["sh", "-c", script], capture_output=True, timeout=timeout),
                args=["sh", "-c", script],
                timeout=timeout,
                grace_s=self._agconfig.sandbox.unkillable_child_grace_s,
            )
            output = (proc.stdout + proc.stderr).decode("utf-8", errors="replace")
            return output, proc.returncode
        except subprocess.TimeoutExpired:
            return f"Command timed out after {timeout}s", -1
        except Exception as e:
            return str(e), -1

    def _exec_with_pid_tracking(
        self, env_export: str, cmd: str, workdir: str, timeout: int
    ) -> "tuple[str, int]":
        """Run *cmd* chrooted for filesystem containment. No before/after
        /proc diff needed -- PGID tracking (see module docstring) already
        covers everything a diff would, including children spawned after
        this call returns. Output goes to a temp file, not `$(...)`, since
        a pipe would block until every backgrounded descendant closes its
        write end too."""
        return self._exec_in_jail(env_export, cmd, workdir, timeout)

    def _exec_in_jail(
        self, env_export: str, cmd: str, workdir: str, timeout: int, *, every_gpu: bool = False
    ) -> "tuple[str, int]":
        """Run *cmd* in a jail, or, when no GPU device node exists to scope and the command is
        not one that starts a daemon, through the harness daemon that already runs in one.
        Where GPU nodes exist the command still gets a jail of its own, scoped to its GPUs, and
        is recorded like any other."""
        if every_gpu:
            return self._exec_in_new_jail(env_export, cmd, workdir, timeout, every_gpu=True)
        daemon_allowed = not every_gpu_device_path()
        inner_cmd = f"cd {shlex.quote(workdir)} 2>/dev/null; {env_export}{cmd}"
        # The output goes to a file, as in a new jail, so a backgrounded descendant that keeps
        # the pipe open does not hold the call.
        daemon_command = (
            "__AGENCY_OUT_FILE=$(mktemp)\n"
            f'bash -c {shlex.quote(inner_cmd)} > "$__AGENCY_OUT_FILE" 2>&1\n'
            "__AGENCY_RC=$?\n"
            'cat "$__AGENCY_OUT_FILE"\n'
            'rm -f "$__AGENCY_OUT_FILE"\n'
            "exit $__AGENCY_RC"
        )
        return self.exec_transport.run(
            cmd,
            workdir,
            timeout,
            None,
            "bash",
            fallback=lambda: self._exec_in_new_jail(env_export, cmd, workdir, timeout),
            fallback_transport="chroot_jail",
            daemon_command=daemon_command,
            daemon_workdir="/",
            record_command=cmd,
            on_process_group=self._invocation_pgids.add,
            daemon_allowed=daemon_allowed,
        )

    def _exec_in_new_jail(
        self, env_export: str, cmd: str, workdir: str, timeout: int, *, every_gpu: bool = False
    ) -> "tuple[str, int]":
        self._ensure_started()
        setup = self._setup_script(every_gpu=every_gpu)
        command = (
            f"umask {self._jail_umask()}; cd {shlex.quote(workdir)} 2>/dev/null; {env_export}{cmd}"
        )
        inner_cmd = self._as_agent(_LOAD_COMMAND)
        script = (
            f"{setup}\n"
            f"{_command_on_descriptor(command)}\n"
            f"__AGENCY_OUT_FILE=$(mktemp)\n"
            # Output goes to a file, not a pipe -- see this method's
            # docstring for why.
            f'{self._enter_jail("bash", inner_cmd)} > "$__AGENCY_OUT_FILE" 2>&1\n'
            f"__AGENCY_RC=$?\n"
            f'cat "$__AGENCY_OUT_FILE"\n'
            f'rm -f "$__AGENCY_OUT_FILE"\n'
            f"exit $__AGENCY_RC"
        )
        output, rc, pgid = self._run_unshared(script, timeout=timeout)
        if pgid is not None:
            self._invocation_pgids.add(pgid)
        return output, rc

    def update_limits(self, *, cpus: float | None = None, memory: str | None = None) -> None:
        """Live-update the jail's cgroup CPU/memory limits, with the same
        semantics as the container backends (`cpus` in CPUs, `memory` a docker
        style string like "512m"; None leaves that limit unchanged). A no-op
        when no cgroup mechanism is usable on this host."""
        if cpus is None and memory is None:
            return
        cgroup = self._cgroup_driver()
        if cgroup is not None:
            cgroup.set_limits(cpus=cpus, memory=memory)
        if cpus is not None:
            self._cpu_limit, self._cpu_limit_requested = cpus, True
            self._deliver_cpu_pin()
        if memory is not None:
            self._memory_limit, self._memory_limit_requested = memory, True
            self._deliver_memory_cap()

    def cpu_pinning_is_fallback(self) -> bool:
        """Whether this jail's CPU limit is applied by pinning because no cgroup CPU
        controller can enforce it."""
        if not self._agconfig.sandbox.chroot_pin_cpus_without_cgroup:
            return False
        cgroup = self._cgroup_driver()
        return cgroup is None or "cpu" not in cgroup.enforces

    def memory_cap_is_fallback(self) -> bool:
        """Whether this jail's memory limit is applied as a per-task RLIMIT_AS cap
        because no cgroup memory controller can enforce it."""
        if not self._agconfig.sandbox.chroot_cap_memory_without_cgroup:
            return False
        cgroup = self._cgroup_driver()
        return cgroup is None or "memory" not in cgroup.enforces

    def set_memory_cap_sink(self, sink: "Callable[[int | None], None] | None" = None) -> None:
        """Register where the per-task memory cap is delivered (None to stop), and
        deliver the current one. The sink is called again whenever the limit changes."""
        with self._cpu_pin_lock:
            self._memory_cap_sink = sink
            self._memory_cap_delivered: "int | None | object" = _NOTHING_DELIVERED
        if sink is not None:
            self._deliver_memory_cap()

    def _memory_cap_limit_bytes(self) -> "int | None":
        """The jail's memory limit in bytes for the per-task cap, or None for none."""
        limit = (
            self._memory_limit
            if getattr(self, "_memory_limit_requested", False)
            else self._agconfig.resources.idle_memory
        )
        if limit is None:
            return None
        return parse_memory_bytes(limit)

    def _deliver_memory_cap(self) -> None:
        with self._cpu_pin_lock:
            sink = self._memory_cap_sink
            if sink is None or not self.memory_cap_is_fallback():
                return
            limit_bytes = self._memory_cap_limit_bytes()
            if limit_bytes == self._memory_cap_delivered:
                return
            try:
                sink(limit_bytes)
            except Exception as e:
                print(
                    f"[agsandbox_backend] WARNING: could not deliver the memory cap of "
                    f"{self._name}: {e}"
                )
                return
            self._memory_cap_delivered = limit_bytes

    def set_cpu_pin_sink(self, sink: "Callable[[list[int] | None], None] | None") -> None:
        """Register where the pinned CPUs are delivered (None to stop), and deliver the
        current ones. The sink is called again whenever the CPU limit changes them."""
        with self._cpu_pin_lock:
            self._cpu_pin_sink = sink
            self._cpu_pin_delivered = _NOTHING_DELIVERED
        if sink is None:
            cpu_pin_planner.release(self._name)
        else:
            self._deliver_cpu_pin()

    def _usable_cpus(self) -> "frozenset[int]":
        usable = frozenset(os.sched_getaffinity(0))
        cpuset = self._agconfig.sandbox.cpuset_cpus
        if cpuset:
            try:
                usable &= parse_cpu_list(cpuset)
            except ValueError:
                print(f"[agsandbox_backend] WARNING: ignoring unparseable cpuset_cpus {cpuset!r}")
        return usable

    def _deliver_cpu_pin(self) -> None:
        with self._cpu_pin_lock:
            sink = self._cpu_pin_sink
            if sink is None or not self.cpu_pinning_is_fallback():
                return
            limit = (
                self._cpu_limit
                if self._cpu_limit_requested
                else self._agconfig.resources.effective_idle_cpus()
            )
            cpus = cpu_pin_planner.claim(self._name, limit, self._usable_cpus())
            if cpus == self._cpu_pin_delivered:
                return
            try:
                sink(cpus)
            except Exception as e:
                print(f"[agsandbox_backend] WARNING: could not pin the CPUs of {self._name}: {e}")
                return
            self._cpu_pin_delivered = cpus

    def commit(self, tag: "str | None" = None) -> bool:
        """Snapshot the current workspace to *tag* (default: this jail's own
        lifecycle tag) -- the chroot equivalent of a container `commit`.
        Leaves the live workspace untouched: the jail keeps running from
        it, no different from a container backend's commit() not removing
        the container. Returns False if the jail was never started
        (nothing to snapshot).

        Checks the workspace directory's existence on disk directly so it
        remains correct when another backend view created the workspace.
        """
        if not self._workspace.is_dir():
            return False
        tag = tag if tag is not None else self._lifecycle_tag()
        snapshot_dir = _CHROOT_SNAPSHOTS_DIR / _sanitize_tag(tag)
        snapshot_dir.parent.mkdir(parents=True, exist_ok=True)
        tmp_dir = snapshot_dir.with_name(snapshot_dir.name + f".tmp-{_uuid.uuid4().hex[:8]}")
        # the workspace may be owned by the per-agent daemon uid: the copy
        # preserves its ownership and falls back to sudo when needed
        _copy_tree_preserving_owner(self._workspace, tmp_dir)
        if self._daemon_uid is not None:
            _chroot_acl.return_ownership(tmp_dir, self._daemon_uid, os.geteuid(), os.getegid())
            _chroot_acl.revoke_tree(tmp_dir, self._daemon_uid, [])
        if snapshot_dir.exists():
            _remove_directory_agent_owned(snapshot_dir)
        tmp_dir.rename(snapshot_dir)
        self._checkpoint_image = tag
        return True

    def stop(self) -> None:
        """Hibernate the jail: kill tracked processes and release the GPU.
        No runtime slot to release (chroot has no container/keyring
        involved). Leaves `self._workspace` untouched, so a later
        `_ensure_started()` resumes from it; use `rm_container()` to
        discard state instead."""
        gpu_ids_to_release = (
            list(self._real_gpu_ids) if self._virtual_gpu_count_requested > 0 else []
        )
        # Kill first: this IS the confirmation the sandbox has exited.
        self._kill_all_sandbox_processes()
        if gpu_ids_to_release and self._real_gpu_release_fn is not None:
            self._real_gpu_release_fn(gpu_ids_to_release)
            self._real_gpu_ids = []
            self._real_gpu_holders.clear()
        self._watched_pids = {}
        self._invocation_pgids = set()
        self.set_cpu_pin_sink(None)
        self.set_memory_cap_sink(None)

    def rm_container(self) -> None:
        """Discard the jail's current workspace outright -- kill tracked
        processes, release the GPU, and delete the live workspace directory
        under /tmp. The chroot equivalent of force-removing a container.

        Does not touch any committed snapshot: the next _ensure_started()
        materializes fresh from self._checkpoint_image (or starts empty if
        none exists yet), which is what makes this the discard/revert
        primitive -- call it without a preceding commit() to throw away
        everything since the last checkpoint.
        """
        gpu_ids_to_release = (
            list(self._real_gpu_ids) if self._virtual_gpu_count_requested > 0 else []
        )
        self._kill_all_sandbox_processes()
        if gpu_ids_to_release and self._real_gpu_release_fn is not None:
            self._real_gpu_release_fn(gpu_ids_to_release)
            self._real_gpu_ids = []
            self._real_gpu_holders.clear()
        self._watched_pids = {}
        self._invocation_pgids = set()
        if self._workspace.exists():
            # the workspace may be owned by the per-agent daemon uid: the
            # engine-side removal falls back to sudo
            _remove_directory_agent_owned(self._workspace)

    def restore(self, tag: str) -> None:
        """Restore the jail's workspace from a previously committed snapshot."""
        # Kill before overwriting the workspace under any still-running process.
        self._kill_all_sandbox_processes()
        self._watched_pids = {}
        self._invocation_pgids = set()
        self._checkpoint_image = tag
        # Materialize explicitly: _ensure_started() no-ops once a workspace exists.
        self._materialize_workspace(tag)

    def destroy(self) -> None:
        if not self._destroyed:
            if self._uid_was_released():
                # the other object removed the grants; this one still frees what it holds
                self._daemon_uid = self._daemon_uid_allocated = None
            # rm_container() kills tracked processes, releases the GPU, and
            # deletes the workspace (all idempotent -- a no-op if a prior
            # stop()/rm_container() already did them) before the root rmtree
            # below removes anything left over; safe to call unconditionally
            # even though it duplicates that one step.
            self.rm_container()
            self.set_cpu_pin_sink(None)
            with self._cgroup_lock:
                self._destroyed = True
                cgroup, self._cgroup = self._cgroup, None
            if cgroup is not None:
                try:
                    cgroup.remove()
                except Exception as _e:
                    print(
                        f"[agsandbox_backend] WARNING: cgroup removal failed for {self._name}: {_e}"
                    )
            if self._jail_dir.exists():
                _remove_jail_directory(self._jail_dir)
            try:
                self._revoke_mounts()
            except Exception as _e:
                # the uid stays reserved while this process lives: its entries remain
                print(
                    f"[agsandbox_backend] WARNING: per-agent permission removal failed "
                    f"for {self._name}; uid {self._daemon_uid} is not released: {_e}",
                    file=sys.stderr,
                    flush=True,
                )
                self._daemon_uid_allocated = None
            if self._checkpoint_image:
                self.delete_image(self._checkpoint_image, force=True)
                self._checkpoint_image = None
            if self._daemon_uid_allocated is not None:
                try:
                    from ..utils.subuid import release as _subuid_release

                    _subuid_release(self._daemon_uid_allocated, owner=self._name)
                except Exception as _e:
                    print(
                        f"[agsandbox_backend] WARNING: per-agent sandbox uid release "
                        f"failed for {self._name}: {_e}",
                        file=sys.stderr,
                        flush=True,
                    )
                self._daemon_uid_allocated = None
            self._destroyed = True

    # ------------------------------------------------------------------
    # Static helpers — snapshot-directory-level operations, the chroot
    # equivalent of _ContainerBackendBase's image-tag helpers.
    # ------------------------------------------------------------------

    @staticmethod
    def tag_image(source: str, dest: str) -> None:
        src_dir = _CHROOT_SNAPSHOTS_DIR / _sanitize_tag(source)
        dest_dir = _CHROOT_SNAPSHOTS_DIR / _sanitize_tag(dest)
        if not src_dir.is_dir():
            return
        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        if dest_dir.exists():
            _remove_directory_agent_owned(dest_dir)
        _copy_tree_preserving_owner(src_dir, dest_dir)

    @staticmethod
    def delete_image(tag: str, *, force: bool = False) -> None:
        snapshot_dir = _CHROOT_SNAPSHOTS_DIR / _sanitize_tag(tag)
        _remove_directory_agent_owned(snapshot_dir)

    @staticmethod
    def export_image(tag: str, timeout: int) -> bytes:
        """Tar up *tag*'s snapshot directory, storing it under the sanitized
        tag name so import_image() can restore the same tag."""
        snapshot_dir = _CHROOT_SNAPSHOTS_DIR / _sanitize_tag(tag)
        if not snapshot_dir.is_dir():
            raise FileNotFoundError(f"No chroot snapshot for tag {tag!r}")
        buf = tempfile.NamedTemporaryFile(delete=False)
        try:
            with tarfile.open(buf.name, "w:gz") as tar:
                tar.add(snapshot_dir, arcname=_sanitize_tag(tag))
            return Path(buf.name).read_bytes()
        finally:
            buf.close()
            os.unlink(buf.name)

    @staticmethod
    def import_image(image_bytes: bytes, timeout: int) -> None:
        buf = tempfile.NamedTemporaryFile(delete=False)
        try:
            buf.write(image_bytes)
            buf.close()
            _CHROOT_SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
            with tarfile.open(buf.name, "r:gz") as tar:
                tar.extractall(_CHROOT_SNAPSHOTS_DIR, filter="data")
        finally:
            os.unlink(buf.name)

    @staticmethod
    def relabel_owner_pid(tag: str, owner_pid: "int | None", timeout: int) -> None:
        """No-op: a chroot snapshot has no label/metadata concept (mirrors
        `_ContainerBackendBase`'s version for API parity)."""

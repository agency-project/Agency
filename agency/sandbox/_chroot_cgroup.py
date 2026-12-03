"""Per-jail cgroup resource control for the chroot backend.

The container backends hand CPU/memory limits to docker/podman. A chroot jail
has no runtime to do that, so this module gives each jail its own cgroup and
exposes the same two knobs: ``set_limits(cpus=<float>, memory=<docker-style
string such as "512m" / "1g">)``, where ``None`` means "leave unchanged"
exactly like ``_ContainerBackendBase.update_limits()``.

Mechanisms are probed once per process, best first, and the first that works
is used for every jail (see ``select_cgroup_factory()``):

1. ``v2``      -- cgroup v2, written directly. Needs a writable subtree that is
                  an ancestor-or-self of our own cgroup (a delegated systemd
                  user manager, a delegated service, or root).
2. ``systemd`` -- cgroup v2 via the systemd *user* manager: every jail command
                  runs in a scope inside a per-jail slice, limits are applied
                  with ``systemctl --user set-property``. Works when our own
                  cgroup is not writable (e.g. an ssh/login session scope).
3. ``v1``      -- legacy cgroup v1 controller hierarchies; usable only when
                  ``<controller>/agency-chroot`` can be created, i.e. as root
                  or on a host that pre-provisioned a writable directory.
4. none        -- no enforcement (a warning is printed once).

``AGENCY_CHROOT_CGROUP`` forces a mechanism (``v2``/``systemd``/``v1``) or
disables the feature (``off``); the default is ``auto``.

Members join their jail's cgroup via ``command_prefix()``: a command prefix
that moves the *spawned process itself* into the cgroup and then execs the
real command (or, for systemd, runs it under ``systemd-run --scope``). All
descendants inherit membership, including ``setsid()``-detached daemons.
"""

from __future__ import annotations

import atexit
import contextlib
import errno
import os
import re
import shlex
import signal
import subprocess
import threading
import time
from pathlib import Path

CGROUP_ROOT = Path("/sys/fs/cgroup")
_GROUP_DIR = "agency-chroot"
_PERIOD_US = 100_000
_WANTED_V2 = ("cpu", "memory", "pids", "cpuset")
_ENV = "AGENCY_CHROOT_CGROUP"

_MEM_UNITS = {"": 1, "b": 1, "k": 1024, "m": 1024**2, "g": 1024**3, "t": 1024**4}


def parse_memory_bytes(value: "str | int | float") -> int:
    """Parse a docker-style memory string ("512m", "1g", "1024", "2gb")."""
    if isinstance(value, (int, float)):
        return int(value)
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([bkmgt]?)b?\s*", value.lower())
    if not m:
        raise ValueError(f"unparseable memory limit: {value!r}")
    return int(float(m.group(1)) * _MEM_UNITS[m.group(2)])


def _warn(msg: str) -> None:
    print(f"[chroot-cgroup] WARNING: {msg}")


def _write(path: "Path | str", value: "str | int") -> None:
    with open(path, "w") as f:
        f.write(str(value))


def _try_write(path: "Path | str", value: "str | int") -> bool:
    try:
        _write(path, value)
        return True
    except OSError:
        return False


def _read_pids(path: Path) -> "list[int]":
    try:
        return [int(x) for x in path.read_text().split()]
    except (OSError, ValueError):
        return []


def _join_prefix(procs_files: "list[Path]") -> "list[str]":
    """Command prefix that writes the spawned process's own pid into each
    cgroup.procs/tasks file, then execs the real command. Failures are
    swallowed silently: stderr is part of the captured command output (a stray
    message would corrupt base64 file reads), and an unenforced limit must not
    fail the command."""
    script = (
        "; ".join(f"echo $$ > {shlex.quote(str(p))} 2>/dev/null" for p in procs_files)
        + '; exec "$@"'
    )
    return ["sh", "-c", script, "sh"]


class CgroupDriver:
    """One jail's cgroup. Subclasses implement a single mechanism."""

    mechanism = ""
    # Controllers this cgroup can actually enforce ("cpu", "memory").
    enforces: "frozenset[str]" = frozenset()

    def __init__(self, jail: str) -> None:
        self.jail = jail
        self._warned: "set[str]" = set()

    # -- interface -----------------------------------------------------
    def command_prefix(self) -> "list[str]":
        raise NotImplementedError

    def set_limits(self, *, cpus: "float | None" = None, memory: "str | None" = None) -> None:
        raise NotImplementedError

    def set_cpuset(self, cpus: "str | None", mems: "str | None") -> None:
        """Pin to CPUs/memory nodes (``cpuset.cpus`` syntax). Best effort."""

    def read_limits(self) -> "dict[str, float | int | None]":
        """The limits in force, read back from the kernel/manager:
        ``{"cpus": float | None, "memory_bytes": int | None}`` (None = unlimited)."""
        raise NotImplementedError

    def cpu_usage_usec(self) -> "int | None":
        """Cumulative CPU time charged to the jail, if readable."""
        return None

    def pids(self) -> "set[int]":
        """Every process currently in the jail's cgroup (zombies included)."""
        raise NotImplementedError

    def kill(self) -> None:
        raise NotImplementedError

    def remove(self) -> None:
        raise NotImplementedError

    # -- helpers -------------------------------------------------------
    def _warn_once(self, key: str, msg: str) -> None:
        if key not in self._warned:
            self._warned.add(key)
            _warn(f"{self.jail}: {msg}")

    @staticmethod
    def _wait_until_empty(read_pids, deadline_s: float = 5.0) -> None:
        """cgroup.kill only signals; return once every member has gone, so a
        caller that stops a jail can rely on nothing of it still running."""
        deadline = time.monotonic() + deadline_s
        while read_pids() and time.monotonic() < deadline:
            time.sleep(0.01)

    @staticmethod
    def _kill_pids(read_pids, deadline_s: float = 5.0) -> None:
        """SIGKILL until *read_pids()* is empty (fallback when the cgroup has
        no cgroup.kill)."""
        deadline = time.monotonic() + deadline_s
        while time.monotonic() < deadline:
            pids = read_pids()
            if not pids:
                break
            for pid in pids:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            time.sleep(0.02)


# ----------------------------------------------------------------------
# cgroup v2, direct
# ----------------------------------------------------------------------


def _own_cgroup_v2() -> "Path | None":
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            if line.startswith("0::"):
                return CGROUP_ROOT / line[3:].split(" (deleted)")[0].lstrip("/")
    except OSError:
        pass
    return None


def _enable_controllers(cg: Path) -> "set[str] | None":
    """Enable every wanted+available controller for *cg*'s children. Returns
    the set now enabled, or None if the kernel refused (EBUSY: *cg* itself
    still holds processes)."""
    try:
        available = set((cg / "cgroup.controllers").read_text().split())
        enabled = set((cg / "cgroup.subtree_control").read_text().split())
    except OSError:
        return None
    for c in _WANTED_V2:
        if c in available and c not in enabled:
            try:
                _write(cg / "cgroup.subtree_control", f"+{c}")
            except OSError as e:
                if e.errno == errno.EBUSY:
                    return None
                continue  # one controller refusing must not hide the others
    try:
        return set((cg / "cgroup.subtree_control").read_text().split())
    except OSError:
        return None


def _try_v2_base(d: Path) -> "tuple[Path, set[str]] | None":
    """Make ``d/agency-chroot`` a parent for per-jail cgroups, or None."""
    if not (os.access(d, os.W_OK | os.X_OK) and os.access(d / "cgroup.procs", os.W_OK)):
        return None
    try:
        if not set((d / "cgroup.controllers").read_text().split()) & {"cpu", "memory"}:
            return None
        group = d / _GROUP_DIR
        group.mkdir(exist_ok=True)
        if _enable_controllers(d) is None:
            return None
        enabled = _enable_controllers(group)
    except OSError:
        return None
    if not enabled or not enabled & {"cpu", "memory"}:
        return None
    return group, enabled


def _probe_v2() -> "tuple[Path, set[str]] | None":
    if not (CGROUP_ROOT / "cgroup.controllers").exists():
        return None  # not a unified (v2) mount
    d = _own_cgroup_v2()
    # Only ancestors-or-self qualify: v2 forbids an unprivileged process from
    # migrating between cgroups unless it can write their common ancestor.
    while d is not None and d.is_relative_to(CGROUP_ROOT):
        found = _try_v2_base(d)
        if found:
            return found
        if d == CGROUP_ROOT:
            break
        d = d.parent
    return None


class _V2Driver(CgroupDriver):
    mechanism = "v2"

    def __init__(self, jail: str, base: Path, enabled: "set[str]") -> None:
        super().__init__(jail)
        self._dir = base / jail
        self._enabled = enabled
        self.enforces = frozenset(enabled & {"cpu", "memory"})
        self._dir.mkdir(exist_ok=True)

    def command_prefix(self) -> "list[str]":
        return _join_prefix([self._dir / "cgroup.procs"])

    def set_limits(self, *, cpus: "float | None" = None, memory: "str | None" = None) -> None:
        if cpus is not None:
            if "cpu" not in self._enabled:
                self._warn_once("cpu", "cpu controller unavailable; CPU limit not enforced")
            elif not _try_write(
                self._dir / "cpu.max", f"{max(int(cpus * _PERIOD_US), 1000)} {_PERIOD_US}"
            ):
                self._warn_once("cpu", "could not write cpu.max")
        if memory is not None:
            if "memory" not in self._enabled:
                self._warn_once(
                    "memory", "memory controller unavailable; memory limit not enforced"
                )
            elif _try_write(self._dir / "memory.max", parse_memory_bytes(memory)):
                # docker's --memory-swap=<memory>: no swap on top of the limit.
                _try_write(self._dir / "memory.swap.max", 0)
            else:
                self._warn_once("memory", "could not write memory.max")

    def set_cpuset(self, cpus: "str | None", mems: "str | None") -> None:
        for name, val in (("cpuset.cpus", cpus), ("cpuset.mems", mems)):
            if val is not None and not (
                "cpuset" in self._enabled and _try_write(self._dir / name, val)
            ):
                self._warn_once(name, f"could not apply {name}={val}")

    def read_limits(self) -> "dict[str, float | int | None]":
        limits: "dict[str, float | int | None]" = {"cpus": None, "memory_bytes": None}
        try:
            quota, period = (self._dir / "cpu.max").read_text().split()
            if quota != "max":
                limits["cpus"] = int(quota) / int(period)
            mem = (self._dir / "memory.max").read_text().strip()
            if mem != "max":
                limits["memory_bytes"] = int(mem)
        except (OSError, ValueError):
            pass
        return limits

    def cpu_usage_usec(self) -> "int | None":
        try:
            for line in (self._dir / "cpu.stat").read_text().splitlines():
                if line.startswith("usage_usec"):
                    return int(line.split()[1])
        except (OSError, ValueError):
            pass
        return None

    def pids(self) -> "set[int]":
        return set(_read_pids(self._dir / "cgroup.procs"))

    def kill(self) -> None:
        read = lambda: _read_pids(self._dir / "cgroup.procs")  # noqa: E731
        if not (self._dir / "cgroup.kill").exists() or not _try_write(self._dir / "cgroup.kill", 1):
            self._kill_pids(read)
        else:
            self._wait_until_empty(read)

    def remove(self) -> None:
        self.kill()
        for _ in range(100):
            try:
                self._dir.rmdir()
                return
            except FileNotFoundError:
                return
            except OSError:
                time.sleep(0.05)  # processes still exiting


# ----------------------------------------------------------------------
# cgroup v2 via the systemd user manager
# ----------------------------------------------------------------------


def _systemctl(*args: str, timeout: int = 10) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(
        ["systemctl", "--user", *args], capture_output=True, text=True, timeout=timeout
    )


# Characters systemd (or a wrapper shell) may treat specially in command lines:
# "$$" and "$VAR"/"${VAR}" (environment expansion), "%h"/"%%" (specifiers).
_ARGUMENT_FIDELITY_PAYLOAD = "$$ ${HOME} $HOME %h %% $(x) '\"\\"


def _arguments_survive(prefix: "list[str]") -> bool:
    """Whether a command run behind *prefix* receives its arguments exactly as
    given. A launcher that expands or unescapes them (systemd-run applies
    unit-file style `$$` and `$VAR` handling to command lines unless told not
    to) would silently alter every jailed command."""
    try:
        r = subprocess.run(
            [*prefix, "sh", "-c", 'printf %s "$1"', "sh", _ARGUMENT_FIDELITY_PAYLOAD],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return r.returncode == 0 and r.stdout == _ARGUMENT_FIDELITY_PAYLOAD


def _systemd_run_prefix(slice_name: str, extra_args: "list[str]") -> "list[str]":
    return [
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "--collect",
        f"--slice={slice_name}",
        *extra_args,
        "--",
    ]


def _negotiate_systemd_arguments(slice_name: str) -> "list[str] | None":
    """Extra systemd-run options under which arguments reach the command
    untouched: none where that is already the default (older systemd), else
    ``--expand-environment=no`` (newer systemd, where the default differs).
    None if neither works."""
    for extra in ([], ["--expand-environment=no"]):
        if _arguments_survive(_systemd_run_prefix(slice_name, extra)):
            return extra
    return None


def _probe_systemd() -> "tuple[set[str], list[str]] | None":
    """``(controllers the user manager can limit, extra systemd-run options)``,
    or None if unusable."""
    import shutil

    if not (shutil.which("systemd-run") and shutil.which("systemctl")):
        return None
    slice_name = f"agency-probe-{os.getpid()}.slice"
    try:
        r = subprocess.run(
            [
                "systemd-run",
                "--user",
                "--scope",
                "--quiet",
                "--collect",
                f"--slice={slice_name}",
                "--",
                "cat",
                "/proc/self/cgroup",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode != 0 or not r.stdout.startswith("0::"):
        return None
    # systemd enables controllers on a slice only on demand, so the slice's own
    # cgroup.controllers under-reports. What can actually be limited is what the
    # user manager (user@UID.service) has delegated to it.
    scope = r.stdout.strip()[3:]
    head, sep, _ = scope.partition(".service/")
    manager = CGROUP_ROOT / ((head + ".service") if sep else str(Path(scope).parent)).lstrip("/")
    try:
        controllers = set((manager / "cgroup.controllers").read_text().split())
    except OSError:
        return None
    if not controllers & {"cpu", "memory"}:
        return None
    extra_args = _negotiate_systemd_arguments(slice_name)
    return None if extra_args is None else (controllers, extra_args)


_TIMESPAN_UNITS = {"us": 1e-6, "ms": 1e-3, "s": 1.0, "min": 60.0, "h": 3600.0}


def _parse_timespan_s(text: str) -> float:
    """systemd timespan ("1.5s", "500ms", "1min 30s") -> seconds."""
    total = 0.0
    for num, unit in re.findall(r"([\d.]+)\s*(us|ms|min|h|s)", text):
        total += float(num) * _TIMESPAN_UNITS[unit]
    return total


class _SystemdDriver(CgroupDriver):
    mechanism = "systemd"

    def __init__(
        self, jail: str, controllers: "set[str]", extra_args: "list[str] | None" = None
    ) -> None:
        super().__init__(jail)
        self._controllers = controllers
        self._extra_args = list(extra_args or [])
        self.enforces = frozenset(controllers & {"cpu", "memory"})
        self._cached_dir: "Path | None" = None
        # systemd treats "-" as a hierarchy separator in slice names.
        self._slice = "agencyjail_" + re.sub(r"[^A-Za-z0-9]", "_", jail) + ".slice"

    def command_prefix(self) -> "list[str]":
        return _systemd_run_prefix(self._slice, self._extra_args)

    def _set_property(self, *props: str) -> bool:
        try:
            return _systemctl("set-property", "--runtime", self._slice, *props).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False

    def set_limits(self, *, cpus: "float | None" = None, memory: "str | None" = None) -> None:
        if cpus is not None:
            if "cpu" not in self._controllers:
                self._warn_once("cpu", "cpu controller not delegated to the user manager")
            elif not self._set_property(f"CPUQuota={max(int(cpus * 100), 1)}%"):
                self._warn_once("cpu", "systemctl set-property CPUQuota failed")
        if memory is not None:
            if "memory" not in self._controllers:
                self._warn_once("memory", "memory controller not delegated to the user manager")
            elif not self._set_property(
                f"MemoryMax={parse_memory_bytes(memory)}", "MemorySwapMax=0"
            ):
                self._warn_once("memory", "systemctl set-property MemoryMax failed")

    def _cgroup_dir(self) -> "Path | None":
        # The slice's path never changes once systemd has placed it, even
        # though the directory itself comes and goes with its scopes.
        if self._cached_dir is not None:
            return self._cached_dir
        try:
            r = _systemctl("show", "-p", "ControlGroup", "--value", self._slice)
        except (OSError, subprocess.TimeoutExpired):
            return None
        cg = r.stdout.strip()
        if r.returncode == 0 and cg:
            self._cached_dir = CGROUP_ROOT / cg.lstrip("/")
        return self._cached_dir

    def read_limits(self) -> "dict[str, float | int | None]":
        limits: "dict[str, float | int | None]" = {"cpus": None, "memory_bytes": None}
        try:
            r = _systemctl("show", "-p", "CPUQuotaPerSecUSec", "-p", "MemoryMax", self._slice)
        except (OSError, subprocess.TimeoutExpired):
            return limits
        props = dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)
        quota = props.get("CPUQuotaPerSecUSec", "infinity")
        if quota != "infinity":
            limits["cpus"] = _parse_timespan_s(quota)
        mem = props.get("MemoryMax", "infinity")
        if mem.isdigit() and int(mem) < 2**62:
            limits["memory_bytes"] = int(mem)
        return limits

    def pids(self) -> "set[int]":
        d = self._cgroup_dir()
        if d is None or not d.is_dir():
            return set()
        # A slice's own cgroup.procs is empty; members live in its scopes.
        found: "set[int]" = set()
        for procs in d.rglob("cgroup.procs"):
            found.update(_read_pids(procs))
        return found

    def kill(self) -> None:
        d = self._cgroup_dir()
        if d is not None and d.is_dir():
            if _try_write(d / "cgroup.kill", 1):
                self._wait_until_empty(self.pids)
            else:
                self._kill_pids(lambda: list(self.pids()))

    def remove(self) -> None:
        self.kill()
        try:
            _systemctl("stop", self._slice)
            _systemctl("revert", self._slice)
        except (OSError, subprocess.TimeoutExpired):
            pass


# ----------------------------------------------------------------------
# cgroup v1
# ----------------------------------------------------------------------


def _probe_v1() -> "dict[str, Path] | None":
    if (CGROUP_ROOT / "cgroup.controllers").exists():
        return None  # unified hierarchy
    found: "dict[str, Path]" = {}
    for c in ("cpu", "memory", "pids", "cpuset"):
        root = CGROUP_ROOT / c
        group = root / _GROUP_DIR
        try:
            if (root / "tasks").exists():
                group.mkdir(exist_ok=True)
                if os.access(group / "tasks", os.W_OK):
                    found[c] = group
        except OSError:
            continue
    return found if found.keys() & {"cpu", "memory"} else None


class _V1Driver(CgroupDriver):
    mechanism = "v1"

    def __init__(self, jail: str, groups: "dict[str, Path]") -> None:
        super().__init__(jail)
        self._dirs = {c: g / jail for c, g in groups.items()}
        self.enforces = frozenset(groups.keys() & {"cpu", "memory"})
        for d in self._dirs.values():
            d.mkdir(exist_ok=True)
        # cpuset children start empty and refuse tasks until populated.
        if "cpuset" in self._dirs:
            for f in ("cpuset.cpus", "cpuset.mems"):
                try:
                    _write(self._dirs["cpuset"] / f, (groups["cpuset"] / f).read_text().strip())
                except OSError:
                    pass

    def command_prefix(self) -> "list[str]":
        return _join_prefix([d / "cgroup.procs" for d in self._dirs.values()])

    def set_limits(self, *, cpus: "float | None" = None, memory: "str | None" = None) -> None:
        if cpus is not None:
            d = self._dirs.get("cpu")
            if d is None:
                self._warn_once("cpu", "cpu controller unavailable; CPU limit not enforced")
            else:
                _try_write(d / "cpu.cfs_period_us", _PERIOD_US)
                if not _try_write(d / "cpu.cfs_quota_us", max(int(cpus * _PERIOD_US), 1000)):
                    self._warn_once("cpu", "could not write cpu.cfs_quota_us")
        if memory is not None:
            d = self._dirs.get("memory")
            if d is None:
                self._warn_once(
                    "memory", "memory controller unavailable; memory limit not enforced"
                )
                return
            limit = parse_memory_bytes(memory)
            memsw = d / "memory.memsw.limit_in_bytes"
            ok = _try_write(d / "memory.limit_in_bytes", limit)
            if memsw.exists():
                # memsw must stay >= limit: when raising, it has to go first.
                if not ok:
                    _try_write(memsw, limit)
                    ok = _try_write(d / "memory.limit_in_bytes", limit)
                _try_write(memsw, limit)
            if not ok:
                self._warn_once("memory", "could not write memory.limit_in_bytes")

    def set_cpuset(self, cpus: "str | None", mems: "str | None") -> None:
        d = self._dirs.get("cpuset")
        for name, val in (("cpuset.cpus", cpus), ("cpuset.mems", mems)):
            if val is not None and not (d is not None and _try_write(d / name, val)):
                self._warn_once(name, f"could not apply {name}={val}")

    def read_limits(self) -> "dict[str, float | int | None]":
        limits: "dict[str, float | int | None]" = {"cpus": None, "memory_bytes": None}
        try:
            if "cpu" in self._dirs:
                quota = int((self._dirs["cpu"] / "cpu.cfs_quota_us").read_text())
                period = int((self._dirs["cpu"] / "cpu.cfs_period_us").read_text())
                if quota > 0:
                    limits["cpus"] = quota / period
            if "memory" in self._dirs:
                mem = int((self._dirs["memory"] / "memory.limit_in_bytes").read_text())
                if mem < 2**62:  # unlimited reads back as ~2**63
                    limits["memory_bytes"] = mem
        except (OSError, ValueError):
            pass
        return limits

    def _read(self) -> "list[int]":
        return sorted({p for d in self._dirs.values() for p in _read_pids(d / "cgroup.procs")})

    def pids(self) -> "set[int]":
        return set(self._read())

    def kill(self) -> None:
        self._kill_pids(self._read)

    def remove(self) -> None:
        self.kill()
        for d in self._dirs.values():
            for _ in range(100):
                try:
                    d.rmdir()
                    break
                except FileNotFoundError:
                    break
                except OSError:
                    time.sleep(0.05)


# ----------------------------------------------------------------------
# Selection
# ----------------------------------------------------------------------


class CgroupFactory:
    """Result of the one-time probe: creates a driver per jail."""

    def __init__(self, mechanism: str, make) -> None:
        self.mechanism = mechanism
        self._make = make

    def for_jail(self, jail: str) -> CgroupDriver:
        return self._make(jail)


_factory_lock = threading.Lock()
_factory_cache: "list[CgroupFactory | None]" = []


def _candidates(choice: str):
    """Usable-looking factories, best first; each probe runs only if reached."""
    if choice in ("auto", "v2"):
        v2 = _probe_v2()
        if v2:
            base, enabled = v2
            atexit.register(lambda: _try_rmdir(base))
            yield CgroupFactory("v2", lambda jail: _V2Driver(jail, base, enabled))
    if choice in ("auto", "systemd"):
        systemd = _probe_systemd()
        if systemd:
            ctrl, extra_args = systemd
            yield CgroupFactory("systemd", lambda jail: _SystemdDriver(jail, ctrl, extra_args))
    if choice in ("auto", "v1"):
        groups = _probe_v1()
        if groups:
            yield CgroupFactory("v1", lambda jail: _V1Driver(jail, groups))


def _verify_membership(factory: "CgroupFactory") -> bool:
    """End-to-end check of a mechanism before it is selected: arguments must
    reach a command behind the driver's prefix unchanged, and a process
    started through it must really show up in the jail's cgroup. Process
    tracking trusts cgroup membership, so a mechanism whose join step silently
    fails (the prefix swallows errors by design) must never be selected, and
    one that alters arguments would corrupt every jailed command."""
    driver = None
    proc = None
    try:
        driver = factory.for_jail(f"probe-{os.getpid()}")
        if not _arguments_survive(driver.command_prefix()):
            return False
        proc = subprocess.Popen(
            [*driver.command_prefix(), "sleep", "30"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if proc.pid in driver.pids():
                return True
            if proc.poll() is not None:
                return False
            time.sleep(0.05)
        return False
    except Exception:
        return False
    finally:
        if proc is not None:
            proc.kill()
            proc.wait()
        if driver is not None:
            with contextlib.suppress(Exception):
                driver.remove()


def _build_factory(choice: str) -> "CgroupFactory | None":
    for factory in _candidates(choice):
        if _verify_membership(factory):
            return factory
        _warn(
            f"cgroup mechanism {factory.mechanism!r} looked usable but failed verification (argument fidelity or cgroup join)"
        )
    return None


def _try_rmdir(path: Path) -> None:
    try:
        path.rmdir()  # only succeeds once every jail cgroup is gone
    except OSError:
        pass


def select_cgroup_factory() -> "CgroupFactory | None":
    """Probe once per process; None means no mechanism is usable."""
    with _factory_lock:
        if not _factory_cache:
            choice = os.environ.get(_ENV, "auto").strip().lower() or "auto"
            factory = None if choice in ("off", "0", "none") else _build_factory(choice)
            if factory is None and choice not in ("off", "0", "none"):
                _warn(
                    "no usable cgroup mechanism found (need a delegated cgroup v2 subtree, "
                    "a systemd user manager with cpu/memory delegated, or writable v1 "
                    "controllers); chroot CPU/memory limits will NOT be enforced"
                )
            _factory_cache.append(factory)
        return _factory_cache[0]


def reset_cgroup_factory_for_tests() -> None:
    with _factory_lock:
        _factory_cache.clear()

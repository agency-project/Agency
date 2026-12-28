"""Launch and discover the sandbox-side Harness Manager daemon.

The host resolves where the harness binary actually lives -- an explicit
`harness_adapter.binary_path`, else the pinned install in Agency's managed
harness directory (see `resolve_harness_binary()` in `harness/executable.py`;
the install directory is mounted at its original host path, so this is where
it's found) -- launches the daemon process detached, then polls its `/health`
endpoint until it's up or the timeout below elapses.

Validating the binary actually starts is
the daemon's own job, done against itself once it's running (see
`HarnessManager._run_adapter_request()` in `harness/daemon.py` and
`prepare_harness_executable_local()` in `harness/executable.py`) -- a
failure there is reported back over the daemon's existing long-lived
`/harness_attempt` connection to the host, the same way any other attempt
failure is: as a `HarnessAttemptResult(ok=False, error_message=...)`.

Ensuring the daemon's required Python packages are importable can *not*
happen that same way, though: importing `agency.harness.daemon` at all
already pulls in most of them transitively (fastapi/uvicorn directly,
openai/httpx/mcp/cloudpickle via `agency`'s own package `__init__`), so a
missing one means the daemon process cannot even start far enough to run
that check -- see `_package_bootstrap_command()` below, which runs a
dependency-free (no `agency` import) check-and-pip-install script ahead of
`exec`'ing into the daemon module, inside the same detached launch.
"""

from __future__ import annotations

import json
import os
import secrets
import shlex
import subprocess
import tempfile
import time
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from ..utils.agutil import (
    AGENCY_LLM_GATEWAY_CONTAINER_MOUNT,
    AGENCY_LOGS_CONTAINER_MOUNT,
    AGENCY_PACKAGE_CONTAINER_MOUNT,
    validate_uds_path,
)
from ..harness.daemon_exec import ORIGINAL_PATH_VARIABLE, ORIGINAL_PYTHONPATH_VARIABLE
from ..harness.executable import HARNESS_PATH, resolve_harness_binary
from ..harness.rpc_transport import DESKTOP_CONTROL_PORT, NetworkPeer, TRANSPORT_TOKEN_HEADER
from ..sandbox.daemon_exec import container_exec_only
from .clients import HarnessInteractionClient

if TYPE_CHECKING:
    from ..configs.agconfig import agconfig as agconfig_cls
    from .host_servers.host_interaction_server import HostInteractionServer
    from ..sandbox.agsandbox import agSandbox

_CONTAINER_GATEWAY_DIR = AGENCY_LLM_GATEWAY_CONTAINER_MOUNT
_INSTALL_RETRIES = 5
_INSTALL_RETRY_DELAY_S = 5
_READY_POLL_INTERVAL_S = 0.5

# Checked (and installed, if the harness Python isn't pinned) by a
# dependency-free pre-exec step *before* this module is ever imported -- see
# `_package_bootstrap_command()` in `engine/harness_daemon_launcher.py`.
# Importing this module already needs all of these transitively (fastapi/
# uvicorn directly, the rest via `agency`'s own package `__init__`), so by
# the time any code here runs, they're already guaranteed present.
_REQUIRED_HARNESS_PACKAGES = (
    "fastapi",
    "uvicorn",
    "openai",
    "httpx",
    "mcp",
    "pyseccomp",
    "cloudpickle",
    "pyte",
)


def _daemon_log_path(engine_name: str) -> str:
    # Per-engine, not a shared "daemon.log": every agent in a run mounts the
    # same host logs/ directory at this same container path, so a single
    # shared filename would have concurrently-launching agents truncate each
    # other's daemon output.
    return f"{AGENCY_LOGS_CONTAINER_MOUNT}/daemon-{engine_name}.log"


@dataclass(frozen=True)
class DaemonHandle:
    host_uds_path: str
    sandbox_uds_path: str
    container_host_uds_path: str
    container_sandbox_uds_path: str
    engine_name: str
    # Authorizes exec commands sent to the daemon; empty when the daemon serves none.
    exec_token: str = field(default="", repr=False)
    host_network_peer: NetworkPeer | None = None
    sandbox_network_peer: NetworkPeer | None = None

    def client(self, timeout_s: "float | None" = 300.0) -> HarnessInteractionClient:
        if self.sandbox_network_peer is not None:
            return HarnessInteractionClient(
                self.sandbox_uds_path, timeout_s=timeout_s, peer=self.sandbox_network_peer
            )
        return HarnessInteractionClient(self.sandbox_uds_path, timeout_s=timeout_s)


# The UI relay lives in the host process. Preserve its observation path without
# returning a network credential in receipts, events, or dashboard results.
_network_daemons: weakref.WeakValueDictionary[str, DaemonHandle] = weakref.WeakValueDictionary()


def observation_client(path: str, timeout_s: float) -> HarnessInteractionClient:
    handle = _network_daemons.get(path)
    if handle is not None:
        return handle.client(timeout_s=timeout_s)
    return HarnessInteractionClient(path, timeout_s=timeout_s)


def _sandbox_socket_path(host_uds_path: str) -> Path:
    host_socket = Path(host_uds_path)
    if host_socket.name == "host.sock":
        name = "sandbox.sock"
    elif host_socket.name.startswith("host-"):
        name = f"sandbox-{host_socket.name.removeprefix('host-')}"
    else:
        name = f"sandbox-{host_socket.name}"
    return host_socket.with_name(name)


def _container_socket_path(host_path: Path) -> str:
    return f"{_CONTAINER_GATEWAY_DIR}/{host_path.name}"


def _daemon_config(agconfig: "agconfig_cls | None") -> dict:
    """Forward adapter and ptrace settings plus the daemon's sandbox controls."""
    if agconfig is None:
        return {}
    # Reject system-owned names and ports here, on the host, rather than
    # inside the detached daemon where the error would only reach its log.
    agconfig.sandbox.validate_env_vars()
    agconfig.sandbox.validate_harness_api_ports()
    limit = agconfig.sandbox.exec_report_output_max_bytes
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("sandbox.exec_report_output_max_bytes must be an integer, 0 or more")
    # The daemon needs harness/ptrace knobs, not host credentials or live
    # Python objects. Keeping this allow-list narrow also keeps secrets out
    # of the detached process command line.
    config = {
        "llm_provider": agconfig.llm.provider,
        "harness_adapter": agconfig.harness_adapter.safe_snapshot(),
        "ptrace": {
            "enabled": agconfig.ptrace.enabled,
            "syscalls": list(agconfig.ptrace.syscalls),
            "file_access": agconfig.ptrace.file_access,
            "profiler": agconfig.ptrace.profiler,
            "disable_harness_native_sandbox": agconfig.ptrace.disable_harness_native_sandbox,
            "time_control": agconfig.ptrace.time_control,
            "time_realtime": agconfig.ptrace.time_realtime,
        },
        "sandbox": {
            # Whether the daemon may pip-install a missing required package
            # into itself: only the unpinned default ("python3") interpreter
            # is allowed to self-heal that way -- see HarnessManager's own
            # bootstrap stage in harness/daemon.py.
            "harness_python_path": agconfig.sandbox.harness_python_path,
            "env_vars": dict(agconfig.sandbox.env_vars),
            "harness_api_ports": list(agconfig.sandbox.harness_api_ports),
            "exec_report_output_max_bytes": agconfig.sandbox.exec_report_output_max_bytes,
        },
    }
    if (
        agconfig.agent.annotation_arm != "baseline"
        or agconfig.agent.native_trace_file
        or agconfig.agent.cli_mode
    ):
        config["agent"] = {
            "annotation_arm": agconfig.agent.annotation_arm,
            "native_trace_file": agconfig.agent.native_trace_file,
            "experiment_run_id": agconfig.agent.experiment_run_id,
            "experiment_agent_id": agconfig.agent.experiment_agent_id,
            "cli_mode": agconfig.agent.cli_mode,
            "cli_arguments": list(agconfig.agent.cli_arguments),
        }
    return config


def _package_bootstrap_command(
    harness_python: str,
    packages: "tuple[str, ...]",
    install_missing: bool,
    *,
    engine_name: str,
    container_host_uds_path: str,
    host_network_peer: NetworkPeer | None = None,
    transport_file: str | None = None,
) -> str:
    """A dependency-free (no `agency` import) check-and-pip-install, run
    ahead of `exec`'ing into `agency.harness.daemon` itself -- see this
    module's own docstring for why the daemon can't do this check on
    itself. Mirrors `agutil.ensure_python_packages_locally()`'s logic
    exactly; that version is for call sites already deep inside a running
    agency process (e.g. the native harness adapter), where importing
    `agency` is already a given.

    Pings the host's existing `/interaction/daemon_ping` over `--host-uds` at each
    stage (pure stdlib HTTP-over-AF_UNIX -- no `httpx`, since nothing from
    `agency` is importable yet either): both to print a live "still
    booting, here's what" line in place of the old silent wait (previously
    visible only via the daemon log's tail, and only after a timeout), and
    so `ensure_harness_daemon()`'s own wait loop can reset its deadline on
    each fresh ping -- the daemon can now genuinely take however long a
    cold pip install takes, capped by silence, not by a fixed total.
    """
    script = (
        "import http.client, importlib, json, os, socket, subprocess, sys, sysconfig, time\n"
        "from urllib.parse import urlsplit\n"
        f"ENGINE = {engine_name!r}\n"
        f"HOST_UDS = {container_host_uds_path!r}\n"
        f"HOST_URL = {host_network_peer.url if host_network_peer else None!r}\n"
        f"TRANSPORT_FILE = {transport_file!r}\n"
        f"TRANSPORT_HEADER = {TRANSPORT_TOKEN_HEADER!r}\n"
        "\n"
        "class _UDSConnection(http.client.HTTPConnection):\n"
        "    def connect(self):\n"
        "        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n"
        "        self.sock.settimeout(self.timeout)\n"
        "        self.sock.connect(HOST_UDS)\n"
        "\n"
        "def ping(stage, ok=True):\n"
        "    mark = '▶' if ok is None else ('✓' if ok else '✗')\n"
        "    body = json.dumps({\n"
        "        'type': 'harness_bootstrap_progress',\n"
        "        'payload': {'engine': ENGINE, 'stage': stage, 'ok': ok},\n"
        "        'term_message': f'[{ENGINE}] BOOT {mark}   {stage}',\n"
        "        'print_to_terminal': True,\n"
        "    }).encode()\n"
        "    try:\n"
        "        headers = {'Content-Type': 'application/json'}\n"
        "        if HOST_URL:\n"
        "            with open(TRANSPORT_FILE) as handle:\n"
        "                headers[TRANSPORT_HEADER] = json.load(handle)['host']\n"
        "            conn = http.client.HTTPConnection(urlsplit(HOST_URL).netloc, timeout=3)\n"
        "        else:\n"
        "            conn = _UDSConnection('localhost', timeout=3)\n"
        "        conn.request('POST', '/interaction/daemon_ping', body=body, headers=headers)\n"
        "        response = conn.getresponse()\n"
        "        response.read()\n"
        "        conn.close()\n"
        "        if response.status != 200:\n"
        "            print(f'bootstrap ping rejected: HTTP {response.status}', file=sys.stderr)\n"
        "    except Exception as exc:\n"
        "        print(f'bootstrap ping failed: {exc}', file=sys.stderr)  # never abort bootstrap\n"
        "\n"
        f"_INSTALL_RETRIES = {_INSTALL_RETRIES}\n"
        f"_INSTALL_RETRY_DELAY_S = {_INSTALL_RETRY_DELAY_S}\n"
        f"packages = {packages!r}\n"
        f"install_missing = {install_missing!r}\n"
        "ping('checking required packages', ok=None)\n"
        "missing = []\n"
        "for pkg in packages:\n"
        "    try:\n"
        "        importlib.import_module(pkg)\n"
        "    except ImportError:\n"
        "        missing.append(pkg)\n"
        "if not missing:\n"
        "    ping('all required packages already present')\n"
        "    ping('starting harness daemon', ok=None)\n"
        "    raise SystemExit(0)\n"
        "if not install_missing:\n"
        "    msg = f'Pinned harness Python lacks {missing}; refusing package "
        "installation during an experiment'\n"
        "    ping(msg, ok=False)\n"
        "    sys.exit(msg)\n"
        f"ping(f'installing missing packages: {{missing}}', ok=None)\n"
        "def install():\n"
        "    with socket.create_connection(('pypi.org', 443), timeout=30):\n"
        "        pass\n"
        "    marker = os.path.join(sysconfig.get_path('stdlib'), 'EXTERNALLY-MANAGED')\n"
        "    flags = ['--break-system-packages'] if os.path.exists(marker) else []\n"
        "    subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', "
        "*flags, *missing], timeout=600, check=True)\n"
        "\n"
        "for retry in range(_INSTALL_RETRIES + 1):\n"
        "    try:\n"
        "        install()\n"
        "        break\n"
        "    except Exception as exc:\n"
        "        if retry == _INSTALL_RETRIES:\n"
        "            msg = f'failed to install {missing} after {_INSTALL_RETRIES} retries: {exc}'\n"
        "            ping(msg, ok=False)\n"
        "            sys.exit(msg)\n"
        "        ping(f'install failed ({exc}); retry {retry + 1}/{_INSTALL_RETRIES} "
        "in {_INSTALL_RETRY_DELAY_S}s', ok=None)\n"
        "        time.sleep(_INSTALL_RETRY_DELAY_S)\n"
        "ping(f'installed: {missing}')\n"
        "ping('starting harness daemon', ok=None)\n"
    )
    return f"{shlex.quote(harness_python)} -c {shlex.quote(script)}"


def _is_ready(
    handle: DaemonHandle,
    timeout_s: float = 0.5,
    *,
    client: "HarnessInteractionClient | None" = None,
) -> bool:
    """One /health probe. A caller polling repeatedly passes its own *client*
    so the connection is reused; otherwise a one-shot client is used."""
    try:
        if client is not None:
            return client.is_ready()
        with handle.client(timeout_s=timeout_s) as one_shot_client:
            return one_shot_client.is_ready()
    except Exception:
        return False


def _host_daemon_log_path(sandbox: "agSandbox", engine_name: str) -> Path:
    """Host-side counterpart of `_daemon_log_path()` -- must match
    agsandbox.py's own derivation of the `_agency_logs` mount source."""
    from ..utils.agutil import _DEFAULT_LOG_DIR

    db_path = sandbox.agconfig.data_logger.db_path
    log_dir = Path(db_path).parent if db_path else _DEFAULT_LOG_DIR
    return log_dir / f"daemon-{engine_name}.log"


def _preclaim_host_daemon_log(sandbox: "agSandbox", engine_name: str) -> None:
    """Touch this engine's daemon log host-side, world-writable, before the
    container's root process can create it first and leave it root-owned."""
    path = _host_daemon_log_path(sandbox, engine_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=True)
    path.chmod(0o666)


def _chown_for_daemon_uid(daemon_uid: int, paths: "list[Path]") -> None:
    """Hand files/directories the daemon must write to its uid. Requires
    passwordless sudo (the same privilege the one-time chroot template build
    uses); a failure here fails the launch loudly rather than letting the
    daemon die on an EPERM halfway through boot."""
    targets = [str(p) for p in paths if p is not None and Path(p).exists()]
    if not targets:
        return
    result = subprocess.run(
        ["sudo", "-n", "chown", f"{daemon_uid}:{daemon_uid}", *targets],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"could not chown the daemon's files to uid {daemon_uid} "
            f"(sudo -n chown failed: {result.stderr.strip()[:200]})"
        )


def _register_cpu_pinning(sandbox, handle) -> None:
    """Send the daemon the CPUs its processes are pinned to, now and after each change of
    the sandbox's CPU limit, when the backend applies that limit by pinning."""
    register = getattr(getattr(sandbox, "_backend", None), "set_cpu_pin_sink", None)
    if register is None or sandbox._backend.cpu_pinning_is_fallback() is not True:
        return

    def deliver(cpus: "list[int] | None") -> None:
        with handle.client(timeout_s=10) as client:
            client.set_cpu_affinity(cpus)

    register(deliver)


def _register_memory_cap(sandbox, handle) -> None:
    """Send the daemon the per-task address-space cap, now and after each change of the
    sandbox's memory limit, when the backend applies that limit as an RLIMIT_AS cap."""
    register = getattr(getattr(sandbox, "_backend", None), "set_memory_cap_sink", None)
    if register is None or sandbox._backend.memory_cap_is_fallback() is not True:
        return

    def deliver(limit_bytes: "int | None") -> None:
        with handle.client(timeout_s=10) as client:
            client.set_memory_cap(limit_bytes)

    register(deliver)


def _exec_token_file(sandbox_socket: Path) -> Path:
    return sandbox_socket.with_name(f"{sandbox_socket.name}.exec-token")


def _write_exec_token_file(path: Path, token: str, daemon_uid: "int | None" = None) -> None:
    """Leave *token* where the daemon reads it at start, readable by its owner only. The host
    removes the file once the daemon is ready (or has failed to start). With a *daemon_uid* the
    directory and the file belong to that uid, so the file is put there with sudo."""
    if daemon_uid is not None:
        with tempfile.TemporaryDirectory(prefix="agency-exec-token-") as directory:
            source = Path(directory) / "token"
            _write_exec_token_file(source, token)
            owner = str(daemon_uid)
            result = subprocess.run(
                ["sudo", "-n", "install", "-T", "-m", "0600", "-o", owner, "-g", owner]
                + [str(source), str(path)],
                capture_output=True,
                text=True,
                timeout=30,
            )
        if result.returncode != 0:
            raise RuntimeError(
                f"could not give the exec token to uid {daemon_uid} "
                f"(sudo -n install failed: {result.stderr.strip()[:200]})"
            )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(token)


def _remove_exec_token_file(path: Path, daemon_uid: "int | None" = None) -> None:
    if daemon_uid is None:
        path.unlink(missing_ok=True)
    elif path.exists():
        subprocess.run(
            ["sudo", "-n", "rm", "-f", str(path)], capture_output=True, text=True, timeout=30
        )


def _register_exec_token(progress_source, handle: DaemonHandle) -> None:
    """Tell this run's host interaction server which token the daemon reports commands with."""
    register = getattr(progress_source, "register_exec_token", None)
    if register is not None and handle.exec_token:
        register(handle.exec_token)


def _register_daemon(sandbox, handle):
    _register_cpu_pinning(sandbox, handle)
    _register_memory_cap(sandbox, handle)
    # The daemon is infrastructure, not a user background job. Explicitly
    # register its PID so a liveness refresh can still discover user children.
    if not hasattr(sandbox, "_register_harness_pid"):
        return  # Minimal direct-call sandbox adapters may not track processes.
    try:
        with handle.client(timeout_s=1) as client:
            identity = client.daemon_identity()
        if identity is not None:
            sandbox._register_harness_pid(*identity)
        elif getattr(getattr(sandbox, "_backend", None), "IMAGE_KIND", None) != "host":
            print(
                "[engine] WARNING: harness daemon did not report its PID; hibernation may be deferred"
            )
    except Exception as exc:
        print(
            f"[engine] WARNING: harness daemon PID registration unavailable: {type(exc).__name__}"
        )


def _launch_host_daemon(
    sandbox,
    handle: DaemonHandle,
    engine_name: str,
    harness: str,
    config_json: str,
    log_path: str,
    handles: dict,
    progress_source,
    timeout_s: float,
    *,
    harness_api_ports: "list[int] | None" = None,
) -> DaemonHandle:
    """Start the daemon as a child of this process on the host.

    It keeps this process's terminal and job, so a CLI it launches in CLI mode
    can use that terminal; its own prints go to *log_path*. It runs this
    process's interpreter and package, so nothing is installed.
    """
    import sys

    from ..utils.agutil import agency_package_dir

    # Let the kernel pick an ephemeral port unless the config supplies its own
    # candidate ports (forwarded via --config-json).
    port_argument = "" if harness_api_ports else " --harness-api-port 0"
    command = (
        f"exec env AGENCY_DAEMON_LOG={shlex.quote(log_path)} "
        f"PYTHONPATH={shlex.quote(str(agency_package_dir()))} "
        # runpy warns before the daemon can move its output to the log, and
        # that stderr is the terminal a CLI is about to use in CLI mode.
        f"{shlex.quote(sys.executable)} -W ignore::RuntimeWarning -m agency.harness.daemon "
        f"--sandbox-uds {shlex.quote(handle.container_sandbox_uds_path)} "
        f"--host-uds {shlex.quote(handle.container_host_uds_path)} "
        f"--engine-name {shlex.quote(engine_name)} "
        f"--harness {shlex.quote(harness)} "
        f"--config-json {shlex.quote(config_json)}"
        f"{port_argument}"
    )
    if progress_source is not None:
        progress_source.bootstrap_failure = None
    sandbox.exec_detached(command, workdir=sandbox._backend.workspace_path)
    deadline = time.monotonic() + timeout_s
    exit_code = None
    poll_client = handle.client(timeout_s=0.5)
    try:
        while time.monotonic() < deadline:
            if _is_ready(handle, client=poll_client):
                _register_daemon(sandbox, handle)
                from ..observability.profiler import agprof

                pid = sandbox._backend.detached_pid()
                if pid is not None:
                    agprof.host_workload_started(str(sandbox._agname), pid)
                handles[engine_name] = handle
                return handle
            exit_code = sandbox._backend.detached_exit_code()
            if exit_code is not None:
                break
            time.sleep(0.05)
    finally:
        poll_client.close()
    try:
        log_tail = Path(log_path).read_text(errors="replace")[-4000:]
    except OSError as exc:
        log_tail = f"could not read daemon log: {exc}"
    reason = (
        f"exited with status {exit_code}"
        if exit_code is not None
        else f"did not become ready at {handle.sandbox_uds_path!r} within {timeout_s}s"
    )
    raise RuntimeError(f"Harness Manager {reason}. Log ({log_path}):\n{log_tail}")


def ensure_harness_daemon(
    sandbox: "agSandbox",
    host_uds_path: str,
    engine_name: str,
    harness: str,
    *,
    agconfig: "agconfig_cls | None" = None,
    timeout_s: float = 600.0,
    progress_source: "HostInteractionServer | None" = None,
    host_network_peer: NetworkPeer | None = None,
) -> DaemonHandle:
    """Ensure one ready Harness Manager exists for this engine and sandbox.

    `progress_source`, when given, is this engine's own host-side
    `HostInteractionServer` -- the same process the bootstrap's `/interaction/daemon_ping`
    pings land on, so no network round trip is needed to observe them. Each
    fresh ping resets the wait deadline to `timeout_s` from *now*, so a
    genuinely slow-but-progressing cold pip install isn't penalized by a
    fixed total; only actual silence (a hung or crashed bootstrap) times out.
    """
    config = agconfig if agconfig is not None else sandbox.agconfig
    on_host = getattr(sandbox._backend, "HOST_PATHS_ARE_SANDBOX_PATHS", False)
    gateway_directory = None if on_host else getattr(sandbox, "_gateway_directory", None)
    host_path = Path(validate_uds_path(host_uds_path, directory=gateway_directory))
    sandbox_path = _sandbox_socket_path(str(host_path))
    validate_uds_path(sandbox_path, directory=gateway_directory)

    handles = getattr(sandbox, "_agency_harness_daemon_handles", None)
    if handles is None:
        handles = {}
        # The handle map lives on the facade; the backend reaches it through
        # the same attribute so both views share one registry per sandbox.
        sandbox._agency_harness_daemon_handles = handles
        sandbox._backend._agency_harness_daemon_handles = handles

    existing = handles.get(engine_name)
    if existing is not None and _is_ready(existing):
        if existing.host_uds_path != str(host_path):
            raise ValueError(
                "Cannot change the host socket path while the harness daemon is running"
            )
        if getattr(existing, "host_network_peer", None) == host_network_peer:
            _register_exec_token(progress_source, existing)
            _register_daemon(sandbox, existing)
            return existing

    sandbox_peer = None
    if host_network_peer is not None:
        # One published listener per sandbox. The engine's sandbox lock
        # serializes attempts, so release any previous idle daemon first.
        for prior in list(handles.values()):
            if prior.sandbox_network_peer is not None and _is_ready(prior):
                with prior.client(timeout_s=5) as client:
                    if not client.shutdown_daemon():
                        raise RuntimeError("Could not retire the previous Docker Desktop daemon")
                deadline = time.monotonic() + 10
                while _is_ready(prior) and time.monotonic() < deadline:
                    time.sleep(0.05)
                if _is_ready(prior):
                    raise RuntimeError("The previous Docker Desktop daemon did not stop")
            _network_daemons.pop(prior.sandbox_uds_path, None)
        handles.clear()
        sandbox_peer = NetworkPeer(sandbox._backend.desktop_control_url(), secrets.token_hex(32))

    serves_exec = bool(config.sandbox.daemon_exec_enabled) and not on_host
    handle = DaemonHandle(
        host_uds_path=str(host_path),
        sandbox_uds_path=str(sandbox_path),
        container_host_uds_path=(
            str(host_path) if on_host else validate_uds_path(_container_socket_path(host_path))
        ),
        container_sandbox_uds_path=(
            str(sandbox_path)
            if on_host
            else validate_uds_path(_container_socket_path(sandbox_path))
        ),
        engine_name=engine_name,
        exec_token=secrets.token_hex(32) if serves_exec else "",
        host_network_peer=host_network_peer,
        sandbox_network_peer=sandbox_peer,
    )
    daemon_config = _daemon_config(config)
    pins_cpus = getattr(sandbox._backend, "cpu_pinning_is_fallback", None)
    if pins_cpus is not None and pins_cpus() is True:
        daemon_config.setdefault("ptrace", {})["cpu_pinning"] = True
    target = getattr(sandbox._backend, "execution_target", None) if sandbox_peer else None
    binary_path = (
        resolve_harness_binary(harness, config, target=target)
        if target is not None
        else resolve_harness_binary(harness, config)
    )
    if binary_path is not None:
        daemon_config.setdefault("harness_adapter", {})["binary_path"] = binary_path
    if on_host:
        daemon_config.setdefault("sandbox", {}).update(
            backend="host", host_workspace=sandbox._backend.workspace_path
        )
    config_json = json.dumps(daemon_config, separators=(",", ":"))
    harness_python = config.sandbox.harness_python_path or "python3"

    log_path = _daemon_log_path(engine_name)
    if on_host:
        log_path = str(_host_daemon_log_path(sandbox, engine_name))
    _preclaim_host_daemon_log(sandbox, engine_name)

    if on_host:
        return _launch_host_daemon(
            sandbox,
            handle,
            engine_name,
            harness,
            config_json,
            log_path,
            handles,
            progress_source,
            timeout_s,
            harness_api_ports=config.sandbox.harness_api_ports,
        )

    transport_file = sandbox_path.with_suffix(".transport")
    guest_transport_file = _container_socket_path(transport_file)
    transport_args = ""
    daemon_host = handle.container_host_uds_path
    if host_network_peer is not None:
        daemon_host = host_network_peer.url
        transport_args = (
            f"--transport-file {shlex.quote(guest_transport_file)} "
            f"--control-port {DESKTOP_CONTROL_PORT} "
            f"--execution-target {shlex.quote('-'.join(target))} "
        )
    bootstrap = _package_bootstrap_command(
        harness_python,
        _REQUIRED_HARNESS_PACKAGES,
        config.sandbox.harness_python_path is None,
        engine_name=engine_name,
        container_host_uds_path=handle.container_host_uds_path,
        **(
            {"host_network_peer": host_network_peer, "transport_file": guest_transport_file}
            if host_network_peer is not None
            else {}
        ),
    )
    # A chroot sandbox shares the host's network stack, so daemons of
    # different agents must not all bind the fixed default port; let the
    # kernel pick one each, unless the config lists its own candidates.
    shares_host_network = getattr(type(sandbox._backend), "IMAGE_KIND", "") == "chroot"
    port_argument = (
        "--harness-api-port 0 "
        if shares_host_network and not config.sandbox.harness_api_ports
        else ""
    )
    token_file = _exec_token_file(sandbox_path)
    token_argument = (
        f"--exec-token-file {shlex.quote(_container_socket_path(token_file))} "
        if handle.exec_token
        else ""
    )
    daemon_cmd = (
        f"exec {shlex.quote(harness_python)} -m agency.harness.daemon "
        f"{port_argument}"
        f"{transport_args}"
        f"{token_argument}"
        f"--sandbox-uds {shlex.quote(handle.container_sandbox_uds_path)} "
        f"--host-uds {shlex.quote(daemon_host)} "
        f"--engine-name {shlex.quote(engine_name)} "
        f"--harness {shlex.quote(harness)} "
        f"--config-json {shlex.quote(config_json)}"
    )
    # `exec > log 2>&1` (redirecting the launch shell's own fds) rather than
    # a trailing `> log 2>&1` on one command -- the bootstrap stage must land
    # in the same log a ready-timeout tails, and it runs as its own command
    # ahead of the final `exec` into the daemon module. `export` (not a bare
    # assignment) is what makes PYTHONPATH -- a variable that, unlike PATH,
    # doesn't already exist in the environment -- actually inherited by the
    # bootstrap and daemon child processes: a plain `VAR=val` before a
    # redirect-only `exec` persists it only as a shell variable, per POSIX,
    # not into the process environment new child processes read from.
    command = (
        f'export {ORIGINAL_PATH_VARIABLE}="$PATH"; '
        f'if [ -n "${{PYTHONPATH+x}}" ]; then '
        f'export {ORIGINAL_PYTHONPATH_VARIABLE}="$PYTHONPATH"; fi; '
        f"export PATH={HARNESS_PATH} "
        f"PYTHONPATH={shlex.quote(AGENCY_PACKAGE_CONTAINER_MOUNT)}; "
        f"exec > {shlex.quote(log_path)} 2>&1; "
        f"{bootstrap} && {daemon_cmd}"
    )

    # A per-agent daemon uid (agconfig.sandbox.daemon_uid) runs the daemon --
    # and the whole process tree beneath it -- as that uid instead of the
    # engine user's: cross-agent signaling becomes impossible because signal
    # permission requires the same uid, while ptrace (ancestor rule), killpg
    # (the daemon's own group, same uid) and every exec-path mechanic are
    # unchanged. The uid is applied by the chroot backend: every engine-side
    # jail exec of this sandbox (the detached daemon start included) runs
    # under `sudo -n setpriv --reuid …` (see chroot.py _run_unshared), so the
    # jail's `unshare --user --map-root-user` maps inside-root to that uid
    # with no in-jail privilege step (sudo is not in the filesystem template,
    # and a subuid is not reachable from inside a single-pair userns map).
    # The uid's files must exist and be writable BEFORE the daemon starts:
    # its log file and the LLM gateway directory (mode 0700, engine-owned) are
    # chowned here; the workspace directory was chowned by the backend at
    # materialization.
    daemon_uid = getattr(config.sandbox, "daemon_uid", None)
    if daemon_uid is not None:
        # The log file is named by its CONTAINER path (AGENCY_LOGS_CONTAINER_MOUNT/…);
        # the chown runs engine-side, so map it through the _agency_logs mount to the
        # host directory the mount sources from, and pre-create it (the daemon's
        # `exec > log` redirect opens, not creates-with-permissions: a file that
        # exists engine-owned 0644 would be unwritable to the daemon's uid).
        host_log = None
        for _name, (host, container, _mode) in sandbox.agconfig.sandbox.mounts.items():
            if container == AGENCY_LOGS_CONTAINER_MOUNT:
                host_log = Path(host) / Path(log_path).name
                break
        if host_log is not None:
            host_log.parent.mkdir(parents=True, exist_ok=True)
            host_log.touch(exist_ok=True)
        _chown_for_daemon_uid(daemon_uid, [host_log, sandbox._gateway_directory])
        # The gateway directory arrives mode 0700 from mkdtemp: once it belongs
        # to the daemon uid the ENGINE can no longer traverse it to reach the
        # daemon's sandbox socket for its readiness poll and every later
        # client connection. Open the traverse bits (0755); the sockets inside
        # carry their own rw-rw-rw- permissions, so nothing else changes.
        subprocess.run(
            ["sudo", "-n", "chmod", "0755", str(sandbox._gateway_directory)],
            capture_output=True,
            text=True,
            timeout=30,
        )

    if progress_source is not None:
        progress_source.bootstrap_failure = (
            None  # a failure from an earlier launch must not abort this one
        )

    def remove_credentials():
        _remove_exec_token_file(token_file, daemon_uid)
        if host_network_peer is not None:
            _remove_exec_token_file(transport_file, daemon_uid)

    try:
        if handle.exec_token:
            _write_exec_token_file(token_file, handle.exec_token, daemon_uid)
            _register_exec_token(progress_source, handle)
        if host_network_peer is not None:
            _write_exec_token_file(
                transport_file,
                json.dumps({"host": host_network_peer.token, "daemon": sandbox_peer.token}),
                daemon_uid,
            )

        sandbox.exec_detached(command, workdir="/workspace")
    except BaseException:
        remove_credentials()
        raise

    deadline = time.monotonic() + timeout_s
    last_seen_ping_ts = None
    bootstrap_failure = None
    # One client for the whole wait: httpx reconnects on its own while the
    # daemon's socket does not exist yet.
    poll_client = handle.client(timeout_s=0.5)
    try:
        while time.monotonic() < deadline:
            if _is_ready(handle, client=poll_client):
                remove_credentials()
                _register_daemon(sandbox, handle)
                handles[engine_name] = handle
                if sandbox_peer is not None:
                    _network_daemons[handle.sandbox_uds_path] = handle
                    from ..observability.profiler import agprof

                    def sample_guest():
                        with handle.client(timeout_s=0.5) as client:
                            return client.resource_sample()

                    agprof.register_guest_metrics(str(sandbox._agname), sample_guest)
                return handle
            bootstrap_failure = getattr(progress_source, "bootstrap_failure", None)
            if bootstrap_failure is not None:
                break
            if progress_source is not None:
                ping_ts = progress_source.last_bootstrap_ping_ts
                if ping_ts is not None and ping_ts != last_seen_ping_ts:
                    last_seen_ping_ts = ping_ts
                    deadline = time.monotonic() + timeout_s
            time.sleep(_READY_POLL_INTERVAL_S)
    finally:
        poll_client.close()
        remove_credentials()

    try:
        # Not through the daemon, which is the thing that failed to start.
        with container_exec_only():
            log_tail, _ = sandbox.exec(
                f"tail -c 4000 {shlex.quote(log_path)} 2>/dev/null",
                timeout=10,
            )
    except Exception as exc:
        log_tail = f"could not read daemon log: {exc}"
    raise RuntimeError(
        f"Harness Manager bootstrap failed: {bootstrap_failure}. Log ({log_path}):\n{log_tail}"
        if bootstrap_failure is not None
        else f"Harness Manager did not become ready at {handle.sandbox_uds_path!r} "
        f"within {timeout_s}s. Log ({log_path}):\n{log_tail}"
    )


__all__ = ["DaemonHandle", "ensure_harness_daemon"]

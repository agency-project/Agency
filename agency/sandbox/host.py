"""Host passthrough sandbox: the working directory and processes of the
calling user, with no isolation.

Every sandbox operation runs directly on the host, so a path inside this
"sandbox" is the same path outside it and nothing is mounted, copied or
rolled back. It exists so the engine and harness daemon can run a coding
CLI in CLI mode in the user's own project, through the same boot sequence as an
isolated run. `checkpoint`, `commit` and `restore` do not snapshot anything.
"""

from __future__ import annotations

import subprocess
import threading
from pathlib import Path

from ..observability.profiler import agprof
from ..configs.agconfig import agconfig as agconfig_cls
from .base import AgSandboxBackendFields, agsandbox_backend, run_with_unkillable_child_grace

_DETACHED_STOP_TIMEOUT_S = 10.0


class _HostBackend(agsandbox_backend):
    IMAGE_KIND = "host"

    # Consulted by the daemon launcher: host paths need no translation
    # into a mount namespace.
    HOST_PATHS_ARE_SANDBOX_PATHS = True

    # The caller's own tools keep seeing the caller's own GPUs.
    SCOPES_GPU_VISIBILITY = False

    # The host process table is shared with every other process of the user.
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
        self._name = name
        self._mounts = mounts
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
        self._watched_pids: dict[int, float] = {}
        self._daemon_pids: set[int] = set()
        self._ptrace_managed_pids: set[int] = set()
        self._baseline_pids = None
        self._checkpoint_image: "str | None" = checkpoint_image
        self._destroyed = False
        self._detached: "list[subprocess.Popen]" = []
        self._detached_lock = threading.Lock()
        self._agconfig = agconfig if agconfig is not None else agconfig_cls()
        self._validate_config(self._agconfig)
        if checkpoint_image is not None:
            raise NotImplementedError("The host backend cannot restore filesystem snapshots")
        self.workspace_path = str(Path(self._agconfig.sandbox.host_workspace or ".").resolve())
        if not Path(self.workspace_path).is_dir():
            raise NotADirectoryError(self.workspace_path)

    def _validate_config(self, config) -> None:
        super()._validate_config(config)
        if (
            config.resources.effective_idle_cpus(host=True) is not None
            or config.resources.idle_memory
        ):
            raise NotImplementedError("The host backend cannot enforce CPU or memory limits")

    def _host_path(self, path: str) -> Path:
        return Path(self.workspace_path) / path

    def _workdir(self, workdir: str) -> str:
        if workdir == "/workspace":
            return self.workspace_path
        if workdir.startswith("/workspace/"):
            return str(self._host_path(workdir.removeprefix("/workspace/")))
        return str(self._host_path(workdir))

    def __getstate__(self) -> dict:
        state = super().__getstate__()
        state["_detached"] = []
        state.pop("_detached_lock", None)
        return state

    def __setstate__(self, state: dict) -> None:
        super().__setstate__(state)
        self._detached_lock = threading.Lock()
        if not hasattr(self, "workspace_path"):
            self.workspace_path = str(Path.cwd())

    def change_config(self, agconfig: "agconfig_cls | None") -> None:
        self._agconfig = agconfig if agconfig is not None else agconfig_cls()
        self._validate_config(self._agconfig)

    def get_config_copy(self) -> "agconfig_cls":
        return self._agconfig.clone()

    def _lifecycle_tag(self) -> str:
        return f"agency/lifecycle-{self._name}".lower()

    # ------------------------------------------------------------------
    # Execution: plain host subprocesses. No GPU environment scoping and
    # no process-table diff, since nothing here owns the host's processes.
    # ------------------------------------------------------------------

    def _container_exec(
        self,
        sh_cmd: str,
        workdir: str = "/workspace",
        timeout: int = AgSandboxBackendFields.DEFAULT_EXEC_TIMEOUT_S,
        stdin: "bytes | None" = None,
        shell: str = "bash",
    ) -> "tuple[str, int]":
        args = [shell, "-c", f"{self._config_env_export()}{sh_cmd}"]
        try:
            completed = run_with_unkillable_child_grace(
                lambda: subprocess.run(
                    args,
                    cwd=self._workdir(workdir),
                    input=stdin,
                    stdin=None if stdin is not None else subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                ),
                args=args,
                timeout=timeout,
                grace_s=self._agconfig.sandbox.unkillable_child_grace_s,
            )
        except subprocess.TimeoutExpired:
            return f"Command timed out after {timeout}s", -1
        except OSError as exc:
            return str(exc), -1
        return completed.stdout.decode("utf-8", errors="replace"), completed.returncode

    def exec(
        self,
        cmd: str,
        workdir: str = "/workspace",
        timeout: int = AgSandboxBackendFields.DEFAULT_EXEC_TIMEOUT_S,
    ) -> "tuple[str, int]":
        return self._container_exec(cmd, workdir=workdir, timeout=timeout)

    def read_file(self, path: str) -> str:
        return self._host_path(path).read_text(encoding="utf-8")

    def read_file_bytes(self, path: str) -> bytes:
        return self._host_path(path).read_bytes()

    def write_file(self, path: str, content: str) -> None:
        self.write_file_bytes(path, content.encode("utf-8"))

    def write_file_bytes(self, path: str, data: bytes) -> None:
        destination = self._host_path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)

    def _container_exec_detached(
        self, sh_cmd: str, workdir: str = "/workspace", shell: str = "bash"
    ) -> None:
        """Start a long-lived child that inherits this process's terminal,
        session and process group, so it takes part in the caller's job
        control rather than running as a detached service."""
        process = subprocess.Popen(
            [shell, "-c", f"{self._config_env_export()}{sh_cmd}"],
            cwd=self._workdir(workdir),
        )
        with self._detached_lock:
            self._detached.append(process)

    def detached_pid(self) -> int | None:
        return self._detached[-1].pid if self._detached else None

    def detached_exit_code(self) -> "int | None":
        """Exit status of the most recently started child, None while it runs."""
        with self._detached_lock:
            return self._detached[-1].poll() if self._detached else None

    def _terminate_detached(self) -> None:
        agprof.host_workload_stopped(self._agname)
        with self._detached_lock:
            processes, self._detached = self._detached, []
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=_DETACHED_STOP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    # ------------------------------------------------------------------
    # Process tracking: the host is not this sandbox's to scan.
    # ------------------------------------------------------------------

    def get_live_pids(self) -> "set[int]":
        return set()

    def pid_status_summary(self) -> str:
        return "no background processes tracked on the host"

    def _has_pending_background_work(self) -> bool:
        return False

    # ------------------------------------------------------------------
    # Lifecycle: nothing to snapshot, restore or limit.
    # ------------------------------------------------------------------

    def update_limits(self, *, cpus: float | None = None, memory: str | None = None) -> None:
        if cpus is not None or memory is not None:
            raise NotImplementedError("The host backend cannot enforce CPU or memory limits")

    def commit(self, tag: "str | None" = None) -> bool:
        if tag is not None:
            raise NotImplementedError("The host backend cannot snapshot the filesystem")
        return True

    def stop(self) -> None:
        self._terminate_detached()
        self._watched_pids = {}

    def rm_container(self) -> None:
        self._terminate_detached()
        self._watched_pids = {}

    def checkpoint(self):
        raise NotImplementedError("The host backend cannot snapshot the filesystem")

    def restore(self, tag: str) -> None:
        raise NotImplementedError("The host backend cannot restore filesystem snapshots")

    def destroy(self) -> None:
        if not self._destroyed:
            self._terminate_detached()
            self._destroyed = True

    @staticmethod
    def tag_image(source: str, dest: str) -> None:
        return None

    @staticmethod
    def delete_image(tag: str, *, force: bool = False) -> None:
        return None

    @staticmethod
    def export_image(tag: str, timeout: int) -> bytes:
        raise NotImplementedError("the host sandbox has no checkpoint image to export")

    @staticmethod
    def import_image(image_bytes: bytes, timeout: int) -> None:
        raise NotImplementedError("the host sandbox has no checkpoint image to import")

    @staticmethod
    def relabel_owner_pid(tag: str, owner_pid: "int | None", timeout: int) -> None:
        return None

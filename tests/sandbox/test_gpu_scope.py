"""Which device nodes a GPU lease hides: discovery of the per-GPU nodes and the hidden set.

No real GPU is needed: the raw host detection step is replaced, so the logic that
chooses nodes is tested apart from nvidia-smi, rocm-smi and the real /dev contents. The
live AMD test at the end runs against real hardware and is skipped without it."""

from __future__ import annotations

import os
import re
import shlex
import subprocess
from unittest.mock import MagicMock, patch

import pytest

from agency.sandbox import gpu_scope
from agency.sandbox.gpu_scope import gpu_device_paths, hidden_gpu_device_paths
from tests.product_space import CONTAINER_SANDBOXES


class TestGpuDevicePaths:
    def test_gpu_ids_empty_returns_empty_even_with_gpus_on_host(self):
        with patch.object(
            gpu_scope,
            "_all_gpu_device_paths",
            return_value=["/dev/nvidiactl", "/dev/nvidia0"],
        ):
            assert gpu_device_paths([]) == []

    def test_no_gpu_devices_on_host_returns_empty(self):
        with patch.object(gpu_scope, "_all_gpu_device_paths", return_value=[]):
            assert gpu_device_paths([0]) == []

    def test_nvidia_control_devices_plus_single_indexed_device(self):
        all_paths = [
            "/dev/nvidiactl",
            "/dev/nvidia-uvm",
            "/dev/nvidia-uvm-tools",
            "/dev/nvidia0",
            "/dev/nvidia1",
            "/dev/nvidia2",
        ]
        with patch.object(gpu_scope, "_all_gpu_device_paths", return_value=all_paths):
            with patch.object(gpu_scope.shutil, "which", return_value="/usr/bin/nvidia-smi"):
                paths = gpu_device_paths([1])
        assert "/dev/nvidia1" in paths
        assert "/dev/nvidia0" not in paths
        assert "/dev/nvidia2" not in paths
        for control in ("/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools"):
            assert control in paths

    def test_nvidia_multiple_indexed_devices(self):
        all_paths = ["/dev/nvidiactl", "/dev/nvidia0", "/dev/nvidia1", "/dev/nvidia2"]
        with patch.object(gpu_scope, "_all_gpu_device_paths", return_value=all_paths):
            with patch.object(gpu_scope.shutil, "which", return_value="/usr/bin/nvidia-smi"):
                paths = gpu_device_paths([0, 2])
        assert paths == ["/dev/nvidiactl", "/dev/nvidia0", "/dev/nvidia2"]

    def test_nvidia_gpu_id_out_of_range_returns_only_control_devices(self):
        all_paths = ["/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia0"]
        with patch.object(gpu_scope, "_all_gpu_device_paths", return_value=all_paths):
            with patch.object(gpu_scope.shutil, "which", return_value="/usr/bin/nvidia-smi"):
                paths = gpu_device_paths([5])
        assert paths == ["/dev/nvidiactl", "/dev/nvidia-uvm"]

    def test_amd_control_device_plus_single_render_node(self):
        """amd_render_node_paths_by_pci_bus() is explicitly forced to None
        here (no rocm-smi/real sysfs in this test), which exercises the
        naive-sorted-order FALLBACK path specifically -- see
        test_amd_uses_pci_bus_ordering_when_available below for the mapping
        actually being applied, and TestChrootAmdRenderNodeLiveHardware for
        the real-hardware check that found sorted order alone is wrong on a
        multi-GPU AMD host."""
        all_paths = ["/dev/kfd", "/dev/dri/card0", "/dev/dri/renderD128", "/dev/dri/renderD129"]
        with patch.object(gpu_scope, "_all_gpu_device_paths", return_value=all_paths):
            with patch.object(gpu_scope.shutil, "which", return_value=None):
                with patch.object(gpu_scope, "amd_render_node_paths_by_pci_bus", return_value=None):
                    paths = gpu_device_paths([1])
        assert paths == ["/dev/kfd", "/dev/dri/renderD129"]

    def test_amd_gpu_id_out_of_range_returns_only_control_device(self):
        all_paths = ["/dev/kfd", "/dev/dri/renderD128"]
        with patch.object(gpu_scope, "_all_gpu_device_paths", return_value=all_paths):
            with patch.object(gpu_scope.shutil, "which", return_value=None):
                with patch.object(gpu_scope, "amd_render_node_paths_by_pci_bus", return_value=None):
                    paths = gpu_device_paths([5])
        assert paths == ["/dev/kfd"]

    def test_amd_uses_pci_bus_ordering_when_available(self):
        """When amd_render_node_paths_by_pci_bus() successfully builds a
        mapping, gpu_device_paths() must use ITS ordering, not naive
        sorted /dev/dri order -- this is the actual fix: on real 8x MI350X
        hardware the two disagree for every GPU (see agresources.py's
        amd_render_node_paths_by_pci_bus docstring)."""
        all_paths = ["/dev/kfd", "/dev/dri/renderD128", "/dev/dri/renderD129"]
        pci_ordered = ["/dev/dri/renderD129", "/dev/dri/renderD128"]  # reversed
        with patch.object(gpu_scope, "_all_gpu_device_paths", return_value=all_paths):
            with patch.object(gpu_scope.shutil, "which", return_value=None):
                with patch.object(
                    gpu_scope, "amd_render_node_paths_by_pci_bus", return_value=pci_ordered
                ):
                    paths_0 = gpu_device_paths([0])
                    paths_1 = gpu_device_paths([1])
        assert paths_0 == ["/dev/kfd", "/dev/dri/renderD129"]
        assert paths_1 == ["/dev/kfd", "/dev/dri/renderD128"]

    def test_amd_multiple_render_nodes_via_pci_bus_ordering(self):
        all_paths = ["/dev/kfd", "/dev/dri/renderD128", "/dev/dri/renderD129"]
        pci_ordered = ["/dev/dri/renderD129", "/dev/dri/renderD128"]  # reversed
        with patch.object(gpu_scope, "_all_gpu_device_paths", return_value=all_paths):
            with patch.object(gpu_scope.shutil, "which", return_value=None):
                with patch.object(
                    gpu_scope, "amd_render_node_paths_by_pci_bus", return_value=pci_ordered
                ):
                    paths = gpu_device_paths([0, 1])
        assert paths == ["/dev/kfd", "/dev/dri/renderD129", "/dev/dri/renderD128"]


class TestHiddenGpuDevicePaths:
    NVIDIA_NODES = [
        "/dev/nvidiactl",
        "/dev/nvidia-uvm",
        "/dev/nvidia0",
        "/dev/nvidia1",
        "/dev/nvidia2",
        "/dev/nvidia10",
    ]

    def _hidden(self, gpu_ids, all_paths=None, which="/usr/bin/nvidia-smi"):
        all_paths = self.NVIDIA_NODES if all_paths is None else all_paths
        with patch.object(gpu_scope, "_all_gpu_device_paths", return_value=all_paths):
            with patch.object(gpu_scope.shutil, "which", return_value=which):
                return hidden_gpu_device_paths(gpu_ids)

    def test_every_per_gpu_node_is_hidden_when_nothing_is_leased(self):
        assert self._hidden([]) == [
            "/dev/nvidia0",
            "/dev/nvidia1",
            "/dev/nvidia2",
            "/dev/nvidia10",
        ]

    def test_only_the_nodes_of_unleased_gpus_are_hidden(self):
        assert self._hidden([1]) == ["/dev/nvidia0", "/dev/nvidia2", "/dev/nvidia10"]

    def test_nothing_is_hidden_when_every_gpu_is_leased(self):
        assert self._hidden([0, 1, 2, 3]) == []

    def test_gpu_ids_sort_numerically_not_lexically(self):
        assert "/dev/nvidia10" not in self._hidden([3])
        assert self._hidden([3]) == ["/dev/nvidia0", "/dev/nvidia1", "/dev/nvidia2"]

    def test_shared_control_nodes_are_never_hidden(self):
        hidden = self._hidden([])
        assert "/dev/nvidiactl" not in hidden
        assert "/dev/nvidia-uvm" not in hidden

    def test_a_host_without_gpus_hides_nothing(self):
        assert self._hidden([], all_paths=[]) == []

    def test_amd_hides_the_render_nodes_of_unleased_gpus_by_pci_bus_order(self):
        all_paths = ["/dev/kfd", "/dev/dri/card0", "/dev/dri/renderD128", "/dev/dri/renderD129"]
        pci_ordered = ["/dev/dri/renderD129", "/dev/dri/renderD128"]
        with patch.object(gpu_scope, "amd_render_node_paths_by_pci_bus", return_value=pci_ordered):
            assert self._hidden([0], all_paths=all_paths, which=None) == ["/dev/dri/renderD128"]
            assert self._hidden([1], all_paths=all_paths, which=None) == ["/dev/dri/renderD129"]

    def test_amd_never_hides_kfd_or_the_card_nodes(self):
        all_paths = ["/dev/kfd", "/dev/dri/card0", "/dev/dri/renderD128"]
        with patch.object(gpu_scope, "amd_render_node_paths_by_pci_bus", return_value=None):
            hidden = self._hidden([], all_paths=all_paths, which=None)
        assert hidden == ["/dev/dri/renderD128"]


class TestGpuScopingApplies:
    def test_true_when_the_host_has_per_gpu_nodes(self):
        with patch.object(
            gpu_scope, "_all_gpu_device_paths", return_value=["/dev/nvidiactl", "/dev/nvidia0"]
        ):
            with patch.object(gpu_scope.shutil, "which", return_value="/usr/bin/nvidia-smi"):
                assert gpu_scope.gpu_scoping_applies() is True

    def test_false_on_a_host_without_gpus(self):
        with patch.object(gpu_scope, "_all_gpu_device_paths", return_value=[]):
            assert gpu_scope.gpu_scoping_applies() is False

    def test_false_when_only_control_nodes_exist(self):
        with patch.object(gpu_scope, "_all_gpu_device_paths", return_value=["/dev/nvidiactl"]):
            with patch.object(gpu_scope.shutil, "which", return_value="/usr/bin/nvidia-smi"):
                assert gpu_scope.gpu_scoping_applies() is False

    def test_every_gpu_device_path_lists_control_and_per_gpu_nodes(self):
        paths = ["/dev/nvidiactl", "/dev/nvidia0", "/dev/nvidia1"]
        with patch.object(gpu_scope, "_all_gpu_device_paths", return_value=paths):
            assert gpu_scope.every_gpu_device_path() == paths


def _host_rocm_available() -> bool:
    try:
        return (
            subprocess.run(["rocm-smi", "--showid"], capture_output=True, timeout=10).returncode
            == 0
        )
    except Exception:
        return False


rocm_hardware = pytest.mark.skipif(
    not _host_rocm_available(), reason="No real ROCm/AMD GPU hardware available"
)


class TestAmdRenderNodeLiveHardware:
    """Runs the real (unmocked) AMD GPU-to-render-node scoping against
    actual ROCm hardware -- no mocks anywhere. Skipped automatically without
    a real rocm-smi + AMD GPU(s). Mirrors
    test_container_backends.py's TestAmdRenderNodeLiveHardware.

    This is the check that actually caught the bug being regression-tested
    here: on an 8x MI350X host, naive sorted /dev/dri/renderD* order did
    NOT correspond to rocm-smi's GPU index for ANY of the 8 GPUs (each GPU
    there exposes itself plus 7 XCD/compute-partition sibling render nodes
    -- 64 nodes total -- and even the primary node's number doesn't sort in
    GPU-index order). This test independently recomputes the "ground truth"
    GPU-to-render-node mapping from rocm-smi --showbus and
    /sys/class/drm/*/device -- without going through
    amd_render_node_paths_by_pci_bus itself -- and asserts the real
    gpu_device_paths() output agrees with it for every real GPU on
    this host.
    """

    _PCI_BUS_RE = re.compile(r"([0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f])$")

    def _ground_truth_bus_by_gpu_id(self) -> "dict[int, str]":
        result = subprocess.run(
            ["rocm-smi", "--showbus", "--csv"], capture_output=True, text=True, timeout=10
        )
        assert result.returncode == 0, f"rocm-smi --showbus failed: {result.stderr!r}"
        mapping = {}
        for line in result.stdout.splitlines():
            line = line.strip()
            if not line or line.lower().startswith("device"):
                continue
            card, bus = (c.strip() for c in line.split(",")[:2])
            mapping[int(card[4:])] = bus.lower()
        return mapping

    def _real_render_node_bus(self, path: str) -> "str | None":
        name = os.path.basename(path)
        target = os.path.realpath(f"/sys/class/drm/{name}/device")
        match = self._PCI_BUS_RE.search(target)
        return match.group(1) if match else None

    @rocm_hardware
    def testgpu_device_paths_match_gpu_pci_bus_on_real_hardware(self):
        gpu_scope._device_paths_cache = None
        bus_by_gpu_id = self._ground_truth_bus_by_gpu_id()
        assert bus_by_gpu_id, "expected at least one real AMD GPU"

        seen_devices = set()
        for gpu_id, expected_bus in bus_by_gpu_id.items():
            paths = gpu_device_paths(gpu_id)
            assert paths and os.path.basename(paths[0]) == "kfd"
            assert len(paths) == 2, f"expected a scoped render node for gpu_id={gpu_id}: {paths}"
            render_path = paths[1]
            actual_bus = self._real_render_node_bus(render_path)
            assert actual_bus == expected_bus, (
                f"gpu_id={gpu_id}: gpu_device_paths() picked {render_path} "
                f"(bus={actual_bus}), but rocm-smi says GPU {gpu_id} is actually "
                f"on bus {expected_bus}"
            )
            assert render_path not in seen_devices, (
                f"gpu_id={gpu_id} was scoped to {render_path}, already used by another gpu_id"
            )
            seen_devices.add(render_path)


class TestGpuDeviceDetection:
    def test_detection_is_cached_for_the_process_lifetime(self, monkeypatch):
        monkeypatch.setattr(gpu_scope, "_device_paths_cache", None)
        detect = MagicMock(return_value=["/dev/nvidiactl"])
        monkeypatch.setattr(gpu_scope, "_detect_gpu_device_paths", detect)
        assert gpu_scope._all_gpu_device_paths() == ["/dev/nvidiactl"]
        assert gpu_scope._all_gpu_device_paths() == ["/dev/nvidiactl"]
        detect.assert_called_once()

    def test_no_detected_gpus_means_no_device_paths(self, monkeypatch):
        monkeypatch.setattr(gpu_scope, "detect_gpus", lambda: [])
        assert gpu_scope._detect_gpu_device_paths() == []


# ---------------------------------------------------------------------------
# What each backend does with the hidden set, without running a sandbox.
# ---------------------------------------------------------------------------


def _backend_with_fake_nodes(
    kind, monkeypatch, *, gpu_passthrough=True, nodes=("/dev/fake_gpu0", "/dev/fake_gpu1")
):
    from tests.sandbox.conftest import make_backend

    monkeypatch.setattr(gpu_scope, "_all_gpu_device_paths", lambda: list(nodes))
    monkeypatch.setattr(gpu_scope, "_per_gpu_device_paths", lambda all_paths: list(nodes))
    backend = make_backend(kind)
    backend._agconfig.sandbox.gpu_passthrough = gpu_passthrough
    return backend


class TestBackendHiddenSet:
    def test_the_nodes_of_unleased_gpus_are_hidden(self, backend_kind, monkeypatch):
        backend = _backend_with_fake_nodes(backend_kind, monkeypatch)
        backend._real_gpu_ids = [1]
        assert backend._hidden_gpu_device_paths() == ["/dev/fake_gpu0"]

    def test_every_node_is_hidden_without_a_lease(self, backend_kind, monkeypatch):
        backend = _backend_with_fake_nodes(backend_kind, monkeypatch)
        assert backend._hidden_gpu_device_paths() == ["/dev/fake_gpu0", "/dev/fake_gpu1"]

    def test_nothing_is_hidden_without_gpu_passthrough(self, backend_kind, monkeypatch):
        backend = _backend_with_fake_nodes(backend_kind, monkeypatch, gpu_passthrough=False)
        assert backend._hidden_gpu_device_paths() == []


class TestContainerExecWrapper:
    @pytest.fixture(autouse=True)
    def _container_kinds_only(self, backend_kind):
        if backend_kind == "chroot":
            pytest.skip("a chroot jail is not given the hidden nodes, so it has no wrapper")

    def test_the_script_is_unchanged_when_nothing_is_hidden(self, backend_kind, monkeypatch):
        backend = _backend_with_fake_nodes(backend_kind, monkeypatch, gpu_passthrough=False)
        assert backend._gpu_scoped_script("echo hi") == "echo hi"

    def test_the_script_runs_under_the_scoping_helper_with_the_hidden_paths(
        self, backend_kind, monkeypatch
    ):
        backend = _backend_with_fake_nodes(backend_kind, monkeypatch)
        backend._real_gpu_ids = [0]
        wrapped = backend._gpu_scoped_script("echo 'it''s'")
        words = shlex.split(wrapped)
        assert words[:2] == ["python3", "-c"]
        assert words[3:] == ["/dev/fake_gpu1", "--", "bash", "-c", "echo 'it''s'"]
        compile(words[2], "<helper>", "exec")

    def test_the_wrapped_script_is_the_one_the_pid_tracking_runs(self, backend_kind, monkeypatch):
        backend = _backend_with_fake_nodes(backend_kind, monkeypatch)
        ran = []
        monkeypatch.setattr(
            backend,
            "_container_exec",
            lambda script, **kwargs: ran.append(script) or ("", 0),
        )
        backend._exec_with_pid_tracking("export A=1\n", "echo hi", "/workspace", 5)
        assert "python3 -c " in ran[0] and "/dev/fake_gpu0 /dev/fake_gpu1 -- bash -c" in ran[0]
        assert "export A=1" in ran[0] and "echo hi" in ran[0]

    def test_exec_no_longer_exports_the_visible_devices_variables(self, backend_kind, monkeypatch):
        backend = _backend_with_fake_nodes(backend_kind, monkeypatch)
        captured = []
        monkeypatch.setattr(
            backend,
            "_exec_with_pid_tracking",
            lambda env_export, cmd, workdir, timeout: captured.append(env_export) or ("", 0),
        )
        backend._exec_with_real_gpus("true", "/workspace", 5)
        assert "VISIBLE_DEVICES" not in captured[0]


class TestContainerScopeFlags:
    @pytest.fixture(autouse=True)
    def _fake_nodes(self, monkeypatch):
        monkeypatch.setattr(gpu_scope, "_all_gpu_device_paths", lambda: ["/dev/fake_gpu0"])
        monkeypatch.setattr(gpu_scope, "_per_gpu_device_paths", lambda all_paths: all_paths)

    def test_podman_gets_sys_admin_only(self, monkeypatch):
        from agency.sandbox import container

        monkeypatch.setattr(container, "_apparmor_is_enabled", lambda: True)
        assert container._gpu_scope_flags("podman") == ["--cap-add=SYS_ADMIN"]

    def test_docker_also_gets_an_unconfined_apparmor_profile_where_apparmor_is_enabled(
        self, monkeypatch
    ):
        from agency.sandbox import container

        monkeypatch.setattr(container, "_apparmor_is_enabled", lambda: True)
        assert container._gpu_scope_flags("docker") == [
            "--cap-add=SYS_ADMIN",
            "--security-opt=apparmor=unconfined",
        ]

    def test_docker_without_apparmor_gets_sys_admin_only(self, monkeypatch):
        from agency.sandbox import container

        monkeypatch.setattr(container, "_apparmor_is_enabled", lambda: False)
        assert container._gpu_scope_flags("docker") == ["--cap-add=SYS_ADMIN"]

    @pytest.mark.parametrize("runtime", CONTAINER_SANDBOXES)
    def test_a_host_without_per_gpu_nodes_adds_nothing(self, runtime, monkeypatch):
        from agency.sandbox import container

        monkeypatch.setattr(gpu_scope, "_all_gpu_device_paths", lambda: [])
        assert container._gpu_scope_flags(runtime) == []


class TestChrootJailSetup:
    """The jail binds only nodes that exist on the host, so /dev/zero and /dev/full stand in."""

    @pytest.fixture
    def backend(self, monkeypatch):
        from agency.sandbox import chroot

        monkeypatch.setattr(chroot, "_CHROOT_DEV_FILES", ("null",))
        return _backend_with_fake_nodes("chroot", monkeypatch, nodes=("/dev/zero", "/dev/full"))

    @staticmethod
    def _bound(lines):
        return [
            line
            for line in lines
            if line.startswith(("mount --bind /dev/zero ", "mount --bind /dev/full "))
        ]

    def test_a_jail_binds_only_the_leased_gpus_node(self, backend):
        backend._real_gpu_ids = [1]
        bound = self._bound(backend._setup_lines())
        assert len(bound) == 1 and bound[0].startswith("mount --bind /dev/full ")

    def test_a_jail_without_a_lease_binds_no_gpu_node(self, backend):
        assert self._bound(backend._setup_lines()) == []

    def test_a_jail_for_a_long_lived_process_binds_every_node(self, backend):
        bound = self._bound(backend._setup_lines(every_gpu=True))
        assert len(bound) == 2

    def test_the_placeholder_of_an_unleased_node_is_removed_before_the_jail_binds(self, backend):
        backend._real_gpu_ids = [1]
        lines = backend._setup_lines()
        removed = [
            line for line in lines if line.startswith("rm -f ") and line.endswith("/dev/zero")
        ]
        assert len(removed) == 1
        assert lines.index(removed[0]) < lines.index(self._bound(lines)[0])

    @pytest.mark.parametrize("every_gpu", [False, True])
    @pytest.mark.parametrize("gpu_ids", [[], [0]])
    def test_a_host_without_per_gpu_nodes_binds_and_removes_no_gpu_node(
        self, every_gpu, gpu_ids, monkeypatch
    ):
        from agency.sandbox import chroot

        backend = _backend_with_fake_nodes("chroot", monkeypatch, nodes=())
        backend._real_gpu_ids = gpu_ids
        lines = backend._setup_lines(every_gpu=every_gpu)
        bound = {line.split()[2] for line in lines if line.startswith("mount --bind ")}
        always_bound = {f"/dev/{name}" for name in chroot._CHROOT_DEV_FILES}
        assert bound <= always_bound
        assert not [line for line in lines if line.startswith("rm -f ")]

    def test_a_detached_launch_uses_the_every_gpu_jail(self, backend, monkeypatch):
        calls = []
        monkeypatch.setattr(
            backend, "_exec_in_jail", lambda *args, **kwargs: calls.append(kwargs) or ("", 0)
        )
        backend._container_exec_detached("sleep 1")
        assert calls == [{"every_gpu": True}]

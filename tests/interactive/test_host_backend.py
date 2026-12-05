"""The host sandbox: the caller's own filesystem and processes."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from agency.configs.agconfig import agconfig, agentconfig, sandboxconfig
from agency.sandbox.base import agsandbox_backend, backend_for_image_kind
from agency.sandbox.host import _HostBackend
from tests.product_space import SANDBOXES


@pytest.fixture
def backend():
    config = agconfig(sandboxconfig(backend="host"))
    instance = agsandbox_backend.for_config(
        config, agname="a", name="sandbox-a", checkpoint_image=None, base_image="x", mounts={}
    )
    yield instance
    instance.destroy()


def test_selected_by_configuration(backend):
    assert isinstance(backend, _HostBackend)
    assert backend_for_image_kind("host") is _HostBackend
    assert backend.HOST_PATHS_ARE_SANDBOX_PATHS


def test_exec_runs_on_the_host_in_the_given_directory(backend, tmp_path):
    output, status = backend.exec("pwd; echo err >&2; exit 3", workdir=str(tmp_path))
    assert status == 3
    assert output.splitlines() == [str(tmp_path), "err"]


def test_exec_leaves_gpu_visibility_alone(backend, tmp_path):
    output, _ = backend.exec('echo "[${CUDA_VISIBLE_DEVICES-unset}]"', workdir=str(tmp_path))
    assert output.strip() == f"[{os.environ.get('CUDA_VISIBLE_DEVICES', 'unset')}]"


def test_exec_times_out(backend, tmp_path):
    output, status = backend.exec("sleep 30", workdir=str(tmp_path), timeout=1)
    assert status == -1
    assert "timed out" in output


def test_file_round_trip_uses_real_paths(backend, tmp_path):
    path = tmp_path / "nested" / "file.txt"
    backend.write_file(str(path), "héllo")
    assert path.read_text() == "héllo"
    assert backend.read_file(str(path)) == "héllo"
    backend.write_file_bytes(str(path), b"\x00\x01")
    assert backend.read_file_bytes(str(path)) == b"\x00\x01"
    with pytest.raises(FileNotFoundError):
        backend.read_file(str(tmp_path / "missing"))
    backend.remove_files([str(path)])
    assert not path.exists()


def test_nothing_is_tracked_or_rolled_back(backend):
    assert backend.get_live_pids() == set()
    assert backend._has_pending_background_work() is False
    assert backend.commit() is True
    backend.update_limits(cpus=1, memory="1g")
    backend.restore("anything")


def test_a_detached_child_shares_the_callers_process_group_and_stops_with_the_sandbox(
    backend, tmp_path
):
    marker = tmp_path / "pgid"
    backend.exec_detached(
        f'python3 -c \'import os,time; open("{marker}","w").write(str(os.getpgrp())); time.sleep(60)\'',
        workdir=str(tmp_path),
    )
    assert backend.detached_exit_code() is None
    deadline_reached = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import os,time\nwhile not os.path.exists({str(marker)!r}): time.sleep(0.05)",
        ],
        timeout=30,
        check=False,
    )
    assert deadline_reached.returncode == 0
    assert int(marker.read_text()) == os.getpgrp()
    child = backend._detached[-1]
    backend.stop()
    assert child.poll() is not None
    assert backend.detached_exit_code() is None  # nothing left to report


def test_a_detached_child_that_exits_reports_its_status(backend, tmp_path):
    backend.exec_detached("exit 5", workdir=str(tmp_path))
    backend._detached[-1].wait(timeout=30)
    assert backend.detached_exit_code() == 5


def test_zfs_checkpoints_are_refused():
    config = agconfig(sandboxconfig(backend="host", checkpoint_backend="cow_zfs"))
    with pytest.raises(ValueError, match="ZFS"):
        agsandbox_backend.for_config(
            config, agname="a", name="n", checkpoint_image=None, base_image="x", mounts={}
        )


def test_no_gpu_environment_is_imposed_on_the_callers_processes():
    """Scoping would rewrite the environment of every process the CLI starts,
    and hide the caller's GPUs from the caller's own tools."""
    from agency.sandbox.agsandbox import agSandbox

    sandbox = agSandbox("gpu-scope", agconfig=agconfig(sandboxconfig(backend="host")))
    try:
        assert sandbox.current_real_gpu_ids() is None
    finally:
        sandbox.destroy()


def _selected_backend(config):
    return agsandbox_backend.for_config(
        config, agname="a", name="sandbox-a", checkpoint_image=None, base_image="x", mounts={}
    )


def test_cli_mode_selects_the_host_sandbox_when_none_is_chosen():
    config = agconfig(agentconfig(cli_mode=True))
    assert config.sandbox.backend == "auto"
    assert isinstance(_selected_backend(config), _HostBackend)


def test_cli_mode_accepts_the_host_sandbox_chosen_explicitly():
    config = agconfig(agentconfig(cli_mode=True), sandboxconfig(backend="host"))
    assert isinstance(_selected_backend(config), _HostBackend)


@pytest.mark.parametrize("backend", SANDBOXES)
def test_cli_mode_rejects_every_sandbox_but_the_host(backend):
    config = agconfig(agentconfig(cli_mode=True), sandboxconfig(backend=backend))
    with pytest.raises(AssertionError, match="CLI mode runs on the host sandbox"):
        _selected_backend(config)


def test_the_host_sandbox_can_be_chosen_without_cli_mode():
    config = agconfig(sandboxconfig(backend="host"))
    assert config.agent.cli_mode is False
    assert isinstance(_selected_backend(config), _HostBackend)


def test_exec_and_detached_receive_config_env_vars(tmp_path):
    config = agconfig(
        sandboxconfig(
            backend="host",
            env_vars={"USER_TEST_HOST_ENV": "hello world"},
        )
    )
    instance = agsandbox_backend.for_config(
        config, agname="a", name="sandbox-env", checkpoint_image=None, base_image="x", mounts={}
    )
    try:
        output, status = instance.exec('printf "%s" "$USER_TEST_HOST_ENV"', workdir=str(tmp_path))
        assert status == 0
        assert output == "hello world"

        out_file = tmp_path / "detached_env.txt"
        instance.exec_detached(
            f'printf "%s" "$USER_TEST_HOST_ENV" > {str(out_file)!r}',
            workdir=str(tmp_path),
        )
        instance._detached[-1].wait(timeout=30)
        assert out_file.read_text() == "hello world"
    finally:
        instance.destroy()

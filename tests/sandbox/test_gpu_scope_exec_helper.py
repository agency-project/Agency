"""The program that runs a container command with some device nodes hidden from it.

Run as root of a user namespace of its own (the privilege a container gives it), so it can
make the mount namespace it needs without a sandbox."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import agency.sandbox._gpu_scope_exec as helper_module

_HELPER = Path(helper_module.__file__)
_CAP_SYS_ADMIN_BIT = 1 << 21


def _user_namespaces_work() -> bool:
    unshare = shutil.which("unshare")
    return (
        unshare is not None
        and subprocess.run([unshare, "--user", "--map-root-user", "true"]).returncode == 0
    )


pytestmark = pytest.mark.skipif(
    not _user_namespaces_work(), reason="unprivileged user namespaces are unavailable"
)


def _run(arguments: "list[str]", **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "unshare",
            "--user",
            "--map-root-user",
            "--",
            sys.executable,
            str(_HELPER),
            *arguments,
        ],
        capture_output=True,
        text=True,
        timeout=60,
        **kwargs,
    )


@pytest.fixture
def nodes(tmp_path):
    """Two plain files standing in for per-GPU device nodes."""
    paths = []
    for index in range(2):
        path = tmp_path / f"fake_gpu{index}"
        path.write_text("")
        paths.append(str(path))
    return paths


def _device_numbers(path: str) -> str:
    return subprocess.run(
        ["stat", "-c", "%t:%T", path], capture_output=True, text=True
    ).stdout.strip()


class TestHiding:
    def test_a_hidden_path_becomes_the_null_device_and_the_others_are_left_alone(self, nodes):
        result = _run([nodes[0], "--", "stat", "-c", "%t:%T", nodes[0], nodes[1]])
        assert result.returncode == 0, result.stderr
        assert result.stdout.split() == ["1:3", "0:0"]

    def test_the_hidden_path_is_hidden_from_what_the_command_starts(self, nodes):
        result = _run([nodes[1], "--", "sh", "-c", f"sh -c 'stat -c %t:%T {nodes[1]}'"])
        assert result.stdout.strip() == "1:3"

    def test_the_host_still_sees_the_real_file(self, nodes):
        _run([nodes[0], "--", "true"])
        assert _device_numbers(nodes[0]) == "0:0"

    def test_a_path_that_does_not_exist_is_skipped(self, nodes, tmp_path):
        result = _run([str(tmp_path / "absent"), nodes[0], "--", "stat", "-c", "%t:%T", nodes[0]])
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "1:3"

    def test_no_hidden_paths_still_runs_the_command(self):
        result = _run(["--", "echo", "ran"])
        assert result.stdout.strip() == "ran"


class TestTheScopeCannotBeUndone:
    def test_the_command_has_given_up_sys_admin(self, nodes):
        result = _run([nodes[0], "--", "grep", "CapEff", "/proc/self/status"])
        assert int(result.stdout.split()[1], 16) & _CAP_SYS_ADMIN_BIT == 0

    def test_the_command_cannot_unmount_the_hidden_path(self, nodes):
        result = _run([nodes[0], "--", "sh", "-c", f"umount {nodes[0]}; stat -c %t:%T {nodes[0]}"])
        assert result.stdout.strip() == "1:3"
        assert "umount" in result.stderr

    def test_the_command_cannot_create_a_mount_namespace_that_unmounts_it(self, nodes):
        script = f"unshare --mount umount {nodes[0]} 2>/dev/null; stat -c %t:%T {nodes[0]}"
        result = _run([nodes[0], "--", "sh", "-c", script])
        assert result.stdout.strip() == "1:3"


class TestCommandIsRunUnchanged:
    def test_arguments_with_spaces_and_the_exit_status_are_kept(self, nodes):
        result = _run([nodes[0], "--", "sh", "-c", 'echo "$1 $2"; exit 5', "-", "a b", "c"])
        assert result.stdout.strip() == "a b c"
        assert result.returncode == 5

    def test_the_working_directory_is_kept(self, nodes, tmp_path):
        result = _run([nodes[0], "--", "pwd"], cwd=tmp_path)
        assert result.stdout.strip() == str(tmp_path)


class TestFailureNeverRunsTheCommandUnscoped:
    def test_a_path_that_cannot_be_hidden_ends_in_status_97(self, nodes, tmp_path):
        result = _run([str(tmp_path), nodes[0], "--", "echo", "the-command-ran"])
        assert result.returncode == 97
        assert "the-command-ran" not in result.stdout
        assert "agency GPU scoping failed" in result.stderr

    def test_a_missing_command_ends_in_status_97(self, nodes):
        result = _run([nodes[0], "--"])
        assert result.returncode == 97
        assert "no command" in result.stderr

    def test_a_missing_separator_ends_in_status_97(self, nodes):
        result = _run([nodes[0], "echo", "x"])
        assert result.returncode == 97

    def test_without_the_privilege_to_make_a_mount_namespace_the_command_does_not_run(self, nodes):
        result = subprocess.run(
            [sys.executable, str(_HELPER), nodes[0], "--", "echo", "the-command-ran"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 97
        assert "the-command-ran" not in result.stdout

    def test_a_command_that_does_not_exist_ends_in_status_127(self, nodes):
        result = _run([nodes[0], "--", "no-such-command-anywhere"])
        assert result.returncode == 127


class TestRunAsProgramText:
    def test_it_runs_as_the_text_of_python_dash_c_like_in_a_container(self, nodes):
        result = subprocess.run(
            [
                "unshare",
                "--user",
                "--map-root-user",
                "--",
                sys.executable,
                "-c",
                _HELPER.read_text(),
                nodes[0],
                "--",
                "stat",
                "-c",
                "%t:%T",
                nodes[0],
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.stdout.strip() == "1:3", result.stderr

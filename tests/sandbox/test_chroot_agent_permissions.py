"""Per-agent permissions of chroot jails: what each jail's uid can and cannot do with its own
trees, with mounts it shares with other jails, and with mounts that belong to another jail."""

from __future__ import annotations

import os
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest

from agency.sandbox import _chroot_acl
from agency.utils.subuid import holds
from tests.sandbox.conftest import make_sandbox
from tests.sandbox.test_all_backends_common import backend_view

pytestmark = pytest.mark.usefixtures("chroot_required")


def _config(*mounts, exempt=()):
    from agency.configs.agconfig import agconfig

    cfg = agconfig()
    cfg.sandbox.gpu_passthrough = False
    for name, host, container, mode in mounts:
        cfg.sandbox.add_mount(name, host, container, mode)
    cfg.sandbox.chroot_grant_exempt_paths = [str(path) for path in exempt]
    return cfg


@pytest.fixture(params=["chroot", "chroot-copy"])
def jails(request):
    """A factory of real jails in one filesystem layout; every jail is destroyed afterwards."""
    built = []

    def build(*mounts, exempt=()):
        sandbox = make_sandbox(request.param, agconfig=_config(*mounts, exempt=exempt))
        built.append(sandbox)
        return sandbox

    yield build
    for sandbox in reversed(built):
        sandbox.destroy()


def _directory(path: Path, mode: int = 0o755) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(mode)
    return path


def _ok(sandbox, command: str) -> str:
    output, rc = sandbox.exec(command)
    assert rc == 0, f"{command!r} failed with {rc}: {output}"
    return output.strip()


def _denied(sandbox, command: str) -> None:
    output, rc = sandbox.exec(command)
    assert rc != 0, f"{command!r} succeeded: {output}"


def _uid(sandbox) -> int:
    return int(_ok(sandbox, "id -u"))


def _acl(path: Path) -> str:
    return subprocess.run(
        ["getfacl", "-cpn", str(path)], capture_output=True, text=True, check=True
    ).stdout


class TestIdentity:
    def test_each_jail_runs_under_its_own_uid(self, jails):
        first, second = jails(), jails()
        _uid(first), _uid(second)
        assert first._backend.daemon_uid != second._backend.daemon_uid
        assert os.geteuid() not in (first._backend.daemon_uid, second._backend.daemon_uid)

    def test_a_jail_built_from_another_jails_config_gets_its_own_uid(self, jails):
        first = jails()
        copy = make_sandbox("chroot", agconfig=first.get_config_copy())
        try:
            assert copy._backend.daemon_uid != first._backend.daemon_uid
        finally:
            copy.destroy()

    def test_one_jail_cannot_signal_another_jails_process(self, jails):
        first, second = jails(), jails()
        first.exec_detached("echo $$ > /workspace/pid; exec sleep 60")
        deadline = time.monotonic() + 30
        while first.exec("test -s /workspace/pid")[1] != 0 and time.monotonic() < deadline:
            time.sleep(0.1)
        pid = _ok(first, "cat /workspace/pid")
        _denied(second, f"kill -TERM {pid}")
        _ok(first, f"kill -0 {pid}")


class TestPrivateTrees:
    def test_the_agent_owns_its_workspace_and_the_engine_can_use_it(self, jails):
        sandbox = jails()
        _ok(sandbox, "mkdir /workspace/d && echo agent > /workspace/d/f")
        workspace = sandbox._backend._workspace
        assert (workspace / "d" / "f").stat().st_uid == sandbox._backend.daemon_uid
        assert (workspace / "d" / "f").read_text() == "agent\n"
        (workspace / "d" / "f").write_text("engine\n")
        assert _ok(sandbox, "cat /workspace/d/f") == "engine"
        assert not workspace.stat().st_mode & 0o002

    def test_nothing_is_made_world_writable(self, jails, tmp_path):
        host = _directory(tmp_path / "rw")
        (host / "seed").write_text("x")
        (host / "seed").chmod(0o644)
        sandbox = jails(("rw", host, "/mnt/rw", "rw"))
        _ok(sandbox, "echo y > /mnt/rw/new")
        for path in (host, host / "seed", host / "new", sandbox._backend._workspace):
            assert not path.stat().st_mode & 0o002, f"{path} is world-writable"


class TestSharedReadOnlyMount:
    def test_every_jail_reads_it_and_none_writes_it(self, jails, tmp_path):
        shared = _directory(tmp_path / "shared")
        (shared / "data").write_text("data\n")
        mount = ("shared", shared, "/mnt/shared", "ro")
        owner = shared.stat().st_uid
        for sandbox in (jails(mount), jails(mount)):
            assert _ok(sandbox, "cat /mnt/shared/data") == "data"
            _denied(sandbox, "echo x > /mnt/shared/data")
            _denied(sandbox, "touch /mnt/shared/new")
            with pytest.raises(OSError):
                sandbox.write_file("/mnt/shared/api", "x")
        assert shared.stat().st_uid == owner
        assert (shared / "data").read_text() == "data\n"

    def test_files_the_engine_publishes_later_are_readable_when_group_readable(
        self, jails, tmp_path
    ):
        shared = _directory(tmp_path / "shared")
        sandbox = jails(("shared", shared, "/mnt/shared", "ro"))
        _ok(sandbox, "true")
        for name, mode in (("group_readable", 0o640), ("owner_only", 0o600)):
            os.close(os.open(shared / name, os.O_WRONLY | os.O_CREAT, mode))
        _ok(sandbox, "cat /mnt/shared/group_readable")
        # the creating mode becomes the ACL mask, which cancels the inherited entry
        _denied(sandbox, "cat /mnt/shared/owner_only")


class TestSharedReadWriteMount:
    def test_jails_sharing_it_read_and_extend_each_others_files(self, jails, tmp_path):
        shared = _directory(tmp_path / "shared")
        mount = ("shared", shared, "/mnt/shared", "rw")
        first, second = jails(mount), jails(mount)
        _ok(first, "mkdir /mnt/shared/d && echo first > /mnt/shared/d/f")
        _ok(second, "echo second >> /mnt/shared/d/f")
        assert (shared / "d" / "f").read_text() == "first\nsecond\n"

    def test_destroying_one_jail_leaves_the_others_access(self, jails, tmp_path):
        shared = _directory(tmp_path / "shared")
        mount = ("shared", shared, "/mnt/shared", "rw")
        first, second = jails(mount), jails(mount)
        _ok(first, "echo first > /mnt/shared/f")
        _ok(second, "true")
        uid = first._backend.daemon_uid
        first.destroy()
        assert (shared / "f").stat().st_uid == os.geteuid()
        assert f"user:{uid}:" not in _acl(shared) + _acl(shared / "f")
        _ok(second, "echo second >> /mnt/shared/f")


class TestPerAgentMount:
    def test_another_jail_cannot_reach_it_through_a_common_parent(self, jails, tmp_path):
        parent = _directory(tmp_path / "captures")
        own = _directory(parent / "own", 0o750)
        owner = jails(("own", own, "/mnt/own", "rw"))
        other = jails(("all", parent, "/mnt/all", "ro"), exempt=[parent])
        _ok(owner, "echo secret > /mnt/own/f")
        _denied(other, "cat /mnt/all/own/f")
        _denied(other, "ls /mnt/all/own")
        assert (own / "f").read_text() == "secret\n"

    def test_the_file_api_writes_and_reads_it(self, jails, tmp_path):
        host = tmp_path / "created_by_the_sandbox"
        sandbox = jails(("own", host, "/mnt/own", "rw"))
        sandbox.write_file("/mnt/own/api.txt", "via-api\n")
        assert (host / "api.txt").read_text() == "via-api\n"
        assert sandbox.read_file("/mnt/own/api.txt") == "via-api\n"

    def test_an_exempt_mount_gets_no_grant(self, jails, tmp_path):
        host = _directory(tmp_path / "exempt")
        sandbox = jails(("exempt", host, "/mnt/exempt", "rw"), exempt=[host])
        _denied(sandbox, "touch /mnt/exempt/new")
        assert f"user:{sandbox._backend.daemon_uid}:" not in _acl(host)


class TestOneUidPerSandbox:
    def test_another_object_for_the_jail_runs_under_the_same_uid(self, jails):
        sandbox = jails()
        _ok(sandbox, "echo kept > /workspace/kept")
        view = backend_view(sandbox)
        assert view.daemon_uid == sandbox._backend.daemon_uid
        assert view.read_file("/workspace/kept") == "kept\n"

    def test_destroying_through_another_object_removes_the_mount_grants(self, jails, tmp_path):
        host = _directory(tmp_path / "shared")
        sandbox = jails(("shared", host, "/mnt/shared", "rw"))
        _ok(sandbox, "true")
        uid = sandbox._backend.daemon_uid
        assert f"user:{uid}:" in _acl(host)
        backend_view(sandbox).destroy()
        assert f"user:{uid}:" not in _acl(host)

    def test_use_after_another_object_destroyed_the_jail_takes_a_uid_again(self, jails):
        sandbox = jails()
        _ok(sandbox, "true")
        backend_view(sandbox).destroy()
        _ok(sandbox, "echo again > /workspace/again")
        backend = sandbox._backend
        assert holds(backend.daemon_uid, backend._name)


class TestSockets:
    def test_the_agent_connects_to_an_engine_socket(self, jails, tmp_path):
        host = _directory(tmp_path / "s", 0o750)
        sandbox = jails(("s", host, "/mnt/s", "rw"))
        _ok(sandbox, "true")
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(str(host / "engine.sock"))
            (host / "engine.sock").chmod(0o666)
            server.listen(1)
            _ok(
                sandbox,
                'python3 -c "import socket; '
                "socket.socket(socket.AF_UNIX).connect('/mnt/s/engine.sock')\"",
            )

    def test_the_engine_connects_to_an_agent_socket(self, jails, tmp_path):
        host = _directory(tmp_path / "s", 0o750)
        sandbox = jails(("s", host, "/mnt/s", "rw"))
        listen = (
            'python3 -c "import socket; s=socket.socket(socket.AF_UNIX); '
            "s.bind('/mnt/s/a.sock'); s.listen(1); s.settimeout(30); "
            "c,_=s.accept(); c.send(b'ok')\""
        )
        server = threading.Thread(target=lambda: sandbox.exec(listen))
        server.start()
        reply = b""
        deadline = time.monotonic() + 30
        while reply != b"ok" and time.monotonic() < deadline:
            try:
                with socket.socket(socket.AF_UNIX) as client:
                    client.connect(str(host / "a.sock"))
                    reply = client.recv(2)
            except (FileNotFoundError, ConnectionRefusedError):
                time.sleep(0.1)
        server.join()
        assert reply == b"ok"


class TestTeardown:
    def test_destroy_removes_the_uid_from_every_mount(self, jails, tmp_path):
        read_write = _directory(tmp_path / "rw")
        read_only = _directory(tmp_path / "ro")
        (read_only / "data").write_text("x")
        sandbox = jails(("rw", read_write, "/mnt/rw", "rw"), ("ro", read_only, "/mnt/ro", "ro"))
        _ok(sandbox, "mkdir /mnt/rw/d && echo a > /mnt/rw/d/f")
        uid = sandbox._backend.daemon_uid
        sandbox.destroy()
        for path in (read_write, read_write / "d", read_write / "d" / "f"):
            assert path.stat().st_uid == os.geteuid(), path
            assert f"user:{uid}:" not in _acl(path), path
        assert f"user:{uid}:" not in _acl(read_only) + _acl(read_only / "data")


def test_concurrent_grants_on_one_directory_are_all_kept(tmp_path):
    uids = [210000 + index for index in range(32)]
    threads = [
        threading.Thread(target=_chroot_acl.grant_path, args=(tmp_path, uid, "r-x")) for uid in uids
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    entries = _acl(tmp_path)
    assert [uid for uid in uids if f"user:{uid}:r-x" not in entries] == []


class TestCommandLaunch:
    def test_a_command_longer_than_one_launch_argument_runs(self, jails):
        sandbox = jails()
        quoted = "'x' " * 50_000  # 200,000 bytes, above Linux's limit for one argument
        assert _ok(sandbox, f"printf %s {quoted}| wc -c") == "50000"

    @pytest.mark.parametrize("own_uid", [True, False], ids=["own_uid", "engine_uid"])
    def test_a_timeout_kills_every_process_of_the_command(self, jails, own_uid):
        sandbox = jails()
        if not own_uid:
            cfg = sandbox.get_config_copy()
            cfg.sandbox.daemon_uid = None
            sandbox = make_sandbox("chroot", agconfig=cfg)
        try:
            _ok(sandbox, "true")
            # timeout(1) moves its child into a process group of its own
            marker = f"61.{os.getpid()}{int(own_uid)}"
            started = time.monotonic()
            output, rc = sandbox.exec(f"timeout 90 sleep {marker} & sleep {marker}", timeout=3)
            assert rc == -1 and "timed out" in output, output
            assert time.monotonic() - started < 8
            left = subprocess.run(
                ["pgrep", "-af", f"sleep {marker}"], capture_output=True, text=True
            )
            assert left.stdout == ""
        finally:
            if not own_uid:
                sandbox.destroy()

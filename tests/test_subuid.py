"""Tests for the per-agent subuid allocator (agency/utils/subuid.py).

The allocator's state is an flock-guarded JSON registry; every test points it at
its own temp file via AGENCY_SUBUID_REGISTRY and monkeypatches the subuid range
so the tests never touch the host's real /etc/subuid.
"""

from __future__ import annotations

import json
import os

import pytest

from agency.utils import subuid
from agency.utils.subuid import (
    SubuidError,
    allocate,
    granted_paths,
    holds,
    record_granted_paths,
    release,
)


@pytest.fixture
def registry(tmp_path, monkeypatch):
    """A fresh registry file and a fixed subuid range for every test."""
    path = tmp_path / "subuid-registry.json"
    monkeypatch.setenv("AGENCY_SUBUID_REGISTRY", str(path))
    monkeypatch.setattr(subuid, "_subuid_range", lambda: (165536, 4))
    return path


def test_allocates_distinct_uids_from_the_range_base(registry):
    first, second = allocate(), allocate()
    assert first == 165536
    assert second == 165537
    assert first != second


def test_preferred_uid_is_honored_when_free(registry):
    assert allocate(preferred=165538) == 165538


def test_preferred_uid_outside_the_range_is_refused(registry):
    with pytest.raises(SubuidError, match="outside this user's subuid range"):
        allocate(preferred=100)


def test_exhaustion_is_reported(registry):
    for _ in range(3):  # the fixture range holds 4 ids, the last of which is the jail group
        allocate()
    with pytest.raises(SubuidError, match="all 3 subuids"):
        allocate()


def test_release_returns_the_uid_to_the_pool(registry):
    first = allocate()
    release(first)
    assert allocate(preferred=first) == first


def test_release_is_idempotent_for_unknown_uids(registry):
    release(165539)  # never allocated
    release(999999)  # outside any range: silently ignored
    # the pool still works afterwards
    assert allocate() == 165536


def test_a_dead_holder_is_reclaimed(registry, monkeypatch):
    held = allocate()
    # forge the registry entry so the holder pid is one that cannot exist
    data = json.loads(registry.read_text())
    data[str(held)] = {"pid": 2**28}  # far above any real pid
    registry.write_text(json.dumps(data))
    # the liveness check consults the forged pid, not the allocator's own
    monkeypatch.setattr(subuid, "_pid_alive", lambda pid: False)
    assert allocate(preferred=held) == held


def test_a_live_holder_is_not_reallocated(registry, monkeypatch):
    held = allocate()
    monkeypatch.setattr(subuid, "_pid_alive", lambda pid: True)
    assert allocate() != held


def test_missing_subuid_range_is_a_loud_error(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENCY_SUBUID_REGISTRY", str(tmp_path / "reg.json"))
    monkeypatch.setattr(subuid, "_subuid_range", lambda: None)
    with pytest.raises(SubuidError, match="no subuid range"):
        allocate()


def test_no_subuid_line_for_this_user_is_a_loud_error(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENCY_SUBUID_REGISTRY", str(tmp_path / "reg.json"))
    monkeypatch.setattr(
        subuid, "_subuid_range", lambda: (_ for _ in ()).throw(SubuidError("no subuid range"))
    )
    with pytest.raises(SubuidError, match="no subuid range"):
        allocate()


def test_registry_survives_concurrent_handles(registry):
    """A second file handle reading the registry sees the first handle's write
    (the flock is released only at close, but writes are flushed+fsynced)."""
    first = allocate()
    on_disk = json.loads(registry.read_text())
    assert str(first) in on_disk
    assert on_disk[str(first)]["pid"] == os.getpid()


def test_one_owner_gets_one_uid_until_it_is_released(registry):
    first = allocate(owner="jail-a")
    assert allocate(owner="jail-a") == first
    assert allocate(owner="jail-b") != first
    release(first, owner="jail-b")  # not the holder: ignored
    assert holds(first, "jail-a")
    release(first, owner="jail-a")
    assert not holds(first, "jail-a")


def test_granted_paths_are_shared_by_every_holder_of_the_owner(registry):
    uid = allocate(owner="jail-a")
    record_granted_paths(uid, "jail-a", [("/data", "ro")])
    record_granted_paths(uid, "jail-a", [("/out", "rw")])
    record_granted_paths(uid, "jail-b", [("/other", "rw")])
    assert granted_paths(uid, "jail-a") == [("/data", "ro"), ("/out", "rw")]
    release(uid, owner="jail-a")
    assert granted_paths(uid, "jail-a") == []

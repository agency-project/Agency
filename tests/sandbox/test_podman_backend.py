"""Tier 1 (podman-only) tests for agency.sandbox.podman._PodmanBackend and
the podman halves of the shared modules.

Only mechanisms that exist for podman alone live here: ``localhost/`` image
qualification of bare names, ``podman info`` parsing (graph root, storage
driver, ``host.security.rootless``, ``host.idMappings``), the containers/storage
``layers.json`` lookup used by the fast squash path, podman's CRIU flow
(``podman container checkpoint/restore`` with the catatonit ``--init-path``) and
its private ZFS-clone storage.

Everything podman shares with docker through ``_ContainerBackendBase`` (run
flags, lifecycle, retries, quota, slot/GPU release, commit/squash/accumulator,
CDI-vs-``--gpus`` GPU flags, ``podman top`` syntax, conmon scope registration,
rootless id translation, the generic diff-dir lookup contract) is tested once
for both runtimes in test_container_backends.py; behaviour every backend shares
is in test_all_backends.py. The docker counterpart is test_docker_backend.py.

Tests that need a real Podman daemon skip automatically when it is unreachable.
"""

from __future__ import annotations

import json
import subprocess
import uuid
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

import agency.sandbox.podman as _mod
from tests.sandbox.conftest import (
    make_backend,
    started_run_cmd,
)

podman_daemon = pytest.mark.usefixtures("podman_required")


def _info_backend(info, **kwargs):
    """A podman backend whose ``podman info`` JSON is *info* (None = failing)."""
    backend = make_backend("podman", **kwargs)
    patch.object(type(backend), "_podman_info", return_value=info).start()
    return backend


@pytest.fixture(autouse=True)
def _stop_info_patches():
    yield
    patch.stopall()


def _entries(rows):
    return [{"container_id": c, "host_id": h, "size": s} for c, h, s in rows]


# ===========================================================================
# containers/storage layers.json
# ===========================================================================


class TestLocateLayerDiffDir:
    """podman-only parts of ``_PodmanBackend._locate_layer_diff_dir``
    (``layers.json`` is append-ordered and may be missing). The shared
    found/not-found/unsupported-driver contract is in
    test_container_backends.py::TestLocateLayerDiffDir."""

    def _fake_podman_root(self, tmp_path, *, driver="overlay"):
        root = tmp_path / "podman-root"
        (root / "overlay-layers").mkdir(parents=True)
        (root / "overlay").mkdir(parents=True)
        (root / "overlay-layers" / "layers.json").write_text("[]")
        return root

    def _add_layer_entry(self, root, diff_id, layer_id, *, with_content=True):
        layers_path = root / "overlay-layers" / "layers.json"
        layers = json.loads(layers_path.read_text())
        layers.append({"id": layer_id, "diff-digest": diff_id})
        layers_path.write_text(json.dumps(layers))
        if with_content:
            diff_dir = root / "overlay" / layer_id / "diff"
            diff_dir.mkdir(parents=True)
            (diff_dir / "marker").write_text("x")
        return layer_id

    def test_prefers_last_matching_entry_when_digest_duplicated(self, tmp_path):
        """Empty layers commonly share a digest; layers.json is
        append-ordered, so the last match is the newest."""
        import agency.sandbox.podman as _mod

        sb = make_backend("podman")
        root = self._fake_podman_root(tmp_path)
        self._add_layer_entry(root, "sha256:shared", "layer-older")
        self._add_layer_entry(root, "sha256:shared", "layer-newer")

        with patch.object(
            _mod._PodmanBackend, "_podman_graph_root_and_driver", return_value=(root, "overlay")
        ):
            result = sb._locate_layer_diff_dir("sha256:shared")

        assert result == root / "overlay" / "layer-newer" / "diff"

    def test_returns_none_when_layers_json_missing(self, tmp_path):
        import agency.sandbox.podman as _mod

        sb = make_backend("podman")
        root = self._fake_podman_root(tmp_path)
        (root / "overlay-layers" / "layers.json").unlink()

        with patch.object(
            _mod._PodmanBackend, "_podman_graph_root_and_driver", return_value=(root, "overlay")
        ):
            result = sb._locate_layer_diff_dir("sha256:anything")

        assert result is None

    @podman_daemon
    def test_real_commit_layer_locates_via_live_storage(self):
        """End-to-end against a real podman commit: the top RootFS.Layers
        digest must resolve to a real overlay diff dir containing the
        file we wrote (no mocking of info/storage)."""
        name = f"test-locate-{uuid.uuid4().hex[:8]}"
        tag = f"localhost/agency-test-locate-{uuid.uuid4().hex[:8]}:latest"
        subprocess.run(
            ["podman", "run", "-d", "--name", name, "alpine:latest", "sleep", "3600"],
            capture_output=True,
            check=True,
        )
        sb = make_backend("podman")
        try:
            subprocess.run(
                ["podman", "exec", name, "sh", "-c", "echo locate-marker > /tmp/locate.txt"],
                capture_output=True,
                check=True,
            )
            subprocess.run(["podman", "commit", name, tag], capture_output=True, check=True)
            layers = json.loads(
                subprocess.run(
                    ["podman", "inspect", "--format={{json .RootFS.Layers}}", tag],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout
            )
            diff_dir = sb._locate_layer_diff_dir(layers[-1])
            assert diff_dir is not None, f"failed to locate diff dir for {layers[-1]}"
            assert (diff_dir / "tmp" / "locate.txt").is_file()
            assert (diff_dir / "tmp" / "locate.txt").read_text() == "locate-marker"
        finally:
            subprocess.run(["podman", "rm", "-f", name], capture_output=True)
            subprocess.run(["podman", "rmi", "-f", tag], capture_output=True)


class TestLayersJsonEdgeCases:
    """Shapes ``<graphRoot>/overlay-layers/layers.json`` can take in the wild."""

    @staticmethod
    def _root(tmp_path, content):
        root = tmp_path / "podman-root"
        (root / "overlay-layers").mkdir(parents=True)
        (root / "overlay").mkdir()
        layers = root / "overlay-layers" / "layers.json"
        if isinstance(content, bytes):
            layers.write_bytes(content)
        else:
            layers.write_text(content if isinstance(content, str) else json.dumps(content))
        return root

    @staticmethod
    def _locate(root, diff_id="sha256:want", driver="overlay", **kwargs):
        backend = make_backend("podman")
        with patch.object(
            _mod._PodmanBackend, "_podman_graph_root_and_driver", return_value=(root, driver)
        ):
            return backend._locate_layer_diff_dir(diff_id, **kwargs)

    @staticmethod
    def _content(root, layer_id):
        (root / "overlay" / layer_id / "diff").mkdir(parents=True)
        return root / "overlay" / layer_id / "diff"

    def test_invalid_json_is_none_with_a_warning(self, tmp_path, capsys):
        assert self._locate(self._root(tmp_path, "{not json")) is None
        assert "could not read/parse" in capsys.readouterr().err

    def test_undecodable_bytes_are_none_with_a_warning(self, tmp_path, capsys):
        assert self._locate(self._root(tmp_path, b"\xff\xfe\x00bad")) is None
        assert "could not read/parse" in capsys.readouterr().err

    def test_json_null_is_none_with_a_warning(self, tmp_path, capsys):
        assert self._locate(self._root(tmp_path, "null")) is None
        assert "WARNING" in capsys.readouterr().err

    @pytest.mark.parametrize("content", [{"a": 1}, [1, 2, 3], ["text"]])
    def test_an_unexpected_shape_is_none_with_a_warning(self, tmp_path, capsys, content):
        assert self._locate(self._root(tmp_path, content)) is None
        assert "unexpected shape" in capsys.readouterr().err

    def test_entries_without_a_digest_are_ignored(self, tmp_path):
        root = self._root(tmp_path, [{"id": "no-digest"}, {"id": "other", "diff-digest": "x"}])
        assert self._locate(root) is None

    def test_a_matching_entry_without_an_id_is_none(self, tmp_path, capsys):
        root = self._root(tmp_path, [{"diff-digest": "sha256:want"}])
        assert self._locate(root) is None
        assert "no layers.json entry found" in capsys.readouterr().err

    def test_a_matching_entry_with_an_empty_id_is_none(self, tmp_path):
        assert (
            self._locate(self._root(tmp_path, [{"diff-digest": "sha256:want", "id": ""}])) is None
        )

    def test_the_newest_duplicate_wins_even_if_an_older_one_has_content(self, tmp_path, capsys):
        """The last matching entry is chosen; an older sibling is not a fallback."""
        root = self._root(
            tmp_path,
            [
                {"diff-digest": "sha256:want", "id": "older"},
                {"diff-digest": "sha256:want", "id": "newer"},
            ],
        )
        self._content(root, "older")
        assert self._locate(root) is None
        assert "doesn't exist" in capsys.readouterr().err

    def test_extra_fields_and_unrelated_entries_are_ignored(self, tmp_path):
        root = self._root(
            tmp_path,
            [
                {"id": "base", "diff-digest": "sha256:base", "parent": None, "created": "t"},
                {"id": "mine", "diff-digest": "sha256:want", "parent": "base", "size": 7},
                {"id": "later", "diff-digest": "sha256:later"},
            ],
        )
        expected = self._content(root, "mine")
        assert self._locate(root) == expected

    def test_the_diff_ids_chain_is_accepted_and_ignored(self, tmp_path):
        """Docker needs the chain for ChainID; podman keys layers by DiffID."""
        root = self._root(tmp_path, [{"id": "mine", "diff-digest": "sha256:want"}])
        expected = self._content(root, "mine")
        assert self._locate(root, diff_ids=["sha256:a", "sha256:want"]) == expected
        assert self._locate(root, diff_ids=["unrelated"]) == expected

    @pytest.mark.parametrize("driver", ["vfs", "btrfs", "zfs", ""])
    def test_only_the_overlay_driver_is_supported(self, tmp_path, capsys, driver):
        root = self._root(tmp_path, [{"id": "mine", "diff-digest": "sha256:want"}])
        self._content(root, "mine")
        assert self._locate(root, driver=driver) is None
        assert "unsupported podman storage driver" in capsys.readouterr().err

    def test_docker_style_overlayfs_driver_is_not_accepted_by_podman(self, tmp_path):
        root = self._root(tmp_path, [{"id": "mine", "diff-digest": "sha256:want"}])
        self._content(root, "mine")
        assert self._locate(root, driver="overlayfs") is None


class TestPodmanInfo:
    def test_info_is_asked_for_as_json_and_cached(self):
        backend = make_backend("podman")
        run = Mock(return_value=SimpleNamespace(stdout=b'{"store": {}}'))
        with patch.object(type(backend), "_run", run):
            assert backend._podman_info() == {"store": {}}
            assert backend._podman_info() == {"store": {}}
        run.assert_called_once()
        assert run.call_args.args[0] == ["podman", "info", "--format", "{{json .}}"]

    def test_malformed_info_is_none_and_not_retried(self, capsys):
        backend = make_backend("podman")
        run = Mock(return_value=SimpleNamespace(stdout=b"<html>"))
        with patch.object(type(backend), "_run", run):
            assert backend._podman_info() is None
            assert backend._podman_info() is None
        run.assert_called_once()
        assert "`podman info` failed" in capsys.readouterr().err

    def test_graph_root_and_driver_come_from_the_store_section(self):
        backend = _info_backend(
            {"store": {"graphRoot": "/var/lib/containers/storage", "graphDriverName": "overlay"}}
        )
        assert backend._podman_graph_root_and_driver() == (
            _mod.Path("/var/lib/containers/storage"),
            "overlay",
        )

    def test_a_missing_driver_name_reads_as_empty(self):
        backend = _info_backend({"store": {"graphRoot": "/g"}})
        assert backend._podman_graph_root_and_driver() == (_mod.Path("/g"), "")

    @pytest.mark.parametrize("info", [{}, {"store": {}}, {"store": None}, {"host": {}}])
    def test_a_missing_store_or_graph_root_is_none_with_a_warning(self, info, capsys):
        assert _info_backend(info)._podman_graph_root_and_driver() is None
        assert "missing store.graphRoot" in capsys.readouterr().err

    def test_unavailable_info_is_none(self):
        assert _info_backend(None)._podman_graph_root_and_driver() is None

    @pytest.mark.parametrize(
        ("info", "rootless"),
        [
            ({"host": {"security": {"rootless": True}}}, True),
            ({"host": {"security": {"rootless": False}}}, False),
            ({"host": {"security": {}}}, False),
            ({"host": {}}, False),
            ({"host": {"security": None}}, False),
            ({}, False),
            (None, False),
        ],
    )
    def test_rootless_is_host_security_rootless(self, info, rootless):
        assert _info_backend(info)._is_rootless() is rootless


class TestPodmanIdMaps:
    """Podman publishes the rootless id maps itself, in ``host.idMappings``."""

    UID = [(0, 1000, 1), (1, 100000, 65536)]

    @staticmethod
    def _info(mappings, rootless=True):
        return {"host": {"security": {"rootless": rootless}, "idMappings": mappings}}

    def test_entries_are_converted_to_namespace_host_length_tuples(self):
        backend = _info_backend(
            self._info({"uidmap": _entries(self.UID), "gidmap": _entries([(0, 1000, 1)])})
        )
        assert backend._rootless_id_maps() == (self.UID, [(0, 1000, 1)])

    def test_numeric_strings_are_accepted(self):
        rows = [{"container_id": "0", "host_id": "1000", "size": "1"}]
        backend = _info_backend(self._info({"uidmap": rows, "gidmap": rows}))
        assert backend._rootless_id_maps() == ([(0, 1000, 1)], [(0, 1000, 1)])

    @pytest.mark.parametrize(
        "mappings",
        [
            {},
            {"uidmap": _entries([(0, 1, 1)])},
            {"gidmap": _entries([(0, 1, 1)])},
            {"uidmap": [], "gidmap": _entries([(0, 1, 1)])},
            {"uidmap": None, "gidmap": None},
        ],
    )
    def test_missing_or_empty_maps_give_none_with_a_warning(self, mappings, capsys):
        assert _info_backend(self._info(mappings))._rootless_id_maps() is None
        assert "no usable uidmap/gidmap" in capsys.readouterr().err

    def test_a_malformed_entry_gives_none_with_a_warning(self, capsys):
        bad = [{"container_id": 0, "host_id": "x", "size": 1}]
        backend = _info_backend(self._info({"uidmap": bad, "gidmap": bad}))
        assert backend._rootless_id_maps() is None
        assert "could not parse" in capsys.readouterr().err

    def test_missing_idmappings_key_gives_none_with_a_warning(self, capsys):
        backend = _info_backend({"host": {"security": {"rootless": True}}})
        assert backend._rootless_id_maps() is None
        assert "could not parse" in capsys.readouterr().err

    def test_the_maps_are_computed_once(self):
        info = self._info({"uidmap": _entries(self.UID), "gidmap": _entries(self.UID)})
        backend = make_backend("podman")
        info_mock = Mock(return_value=info)
        with patch.object(type(backend), "_podman_info", info_mock):
            first = backend._rootless_id_maps()
            assert backend._rootless_id_maps() is first
        assert info_mock.call_count == 1

    def test_ids_are_translated_end_to_end_for_a_rootless_podman(self):
        backend = _info_backend(
            self._info({"uidmap": _entries(self.UID), "gidmap": _entries([(0, 1000, 1)])})
        )
        assert backend._host_to_container_id(100005, 1000) == (6, 0)

    def test_a_rootful_podman_translates_nothing_even_with_maps_present(self):
        backend = _info_backend(
            self._info({"uidmap": _entries(self.UID), "gidmap": _entries(self.UID)}, rootless=False)
        )
        assert backend._host_to_container_id(100005, 100005) == (100005, 100005)


class TestResolveImage:
    @pytest.mark.parametrize(
        ("name", "resolved"),
        [
            ("alpine", "localhost/alpine"),
            ("agency/lifecycle-x", "agency/lifecycle-x"),
            ("docker.io/library/python:3.12", "docker.io/library/python:3.12"),
            ("localhost/already:latest", "localhost/already:latest"),
            ("sha256:" + "a" * 64, "sha256:" + "a" * 64),
            ("a" * 64, "a" * 64),
        ],
    )
    def test_only_bare_names_get_the_localhost_prefix(self, name, resolved):
        assert make_backend("podman")._resolve_image(name) == resolved

    def test_a_short_hex_string_is_a_name_not_an_image_id(self):
        assert make_backend("podman")._resolve_image("abc123") == "localhost/abc123"

    def test_a_sixty_four_char_name_that_is_not_hex_is_still_prefixed(self):
        assert make_backend("podman")._resolve_image("z" * 64) == "localhost/" + "z" * 64


class TestPodmanRunFlags:
    def test_the_cgroup_parent_flag_is_never_passed_to_podman(self):
        with patch(
            "agency.sandbox.container.agprof.container_cgroup_parent", return_value="p.slice"
        ):
            cmd = started_run_cmd(make_backend("podman"))
        assert not any(arg.startswith("--cgroup-parent") for arg in cmd)

    def test_the_run_uses_a_fully_qualified_image(self):
        backend = make_backend("podman", base_image="python:3.12-slim")
        assert "localhost/python:3.12-slim" in started_run_cmd(backend)

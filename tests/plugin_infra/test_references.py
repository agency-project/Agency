"""Plugin references: instances, specs, dictionaries, strings, import references and files."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from agency.plugin_infra import (
    Plugin,
    PluginReferenceError,
    PluginRegistry,
    PluginSpec,
    load_plugin_type,
    normalize_reference,
    plugin_instance_name,
    with_instance_name,
)
from tests.plugin_infra.sample_plugins import ShortenToolOutput

SAMPLE = "tests.plugin_infra.sample_plugins:ShortenToolOutput"


def test_an_instance_a_spec_a_dict_and_a_string_are_references():
    plugin = ShortenToolOutput()
    assert normalize_reference(plugin) is plugin
    spec = PluginSpec(name="x")
    assert normalize_reference(spec) is spec
    assert normalize_reference({"name": "x", "options": {"a": 1}}) == PluginSpec("x", {"a": 1})
    assert normalize_reference("x") == PluginSpec(name="x")


@pytest.mark.parametrize("bad", [3, None, [], "", {"options": {}}, {"name": "x", "extra": 1}])
def test_anything_else_is_a_reference_error(bad):
    with pytest.raises(PluginReferenceError):
        normalize_reference(bad)


def test_an_instance_keeps_its_name_and_a_spec_takes_a_new_one():
    plugin = ShortenToolOutput(instance_name="first")
    assert with_instance_name(plugin, None) is plugin
    assert with_instance_name(plugin, "first") is plugin
    with pytest.raises(PluginReferenceError, match="cannot be given"):
        with_instance_name(plugin, "second")
    assert with_instance_name(PluginSpec("x"), "second").instance_name == "second"


def test_a_registry_builds_a_plugin_from_every_form_of_reference():
    registry = PluginRegistry()
    registry.register_plugin_type(ShortenToolOutput)
    from_name = registry.create("sample_shorten_tool_output")
    from_dict = registry.create(
        {"name": "sample_shorten_tool_output", "options": {"limit": 3}, "instance_name": "short"}
    )
    from_import = registry.create(SAMPLE)
    assert type(from_name) is type(from_dict) is type(from_import) is ShortenToolOutput
    assert (from_dict.options, from_dict.instance_name) == ({"limit": 3}, "short")
    assert from_import.instance_name == "sample_shorten_tool_output"
    with pytest.raises(TypeError):
        registry.create(3)


def test_an_unknown_name_lists_the_registered_types():
    registry = PluginRegistry()
    registry.register_plugin_type(ShortenToolOutput)
    with pytest.raises(KeyError, match="sample_shorten_tool_output"):
        registry.create("no_such_type")


def test_the_instance_name_of_a_reference_is_known_before_a_plugin_is_built():
    registry = PluginRegistry()
    assert plugin_instance_name(ShortenToolOutput(instance_name="a"), registry) == "a"
    assert plugin_instance_name(PluginSpec(SAMPLE), registry) == "sample_shorten_tool_output"
    assert plugin_instance_name(PluginSpec(SAMPLE, instance_name="b"), registry) == "b"


def test_a_module_reference_loads_the_class():
    assert load_plugin_type(SAMPLE) is ShortenToolOutput


@pytest.mark.parametrize(
    "reference, message",
    [
        ("no_colon", "not an import reference"),
        ("tests.plugin_infra.sample_plugins:Missing", "cannot load plugin"),
        ("tests.plugin_infra.no_such_module:Anything", "cannot load plugin"),
        ("tests.plugin_infra.sample_plugins:NotAPlugin", "not a Plugin subclass"),
        ("/no/such/file.py:Anything", "no plugin file"),
    ],
)
def test_a_reference_that_does_not_resolve_says_why(reference, message):
    with pytest.raises(PluginReferenceError, match=message):
        load_plugin_type(reference)


def write_plugin_file(path, marker):
    path.write_text(
        "from agency.plugin_infra import Plugin\n"
        "class FromFile(Plugin):\n"
        "    name = 'from_file'\n"
        f"    marker = {marker!r}\n"
    )


def test_a_file_reference_is_read_again_on_every_load(tmp_path):
    path = tmp_path / "my_plugin.py"
    write_plugin_file(path, "first")
    first = load_plugin_type(f"{path}:FromFile")
    write_plugin_file(path, "second")
    second = load_plugin_type(f"{path}:FromFile")
    assert (first.marker, second.marker) == ("first", "second")
    assert first is not second and issubclass(second, Plugin)


def test_a_file_that_raises_when_it_runs_leaves_nothing_behind(tmp_path):
    path = tmp_path / "broken.py"
    path.write_text("raise RuntimeError('broken on import')\n")
    before = set(sys.modules)
    with pytest.raises(PluginReferenceError, match="broken on import"):
        load_plugin_type(f"{path}:Anything")
    assert set(sys.modules) == before


def test_an_installed_package_registers_a_type_in_the_entry_point_group(monkeypatch):
    entry_point = SimpleNamespace(name="packaged", load=lambda: ShortenToolOutput)
    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda group=None: [entry_point] if group == "agency.plugins" else [],
    )
    registry = PluginRegistry()
    assert registry.plugin_type("packaged") is ShortenToolOutput
    assert type(registry.create("packaged")) is ShortenToolOutput


def test_an_entry_point_that_is_not_a_plugin_is_rejected(monkeypatch):
    entry_point = SimpleNamespace(name="packaged", load=lambda: object)
    monkeypatch.setattr("importlib.metadata.entry_points", lambda group=None: [entry_point])
    with pytest.raises(PluginReferenceError, match="not a Plugin subclass"):
        PluginRegistry().plugin_type("packaged")


def test_a_file_can_import_its_sibling_files_with_relative_imports(tmp_path):
    (tmp_path / "_sibling.py").write_text("MARKER = 'first'\n")
    (tmp_path / "with_sibling.py").write_text(
        "from agency.plugin_infra import Plugin\n"
        "from . import _sibling\n"
        "from ._sibling import MARKER\n"
        "class WithSibling(Plugin):\n"
        "    name = 'with_sibling'\n"
        "    marker = MARKER\n"
        "    via_module = _sibling.MARKER\n"
    )
    first = load_plugin_type(f"{tmp_path / 'with_sibling.py'}:WithSibling")
    assert (first.marker, first.via_module) == ("first", "first")
    (tmp_path / "_sibling.py").write_text("MARKER = 'second'\n")
    second = load_plugin_type(f"{tmp_path / 'with_sibling.py'}:WithSibling")
    assert (second.marker, second.via_module) == ("second", "second")


def test_a_file_whose_sibling_import_fails_leaves_nothing_behind(tmp_path):
    (tmp_path / "needs_missing.py").write_text(
        "from agency.plugin_infra import Plugin\nfrom . import _missing\n"
    )
    before = set(sys.modules)
    with pytest.raises(PluginReferenceError, match="_missing"):
        load_plugin_type(f"{tmp_path / 'needs_missing.py'}:Anything")
    assert set(sys.modules) == before


def test_a_failed_import_leaves_another_load_with_a_shared_prefix_alone(tmp_path, monkeypatch):
    from agency.plugin_infra import references

    monkeypatch.setattr(references, "_file_load_counter", iter([10, 1]))
    path = tmp_path / "example.py"
    write_plugin_file(path, "ok")
    first = load_plugin_type(f"{path}:FromFile")
    path.write_text("raise RuntimeError('broken on import')\n")
    with pytest.raises(PluginReferenceError, match="broken on import"):
        load_plugin_type(f"{path}:FromFile")
    assert sys.modules[first.__module__].FromFile is first

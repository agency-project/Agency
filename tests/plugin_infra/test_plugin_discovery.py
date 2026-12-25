"""Finding plugins in a directory by reading source, without importing it."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from agency.plugin_infra.discovery import (
    PLUGINS_DIRECTORY_ENVIRONMENT_VARIABLE,
    default_plugins_directory,
    discover_plugins,
)

PLUGIN_SOURCE = '''
"""A module about two plugins.

More detail the summary leaves out."""

from dataclasses import dataclass, field

from agency.plugin_infra import Plugin


@dataclass
class ExampleOptions:
    level: str = "heavy"
    """How strong it is.

    A second paragraph."""
    count: int = 3
    ratio: float = 0.5
    names: tuple = ("a", "b")
    computed: tuple = DEFAULT_TABLE
    maybe: "str | None" = None
    required_field: int
    _private: int = 1


class Example(Plugin):
    """The example plugin.

    It has a second paragraph."""

    name = "example"
    display_name = "Example Plugin"
    options_type = ExampleOptions


class ExampleVariant(Example):
    pass


class NamedVariant(Example):
    name = "named_variant"


class _Hidden(Plugin):
    name = "hidden"


class NoName(Plugin):
    pass


class NotAPlugin:
    name = "not_a_plugin"
'''


def write(root: Path, relative: str, source: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source)
    return path


@pytest.fixture
def plugins_directory(tmp_path):
    root = tmp_path / "plugins"
    write(root, "__init__.py", "")
    write(root, "group/__init__.py", "")
    write(root, "group/plugin_example.py", PLUGIN_SOURCE)
    return root


def by_name(plugins):
    return {plugin.name: plugin for plugin in plugins}


def test_plugin_classes_are_found_by_their_base_and_their_name(plugins_directory):
    found = by_name(discover_plugins(plugins_directory))
    assert sorted(found) == ["example", "named_variant"]
    assert found["example"].class_name == "Example"


def test_a_plugin_shows_the_display_name_its_class_gives(plugins_directory):
    assert by_name(discover_plugins(plugins_directory))["example"].display_name == "Example Plugin"


def test_a_plugin_that_gives_no_display_name_shows_its_registered_name(plugins_directory):
    found = by_name(discover_plugins(plugins_directory))
    assert found["named_variant"].display_name == "named_variant"
    assert found["named_variant"].to_dict()["display_name"] == "named_variant"


def test_a_subclass_without_a_name_of_its_own_is_not_listed(plugins_directory):
    classes = {plugin.class_name for plugin in discover_plugins(plugins_directory)}
    assert classes == {"Example", "NamedVariant"}


def test_private_classes_a_class_with_no_name_and_non_plugins_are_not_listed(plugins_directory):
    names = {plugin.class_name for plugin in discover_plugins(plugins_directory)}
    assert names.isdisjoint({"_Hidden", "NoName", "NotAPlugin"})


def test_a_plugin_comes_with_the_references_that_load_it(plugins_directory):
    plugin = by_name(discover_plugins(plugins_directory))["example"]
    file = (plugins_directory / "group" / "plugin_example.py").resolve()
    assert plugin.file == str(file)
    assert plugin.reference == f"{file}:Example"
    assert plugin.import_reference == "plugins.group.plugin_example:Example"


def test_the_import_reference_is_missing_when_a_directory_is_not_a_package(tmp_path):
    root = tmp_path / "plugins"
    write(root, "loose/plugin_example.py", PLUGIN_SOURCE)
    assert discover_plugins(root)[0].import_reference is None
    write(root, "__init__.py", "")
    assert discover_plugins(root)[0].import_reference is None
    write(root, "loose/__init__.py", "")
    assert discover_plugins(root)[0].import_reference == "plugins.loose.plugin_example:Example"


def test_the_summary_is_the_first_paragraph_of_the_class_then_of_the_module(plugins_directory):
    found = by_name(discover_plugins(plugins_directory))
    assert found["example"].summary == "The example plugin."
    assert found["named_variant"].summary == "A module about two plugins."


def test_options_come_from_the_options_dataclass_with_defaults_and_descriptions(plugins_directory):
    options = {
        option.name: option
        for option in by_name(discover_plugins(plugins_directory))["example"].options
    }
    assert list(options) == [
        "level",
        "count",
        "ratio",
        "names",
        "computed",
        "maybe",
        "required_field",
    ]
    assert (options["level"].default, options["level"].annotation) == ("heavy", "str")
    assert options["level"].description == "How strong it is."
    assert options["count"].default == 3 and options["ratio"].default == 0.5
    assert options["names"].default == ["a", "b"]
    assert options["maybe"].default is None and options["maybe"].annotation == "str | None"
    assert options["computed"].default == "DEFAULT_TABLE"
    assert options["computed"].default_is_expression is True
    assert options["required_field"].has_default is False
    assert options["level"].default_is_expression is False


def test_a_plugin_without_an_options_type_has_no_options(plugins_directory):
    assert by_name(discover_plugins(plugins_directory))["named_variant"].options == ()


def test_private_modules_and_directories_and_broken_files_are_skipped(tmp_path):
    root = tmp_path / "plugins"
    write(root, "_plugin_helper.py", PLUGIN_SOURCE)
    write(root, "_private/plugin_example.py", PLUGIN_SOURCE)
    write(root, "plugin_broken.py", "class Broken(Plugin:\n")
    write(root, "plugin_unreadable.py", "")
    (root / "plugin_unreadable.py").write_bytes(b"\xff\xfe\x00bad")
    write(root, "plugin_good.py", PLUGIN_SOURCE.replace('name = "example"', 'name = "good"', 1))
    assert {plugin.name for plugin in discover_plugins(root)} == {"good", "named_variant"}


def test_only_files_whose_names_start_with_plugin_are_read(tmp_path):
    root = tmp_path / "plugins"
    write(root, "plugin_listed.py", PLUGIN_SOURCE.replace('name = "example"', 'name = "listed"', 1))
    write(
        root, "unprefixed.py", PLUGIN_SOURCE.replace('name = "example"', 'name = "unprefixed"', 1)
    )
    write(
        root, "test_plugin_like.py", PLUGIN_SOURCE.replace('name = "example"', 'name = "tested"', 1)
    )
    write(root, "tests/helper.py", PLUGIN_SOURCE.replace('name = "example"', 'name = "helper"', 1))
    write(root, "pluginish.py", PLUGIN_SOURCE.replace('name = "example"', 'name = "pluginish"', 1))
    names = {plugin.name for plugin in discover_plugins(root)}
    assert "listed" in names
    assert names.isdisjoint({"unprefixed", "tested", "helper", "pluginish"})


def test_a_prefixed_file_in_a_subdirectory_is_read(tmp_path):
    root = tmp_path / "plugins"
    write(
        root,
        "group/inner/plugin_deep.py",
        PLUGIN_SOURCE.replace('name = "example"', 'name = "deep"', 1),
    )
    assert "deep" in {plugin.name for plugin in discover_plugins(root)}


def test_the_test_helpers_of_the_repository_are_not_listed_as_plugins():
    files = [Path(plugin.file) for plugin in discover_plugins()]
    assert all(file.name.startswith("plugin_") for file in files)
    assert not [file for file in files if "tests" in file.parts]


def test_discovery_does_not_import_what_it_reads(tmp_path):
    root = tmp_path / "plugins"
    marker = tmp_path / "imported"
    write(
        root,
        "plugin_side_effect.py",
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('x')\n" + PLUGIN_SOURCE,
    )
    discover_plugins(root)
    assert not marker.exists()
    assert "plugin_side_effect" not in sys.modules


def test_a_missing_directory_has_no_plugins(tmp_path):
    assert discover_plugins(tmp_path / "nowhere") == []


def test_the_default_directory_is_the_repository_plugins_directory_unless_the_environment_names_one(
    monkeypatch, tmp_path
):
    monkeypatch.delenv(PLUGINS_DIRECTORY_ENVIRONMENT_VARIABLE, raising=False)
    assert default_plugins_directory().name == "plugins"
    assert (default_plugins_directory() / "cost_optimization").is_dir()
    monkeypatch.setenv(PLUGINS_DIRECTORY_ENVIRONMENT_VARIABLE, str(tmp_path))
    assert default_plugins_directory() == tmp_path


def test_the_repository_plugins_are_all_found_with_their_options():
    found = by_name(discover_plugins())
    assert {"batched_tool_calls", "tool_output_compaction"} <= set(found)
    level = {o.name: o for o in found["tool_output_compaction"].options}["level"]
    assert level.default == "heavy"
    assert found["tool_output_compaction"].import_reference == (
        "plugins.cost_optimization.plugin_tool_output_compaction:ToolOutputCompaction"
    )


def test_the_repository_plugins_give_the_display_names_the_interface_shows():
    found = by_name(discover_plugins())
    assert found["batched_tool_calls"].display_name == "Batched Tool Calls"
    assert found["tool_output_compaction"].display_name == "Tool output compaction"


def test_a_discovered_display_name_is_the_one_the_loaded_class_declares():
    from agency.plugin_infra import load_plugin_type

    for plugin in discover_plugins():
        assert load_plugin_type(plugin.reference).display_name == plugin.display_name


def test_a_discovered_reference_loads_the_class_it_names():
    from agency.plugin_infra import load_plugin_type

    plugin = by_name(discover_plugins())["batched_tool_calls"]
    assert load_plugin_type(plugin.reference).__name__ == "BatchedToolCalls"
    assert load_plugin_type(plugin.import_reference).name == plugin.name


def test_a_plugin_is_json_data():
    import json

    for plugin in discover_plugins():
        assert json.loads(json.dumps(plugin.to_dict()))["reference"] == plugin.reference


def test_an_option_with_known_values_lists_them_as_its_choices():
    found = by_name(discover_plugins())
    options = {o.name: o for o in found["tool_output_compaction"].options}
    assert options["level"].choices == ("light", "medium", "heavy")
    assert options["delay_in_turns"].choices == ()
    batched = {o.name: o for o in found["batched_tool_calls"].options}
    assert batched["placement"].to_dict()["choices"] == ["auto", "new_block", "join_text"]

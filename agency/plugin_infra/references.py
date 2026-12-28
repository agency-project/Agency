"""Plugin references: the ways a plugin is named in code, in a configuration and over HTTP.

A reference is one of:

* a ``Plugin`` instance, used as it is;
* a ``PluginSpec`` or a dictionary of its fields, whose ``name`` is a registered plugin type;
* a string, which is a ``PluginSpec`` with that name and no options.

A spec's ``name`` is a registered type name, or an import reference ``package.module:ClassName``
or ``/path/to/file.py:ClassName``. A file is read again on every load, so loading it again picks
up the file's current content.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import importlib.util
import itertools
import sys
import threading
import types
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .errors import PluginReferenceError
from .plugin import Plugin, PluginSpec

if TYPE_CHECKING:
    from .registry import PluginRegistry

_file_load_counter = itertools.count(1)
_file_load_lock = threading.Lock()


def is_import_reference(name: str) -> bool:
    """Whether *name* is ``module:ClassName`` or ``file.py:ClassName`` and not a registered name."""
    module_part, separator, attribute = name.rpartition(":")
    return bool(separator and module_part and attribute)


def _load_module_from_file(path: Path):
    """Load *path* as a module of a package made for this load, whose directory is the file's
    own, so the file can import its sibling files with relative imports. Every load makes a
    package of its own, so the file and its siblings are read again."""
    digest = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:12]
    with _file_load_lock:
        package_name = f"agency_plugin_file_{digest}_{next(_file_load_counter)}"
    module_name = f"{package_name}.{path.stem.replace('.', '_')}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise PluginReferenceError(f"{str(path)!r} is not a Python file that can be loaded")
    package = types.ModuleType(package_name)
    package.__path__ = [str(path.parent)]
    module = importlib.util.module_from_spec(spec)
    # Registered before the file runs: dataclasses, pickling and relative imports look a module
    # up by name.
    sys.modules[package_name] = package
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        for name in tuple(sys.modules):
            if name == package_name or name.startswith(package_name + "."):
                sys.modules.pop(name, None)
        raise
    return module


def load_plugin_type(reference: str) -> "type[Plugin]":
    """The plugin class an import reference names."""
    if not is_import_reference(reference):
        raise PluginReferenceError(
            f"{reference!r} is not an import reference (package.module:ClassName "
            "or /path/to/file.py:ClassName)"
        )
    module_part, _, attribute = reference.rpartition(":")
    try:
        if module_part.endswith(".py") or "/" in module_part:
            path = Path(module_part).expanduser()
            if not path.is_file():
                raise PluginReferenceError(f"no plugin file at {str(path)!r}")
            module = _load_module_from_file(path)
        else:
            module = importlib.import_module(module_part)
        plugin_type = getattr(module, attribute)
    except PluginReferenceError:
        raise
    except Exception as exc:  # noqa: BLE001 - whatever the plugin's module raises is a bad reference
        raise PluginReferenceError(
            f"cannot load plugin {reference!r}: {type(exc).__name__}: {exc}"
        ) from exc
    if not (isinstance(plugin_type, type) and issubclass(plugin_type, Plugin)):
        raise PluginReferenceError(f"{reference!r} is not a Plugin subclass")
    return plugin_type


def entry_point_plugin_type(name: str) -> "type[Plugin] | None":
    """The plugin class an installed package registered under *name* in the ``agency.plugins``
    entry-point group, or None."""
    from importlib.metadata import entry_points

    for entry_point in entry_points(group="agency.plugins"):
        if entry_point.name == name:
            plugin_type = entry_point.load()
            if not (isinstance(plugin_type, type) and issubclass(plugin_type, Plugin)):
                raise PluginReferenceError(
                    f"entry point {name!r} of group agency.plugins is not a Plugin subclass"
                )
            return plugin_type
    return None


def normalize_reference(reference: Any) -> "Plugin | PluginSpec":
    """*reference* as a ``Plugin`` or a ``PluginSpec``."""
    if isinstance(reference, (Plugin, PluginSpec)):
        return reference
    if isinstance(reference, str):
        if not reference:
            raise PluginReferenceError("a plugin reference must not be empty")
        return PluginSpec(name=reference)
    if isinstance(reference, dict):
        try:
            return PluginSpec(**reference)
        except TypeError as exc:
            raise PluginReferenceError(f"bad plugin spec {reference!r}: {exc}") from exc
    raise PluginReferenceError(
        f"a plugin reference is a Plugin, a PluginSpec, a dict or a string, "
        f"not {type(reference).__name__}"
    )


def with_instance_name(entry: "Plugin | PluginSpec", instance_name: "str | None"):
    """*entry* under *instance_name*. A plugin instance already has its name and cannot be
    renamed; giving it the name it has is accepted."""
    if instance_name is None:
        return entry
    if isinstance(entry, Plugin):
        if entry.instance_name != instance_name:
            raise PluginReferenceError(
                f"plugin instance {entry.instance_name!r} cannot be given the instance name "
                f"{instance_name!r}"
            )
        return entry
    return dataclasses.replace(entry, instance_name=instance_name)


def plugin_instance_name(entry: "Plugin | PluginSpec", registry: "PluginRegistry") -> str:
    """The instance name *entry* gets when it becomes a plugin, without building one."""
    if isinstance(entry, Plugin):
        return entry.instance_name
    if entry.instance_name:
        return entry.instance_name
    name = registry.plugin_type(entry.name).name
    if not name:
        raise PluginReferenceError(f"plugin type {entry.name!r} has no name")
    return name

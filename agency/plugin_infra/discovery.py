"""Find the plugins in a directory by reading their source, never by importing it.

Only a file whose name starts with ``plugin_`` is read. A plugin is a top-level class in such a file
that subclasses ``Plugin`` (directly, or through another plugin class of the same file) and gives
itself, in its own body, a ``name`` string. The class may also give itself a ``display_name``
string, the public name a user interface shows, which is the ``name`` when the class gives none. A module, directory or class whose name starts with an
underscore is private and is not listed. Each plugin comes with the references that load it, its
option fields as its options dataclass declares them, and the first paragraph of its description.
"""

from __future__ import annotations

import ast
import inspect
import json
import os
from dataclasses import dataclass
from pathlib import Path

PLUGINS_DIRECTORY_ENVIRONMENT_VARIABLE = "AGENCY_PLUGINS_DIRECTORY"
SUMMARY_MAXIMUM_CHARACTERS = 400
PLUGIN_FILE_PREFIX = "plugin_"


@dataclass(frozen=True)
class DiscoveredOption:
    name: str
    annotation: str
    default: object
    """The default as JSON data. When the source default is an expression and not a literal,
    this is the expression's source text and ``default_is_expression`` is true."""
    default_is_expression: bool
    has_default: bool
    description: str
    choices: "tuple[object, ...]" = ()
    """The values an option annotated ``Literal[...]`` can have, else empty."""

    def to_dict(self) -> dict:
        return {
            "choices": list(self.choices),
            "name": self.name,
            "annotation": self.annotation,
            "default": self.default,
            "default_is_expression": self.default_is_expression,
            "has_default": self.has_default,
            "description": self.description,
        }


@dataclass(frozen=True)
class DiscoveredPlugin:
    name: str
    """The plugin type's registered name, which is also its default instance name."""
    display_name: str
    """The public name a user interface shows for the plugin: the class's ``display_name``, or
    ``name`` when the class gives none."""
    class_name: str
    file: str
    reference: str
    """``/absolute/path/to/file.py:ClassName``, loadable on any host that has the file."""
    import_reference: "str | None"
    """``package.module:ClassName`` when every directory from the plugins directory down is a
    package, else None."""
    summary: str
    options: "tuple[DiscoveredOption, ...]"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "display_name": self.display_name,
            "class_name": self.class_name,
            "file": self.file,
            "reference": self.reference,
            "import_reference": self.import_reference,
            "summary": self.summary,
            "options": [option.to_dict() for option in self.options],
        }


def default_plugins_directory() -> Path:
    """The ``plugins`` directory next to the ``agency`` package, unless the environment names
    another."""
    override = os.environ.get(PLUGINS_DIRECTORY_ENVIRONMENT_VARIABLE)
    if override:
        return Path(override)
    return Path(__file__).resolve().parent.parent.parent / "plugins"


def _is_private(name: str) -> bool:
    return name.startswith("_") or name.startswith(".")


def _first_paragraph(text: "str | None") -> str:
    if not text:
        return ""
    paragraph = inspect.cleandoc(text).split("\n\n", 1)[0]
    collapsed = " ".join(paragraph.split())
    if len(collapsed) > SUMMARY_MAXIMUM_CHARACTERS:
        return collapsed[: SUMMARY_MAXIMUM_CHARACTERS - 1].rstrip() + "…"
    return collapsed


def _is_plugin_base(base: ast.expr, plugin_classes: "set[str]") -> bool:
    if isinstance(base, ast.Name):
        return base.id == "Plugin" or base.id in plugin_classes
    if isinstance(base, ast.Attribute):
        return base.attr == "Plugin"
    return False


def _class_attribute(node: ast.ClassDef, attribute: str) -> "ast.expr | None":
    value = None
    for statement in node.body:
        if isinstance(statement, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == attribute for t in statement.targets):
                value = statement.value
        elif isinstance(statement, ast.AnnAssign):
            if (
                isinstance(statement.target, ast.Name)
                and statement.target.id == attribute
                and statement.value is not None
            ):
                value = statement.value
    return value


def _json_safe(value: object) -> object:
    return json.loads(json.dumps(value, default=repr))


def _choices(annotation: ast.expr) -> "tuple[object, ...]":
    """The values of a ``Literal[...]`` annotation, or none for any other annotation."""
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        try:
            annotation = ast.parse(annotation.value, mode="eval").body
        except SyntaxError:
            return ()
    if not isinstance(annotation, ast.Subscript):
        return ()
    base = annotation.value
    if getattr(base, "attr", getattr(base, "id", None)) != "Literal":
        return ()
    listed = annotation.slice
    elements = listed.elts if isinstance(listed, ast.Tuple) else [listed]
    try:
        return tuple(_json_safe(ast.literal_eval(element)) for element in elements)
    except (ValueError, SyntaxError, TypeError):
        return ()


def _options_of(
    node: ast.ClassDef, classes: "dict[str, ast.ClassDef]"
) -> "tuple[DiscoveredOption, ...]":
    reference = _class_attribute(node, "options_type")
    if not isinstance(reference, ast.Name) or reference.id not in classes:
        return ()
    options_class = classes[reference.id]
    options: "list[DiscoveredOption]" = []
    body = options_class.body
    for index, statement in enumerate(body):
        if not (isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name)):
            continue
        if _is_private(statement.target.id):
            continue
        description = ""
        following = body[index + 1] if index + 1 < len(body) else None
        if (
            isinstance(following, ast.Expr)
            and isinstance(following.value, ast.Constant)
            and isinstance(following.value.value, str)
        ):
            description = _first_paragraph(following.value.value)
        default: object = None
        is_expression = False
        has_default = statement.value is not None
        if statement.value is not None:
            try:
                default = _json_safe(ast.literal_eval(statement.value))
            except (ValueError, SyntaxError, TypeError):
                default = ast.unparse(statement.value)
                is_expression = True
        annotation = statement.annotation
        options.append(
            DiscoveredOption(
                statement.target.id,
                annotation.value
                if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str)
                else ast.unparse(annotation),
                default,
                is_expression,
                has_default,
                description,
                _choices(annotation),
            )
        )
    return tuple(options)


def _import_reference(directory: Path, file: Path, class_name: str) -> "str | None":
    relative = file.relative_to(directory).with_suffix("")
    if not (directory / "__init__.py").is_file():
        return None
    parent = directory
    for part in relative.parts[:-1]:
        parent = parent / part
        if not (parent / "__init__.py").is_file():
            return None
    return f"{'.'.join((directory.name, *relative.parts))}:{class_name}"


def _plugins_of_file(directory: Path, file: Path) -> "list[DiscoveredPlugin]":
    try:
        tree = ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
    except (OSError, SyntaxError, ValueError):
        return []
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    plugin_classes: "set[str]" = set()
    changed = True
    while changed:
        changed = False
        for name, node in classes.items():
            if name not in plugin_classes and any(
                _is_plugin_base(base, plugin_classes) for base in node.bases
            ):
                plugin_classes.add(name)
                changed = True
    module_summary = _first_paragraph(ast.get_docstring(tree))
    found: "list[DiscoveredPlugin]" = []
    registered: "dict[str, str]" = {}
    for name, node in classes.items():
        if name not in plugin_classes:
            continue
        declared = _class_attribute(node, "name")
        if isinstance(declared, ast.Constant) and isinstance(declared.value, str):
            registered[name] = declared.value
    for name, node in classes.items():
        if name not in plugin_classes or _is_private(name):
            continue
        registered_name = registered.get(name)
        if not registered_name:
            continue
        displayed = _class_attribute(node, "display_name")
        display_name = (
            displayed.value
            if isinstance(displayed, ast.Constant) and isinstance(displayed.value, str)
            else ""
        )
        found.append(
            DiscoveredPlugin(
                name=registered_name,
                display_name=display_name or registered_name,
                class_name=name,
                file=str(file),
                reference=f"{file}:{name}",
                import_reference=_import_reference(directory, file, name),
                summary=_first_paragraph(ast.get_docstring(node)) or module_summary,
                options=_options_of(node, classes),
            )
        )
    return found


def discover_plugins(directory: "str | Path | None" = None) -> "list[DiscoveredPlugin]":
    """The plugins under *directory* (default: ``default_plugins_directory()``), ordered by name.
    A missing directory has none. A file that cannot be read or parsed is skipped."""
    root = Path(directory) if directory is not None else default_plugins_directory()
    root = root.resolve()
    if not root.is_dir():
        return []
    plugins: "list[DiscoveredPlugin]" = []
    for file in sorted(root.rglob("*.py")):
        relative = file.relative_to(root)
        if not file.name.startswith(PLUGIN_FILE_PREFIX):
            continue
        if any(_is_private(part) for part in relative.parts):
            continue
        plugins.extend(_plugins_of_file(root, file))
    return sorted(plugins, key=lambda plugin: (plugin.name, plugin.reference))

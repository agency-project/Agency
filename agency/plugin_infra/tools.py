"""Host tools a plugin contributes to a run.

A host tool is a method of a plugin, declared with ``host_tool``, that the model can call. It
runs on the host, in the plugin's own process, with the plugin's run state at hand, and it
reaches every harness through the host MCP server like the skill's own host tools.

The harness learns its tools when it launches, so the tools are collected from the plugins
present at the start of the run (``PluginRuntime.collect_host_tools``). A plugin that joins
later cannot add one. A tool of a plugin that is removed or replaced during the run stays
listed, and answers with an error, or with the replacement's tool of that name.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

from ..agdata import agdata, agerror
from ..agtool import agtool
from .contexts import PluginContext
from .errors import UnknownPluginError

if TYPE_CHECKING:
    from .plugin import Plugin
    from .runtime import PluginRuntime

_DECLARATION_ATTRIBUTE = "_plugin_host_tool_declaration"


@dataclass(frozen=True)
class HostToolDeclaration:
    name: str
    description: str
    parameters: dict


@dataclass(frozen=True)
class PluginTool:
    """A host tool bound to a plugin instance. ``handler(context, arguments)`` returns a dict,
    which is the tool's result, or raises, which becomes an error result."""

    plugin: "Plugin"
    name: str
    description: str
    parameters: dict
    handler: Callable[["HostToolContext", dict], Any]


class HostToolContext(PluginContext):
    """What a host tool receives: the run, the plugin and a report like any handler's."""

    def __init__(self, run: Any, plugin: "Plugin", tool_name: str) -> None:
        super().__init__(run, plugin)
        self.tool_name = tool_name


def host_tool(*, name: str, description: str, parameters: "dict | None" = None):
    """Declare a plugin method as a host tool. *parameters* is a JSON schema of the arguments
    (``type``, ``properties`` and ``required``); without one the tool takes none."""
    declaration = HostToolDeclaration(
        name, description, parameters or {"type": "object", "properties": {}}
    )

    def decorator(function):
        setattr(function, _DECLARATION_ATTRIBUTE, declaration)
        return function

    return decorator


def collect_host_tools(plugin: "Plugin") -> "list[PluginTool]":
    """The host tools declared on *plugin*'s class, in definition order."""
    declared: "dict[str, Any]" = {}
    for klass in reversed(type(plugin).__mro__):
        for member_name, member in vars(klass).items():
            if callable(member) and getattr(member, _DECLARATION_ATTRIBUTE, None) is not None:
                declared[member_name] = member
            else:
                declared.pop(member_name, None)
    tools = []
    for member_name in declared:
        declaration = getattr(declared[member_name], _DECLARATION_ATTRIBUTE)
        tools.append(
            PluginTool(
                plugin,
                declaration.name,
                declaration.description,
                declaration.parameters,
                getattr(plugin, member_name),
            )
        )
    return tools


def _as_result(value: Any) -> agdata:
    if isinstance(value, agdata):
        return value
    if isinstance(value, dict):
        return agdata(**value)
    return agdata(result=value)


def tool_as_agtool(runtime: "PluginRuntime", tool: PluginTool) -> agtool:
    """The ``agtool`` the host MCP server registers for *tool*. A call looks the plugin up by
    its instance name when it is made, so a plugin removed or replaced since the run started
    is answered for, never called detached."""
    instance_name = tool.plugin.instance_name
    name = tool.name

    def call(arg: agdata) -> agdata:
        try:
            with runtime._dispatch(tool_owner=instance_name) as plugin:
                current = next((c for c in plugin.host_tools() if c.name == name), None)
                if current is None:
                    return agerror(f"the plugin {instance_name!r} no longer provides {name!r}")
                context = HostToolContext(runtime.handle, plugin, name)
                try:
                    with plugin._working_for(runtime.handle):
                        return _as_result(current.handler(context, dict(arg._data)))
                except Exception as exc:  # noqa: BLE001 - a tool's failure is its result, not the run's
                    runtime._record_error(instance_name, f"host_tool:{name}", exc)
                    return agerror(f"{type(exc).__name__}: {exc}")
        except UnknownPluginError:
            return agerror(f"the plugin {instance_name!r} that provides {name!r} is not active")

    return agtool(name, tool.description, call, tool.parameters)

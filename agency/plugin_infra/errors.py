"""Errors raised when plugins are named, found, added or removed."""

from __future__ import annotations


class PluginReferenceError(ValueError):
    """A plugin reference could not be turned into a plugin."""


class UnknownPluginError(KeyError):
    """No plugin of that instance name is attached."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


class PluginNameConflictError(ValueError):
    """A plugin with that instance name is already attached."""


class PluginHostToolsLockedError(PluginReferenceError):
    """A plugin joining a run in progress would add host tools, which the harness cannot
    learn of after it has launched."""

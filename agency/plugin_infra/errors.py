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

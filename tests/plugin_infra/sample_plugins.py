"""Plugins the tests name by import reference."""

from agency.plugin_infra import Plugin, tool_output


class ShortenToolOutput(Plugin):
    name = "sample_shorten_tool_output"

    @tool_output()
    def shorten(self, context):
        limit = self.options.get("limit", 10)
        context.replace_text(context.original_text[:limit])


class NotAPlugin:
    pass


class MarkerPlugin(Plugin):
    name = "sample_marker"

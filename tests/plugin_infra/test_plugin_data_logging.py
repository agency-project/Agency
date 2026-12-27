"""A plugin's access to the agent's data logger, and the patches its handlers leave in the
plugin_applied events."""

from __future__ import annotations

from agency.llm.message_store import MessageBlock
from agency.plugin_infra import Plugin, PluginRegistry, PluginRuntime, llm_egress
from tests.engine.host_servers_tests.test_llm_handler_unusable_responses import (
    GOOD_TOOL,
    server_with,
)
from tests.plugin_infra.test_wiring import RecordingBackend

REQUEST_BLOCK = {"type": "text", "text": "hello"}


def request(*texts):
    blocks = [{"type": "text", "text": text} for text in texts] or [REQUEST_BLOCK]
    return {"messages": [{"role": "user", "blocks": blocks}]}


def make_runtime(*plugins, with_logger=True):
    server, _ = server_with([[]])
    server._backend = RecordingBackend([GOOD_TOOL])
    runtime = PluginRuntime(
        list(plugins),
        registry=PluginRegistry(),
        llm_handler_server=server,
        data_logger=server._data_logger if with_logger else None,
    )
    server._plugin_runtime = runtime
    return server, runtime


def events(server, kind):
    return [payload for recorded, payload, _label in server._data_logger.events if recorded == kind]


def replace_with(context, text, *, identity=False):
    """Patch the first block of the request straight in the store, with no report and no
    modified mark."""
    view = context.blocks()[0]
    store = context.store
    with store:
        shown = (
            view.block_hash
            if identity
            else store.add_block(MessageBlock(view.role, {"type": "text", "text": text}))
        )
        store.add_patch(view.block_hash, [shown], origin=context.origin)


class SilentPatcher(Plugin):
    name = "silent_patcher"

    @llm_egress()
    def patch(self, context):
        replace_with(context, "patched")


class IdentityPatcher(Plugin):
    name = "identity_patcher"

    @llm_egress()
    def patch(self, context):
        replace_with(context, "", identity=True)


class ManyPatcher(Plugin):
    name = "many_patcher"

    @llm_egress()
    def patch(self, context):
        for view in context.blocks():
            context.replace_text(view, view.shown_text + "!")


class Writer(Plugin):
    name = "writer"

    def attach(self, run):
        self.logger_at_attach = self.data_logger
        self.record_event("writer_attached", {"value": 1})

    @llm_egress()
    def write(self, context):
        self.record_event("writer_note", {"value": 2}, call_label="label_one")
        context.record_event("writer_context_note", {"plugin": "somebody_else"})


class Quiet(Plugin):
    name = "quiet"

    @llm_egress()
    def nothing(self, context):
        context.blocks()


def test_a_plugin_writes_events_to_the_data_log_under_its_own_name():
    plugin = Writer()
    server, runtime = make_runtime(plugin)
    runtime.attach()
    server.dispatch(request())
    assert plugin.logger_at_attach is server._data_logger
    assert events(server, "writer_attached") == [{"plugin": "writer", "value": 1}]
    assert events(server, "writer_note") == [{"plugin": "writer", "value": 2}]
    labels = [label for kind, _p, label in server._data_logger.events if kind == "writer_note"]
    assert labels == ["label_one"]
    assert events(server, "writer_context_note") == [{"plugin": "somebody_else"}]


def test_a_plugin_that_is_not_attached_or_has_no_data_logger_records_nothing_and_does_not_fail():
    alone = Writer()
    assert alone.data_logger is None
    alone.record_event("writer_note", {"value": 1})

    plugin = Writer()
    server, runtime = make_runtime(plugin, with_logger=False)
    runtime.attach()
    assert plugin.data_logger is None
    server.dispatch(request())
    plugin.record_event("writer_note", {"value": 1})


def test_a_removed_plugin_loses_its_data_logger():
    plugin = Writer()
    server, runtime = make_runtime(plugin)
    runtime.attach()
    assert plugin.data_logger is server._data_logger
    runtime.remove_plugin("writer")
    assert plugin.data_logger is None


def test_a_plugin_added_in_the_middle_of_a_run_has_the_data_logger():
    server, runtime = make_runtime(Quiet())
    runtime.attach()
    added = runtime.add_plugin(Writer())
    assert added.data_logger is server._data_logger


def test_the_event_lists_the_patches_the_handler_made_even_when_it_reported_nothing():
    server, runtime = make_runtime(SilentPatcher())
    server.dispatch(request())
    (event,) = events(server, "plugin_applied")
    original = MessageBlock("user", REQUEST_BLOCK).hash
    replacement = MessageBlock("user", {"type": "text", "text": "patched"}).hash
    assert event["plugin"] == "silent_patcher"
    assert event["handler"] == "silent_patcher.patch"
    assert event["point"] == "llm_egress"
    assert event["patches"] == [
        {"original_block_hash": original, "replacement_block_hashes": [replacement]}
    ]
    assert event["patch_count"] == 1 and event["identity_patch_count"] == 0
    assert event["details"]["call_label"]


def test_a_handler_is_not_credited_with_patches_it_made_in_an_earlier_invocation():
    server, runtime = make_runtime(SilentPatcher())
    server.dispatch(request("first"))
    server.dispatch(request("other", "first"))
    first, second = events(server, "plugin_applied")
    assert first["patch_count"] == 1
    assert second["patches"][0]["original_block_hash"] != first["patches"][0]["original_block_hash"]
    assert second["patch_count"] == 1


def test_a_patch_to_the_block_itself_is_counted_and_not_listed():
    server, runtime = make_runtime(IdentityPatcher())
    server.dispatch(request())
    (event,) = events(server, "plugin_applied")
    assert event["patches"] == []
    assert event["patch_count"] == 0 and event["identity_patch_count"] == 1


def test_the_event_lists_a_bounded_number_of_patches_and_counts_all_of_them():
    texts = [f"block {number}" for number in range(60)]
    server, runtime = make_runtime(ManyPatcher())
    server.dispatch(request(*texts))
    (event,) = events(server, "plugin_applied")
    assert len(event["patches"]) == 50
    assert event["patch_count"] == 60


def test_a_handler_that_changed_nothing_and_reported_nothing_leaves_no_event():
    server, runtime = make_runtime(Quiet())
    server.dispatch(request())
    assert events(server, "plugin_applied") == []


def test_every_plugin_applied_event_carries_the_patch_fields():
    class Reporter(Plugin):
        name = "reporter"

        @llm_egress()
        def report(self, context):
            context.report["seen"] = True

    server, runtime = make_runtime(Reporter())
    server.dispatch(request())
    (event,) = events(server, "plugin_applied")
    assert event["patches"] == [] and event["patch_count"] == 0
    assert event["identity_patch_count"] == 0 and event["details"]["seen"] is True


def test_patches_of_another_plugin_are_not_credited_to_a_plugin_that_ran_after_it():
    server, runtime = make_runtime(SilentPatcher(), Quiet())
    server.dispatch(request())
    assert [event["plugin"] for event in events(server, "plugin_applied")] == ["silent_patcher"]

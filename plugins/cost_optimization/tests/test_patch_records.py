"""The plugin_applied events of the two conversation plugins list the patches they made, run
through the LLM handler server on a long scripted session."""

from __future__ import annotations

from plugins.cost_optimization.plugin_batched_tool_calls import CALLING_RULES
from plugins.cost_optimization.tests.test_stack import (
    history,
    make_stack,
    run_session,
)


def applied_by(server, plugin, handler=None):
    return [
        payload
        for kind, payload, _label in server._data_logger.events
        if kind == "plugin_applied"
        and payload["plugin"] == plugin
        and (handler is None or payload["handler"] == f"{plugin}.{handler}")
    ]


def block_text(server, block_hash):
    return server.message_store.message_block_lookup[block_hash].get("text")


def finished_session(*, length=24):
    server, _backend, _runtime = make_stack()
    run_session(server, history(length))
    return server


def test_every_listed_patch_names_blocks_the_message_store_holds():
    server = finished_session()
    lookup = server.message_store.message_block_lookup
    for plugin in ("batched_tool_calls", "cross_tool_output_pointers"):
        events = applied_by(server, plugin)
        assert events, plugin
        assert sum(event["patch_count"] for event in events) >= 1, plugin
        for event in events:
            assert len(event["patches"]) <= event["patch_count"]
            for patch in event["patches"]:
                assert patch["original_block_hash"] in lookup
                assert all(h in lookup for h in patch["replacement_block_hashes"])


def test_batched_tool_calls_lists_the_one_patch_that_adds_the_rules_after_the_task_block():
    server = finished_session()
    (event,) = applied_by(server, "batched_tool_calls", "add_calling_rules")
    (patch,) = event["patches"]
    original, rules = patch["original_block_hash"], patch["replacement_block_hashes"]
    assert event["patch_count"] == 1 and event["identity_patch_count"] == 0
    assert len(rules) == 2 and rules[0] == original
    assert block_text(server, rules[1]) == CALLING_RULES
    assert event["details"]["message_index"] >= 0


def test_cross_tool_output_pointers_lists_a_shorter_text_for_the_result_it_compacted():
    server = finished_session()
    events = applied_by(server, "cross_tool_output_pointers")
    assert len(events) >= 2
    for event in events:
        (patch,) = event["patches"]
        (shown,) = patch["replacement_block_hashes"]
        before, after = block_text(server, patch["original_block_hash"]), block_text(server, shown)
        assert len(after) < len(before)
        assert event["details"]["chars_before"] > event["details"]["chars_after"]
        assert event["details"]["tool_call_id"]
        assert event["point"] == "tool_output"

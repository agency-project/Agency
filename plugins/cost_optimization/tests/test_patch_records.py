"""The plugin_applied events of the four conversation plugins list the patches they made, run
through the LLM handler server on a long scripted session."""

from __future__ import annotations

from plugins.cost_optimization._subtask_compaction_labels import SUMMARY_HEADER
from plugins.cost_optimization.plugin_batched_tool_calls import CALLING_RULES
from plugins.cost_optimization.tests.test_mechanical_compaction import position_models
from plugins.cost_optimization.tests.test_stack import (
    history,
    make_stack,
    run_session,
)


def applied_by(server, plugin):
    return [
        payload
        for kind, payload, _label in server._data_logger.events
        if kind == "plugin_applied" and payload["plugin"] == plugin
    ]


def block_text(server, block_hash):
    return server.message_store.message_block_lookup[block_hash].get("text")


def finished_session(*, models=None, length=24):
    server, _backend, _runtime = make_stack(models=models)
    run_session(server, history(length))
    return server


def test_every_listed_patch_names_blocks_the_message_store_holds():
    server = finished_session()
    lookup = server.message_store.message_block_lookup
    for plugin in (
        "batched_tool_calls",
        "tool_output_compaction",
        "mechanical_compaction",
        "subtask_compaction",
    ):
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
    (event,) = applied_by(server, "batched_tool_calls")
    (patch,) = event["patches"]
    original, rules = patch["original_block_hash"], patch["replacement_block_hashes"]
    assert event["patch_count"] == 1 and event["identity_patch_count"] == 0
    assert len(rules) == 2 and rules[0] == original
    assert block_text(server, rules[1]) == CALLING_RULES
    assert event["details"]["message_index"] >= 0


def test_tool_output_compaction_lists_a_shorter_text_for_the_result_it_compacted():
    server = finished_session()
    events = applied_by(server, "tool_output_compaction")
    assert len(events) >= 2
    for event in events:
        (patch,) = event["patches"]
        (shown,) = patch["replacement_block_hashes"]
        before, after = block_text(server, patch["original_block_hash"]), block_text(server, shown)
        assert len(after) < len(before)
        assert event["details"]["chars_before"] > event["details"]["chars_after"]
        assert event["details"]["tool_call_id"]
        assert event["point"] == "tool_output"


def test_mechanical_compaction_lists_the_patches_of_each_window():
    server = finished_session()
    windows = [
        event
        for event in applied_by(server, "mechanical_compaction")
        if "window" in event["details"]
    ]
    assert windows
    for event in windows:
        assert event["patch_count"] + event["identity_patch_count"] >= 1
        assert (
            event["details"]["window"]["chars_after"] < event["details"]["window"]["chars_before"]
        )


def test_mechanical_compaction_lists_the_patch_of_the_system_prompt():
    server = finished_session(models=position_models(), length=12)
    system = [
        event
        for event in applied_by(server, "mechanical_compaction")
        if "system_prompt" in event["details"]
    ]
    assert len(system) == 1
    ((patch),) = system[0]["patches"]
    assert block_text(server, patch["replacement_block_hashes"][0]) != block_text(
        server, patch["original_block_hash"]
    )


def test_subtask_compaction_lists_the_removed_blocks_and_the_summary_that_replaces_one():
    server = finished_session()
    events = applied_by(server, "subtask_compaction")
    assert events
    patches = [patch for event in events for patch in event["patches"]]
    assert any(patch["replacement_block_hashes"] == [] for patch in patches)
    summaries = [
        patch
        for patch in patches
        if len(patch["replacement_block_hashes"]) == 1
        and str(block_text(server, patch["replacement_block_hashes"][0])).startswith(SUMMARY_HEADER)
    ]
    assert len(summaries) == len(events)
    for event in events:
        assert event["details"]["turns_removed"] >= 1

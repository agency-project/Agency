"""The line diffs of the context edits a plugin logged."""

from __future__ import annotations

import json
import sqlite3

import pytest

from agency.observability.agwebui import plugin_diffs
from agency.observability.agwebui.plugin_diffs import (
    MAXIMUM_DIFF_LINES,
    MAXIMUM_LINE_CHARACTERS,
    block_text,
    patch_diffs,
    text_diff,
)


@pytest.fixture
def connection():
    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE TABLE message_block_lookup (hash TEXT PRIMARY KEY, payload TEXT)")
    yield connection
    connection.close()


def store(connection, digest, payload):
    connection.execute(
        "INSERT INTO message_block_lookup VALUES (?, ?)", (digest, json.dumps(payload))
    )


def kinds(diff):
    return [line["kind"] for hunk in diff["hunks"] for line in hunk["lines"]]


def test_identical_texts_have_no_hunks():
    diff = text_diff("a\nb", "a\nb")
    assert diff["unchanged"] is True and diff["hunks"] == []
    assert (diff["added"], diff["removed"]) == (0, 0)


def test_a_changed_line_is_a_removal_and_an_addition_with_three_lines_of_context():
    old = "\n".join(f"line {number}" for number in range(1, 11))
    new = old.replace("line 5", "line five")
    diff = text_diff(old, new)
    (hunk,) = diff["hunks"]
    assert hunk["header"] == "@@ -2,7 +2,7 @@"
    assert kinds(diff) == ["context"] * 3 + ["remove", "add"] + ["context"] * 3
    removed = next(line for line in hunk["lines"] if line["kind"] == "remove")
    added = next(line for line in hunk["lines"] if line["kind"] == "add")
    assert (removed["old"], removed["new"], removed["text"]) == (5, None, "line 5")
    assert (added["old"], added["new"], added["text"]) == (None, 5, "line five")
    assert (diff["added"], diff["removed"]) == (1, 1)


def test_line_numbers_follow_each_side_through_an_insertion():
    diff = text_diff("a\nb\nc", "a\nx\ny\nb\nc")
    lines = diff["hunks"][0]["lines"]
    assert [(line["kind"], line["old"], line["new"]) for line in lines] == [
        ("context", 1, 1),
        ("add", None, 2),
        ("add", None, 3),
        ("context", 2, 4),
        ("context", 3, 5),
    ]
    assert diff["hunks"][0]["header"] == "@@ -1,3 +1,5 @@"


def test_far_apart_changes_make_separate_hunks():
    old = "\n".join(str(number) for number in range(40))
    new = old.replace("\n2\n", "\ntwo\n").replace("\n35\n", "\nthirty-five\n")
    assert len(text_diff(old, new)["hunks"]) == 2


def test_the_characters_that_changed_inside_a_replaced_line_are_marked():
    diff = text_diff("total: 10 items  \nkeep", "total: 10 items\nkeep")
    removed, added = diff["hunks"][0]["lines"][:2]
    assert removed["kind"] == "remove" and removed["marks"] == [[15, 17]]
    assert "marks" not in added


def test_replaced_lines_that_share_little_are_not_marked():
    diff = text_diff("abcdefgh", "12345678")
    assert all("marks" not in line for line in diff["hunks"][0]["lines"])


def test_a_very_long_line_is_cut_and_its_marks_are_clipped():
    old = "x" * (MAXIMUM_LINE_CHARACTERS + 500)
    diff = text_diff(old, old + "y")
    for line in diff["hunks"][0]["lines"]:
        assert len(line["text"]) == MAXIMUM_LINE_CHARACTERS + 1 and line["text"].endswith("…")


def test_the_lines_shown_are_capped_and_the_rest_is_counted():
    diff = text_diff("", "\n".join(f"new {number}" for number in range(MAXIMUM_DIFF_LINES + 40)))
    assert sum(len(hunk["lines"]) for hunk in diff["hunks"]) == MAXIMUM_DIFF_LINES
    assert diff["omitted_lines"] == 41
    assert diff["added"] == MAXIMUM_DIFF_LINES + 40


def test_a_text_with_too_many_lines_is_not_diffed():
    diff = text_diff("\n".join("a" * 3 for _ in range(plugin_diffs.MAXIMUM_SOURCE_LINES + 1)), "x")
    assert "more than" in diff["unavailable"] and "hunks" not in diff


def test_block_text_is_the_text_a_tool_call_or_the_fields():
    assert block_text({"type": "text", "text": "hello"}) == "hello"
    assert (
        block_text({"type": "tool_use", "name": "Bash", "arguments": '{"command": "ls"}'})
        == 'Bash({"command": "ls"})'
    )
    assert json.loads(block_text({"type": "image", "role": "user", "source": "s"})) == {
        "source": "s"
    }


def test_a_patch_that_replaces_a_block_shows_the_change_of_its_text(connection):
    store(connection, "old", {"role": "tool", "type": "tool_result", "text": "a  \nb"})
    store(connection, "new", {"role": "tool", "type": "tool_result", "text": "a\nb"})
    (diff,) = patch_diffs(
        connection, [{"original_block_hash": "old", "replacement_block_hashes": ["new"]}]
    )
    assert (diff["block_type"], diff["role"], diff["replacement_blocks"]) == (
        "tool_result",
        "tool",
        1,
    )
    assert (diff["added"], diff["removed"]) == (1, 1)


def test_a_patch_that_keeps_the_block_and_adds_one_shows_only_additions(connection):
    store(connection, "task", {"role": "user", "type": "text", "text": "Fix the bug."})
    store(connection, "rules", {"role": "user", "type": "text", "text": "Rule one.\nRule two."})
    (diff,) = patch_diffs(
        connection,
        [{"original_block_hash": "task", "replacement_block_hashes": ["task", "rules"]}],
    )
    assert kinds(diff) == ["context", "add", "add"]
    assert (diff["added"], diff["removed"], diff["replacement_blocks"]) == (2, 0, 2)


def test_a_patch_with_no_replacement_removes_every_line(connection):
    store(connection, "gone", {"role": "tool", "type": "tool_result", "text": "one\ntwo"})
    (diff,) = patch_diffs(
        connection, [{"original_block_hash": "gone", "replacement_block_hashes": []}]
    )
    assert kinds(diff) == ["remove", "remove"]
    assert diff["hunks"][0]["header"] == "@@ -1,2 +0,0 @@"


def test_a_patch_that_changes_nothing_is_unchanged(connection):
    store(connection, "same", {"role": "user", "type": "text", "text": "x"})
    (diff,) = patch_diffs(
        connection, [{"original_block_hash": "same", "replacement_block_hashes": ["same"]}]
    )
    assert diff["unchanged"] is True


def test_blocks_missing_from_the_data_log_and_unreadable_patches_say_so(connection):
    store(connection, "present", {"role": "user", "type": "text", "text": "x"})
    diffs = patch_diffs(
        connection,
        [
            {"original_block_hash": "present", "replacement_block_hashes": ["absent"]},
            "not a patch",
            {"original_block_hash": "absent", "replacement_block_hashes": []},
        ],
    )
    assert all("unavailable" in diff and "hunks" not in diff for diff in diffs)


def test_only_a_patch_whose_blocks_are_not_stored_yet_is_pending(connection):
    store(connection, "present", {"role": "user", "type": "text", "text": "x"})
    waiting, unreadable, removal = patch_diffs(
        connection,
        [
            {"original_block_hash": "present", "replacement_block_hashes": ["absent"]},
            "not a patch",
            {"original_block_hash": "absent", "replacement_block_hashes": []},
        ],
    )
    assert waiting["pending"] is True and removal["pending"] is True
    assert "pending" not in unreadable


def test_a_data_log_without_the_block_table_gives_unavailable_diffs():
    bare = sqlite3.connect(":memory:")
    try:
        (diff,) = patch_diffs(bare, [{"original_block_hash": "a", "replacement_block_hashes": []}])
    finally:
        bare.close()
    assert "unavailable" in diff

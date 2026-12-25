"""Line diffs for the context edits a plugin logged, in the shape a unified diff has.

A ``plugin_applied`` row lists patches. A patch names the block it replaced and the blocks it put
in its place, both by hash, and the agent's data log keeps the blocks themselves by hash. This
module reads those blocks and returns each patch as hunks of added, removed and unchanged lines,
with the characters that changed inside a replaced line marked, so the page can draw what the
plugin did to the conversation the model saw.
"""

from __future__ import annotations

import difflib
import json
import sqlite3

CONTEXT_LINES = 3
MAXIMUM_DIFF_LINES = 300
MAXIMUM_LINE_CHARACTERS = 1_000
MAXIMUM_SOURCE_LINES = 5_000
MAXIMUM_PAIRED_LINE_CHARACTERS = 2_000
MINIMUM_SIMILARITY_FOR_MARKS = 0.4


def block_text(payload: dict) -> str:
    """The text a block stands for: its own text, else a tool call written out, else its fields."""
    text = payload.get("text")
    if isinstance(text, str):
        return text
    if payload.get("type") == "tool_use":
        return f"{payload.get('name')}({payload.get('arguments')})"
    fields = {key: value for key, value in payload.items() if key not in ("role", "type")}
    return json.dumps(fields, ensure_ascii=False, indent=2, default=str)


def _read_blocks(connection: sqlite3.Connection, hashes: "list[str]") -> "dict[str, dict]":
    found: "dict[str, dict]" = {}
    for digest in set(hashes):
        row = connection.execute(
            "SELECT payload FROM message_block_lookup WHERE hash = ?", (digest,)
        ).fetchone()
        if row is None:
            continue
        try:
            payload = json.loads(row[0])
        except ValueError:
            continue
        if isinstance(payload, dict):
            found[digest] = payload
    return found


def _marks(old: str, new: str) -> "tuple[list[list[int]], list[list[int]]]":
    """The character ranges of *old* and of *new* that differ, or empty lists when the two lines
    have too little in common for a mark to say anything."""
    if len(old) > MAXIMUM_PAIRED_LINE_CHARACTERS or len(new) > MAXIMUM_PAIRED_LINE_CHARACTERS:
        return [], []
    matcher = difflib.SequenceMatcher(None, old, new, autojunk=False)
    if matcher.ratio() < MINIMUM_SIMILARITY_FOR_MARKS:
        return [], []
    old_marks: "list[list[int]]" = []
    new_marks: "list[list[int]]" = []
    for tag, old_start, old_end, new_start, new_end in matcher.get_opcodes():
        if tag in ("replace", "delete") and old_end > old_start:
            old_marks.append([old_start, old_end])
        if tag in ("replace", "insert") and new_end > new_start:
            new_marks.append([new_start, new_end])
    return old_marks, new_marks


def _clipped(text: str, marks: "list[list[int]]") -> "tuple[str, list[list[int]]]":
    if len(text) <= MAXIMUM_LINE_CHARACTERS:
        return text, marks
    kept = [
        [start, min(end, MAXIMUM_LINE_CHARACTERS)]
        for start, end in marks
        if start < MAXIMUM_LINE_CHARACTERS
    ]
    return text[:MAXIMUM_LINE_CHARACTERS] + "…", kept


def _line(kind: str, old: "int | None", new: "int | None", text: str, marks=None) -> dict:
    text, marks = _clipped(text, marks or [])
    line = {"kind": kind, "old": old, "new": new, "text": text}
    if marks:
        line["marks"] = marks
    return line


def _hunk_lines(old_lines: "list[str]", new_lines: "list[str]", group: list) -> "list[dict]":
    lines: "list[dict]" = []
    for tag, old_start, old_end, new_start, new_end in group:
        if tag == "equal":
            for offset in range(old_end - old_start):
                lines.append(
                    _line(
                        "context",
                        old_start + offset + 1,
                        new_start + offset + 1,
                        old_lines[old_start + offset],
                    )
                )
            continue
        removed = old_lines[old_start:old_end]
        added = new_lines[new_start:new_end]
        paired = tag == "replace" and len(removed) == len(added)
        marks = [_marks(a, b) for a, b in zip(removed, added)] if paired else []
        for offset, text in enumerate(removed):
            lines.append(
                _line(
                    "remove",
                    old_start + offset + 1,
                    None,
                    text,
                    marks[offset][0] if paired else None,
                )
            )
        for offset, text in enumerate(added):
            lines.append(
                _line(
                    "add", None, new_start + offset + 1, text, marks[offset][1] if paired else None
                )
            )
    return lines


def _range_header(start: int, length: int) -> str:
    return f"{start + 1 if length else start},{length}"


def text_diff(old_text: str, new_text: str) -> dict:
    """Hunks that turn *old_text* into *new_text*, line by line, with three lines of context."""
    return lines_diff(old_text.split("\n"), new_text.split("\n"))


def lines_diff(old_lines: "list[str]", new_lines: "list[str]") -> dict:
    """Hunks that turn *old_lines* into *new_lines*, with three lines of context."""
    if len(old_lines) > MAXIMUM_SOURCE_LINES or len(new_lines) > MAXIMUM_SOURCE_LINES:
        return {
            "unavailable": f"the text has more than {MAXIMUM_SOURCE_LINES} lines, so no diff is made",
            "old_lines": len(old_lines),
            "new_lines": len(new_lines),
        }
    matcher = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    hunks: "list[dict]" = []
    added = removed = shown = omitted = 0
    for group in matcher.get_grouped_opcodes(CONTEXT_LINES):
        lines = _hunk_lines(old_lines, new_lines, group)
        added += sum(line["kind"] == "add" for line in lines)
        removed += sum(line["kind"] == "remove" for line in lines)
        room = MAXIMUM_DIFF_LINES - shown
        if room <= 0:
            omitted += len(lines)
            continue
        if len(lines) > room:
            omitted += len(lines) - room
            lines = lines[:room]
        shown += len(lines)
        first, last = group[0], group[-1]
        hunks.append(
            {
                "header": (
                    f"@@ -{_range_header(first[1], last[2] - first[1])} "
                    f"+{_range_header(first[3], last[4] - first[3])} @@"
                ),
                "lines": lines,
            }
        )
    return {
        "unchanged": not hunks,
        "added": added,
        "removed": removed,
        "hunks": hunks,
        "omitted_lines": omitted,
    }


def patch_diffs(connection: sqlite3.Connection, patches: "list") -> "list[dict]":
    """One diff per patch, in order. A patch whose blocks are not in the data log, or that is not
    a patch at all, gets an ``unavailable`` reason instead of hunks. A patch whose blocks are not
    in the data log yet also has ``pending`` set, because the blocks are stored when the model
    response that used them ends, after the row that lists the patch is written."""
    wanted: "list[str]" = []
    for patch in patches:
        if isinstance(patch, dict):
            wanted.append(str(patch.get("original_block_hash")))
            wanted.extend(str(item) for item in patch.get("replacement_block_hashes") or [])
    try:
        blocks = _read_blocks(connection, wanted)
    except sqlite3.Error:
        blocks = {}
    diffs: "list[dict]" = []
    for patch in patches:
        if not isinstance(patch, dict):
            diffs.append({"unavailable": "the patch record is not readable"})
            continue
        original = blocks.get(str(patch.get("original_block_hash")))
        replacements = [
            blocks.get(str(item)) for item in patch.get("replacement_block_hashes") or []
        ]
        if original is None or any(item is None for item in replacements):
            diffs.append(
                {"unavailable": "the blocks of this patch are not in the data log", "pending": True}
            )
            continue
        new_lines = [line for item in replacements for line in block_text(item).split("\n")]
        diff = lines_diff(block_text(original).split("\n"), new_lines)
        diff["block_type"] = original.get("type")
        diff["role"] = original.get("role")
        diff["replacement_blocks"] = len(replacements)
        diffs.append(diff)
    return diffs

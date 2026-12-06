"""The rewrite of a window of turns by mechanical compaction, without a model call.

The turns since the last compaction are rewritten in place with sixteen techniques. The hindsight
techniques use the turns after an output: an output no later call used is dropped, trimmed to the
lines a later call used, or kept, as the reuse decision says. Every change is a replacement of one
block by another, so the plan is a mapping from block hashes to replacement blocks.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Callable, NamedTuple

from agency.llm.message_store import MessageBlock, block_of

from . import _mechanical_compaction_text_features as features_module
from . import _mechanical_compaction_turns as turns_module

TECHNIQUES = (
    "drop replaced copies",
    "drop unused outputs",
    "collapse dead ends",
    "reduce test series",
    "collapse failed attempts",
    "drop stale views",
    "trim to used parts",
    "remove duplicate lines",
    "tool output compaction techniques",
    "keep one of edit and diff",
    "drop stale edit details",
    "shorten written files",
    "shorten one-off scripts",
    "pointers for repeated commands",
    "drop thinking",
    "drop narration",
)
KEPT_BY_REUSE_MODEL = "kept by the reuse prediction"
KEPT_BY_COMBINED_SCORE = "kept by the combined score"
HINDSIGHT_SHARE = 0.25
"""Usage-based techniques apply to a turn that has at least this share of the window after it."""

LINES_KEPT_AROUND_USE = 5
TEXT_FIELDS = ("output", "content")
"""The fields of a JSON tool result that may hold the command output."""

_USAGE_TOOLS_READ = {"read", "read_file", "view", "view_file"}
_USAGE_TOOLS_SEARCH = {"grep", "glob", "search", "ls", "list_dir"}
_LOOK_COMMAND = re.compile(
    r"^\s*(cd \S+ && )?(cat|sed -n|head|tail|grep|rg|find|ls|git (diff|log|show|status)|wc|nl)\b"
)
_SED_RANGE = re.compile(r"sed\s+-n\s+['\"]?(\d+)\s*,\s*(\d+)p")
_ERROR_START = re.compile(
    r"Traceback|Error|error:|No such file|command not found|not found|Permission denied|SyntaxError"
)
_LINE_NUMBER_PREFIX = re.compile(r"^\s*\d+[:|\t→]\s?")
_FILE_PATH = re.compile(
    r"(?<![\w/])/?(?:[\w.-]+/)+[\w.-]+\.\w{1,5}\b|\b[\w-]+\.(?:py|go|js|ts|rs|c|h|cc|cpp|java|rb|scm|"
    r"toml|cfg|json|ya?ml|md|rst|txt|sh|html)\b"
)
_LONG_IDENTIFIER = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{6,}\b")

REUSE_MODEL_DECISION_DROP = "drop"
REUSE_MODEL_DECISION_KEEP = "keep"


@dataclass(frozen=True)
class ToolOutputCompactionRequest:
    """What a tool output compactor is told about the output it shortens."""

    tool_name: str
    command: str
    """The command of the call, or its description when it has none."""

    description: str
    """The command or the JSON arguments of the call, cut to 160 characters."""

    query: str
    """The raw arguments of the call."""

    prior_outputs: "list[dict]"
    """The tool outputs shown before the window, oldest first: dictionaries with the keys tool,
    command, kind and text."""

    keep_lines: frozenset = frozenset()
    """Stripped lines that no technique may remove."""


ToolOutputCompactor = Callable[[str, ToolOutputCompactionRequest], str]


class WindowPlan(NamedTuple):
    patches: dict
    """Block hash to the list of replacement blocks, or None for a block left as it is."""

    chars_before: int
    chars_after: int
    by_technique: dict
    dropped: list


@dataclass
class _WindowCall:
    turn: int
    tool_use_hash: str
    tool_use: dict
    name: str
    arguments: dict
    result_hash: "str | None" = None
    result: "dict | None" = None
    text: str = ""
    wrapper: "tuple | None" = None
    category: str = "other"
    command: str = ""
    view: "tuple | None" = None
    edit_file: "str | None" = None
    lines: list = field(default_factory=list)
    normalized_lines: list = field(default_factory=list)
    uses: list = field(default_factory=list)
    kept_line_indexes: "set | None" = None
    pointer: "str | None" = None
    new_arguments: "dict | None" = None


def _size_of_block(payload: dict) -> int:
    """Characters a block adds to the prompt; a signature (encrypted reasoning) is not counted."""
    return len(json.dumps({k: v for k, v in payload.items() if k != "signature"}, default=str))


def _normalize_line(line: str) -> str:
    return re.sub(r"\s+", " ", _LINE_NUMBER_PREFIX.sub("", line)).strip()


def _short_path(path: str) -> str:
    stripped = str(path).replace("/testbed/", "").replace("/app/", "").lstrip("./")
    return "/".join(stripped.split("/")[-2:])


def unwrap_tool_result_text(text: str) -> "tuple[str, tuple | None]":
    """The text to compact and, for a JSON tool result, (field, whole object) to put it back."""
    if text.startswith("{"):
        try:
            value = json.loads(text)
        except ValueError:
            return text, None
        if isinstance(value, dict):
            for name in TEXT_FIELDS:
                if isinstance(value.get(name), str):
                    return value[name], (name, value)
    return text, None


def _category(name: str, command: str) -> str:  # noqa: PLR0911
    short = name.lower().rsplit("__", 1)[-1]
    if short in _USAGE_TOOLS_READ:
        return "read"
    if short in _USAGE_TOOLS_SEARCH:
        return "search"
    if short in turns_module.EDIT_TOOLS:
        return "edit"
    if short.startswith("submit"):
        return "submit"
    if short in turns_module.SHELL_TOOLS:
        if turns_module.WRITES_FILE.search(command):
            return "edit"
        if turns_module.RUNS_CHECK.search(command):
            return "test"
        return "look" if _LOOK_COMMAND.match(command) else "run"
    return "other"


def _view_of(call: _WindowCall) -> "tuple | None":
    path = call.arguments.get("file_path") or call.arguments.get("path")
    if call.category == "read" and isinstance(path, str):
        offset = int(call.arguments.get("offset") or 1)
        limit = int(call.arguments.get("limit") or 2000)
        return ("file", _short_path(path), offset, offset + limit - 1)
    if call.category == "search":
        return ("search", json.dumps(call.arguments, sort_keys=True))
    if call.command:
        sed = _SED_RANGE.search(call.command)
        named = re.search(r"([\w./-]+\.\w+)", call.command[sed.end() :] if sed else call.command)
        if sed and named:
            return ("file", _short_path(named.group(1)), int(sed.group(1)), int(sed.group(2)))
        if re.match(r"(cd \S+ && )?cat\s+[\w./-]+\s*$", call.command) and named:
            return ("file", _short_path(named.group(1)), 1, 10**9)
        return ("cmd", re.sub(r"\s+", " ", call.command).strip())
    return None


def _edit_file_of(call: _WindowCall) -> "str | None":
    if call.category != "edit":
        return None
    path = call.arguments.get("file_path") or call.arguments.get("path")
    if isinstance(path, str):
        return _short_path(path)
    found = turns_module.PATCH_FILE.findall(
        str(call.arguments.get("input") or call.arguments.get("patch") or "")
    ) or turns_module.EDITED_IN_COMMAND.findall(call.command)
    return _short_path(found[0]) if found else None


def with_short_runs(lines: list, current: set, new: set) -> set:
    """*new* (a subset of the kept lines *current*) plus the lines of every run of removed lines
    shorter than the minimum run length."""
    result, run = set(new), []
    for index in [index for index in range(len(lines)) if index not in new] + [None]:
        if run and (index is None or index != run[-1] + 1):
            if (
                sum(len(lines[member]) + 1 for member in run)
                < features_module.MIN_REMOVED_RUN_CHARS
            ):
                result |= set(run) & current
            run = []
        if index is not None:
            run.append(index)
    return result


def keep_lines(lines: list, kept: set, labels: "list | None" = None, markers: bool = True) -> str:
    """*lines* with the ones not in *kept* replaced by a marker per run of removed lines (left out
    without *markers*). With *labels* (a file name and line number per line) the marker gives the
    line numbers when the run is the numbered lines of one file."""
    parts, run = [], []
    several = len({label[0] for label in labels or () if label and label[0]}) > 1

    def flush() -> None:
        if run and not markers:
            run.clear()
        if run:
            where = [labels[index] for index in run] if labels else []
            files = {entry[0] for entry in where}
            if where and len(files) == 1 and None not in files:
                parts.append(
                    features_module.removed_run_marker(
                        where[0][0] if several else None, where[0][1], where[-1][1]
                    )
                )
            else:
                parts.append(f"[{len(run)} lines omitted]")
            run.clear()

    for index, line in enumerate(lines):
        if index in kept:
            flush()
            parts.append(line)
        else:
            run.append(index)
    flush()
    return "\n".join(parts)


def compute_window_plan(
    store,
    roles: "list[str | None]",
    blocks: "list[list[str]]",
    window: "list[tuple[int, int]]",
    earlier_text: str,
    prior_outputs: list,
    *,
    decide_unused_output: "Callable[[str], object] | None" = None,
    veto: "Callable[[str, str, object], object] | None" = None,
    markers: bool = True,
    tool_output_compactor: "ToolOutputCompactor | None" = None,
) -> WindowPlan:
    """The compaction of the turns in *window* (message ranges, the last turn is the newest).

    *earlier_text* is everything shown before the window and *prior_outputs* the tool outputs shown
    before it. *decide_unused_output*(call id) returns "drop", "keep" or the set of line indexes to
    keep for an output no later call used; None drops every unused output. *veto*(call id,
    technique, line indexes or None for the whole output) returns the lines the combined score
    keeps (True for the whole output), so that no other technique removes them. Without *markers*
    every pointer and marker is empty. Without *tool_output_compactor* the technique of that name
    does nothing."""
    mark: Callable[[str], str] = (lambda text: text) if markers else (lambda text: "")
    block_lookup = store.message_block_lookup
    patch_lookup = store.message_patch_lookup
    shown_payload: dict = {}
    for hashes in blocks:
        for block_hash in hashes:
            replacement = patch_lookup.get(block_hash)
            if (
                replacement
                and len(replacement) == 1
                and block_lookup[block_hash].get("type") == "tool_result"
            ):
                shown_payload[block_hash] = block_lookup[replacement[0]]

    def payload_of(block_hash: str) -> dict:
        return shown_payload.get(block_hash) or block_lookup[block_hash]

    calls: "list[_WindowCall]" = []
    by_id: "dict[str, _WindowCall]" = {}
    thinking, narration = [], []
    for turn, (start, end) in enumerate(window):
        for message_index in range(start, end):
            role = roles[message_index]
            for block_hash in blocks[message_index]:
                payload = payload_of(block_hash)
                kind = payload.get("type")
                if role == "assistant" and kind == "tool_use":
                    raw = payload.get("arguments")
                    try:
                        arguments = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
                    except (ValueError, TypeError):
                        arguments = {}
                    arguments = arguments if isinstance(arguments, dict) else {}
                    call = _WindowCall(
                        turn, block_hash, payload, str(payload.get("name") or ""), arguments
                    )
                    call.command = turns_module.command_of(arguments)
                    call.category = _category(call.name, call.command)
                    calls.append(call)
                    by_id[str(payload.get("id"))] = call
                elif role == "assistant" and kind == "thinking" and turn < len(window) - 1:
                    thinking.append((turn, block_hash, message_index))
                elif role == "assistant" and kind == "text":
                    narration.append((turn, block_hash, message_index))
                elif (
                    kind == "tool_result"
                    and str(payload.get("tool_call_id")) in by_id
                    and isinstance(payload.get("text"), str)
                ):
                    call = by_id[str(payload["tool_call_id"])]
                    call.result_hash, call.result = block_hash, payload
                    call.text, call.wrapper = unwrap_tool_result_text(payload["text"])
    for call in calls:
        call.view, call.edit_file = _view_of(call), _edit_file_of(call)
        call.lines = call.text.splitlines()
        call.normalized_lines = [_normalize_line(line) for line in call.lines]
    window_size = len(window)
    min_hindsight = max(1, math.ceil(HINDSIGHT_SHARE * window_size))
    hindsight = {id(call): (window_size - 1) - call.turn for call in calls}
    known_identifiers = set(_LONG_IDENTIFIER.findall(earlier_text))
    first_seen: "dict[str, _WindowCall]" = {}
    for call in calls:
        if call.turn > 0:
            text = (
                "\n".join(str(value) for value in call.arguments.values())
                if call.arguments
                else str(call.tool_use.get("arguments") or "")
            )
            argument_lines = {
                _normalize_line(line)
                for line in text.splitlines()
                if len(_normalize_line(line)) >= 12
            }
            for output_call in calls:
                if output_call.turn >= call.turn or not output_call.result:
                    continue
                for line in argument_lines & set(output_call.normalized_lines):
                    output_call.uses.append((call.turn, "line", line))
                for path in {_short_path(found) for found in _FILE_PATH.findall(text)}:
                    if path in output_call.text:
                        output_call.uses.append((call.turn, "path", path))
            for word in set(_LONG_IDENTIFIER.findall(text)) - known_identifiers:
                shown_by = first_seen.get(word)
                if shown_by is not None and shown_by.turn < call.turn:
                    shown_by.uses.append((call.turn, "identifier", word))
        if call.result:
            for word in set(_LONG_IDENTIFIER.findall(call.text)) - known_identifiers:
                first_seen.setdefault(word, call)
    statistics: dict = {t: {"chars_removed": 0, "items": 0} for t in TECHNIQUES}
    statistics[KEPT_BY_REUSE_MODEL] = {"chars_kept": 0, "items": 0}
    statistics[KEPT_BY_COMBINED_SCORE] = {"chars_kept": 0, "items": 0}
    dropped: list = []

    def shown_size(call: _WindowCall) -> int:
        if call.pointer is not None:
            return len(call.pointer)
        indexes = (
            call.kept_line_indexes if call.kept_line_indexes is not None else range(len(call.lines))
        )
        return sum(len(call.lines[index]) + 1 for index in indexes)

    def drop(call: _WindowCall, technique: str, what: str) -> None:
        if (
            veto
            and technique != "drop unused outputs"
            and veto(str(call.tool_use.get("id")), technique, None) is True
        ):
            statistics[KEPT_BY_COMBINED_SCORE]["chars_kept"] += shown_size(call)
            statistics[KEPT_BY_COMBINED_SCORE]["items"] += 1
            return
        before = shown_size(call)
        call.pointer = mark(f"[omitted: {what}]")
        statistics[technique]["chars_removed"] += max(0, before - len(call.pointer))
        statistics[technique]["items"] += 1
        dropped.append(
            {"tool_call_id": call.tool_use.get("id"), "technique": technique, "kept_lines": None}
        )

    def keep_only(call: _WindowCall, keep: set, technique: str) -> None:
        current = (
            call.kept_line_indexes
            if call.kept_line_indexes is not None
            else set(range(len(call.lines)))
        )
        new = current & keep
        if veto and current - new and technique != "drop unused outputs":
            held = veto(str(call.tool_use.get("id")), technique, sorted(current - new))
            held = set(range(len(call.lines))) if held is True else set(held or ())
            if held & (current - new):
                statistics[KEPT_BY_COMBINED_SCORE]["chars_kept"] += sum(
                    len(call.lines[index]) + 1 for index in held & (current - new)
                )
                statistics[KEPT_BY_COMBINED_SCORE]["items"] += 1
            new |= held & current
        new = with_short_runs(call.lines, current, new)
        if new == current:
            return
        before = shown_size(call)
        call.kept_line_indexes = new
        statistics[technique]["chars_removed"] += before - shown_size(call)
        statistics[technique]["items"] += 1
        dropped.append(
            {
                "tool_call_id": call.tool_use.get("id"),
                "technique": technique,
                "removed_lines": sorted(current - new),
            }
        )

    def what_of(call: _WindowCall) -> str:
        return (call.command or json.dumps(call.arguments))[:160]

    outputs = [call for call in calls if call.result]
    for call in outputs:
        if call.pointer is None and call.view:
            for later in outputs:
                if later.turn <= call.turn or not later.view or later.view[0] != call.view[0]:
                    continue
                covers_file = (
                    call.view[0] == "file"
                    and later.view[1] == call.view[1]
                    and later.view[2] <= call.view[2]
                    and later.view[3] >= call.view[3]
                )
                same_other = call.view[0] != "file" and later.view[1] == call.view[1]
                if covers_file or same_other:
                    drop(call, "drop replaced copies", what_of(call))
                    break
    previous = None
    for call in outputs:
        if (
            call.pointer is None
            and hindsight[id(call)] >= min_hindsight
            and call.category in ("read", "search", "look", "run", "test")
            and not call.uses
        ):
            decision = (
                decide_unused_output(str(call.tool_use.get("id")))
                if decide_unused_output
                else REUSE_MODEL_DECISION_DROP
            )
            if decision == REUSE_MODEL_DECISION_KEEP:
                statistics[KEPT_BY_REUSE_MODEL]["chars_kept"] += len(call.text)
                statistics[KEPT_BY_REUSE_MODEL]["items"] += 1
                previous = None
                continue
            if decision != REUSE_MODEL_DECISION_DROP:
                keep_only(call, set(decision), "drop unused outputs")
                previous = None
                continue
            drop(call, "drop unused outputs", what_of(call))
            if previous is not None and outputs.index(previous) == outputs.index(call) - 1:
                short = mark(f"[omitted: {what_of(call)[:60]}]")
                gain = len(call.pointer) - len(short)
                if gain > 0:
                    call.pointer = short
                    statistics["collapse dead ends"]["chars_removed"] += gain
                    statistics["collapse dead ends"]["items"] += 1
            previous = call
    for call in outputs:
        if (
            call.pointer is None
            and call.category == "test"
            and any(later.turn > call.turn and later.command == call.command for later in outputs)
        ):
            keep_only(
                call,
                set(range(max(0, len(call.lines) - 6), len(call.lines))),
                "reduce test series",
            )
    for call in outputs:
        if (
            call.pointer is None
            and call.category != "test"
            and len(call.text) < 3000
            and _ERROR_START.search(call.text[:400])
        ):
            if any(
                later.turn > call.turn and later.turn <= call.turn + 2 and later.name == call.name
                for later in calls
            ):
                drop(call, "collapse failed attempts", what_of(call))
    in_window = [call for call in calls if call.turn < window_size]
    for call in outputs:
        if call.pointer is None and call.view and call.view[0] == "file":
            replaced: set = set()
            for later in in_window:
                if later.turn > call.turn and later.edit_file == call.view[1]:
                    replaced |= {
                        _normalize_line(line)
                        for line in str(later.arguments.get("old_string", "")).splitlines()
                        if len(_normalize_line(line)) >= 8
                    }
            if replaced:
                keep_only(
                    call,
                    {
                        index
                        for index, normalized in enumerate(call.normalized_lines)
                        if normalized not in replaced
                    },
                    "drop stale views",
                )
    for call in outputs:
        if (
            call.pointer is None
            and hindsight[id(call)] >= min_hindsight
            and call.category in ("read", "search", "look", "run", "test")
            and len(call.lines) > 40
            and call.uses
        ):
            hit: set = set()
            for _, kind, used in call.uses:
                hit |= {
                    index
                    for index, normalized in enumerate(call.normalized_lines)
                    if (normalized == used if kind == "line" else used in normalized)
                }
            if hit:
                keep_only(
                    call,
                    {
                        around
                        for index in hit
                        for around in range(
                            max(0, index - LINES_KEPT_AROUND_USE),
                            min(len(call.lines), index + LINES_KEPT_AROUND_USE + 1),
                        )
                    },
                    "trim to used parts",
                )
    seen = {
        _normalize_line(line)
        for line in earlier_text.splitlines()
        if len(_normalize_line(line)) >= 8
    }
    for call in outputs:
        if call.pointer is None:
            current = (
                call.kept_line_indexes
                if call.kept_line_indexes is not None
                else set(range(len(call.lines)))
            )
            keep_only(
                call,
                {
                    index
                    for index in current
                    if len(call.normalized_lines[index]) < 8
                    or call.normalized_lines[index] not in seen
                },
                "remove duplicate lines",
            )
            kept_now = (
                call.kept_line_indexes
                if call.kept_line_indexes is not None
                else range(len(call.lines))
            )
            seen |= {
                call.normalized_lines[index]
                for index in kept_now
                if len(call.normalized_lines[index]) >= 8
            }
    new_text: dict = {}
    for call in outputs:
        if call.pointer is not None:
            new_text[id(call)] = call.pointer
        elif call.kept_line_indexes is None:
            compacted = call.text
            if tool_output_compactor is not None:
                held = (
                    veto(
                        str(call.tool_use.get("id")),
                        "tool output compaction techniques",
                        list(range(len(call.lines))),
                    )
                    if veto
                    else ()
                )
                held = range(len(call.lines)) if held is True else (held or ())
                request = ToolOutputCompactionRequest(
                    tool_name=call.name,
                    command=turns_module.command_of(call.arguments) or what_of(call),
                    description=what_of(call),
                    query=str(call.tool_use.get("arguments") or ""),
                    prior_outputs=prior_outputs,
                    keep_lines=frozenset(
                        call.lines[index].strip() for index in held if call.lines[index].strip()
                    ),
                )
                compacted = tool_output_compactor(call.text, request)
            if len(compacted) < len(call.text):
                statistics["tool output compaction techniques"]["chars_removed"] += len(
                    call.text
                ) - len(compacted)
                statistics["tool output compaction techniques"]["items"] += 1
            new_text[id(call)] = compacted
        else:
            rows = features_module.view_rows(
                features_module.ToolCallRecord(
                    turn=call.turn,
                    call_id=str(call.tool_use.get("id")),
                    tool_name=call.name,
                    arguments=call.arguments,
                    output=call.result.get("text") or "",
                )
            )
            labels = (
                [(row.file_name, row.line_number) for row in rows]
                if len(rows) == len(call.lines)
                else None
            )
            new_text[id(call)] = keep_lines(call.lines, call.kept_line_indexes, labels, markers)
    edited = {call.edit_file for call in in_window if call.edit_file}
    for call in outputs:
        if (
            call.pointer is None
            and call.command
            and "git diff" in call.command
            and edited
            and any(name in call.text for name in edited)
        ):
            replacement = mark(f"[omitted: {what_of(call)}]")
            statistics["keep one of edit and diff"]["chars_removed"] += max(
                0, len(new_text[id(call)]) - len(replacement)
            )
            statistics["keep one of edit and diff"]["items"] += 1
            new_text[id(call)] = replacement
            dropped.append(
                {
                    "tool_call_id": call.tool_use.get("id"),
                    "technique": "keep one of edit and diff",
                    "kept_lines": None,
                }
            )
    for call in in_window:
        raw = str(call.tool_use.get("arguments") or "")
        arguments = dict(call.arguments)
        later_calls = [other for other in calls if other.turn > call.turn]
        if call.edit_file and any(
            other.edit_file == call.edit_file
            or (other.view and other.view[0] == "file" and other.view[1] == call.edit_file)
            or "git diff" in other.command
            for other in later_calls
        ):
            technique = (
                "shorten written files"
                if call.name.lower() == "write"
                else "drop stale edit details"
            )
            for key in ("old_string", "new_string", "content", "input", "patch", "edits"):
                if key in arguments and len(json.dumps(arguments[key])) > 80:
                    arguments[key] = mark("[edit details omitted]")
            if (
                call.category == "edit"
                and call.command
                and len(call.command) > 200
                and "command" in arguments
            ):
                arguments["command"] = call.command.splitlines()[0][:120] + mark(
                    " [edit details omitted]"
                )
            if arguments != call.arguments:
                call.new_arguments = arguments
                statistics[technique]["chars_removed"] += len(raw) - len(json.dumps(arguments))
                statistics[technique]["items"] += 1
        elif (
            call.command
            and len(call.command) > 300
            and re.search(r"<<|python3? -c|python3? -\s", call.command)
            and not any(other is not call and other.command == call.command for other in calls)
        ):
            key = "command" if "command" in arguments else "cmd"
            arguments[key] = call.command.splitlines()[0][:120] + mark(
                f" [script shortened by context compaction: {len(call.command)} chars]"
            )
            call.new_arguments = arguments
            statistics["shorten one-off scripts"]["chars_removed"] += len(raw) - len(
                json.dumps(arguments)
            )
            statistics["shorten one-off scripts"]["items"] += 1
        elif (
            call.command
            and len(call.command) > 60
            and any(other.turn < call.turn and other.command == call.command for other in in_window)
        ):
            key = "command" if "command" in arguments else "cmd"
            arguments[key] = mark("[same command as earlier in the context]")
            call.new_arguments = arguments
            statistics["pointers for repeated commands"]["chars_removed"] += len(raw) - len(
                json.dumps(arguments)
            )
            statistics["pointers for repeated commands"]["items"] += 1
    counts: dict = {}
    for hashes in blocks:
        for block_hash in hashes:
            counts[block_hash] = counts.get(block_hash, 0) + 1
    removed_blocks: set = set()
    for technique, items in (("drop thinking", thinking), ("drop narration", narration)):
        last_text_turn = max((turn for turn, _, _ in items), default=-1)
        for turn, block_hash, message_index in items:
            if technique == "drop narration" and turn == last_text_turn:
                continue
            others = [
                other
                for other in blocks[message_index]
                if other != block_hash
                and other not in removed_blocks
                and payload_of(other).get("type") != "thinking"
            ]
            if counts.get(block_hash) == 1 and others:
                removed_blocks.add(block_hash)
                statistics[technique]["chars_removed"] += len(
                    str(payload_of(block_hash).get("text") or "")
                )
                statistics[technique]["items"] += 1
    patches: dict = {}
    before_total = after_total = 0
    for start, end in window:
        for message_index in range(start, end):
            role = roles[message_index]
            for block_hash in blocks[message_index]:
                payload = payload_of(block_hash)
                size = _size_of_block(payload)
                before_total += size
                if block_hash in removed_blocks:
                    patches[block_hash] = []
                    continue
                new = None
                if payload.get("type") == "tool_use":
                    call = by_id.get(str(payload.get("id")))
                    if call is not None and call.new_arguments is not None:
                        new = dict(block_of(payload))
                        new["arguments"] = (
                            json.dumps(call.new_arguments)
                            if isinstance(payload.get("arguments"), str)
                            else call.new_arguments
                        )
                elif payload.get("type") == "tool_result":
                    call = by_id.get(str(payload.get("tool_call_id")))
                    if (
                        call is not None
                        and id(call) in new_text
                        and new_text[id(call)] != call.text
                    ):
                        text = new_text[id(call)]
                        new = dict(block_of(payload))
                        new["text"] = (
                            json.dumps({**call.wrapper[1], call.wrapper[0]: text})
                            if call.wrapper
                            else text
                        )
                if new is None:
                    patches[block_hash] = None
                    after_total += size
                else:
                    block = MessageBlock(payload.get("role", role), new)
                    patches[block_hash] = [block]
                    after_total += _size_of_block(block.payload)
    return WindowPlan(patches, before_total, after_total, statistics, dropped)

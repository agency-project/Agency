"""Inputs of the reuse models of mechanical compaction.

A reuse model gives the probability that the model goes back for a tool output, or for one line of
a file view, once it is hidden. This module builds those inputs from the tool calls of a run: the
view of one call, its lines when it shows a file, and what the later calls of the run did with
them. The input names are the names the shipped models were trained with and must not change.

A call is a ``ToolCallRecord``. ``turn`` counts the model's turns from 0; ``at`` is the number of
turns that exist when the decision is made; ``remaining`` is the estimated number of calls still to
come.
"""

from __future__ import annotations

import difflib
import json
import math
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import NamedTuple

IDENTIFIER = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{6,}\b")
SHORT_IDENTIFIER = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{3,5}\b")
ERROR_MARKER = re.compile(
    r"Traceback|Error|error:|No such file|command not found|not found|Permission denied|SyntaxError"
)
SED_RANGE = re.compile(r"sed\s+-n\s+['\"]?(\d+)\s*,\s*(\d+)p")
SOURCE_EXTENSIONS = {
    "py", "go", "js", "ts", "rs", "c", "h", "cc", "cpp", "java", "rb", "scm", "php", "cs", "kt",
    "scala", "swift", "lua", "pl", "sh",
}  # fmt: skip
CODE_EXTENSIONS = {"py", "go", "js", "ts", "rs", "c", "h", "cc", "cpp", "java", "rb"}
CONFIG_EXTENSIONS = {"json", "toml", "yaml", "yml", "cfg", "ini", "lock", "xml"}
DOCUMENT_EXTENSIONS = {"md", "rst", "txt"}
COMMON_WORDS = {
    "self", "None", "True", "False", "return", "import", "from", "class", "def", "else", "elif",
    "while", "with", "pass", "break", "print", "path", "file", "line", "name", "type", "data",
    "test", "main", "args", "value", "list", "dict", "json", "open", "read", "echo", "grep", "head",
    "tail", "then", "this", "that", "const", "func", "false", "true", "null", "void", "static",
    "public", "int", "str", "len",
}  # fmt: skip
OUTPUT_KINDS = ("read", "search", "look", "run", "test")
FILE_ROLES = ("source", "test_file", "config", "docs", "other", "none")
LINE_TYPES = (
    "definition",
    "import",
    "comment",
    "decorator",
    "return",
    "control",
    "code",
    "blank",
)
READ_TOOLS = ("read", "read_file", "view")
EDIT_TOOL_NAMES = ("edit", "write", "multiedit", "apply_patch")

READ_LINE = re.compile(r"^\s*(\d+)(?::|\t|→|\|)\s?(.*)$")
GREP_LINE = re.compile(r"^(\d+)([:-])(.*)$")
GREP_FILE_LINE = re.compile(r"^([\w./-]+\.\w+)([:-])(\d+)[:-](.*)$")
PATH_IN_COMMAND = re.compile(r"(?<![\w$])([\w./-]*[\w-]\.[A-Za-z]\w{0,5})\b")
LEADING_CD = re.compile(r"^\s*(?:cd\s+\S+\s*(?:&&|;)\s*)+")
CAT_HEREDOC = re.compile(r"cat\s+>>?\s*([\w./-]+\.\w+)")
PIPED_NUMBERS = re.compile(r"\|\s*(?:(?:grep|rg)\b[^|;&]*\s-\w*n|cat\s+-\w*n|nl\b)")
LINE_REFERENCE = r"""(?:{}(?:"?, line |:|#L| line )(\d+))"""
MIN_REMOVED_RUN_CHARS = 200


@dataclass
class ToolCallRecord:
    """One tool call of the run, with its output as the harness produced it."""

    turn: int
    call_id: str
    tool_name: str
    arguments: dict
    output: str
    model_text: str = ""
    """The visible text and thinking of the turn that made the call."""

    hidden_lines: "set[tuple[str, int]]" = field(default_factory=set)
    """(file, line number) of the file-view lines the model was shown a marker for."""

    output_dropped: bool = False
    """The output was replaced by a pointer: none of its non-blank lines is shown."""

    shown_chars: "int | None" = None
    """The size of the output as the model sees it now; the original size when None."""


class ViewRow(NamedTuple):
    file_name: "str | None"
    line_number: "int | None"
    text: str
    grep_hit: bool


class FileViewLine(NamedTuple):
    output_line_index: int
    file_name: str
    line_number: int
    text: str
    features: dict


def what_was_looked_at(call: ToolCallRecord) -> "tuple[tuple, str | None]":
    """The thing a call looked at as a (kind, key) pair with kind file, search or cmd, and the path
    when there is one."""
    arguments, tool = call.arguments, call.tool_name.lower()
    path = arguments.get("file_path") or arguments.get("path")
    if tool in ("grep", "glob"):
        return ("search", json.dumps(arguments, sort_keys=True)), None
    if path:
        return ("file", os.path.basename(str(path))), str(path)
    command = str(arguments.get("command") or "")
    match = re.search(r"([\w./-]+\.\w+)", command)
    if match and re.match(r"\s*(cd \S+ && )?(cat|sed -n|head|tail|nl)\b", command):
        return ("file", os.path.basename(match.group(1))), match.group(1)
    return ("cmd", re.sub(r"\s+", " ", command).strip()), (match.group(1) if match else None)


def call_kind(call: ToolCallRecord) -> str:
    tool, command = call.tool_name.lower(), str(call.arguments.get("command") or "")
    if tool in READ_TOOLS:
        return "read"
    if tool in ("grep", "glob"):
        return "search"
    if tool in EDIT_TOOL_NAMES:
        return "edit"
    if re.search(r"pytest|unittest|tox|go test|npm test|cargo test|make test", command):
        return "test"
    look = (
        r"\s*(cd \S+ && )?(cat|sed -n|head|tail|grep|rg|find|ls|git (diff|log|show|status)|wc|nl)\b"
    )
    if re.match(look, command):
        return "look"
    return "run"


def file_role(path: "str | None") -> str:
    if not path:
        return "none"
    extension = path.rsplit(".", 1)[-1].lower() if "." in os.path.basename(path) else ""
    if "test" in path.lower():
        return "test_file"
    if extension in SOURCE_EXTENSIONS:
        return "source"
    if extension in CONFIG_EXTENSIONS:
        return "config"
    return "docs" if extension in DOCUMENT_EXTENSIONS else "other"


def file_view_range(call: ToolCallRecord) -> "tuple[str, int, int | None] | None":
    """(file name, first line, last line or None for the whole file) of a file view, else None."""
    arguments, tool = call.arguments, call.tool_name.lower()
    path = arguments.get("file_path") or arguments.get("path")
    if tool in READ_TOOLS and path:
        offset, limit = arguments.get("offset"), arguments.get("limit")
        first = int(offset or 1)
        return (os.path.basename(str(path)), first, (first + int(limit) - 1) if limit else None)
    command = str(arguments.get("command") or "")
    sed = SED_RANGE.search(command)
    named = re.search(r"([\w./-]+\.\w+)", command[sed.end() :] if sed else command)
    if sed and named:
        return (os.path.basename(named.group(1)), int(sed.group(1)), int(sed.group(2)))
    if re.match(r"\s*(cd \S+ && )?cat\s+[\w./-]+\s*$", command) and named:
        return (os.path.basename(named.group(1)), 1, None)
    return None


def line_type(text: str) -> str:  # noqa: PLR0911
    stripped = text.strip()
    if not stripped:
        return "blank"
    if re.match(
        r"(async\s+)?def |class |func |function |fn |(public|private|protected|static)\b", stripped
    ):
        return "definition"
    if re.match(r"(import |from \S+ import |#include|use |require\()", stripped):
        return "import"
    if stripped.startswith(("#", "//", "/*", "*", '"""', "'''")):
        return "comment"
    if stripped.startswith("@"):
        return "decorator"
    if re.match(r"(return|raise|throw)\b", stripped):
        return "return"
    if re.match(r"(if|elif|else|for|while|try|except|with|switch|case)\b", stripped):
        return "control"
    return "code"


def _edited_path(call: ToolCallRecord) -> "str | None":
    if call_kind(call) != "edit":
        return None
    return str(call.arguments.get("file_path") or call.arguments.get("path") or "")


def _paths_in(text: str) -> "list[str]":
    return re.findall(r"([\w./-]+\.\w{1,5})\b", text)


def hindsight_labels(text: str, path: "str | None", later_calls: "list[ToolCallRecord]") -> dict:
    """What the calls after an output and before the decision did with it."""
    base, directory = (os.path.basename(path), os.path.dirname(path)) if path else (None, None)
    arguments_blob = "\n".join(json.dumps(call.arguments) for call in later_calls)
    edits = [edit for edit in (_edited_path(call) for call in later_calls) if edit]
    searches = " ".join(
        str(call.arguments.get("pattern") or "")
        for call in later_calls
        if call.tool_name.lower() in ("grep", "glob")
    )
    searches += " " + " ".join(
        str(call.arguments.get("command") or "")
        for call in later_calls
        if re.match(r"\s*(cd \S+ && )?(grep|rg)\b", str(call.arguments.get("command") or ""))
    )
    terms = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", searches)) - COMMON_WORDS
    touched = [path_ for call in later_calls for path_ in _paths_in(json.dumps(call.arguments))]
    other = [
        path_
        for path_ in touched
        if base
        and os.path.basename(path_) != base
        and (not directory or os.path.dirname(path_) != directory)
    ]
    last = max(
        [
            index
            for index, call in enumerate(later_calls)
            if base
            and any(os.path.basename(p) == base for p in _paths_in(json.dumps(call.arguments)))
        ],
        default=None,
    )
    return dict(
        h_calls=len(later_calls),
        h_edit_same_file=bool(base) and any(os.path.basename(edit) == base for edit in edits),
        h_edit_same_dir=bool(directory)
        and any(os.path.dirname(edit) == directory for edit in edits),
        h_long_ids=len(set(IDENTIFIER.findall(text)) & set(IDENTIFIER.findall(arguments_blob))),
        h_short_ids=len(
            (set(SHORT_IDENTIFIER.findall(text)) - COMMON_WORDS)
            & (set(SHORT_IDENTIFIER.findall(arguments_blob)) - COMMON_WORDS)
        ),
        h_search_terms=len({term for term in terms if term in text}),
        h_topic_shift=len(other) / max(1, len(touched)),
        h_gap=(len(later_calls) - 1 - last) if last is not None else len(later_calls),
    )


def output_content(output: str) -> str:
    """The text of an output: the content or output field of a JSON object, else the output."""
    try:
        value = json.loads(output)
    except (ValueError, TypeError):
        return output
    if isinstance(value, dict):
        for key in ("content", "output"):
            if isinstance(value.get(key), str):
                return value[key]
    return output


def output_features(
    calls: "list[ToolCallRecord]", index: int, at: int, task_text: str, remaining: float
) -> dict:
    """Inputs for the output of calls[index] at a decision when *at* turns exist."""
    call = calls[index]
    before = [other for other in calls if other.turn < at]
    task_identifiers = set(IDENTIFIER.findall(task_text))
    looked_at, path = what_was_looked_at(call)
    output = call.output
    identifiers = set(IDENTIFIER.findall(output))
    earlier_arguments: set = set()
    later_arguments: set = set()
    for other in before:
        target = earlier_arguments if other.turn <= call.turn else later_arguments
        target.update(IDENTIFIER.findall(json.dumps(other.arguments)))
    edited = {os.path.basename(edit) for edit in (_edited_path(other) for other in before) if edit}
    features: dict = {f"kind={kind}": float(call_kind(call) == kind) for kind in OUTPUT_KINDS}
    features.update({f"file_role={role}": float(file_role(path) == role) for role in FILE_ROLES})
    features.update(
        file_edited=bool(path) and os.path.basename(path) in edited,
        in_task=bool(path) and os.path.basename(path) in task_text,
        exploration=not edited,
        error=bool(ERROR_MARKER.search(output[:400])),
        task_ident_overlap=len(identifiers & task_identifiers),
        call_ids_before=len(identifiers & earlier_arguments),
        call_ids_after=len(identifiers & later_arguments),
        popularity=sum(1 for other in before if what_was_looked_at(other)[0] == looked_at),
        age=at - call.turn,
        chars=len(output),
        lines=output.count("\n") + 1,
        remaining=remaining,
    )
    features.update(
        hindsight_labels(output, path, [other for other in before if other.turn > call.turn])
    )
    return features


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


@lru_cache(maxsize=4096)
def _removed_line_indexes(output: str, shown: str) -> frozenset:
    original = [line.strip() for line in output.splitlines()]
    now = [line.strip() for line in shown.splitlines()]
    matcher = difflib.SequenceMatcher(None, original, now, autojunk=False)
    kept = {
        index
        for block in matcher.get_matching_blocks()
        for index in range(block.a, block.a + block.size)
    }
    return frozenset(set(range(len(original))) - kept)


def hidden_file_lines(call: ToolCallRecord, shown: "str | None") -> "set[tuple[str, int]]":
    """(file, line number) of the file-view lines of *call* that its shown text no longer has."""
    if shown is None:
        return set()
    gone = _removed_line_indexes(output_content(call.output) or "", output_content(shown) or "")
    return {
        (row.file_name, row.line_number)
        for index, row in enumerate(view_rows(call))
        if row.file_name and index in gone
    }


def output_is_dropped(call: ToolCallRecord, shown: "str | None") -> bool:
    """True when the shown text keeps none of the non-blank lines of the output."""
    if shown is None:
        return False
    output = output_content(call.output) or ""
    lines = output.splitlines()
    gone = _removed_line_indexes(output, output_content(shown) or "")
    return bool(lines) and all(
        index in gone or not text.strip() for index, text in enumerate(lines)
    )


def edited_file_names(call: ToolCallRecord) -> "set[str]":
    """The file names a call edits: edit tools, patches, and shell commands that write a file."""
    arguments, tool = call.arguments, call.tool_name.lower()
    if tool in ("edit", "write", "multiedit", "str_replace_based_edit_tool", "create"):
        path = arguments.get("file_path") or arguments.get("path")
        return {os.path.basename(str(path))} if path else set()
    text = str(arguments.get("command") or arguments.get("input") or arguments.get("patch") or "")
    names = {
        os.path.basename(path)
        for path in re.findall(r"^\*\*\* (?:Update|Add|Delete) File: (\S+)", text, re.M)
    }
    if re.search(
        r"sed\s+(?:-[a-zE]+\s+)*-i|open\([^)]*['\"][wa]b?['\"]|\.write_text\(|\.write\(", text
    ):
        written = re.findall(
            r"(?:sed\s+(?:-[a-zE]+\s+)*-i[^\n]*?\s|open\(['\"])([\w./-]+\.\w+)", text
        )
        names |= {os.path.basename(path) for path in written}
    names |= {os.path.basename(path) for path in CAT_HEREDOC.findall(text)}
    return names


def view_rows(call: ToolCallRecord) -> "list[ViewRow]":
    """(file name, line number, text, grep hit) of every line of the output; file and number are
    None for a line that is not part of a file view. Numbered lines (read tool, numbered cat, grep
    -n) are found in the output; the file comes from the line itself or from the files the command
    names, in order, where a number that goes down starts the next file."""
    lines = (output_content(call.output) or "").splitlines()
    arguments, tool = call.arguments, call.tool_name.lower()
    command = LEADING_CD.sub("", str(arguments.get("command") or ""))
    path = arguments.get("file_path") or arguments.get("path")
    grep = bool(re.search(r"\b(grep|rg)\b[^|;&]*\s-\w*n", command))
    if PIPED_NUMBERS.search(command):
        return [ViewRow(None, None, text, False) for text in lines]
    files = [] if path is None else [os.path.basename(str(path))]
    if not files:
        edited = edited_file_names(call)
        for named in PATH_IN_COMMAND.findall(re.sub(r"[12]?>>?\s*\S+", " ", command)):
            base = os.path.basename(named)
            if base not in files and base not in edited and not re.fullmatch(r"\d+(\.\d+)*", base):
                files.append(base)
    rows: "list[ViewRow]" = []
    numbered = 0
    segment, previous = 0, None
    for text in lines:
        grep_file_match = GREP_FILE_LINE.match(text)
        if grep_file_match and grep:
            rows.append(
                ViewRow(
                    os.path.basename(grep_file_match.group(1)),
                    int(grep_file_match.group(3)),
                    grep_file_match.group(4),
                    grep_file_match.group(2) == ":",
                )
            )
            numbered += 1
            continue
        match = GREP_LINE.match(text) if grep else READ_LINE.match(text)
        if match:
            number = int(match.group(1))
            if previous is not None and number < previous:
                segment += 1
            previous = number
            file_name = (
                files[segment] if segment < len(files) else (files[0] if len(files) == 1 else None)
            )
            rows.append(
                ViewRow(
                    file_name,
                    number,
                    match.group(3) if grep else match.group(2),
                    grep and match.group(2) == ":",
                )
            )
            numbered += 1
        else:
            rows.append(ViewRow(None, None, text, False))
    counted = sum(1 for text in lines if text.strip() and text.strip() != "--")
    if numbered and numbered >= 0.5 * counted:
        return rows
    view_range = file_view_range(call)
    if view_range and tool in READ_TOOLS:
        return [
            ViewRow(view_range[0], view_range[1] + index, text, False)
            for index, text in enumerate(lines)
        ]
    return _segment_rows(command, lines)


_SED_VIEW = re.compile(r"""^sed\s+-n\s+['"]?(\d+)\s*,\s*(\d+)p['"]?\s+([\w./-]+\.\w+)$""")
_CAT_VIEW = re.compile(r"^cat\s+([\w./-]+\.\w+)$")
_HEAD_VIEW = re.compile(r"^head\s+(?:-n\s*)?-?(\d+)\s+([\w./-]+\.\w+)$")
_PIPED_HEAD = re.compile(r"^head\s+(?:-n\s*)?-?(\d+)$")
_PIPED_SED = re.compile(r"""^sed\s+-n\s+['"]?(\d+)\s*,\s*(\d+)p['"]?$""")
_ECHO = re.compile(r"""^echo(?:\s+(?:'([^']*)'|"([^"$`\\]*)"|([^\s'"$`|;&<>]+)))?$""")


def _shell_segment(segment: str):
    """("view", file, first line, most lines or None), ("echo", text) or None."""
    stages = [stage.strip() for stage in segment.split("|")]
    echo = _ECHO.match(stages[0])
    if echo and len(stages) == 1:
        return ("echo", next((group for group in echo.groups() if group is not None), ""))
    view = None
    for position, stage in enumerate(stages):
        if position == 0:
            match = _SED_VIEW.match(stage) or _CAT_VIEW.match(stage) or _HEAD_VIEW.match(stage)
            if not match:
                return None
            if stage.startswith("sed"):
                view = [
                    os.path.basename(match.group(3)),
                    int(match.group(1)),
                    int(match.group(2)) - int(match.group(1)) + 1,
                ]
            elif stage.startswith("cat"):
                view = [os.path.basename(match.group(1)), 1, None]
            else:
                view = [os.path.basename(match.group(2)), 1, int(match.group(1))]
            continue
        head, sed = _PIPED_HEAD.match(stage), _PIPED_SED.match(stage)
        if head:
            view[2] = int(head.group(1)) if view[2] is None else min(view[2], int(head.group(1)))
        elif sed and view[1] == 1 and view[2] is None:
            view[1], view[2] = int(sed.group(1)), int(sed.group(2)) - int(sed.group(1)) + 1
        else:
            return None
    return ("view", *view)


def _segment_rows(command: str, lines: "list[str]") -> "list[ViewRow]":
    """Unnumbered views in a shell command (sed -n a,bp, cat, head, and pipes into head or sed -n),
    split at && ; || and newlines. A view ends where the next echo prints its text, at the end of
    the output, or after its line count; lines of other commands are not part of a view, and
    nothing after an unknown command that is followed by a view is assigned."""
    segments = [
        _shell_segment(part.strip())
        for part in re.split(r"\s*(?:&&|;|\|\||\n)\s*", command.strip())
        if part.strip()
    ]
    rows = [ViewRow(None, None, text, False) for text in lines]
    position = 0
    for index, segment in enumerate(segments):
        if segment is None:
            break
        if segment[0] == "echo":
            if position < len(lines) and lines[position] == segment[1]:
                position += 1
                continue
            break
        _, file_name, start, most = segment
        is_last = index + 1 >= len(segments)
        following = segments[index + 1] if index + 1 < len(segments) else None
        if is_last:
            end = len(lines) if most is None or len(lines) - position <= most else None
        elif following is not None and following[0] == "echo":
            end = next((q for q in range(position, len(lines)) if lines[q] == following[1]), None)
            end = end if end is not None and (most is None or end - position <= most) else None
        else:
            end = position + most if most is not None and len(lines) - position >= most else None
        if end is None:
            break
        for q in range(position, end):
            rows[q] = ViewRow(file_name, start + q - position, lines[q], False)
        position = end
    return rows


_WORD_PART = re.compile(r"[A-Za-z][a-z]+|[A-Z]+(?![a-z])|\d+")
STOP_WORDS = {
    "the", "and", "for", "with", "this", "that", "from", "not", "are", "was", "but", "you", "can",
    "use", "all", "any", "has", "have", "will", "should", "when", "then", "def", "self", "return",
    "none", "true", "false", "import", "class", "if", "else", "let", "check", "file", "line",
    "lines", "test", "value", "get", "set", "new", "into", "also", "its", "need", "now", "see",
}  # fmt: skip


def word_parts(text: str) -> "set[str]":
    """Lower-case word parts of 3 or more letters (identifiers split at underscores and case
    changes), without stop words."""
    return {
        word.lower() for word in _WORD_PART.findall(text) if len(word) >= 3 and not word.isdigit()
    } - STOP_WORDS


def model_text_of_call(call: ToolCallRecord) -> str:
    """What the model wrote for the call: its arguments, and the visible text and thinking of its
    turn."""
    return (
        "\n".join(str(value) for value in call.arguments.values())
        + "\n"
        + str(call.model_text or "")
    )


def _enclosing_definitions(bodies: "list[str]") -> "tuple[list, list, list]":
    """Per line: the identifiers of the enclosing definition, the lines since its header, and the
    size of that definition."""
    identifiers, positions, sizes = [], [], []
    stack: list = []
    for index, body in enumerate(bodies):
        if body.strip():
            indent = len(body) - len(body.lstrip())
            while stack and indent <= stack[-1][0] and line_type(body) != "blank":
                stack.pop()
            if line_type(body) == "definition":
                stack.append(
                    (
                        indent,
                        set(IDENTIFIER.findall(body))
                        | (set(SHORT_IDENTIFIER.findall(body)) - COMMON_WORDS),
                        index,
                    )
                )
        identifiers.append(stack[-1][1] if stack else set())
        positions.append(index - stack[-1][2] if stack else index)
        sizes.append(0)
    members: dict = {}
    for index in range(len(bodies)):
        members.setdefault(index - positions[index], []).append(index)
    for indexes in members.values():
        for index in indexes:
            sizes[index] = len(indexes)
    return identifiers, positions, sizes


def _distance_to_nearest(flags: "list[bool]") -> "list[int]":
    hits = [index for index, flag in enumerate(flags) if flag]
    distances, cursor = [], 0
    for index in range(len(flags)):
        while cursor + 1 < len(hits) and abs(hits[cursor + 1] - index) <= abs(hits[cursor] - index):
            cursor += 1
        distances.append(min(abs(hits[cursor] - index), 999) if hits else 999)
    return distances


def arrival_line_features(
    calls: "list[ToolCallRecord]", index: int, task_text: str, remaining: float
) -> "list[FileViewLine] | None":
    """For each file-view line of calls[index]'s output, its inputs as they are when the output
    arrives: only the calls before it and the text and arguments of its own turn are known. None
    when the output has no file-view line."""
    call = calls[index]
    rows = view_rows(call)
    candidates = [position for position, row in enumerate(rows) if row.file_name is not None]
    if not candidates:
        return None
    before = [other for other in calls[:index] if other.turn <= call.turn]
    task_identifiers = set(IDENTIFIER.findall(task_text)) | (
        set(SHORT_IDENTIFIER.findall(task_text)) - COMMON_WORDS
    )
    query = model_text_of_call(call)
    query_identifiers = (
        set(IDENTIFIER.findall(query)) | (set(SHORT_IDENTIFIER.findall(query)) - COMMON_WORDS)
    ) - task_identifiers
    call_identifiers: set = set()
    edited: set = set()
    edit_text: set = set()
    run_identifiers: set = set()
    seen_lines: dict = {}
    file_views: dict = {}
    seen_text: set = set()
    references: dict = {}
    own_files = {row.file_name for row in rows if row.file_name}
    for other in before:
        call_identifiers.update(IDENTIFIER.findall(model_text_of_call(other)))
        edited |= edited_file_names(other)
        edit_text |= {
            _normalize_whitespace(part)
            for part in model_text_of_call(other).splitlines()
            if len(_normalize_whitespace(part)) >= 8
        }
        other_output = output_content(other.output) or ""
        if call_kind(other) in ("run", "test"):
            run_identifiers.update(IDENTIFIER.findall(other_output[:20000]))
        hidden = other.hidden_lines or ()
        shown_in_call = set()
        for row in view_rows(other):
            if row.file_name is not None and (row.file_name, row.line_number) not in hidden:
                key = (row.file_name, row.line_number)
                seen_lines[key] = seen_lines.get(key, 0) + 1
                seen_text.add(_normalize_whitespace(row.text))
                shown_in_call.add(row.file_name)
        for file_name in shown_in_call:
            file_views[file_name] = file_views.get(file_name, 0) + 1
        blob = other_output[:50000] + "\n" + model_text_of_call(other)
        for file_name in own_files:
            for found in re.finditer(LINE_REFERENCE.format(re.escape(file_name)), blob):
                references.setdefault(file_name, set()).add(int(found.group(1)))
    for file_name in own_files:
        for found in re.finditer(LINE_REFERENCE.format(re.escape(file_name)), query):
            references.setdefault(file_name, set()).add(int(found.group(1)))
    bodies = [rows[position].text for position in candidates]
    normalized = [_normalize_whitespace(body) for body in bodies]
    duplicates: dict = {}
    for text in normalized:
        duplicates[text] = duplicates.get(text, 0) + 1
    enclosing, definition_positions, definition_sizes = _enclosing_definitions(bodies)
    line_identifiers = [
        set(IDENTIFIER.findall(body)) | (set(SHORT_IDENTIFIER.findall(body)) - COMMON_WORDS)
        for body in bodies
    ]
    parts = [word_parts(body) for body in bodies]
    document_frequency: dict = {}
    for line_parts in parts:
        for word in line_parts:
            document_frequency[word] = document_frequency.get(word, 0) + 1
    idf = {
        word: math.log((1 + len(parts)) / (1 + count)) + 1
        for word, count in document_frequency.items()
    }
    task_parts, query_parts = word_parts(task_text), word_parts(query)
    said_parts = word_parts("\n".join(model_text_of_call(other) for other in before))
    run_parts = word_parts(
        "\n".join(
            (output_content(other.output) or "")[:20000]
            for other in before
            if call_kind(other) in ("run", "test")
        )
    )
    block_starts = [
        position - definition_positions[position] for position in range(len(candidates))
    ]
    block_parts: dict = {}
    for position, start in enumerate(block_starts):
        block_parts.setdefault(start, set()).update(parts[position])

    def overlap_score(words: set, reference: set) -> float:
        return sum(idf.get(word, 1.0) for word in words & reference)

    block_scores = {
        start: (
            overlap_score(words, task_parts),
            overlap_score(words, query_parts),
            overlap_score(words, said_parts),
            overlap_score(words, run_parts),
        )
        for start, words in block_parts.items()
    }
    distance_to_task = _distance_to_nearest(
        [bool(ids & task_identifiers) for ids in line_identifiers]
    )
    distance_to_query = _distance_to_nearest(
        [bool(ids & query_identifiers) for ids in line_identifiers]
    )
    distance_to_call = _distance_to_nearest(
        [bool(ids & call_identifiers) for ids in line_identifiers]
    )
    distance_to_run = _distance_to_nearest(
        [bool(ids & run_identifiers) for ids in line_identifiers]
    )
    distance_to_hit = _distance_to_nearest([rows[position].grep_hit for position in candidates])
    files = {rows[position].file_name for position in candidates}
    extensions = {name: (name.rsplit(".", 1)[-1].lower() if "." in name else "") for name in files}
    all_line_identifiers = set().union(*line_identifiers) if line_identifiers else set()
    common = dict(
        out_lines=len(candidates),
        out_all_lines=len(rows),
        out_files=len(files),
        turn=call.turn,
        remaining=remaining,
        grep=any(row.grep_hit for row in rows),
        hits=sum(1 for row in rows if row.grep_hit),
        ranged=bool(call.arguments.get("offset") or call.arguments.get("limit"))
        or "sed -n" in str(call.arguments.get("command") or ""),
        exploration=not edited,
        q_ids=len(query_identifiers),
        out_q=len(all_line_identifiers & query_identifiers) if line_identifiers else 0,
        out_task=len(all_line_identifiers & task_identifiers) if line_identifiers else 0,
        name_read=call.tool_name.lower() in READ_TOOLS,
    )
    result: "list[FileViewLine]" = []
    for position, row_index in enumerate(candidates):
        row = rows[row_index]
        file_name, number, body = row.file_name, row.line_number, row.text
        identifiers = line_identifiers[position]
        extension = extensions[file_name]
        features = dict(common, **{f"type={t}": float(line_type(body) == t) for t in LINE_TYPES})
        referenced = references.get(file_name, ())
        scores = block_scores[block_starts[position]]
        features.update(
            chars=len(body),
            indent=len(body) - len(body.lstrip()),
            ids=len(identifiers),
            task_ids=len(identifiers & task_identifiers),
            q_line=len(identifiers & query_identifiers),
            call_line=len(identifiers & call_identifiers),
            run_line=len(identifiers & run_identifiers),
            dist_task=distance_to_task[position],
            dist_q=distance_to_query[position],
            dist_call=distance_to_call[position],
            dist_run=distance_to_run[position],
            dist_hit=distance_to_hit[position],
            hit=row.grep_hit,
            rel=position / max(1, len(candidates)),
            shown_before=seen_lines.get((file_name, number), 0),
            text_seen=normalized[position] in seen_text,
            in_edit=normalized[position] in edit_text,
            dup=duplicates[normalized[position]],
            encl_task=bool(enclosing[position] & task_identifiers),
            encl_q=bool(enclosing[position] & query_identifiers),
            encl_call=bool(enclosing[position] & call_identifiers),
            encl_run=bool(enclosing[position] & run_identifiers),
            def_pos=definition_positions[position],
            def_size=definition_sizes[position],
            ref_dist=min([abs(number - x) for x in referenced], default=9999),
            file_edited=file_name in edited,
            in_task=file_name in task_text,
            source=extension in CODE_EXTENSIONS,
            test_file="test" in file_name.lower(),
            config=extension in CONFIG_EXTENSIONS,
            docs=extension in DOCUMENT_EXTENSIONS,
            popularity=sum(1 for (name, _) in seen_lines if name == file_name),
            file_shown_before=file_views.get(file_name, 0),
            sub_task=overlap_score(parts[position], task_parts),
            sub_q=overlap_score(parts[position], query_parts),
            sub_said=overlap_score(parts[position], said_parts),
            sub_run=overlap_score(parts[position], run_parts),
            blk_task=scores[0],
            blk_q=scores[1],
            blk_said=scores[2],
            blk_run=scores[3],
            idf_max=max([idf[word] for word in parts[position]], default=0.0),
        )
        result.append(FileViewLine(row_index, file_name, number, body, features))
    return result


def _later_text(calls: "list[ToolCallRecord]", index: int, at: int) -> "tuple[list, str]":
    call = calls[index]
    between = [other for other in calls if call.turn < other.turn < at]
    return between, "\n".join(model_text_of_call(other) for other in between)


def window_line_features(
    calls: "list[ToolCallRecord]", index: int, at: int, task_text: str, remaining: float
) -> "list[FileViewLine] | None":
    """The arrival inputs of calls[index]'s file-view lines plus what the calls between the output
    and the decision did: identifiers and word parts of the line, of its enclosing definition and
    of its neighbours in the model's later arguments and text, later edits of the file, later views
    of the same lines, and the age of the output."""
    rows = arrival_line_features(calls, index, task_text, remaining)
    if not rows:
        return None
    call = calls[index]
    between, said = _later_text(calls, index, at)
    said_identifiers = set(IDENTIFIER.findall(said)) | (
        set(SHORT_IDENTIFIER.findall(said)) - COMMON_WORDS
    )
    said_parts = word_parts(said)
    edited: set = set()
    seen: set = set()
    for other in between:
        edited |= edited_file_names(other)
        seen |= {
            (row.file_name, row.line_number)
            for row in view_rows(other)
            if row.file_name is not None
        }
    flat = _normalize_whitespace(said)
    parts = [word_parts(row.text) for row in rows]
    document_frequency: dict = {}
    for line_parts in parts:
        for word in line_parts:
            document_frequency[word] = document_frequency.get(word, 0) + 1
    idf = {
        word: math.log((1 + len(parts)) / (1 + count)) + 1
        for word, count in document_frequency.items()
    }
    starts = [position - int(row.features["def_pos"]) for position, row in enumerate(rows)]
    block_scores: dict = {}
    for position, start in enumerate(starts):
        block_scores[start] = block_scores.get(start, 0.0) + sum(
            idf[word] for word in parts[position] & said_parts
        )
    hit_flags = [
        bool(
            (
                set(IDENTIFIER.findall(row.text))
                | (set(SHORT_IDENTIFIER.findall(row.text)) - COMMON_WORDS)
            )
            & said_identifiers
        )
        for row in rows
    ]
    hit_positions = [position for position, flag in enumerate(hit_flags) if flag]
    result: "list[FileViewLine]" = []
    for position, row in enumerate(rows):
        normalized = _normalize_whitespace(row.text)
        line_identifiers = set(IDENTIFIER.findall(row.text)) | (
            set(SHORT_IDENTIFIER.findall(row.text)) - COMMON_WORDS
        )
        features = dict(
            row.features,
            age=at - call.turn,
            remaining=remaining,
            h_calls=len(between),
            h_ids=len(line_identifiers & said_identifiers),
            h_sub=sum(idf[word] for word in parts[position] & said_parts),
            h_blk=block_scores[starts[position]],
            h_dist=min([abs(position - q) for q in hit_positions], default=999),
            h_edit_file=row.file_name in edited,
            h_seen=(row.file_name, row.line_number) in seen,
            h_quoted=len(normalized) >= 10 and normalized in flat,
        )
        result.append(row._replace(features=features))
    return result


def window_output_features(
    calls: "list[ToolCallRecord]", index: int, at: int, task_text: str, remaining: float
) -> dict:
    """The output inputs of calls[index] at a decision when *at* turns exist, plus edits made by
    shell commands and the word-part overlap of the output with the task, its own turn's text and
    the later turns' arguments and text."""
    call = calls[index]
    features = output_features(calls, index, at, task_text, remaining)
    between, said = _later_text(calls, index, at)
    output = output_content(call.output) or ""
    words = word_parts(output[:50000])
    _, path = what_was_looked_at(call)
    base = os.path.basename(path) if path else None
    rows = view_rows(call)
    features.update(
        h_bash_edit_same_file=bool(base)
        and any(base in edited_file_names(other) for other in between),
        sub_task=len(words & word_parts(task_text)),
        sub_q=len(words & word_parts(model_text_of_call(call))),
        sub_said=len(words & word_parts(said)),
        view_share=sum(1 for row in rows if row.file_name) / max(1, len(rows)),
        h_named=bool(base) and base in said,
    )
    return features


def model_input_vector(features: dict, names: "list[str]") -> "list[float]":
    """The model input: log1p of the non-negative inputs (the relative position as it is), in the
    model's order; an input that is missing is 0."""
    vector = []
    for name in names:
        value = float(features.get(name, 0.0))
        vector.append(math.log1p(min(value, 999.0)) if value > 0 and name != "rel" else value)
    return vector


def removed_run_marker(file_name: "str | None", first: int, last: int) -> str:
    """What replaces a run of removed file lines; the file is named only when the output shows
    several files."""
    span = f"line {first}" if first == last else f"lines {first}-{last}"
    return f"[{file_name + ' ' if file_name else ''}{span} omitted]"

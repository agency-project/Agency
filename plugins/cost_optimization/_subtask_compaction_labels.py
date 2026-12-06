"""Turns, turn classes and segments of a conversation, and the pieces of the harness-written summary.

A turn is the run of assistant messages the model produced in one go and the non-assistant messages that
answer them. Tool names differ per harness, so they are matched in lower case by class. A call is a
dictionary with ``turn``, ``id``, ``name``, ``args``, ``out`` (its tool result) and ``text``.
"""

from __future__ import annotations

import collections
import json
import re

EDIT_TOOLS = {
    "edit",
    "write",
    "multiedit",
    "notebookedit",
    "apply_patch",
    "str_replace_editor",
    "str_replace_based_edit_tool",
}
SHELL_TOOLS = {
    "bash",
    "shell",
    "shell_command",
    "exec",
    "exec_command",
    "local_shell",
    "run_command",
    "container.exec",
}
WRITE = re.compile(
    r"""open\([^)]*,\s*['"][wa]b?['"]|\.write_text\(|\.write\(|sed -i|perl -pi|\bpatch\b -|git apply|"""
    r"""(?:cat|tee)\s*>{1,2}\s*(?!/tmp|/dev)[\w./-]+|>{1,2}\s*(?!/tmp|/dev|&)[\w./-]+\.\w+\s*(?:<<|$)""",
    re.M,
)
CHECK = re.compile(
    r"\b(pytest|py\.test|unittest|tox\b|nox\b|make (test|check)|go test|npm (run )?test|yarn test|"
    r"cargo test|mvn test|gradle test|ctest|runtests|run_tests|"
    r"(python[0-9.]*|node|bash|sh|ruby)\s+\S*(test|repro|check|verify)\S*)"
)
LINE_NUMBER = re.compile(r"^\s*\d+[:|\t]\s?")
PATH = re.compile(
    r"(?<![\w/])/?(?:[\w.-]+/)+[\w.-]+\.\w{1,5}\b|\b[\w-]+\.(?:py|go|js|ts|rs|c|h|cc|cpp|java|rb|scm|"
    r"toml|cfg|json|ya?ml|md|rst|txt|sh|html)\b"
)
IDENT = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{6,}\b")
DEFINITION = re.compile(
    r"^\s*(?:\d+[:|\t]\s?)?\s*(?:async\s+)?(?:def|class|func|fn|struct|interface|type|enum|trait|impl|"
    r"module|function|const|let|var|public|private|protected|static)\b[^\n]*",
    re.M,
)
SETUP = re.compile(
    r"\b(pip3? install|apt(-get)? install|npm (install|ci)|yarn( install)?\b|cmake|\./configure|make\b|"
    r"cargo build|go (build|mod)|conda (install|create)|poetry install|python3? setup\.py|docker build|"
    r"wget |curl [^|]*-[oO]|gem install|bundle install|mvn |gradle)"
)
REVERT = re.compile(r"git (checkout|restore|stash|reset)\b")
LOOK = re.compile(
    r"\s*(cd \S+ && )?(cat|sed -n|head|tail|grep|rg|find|ls|git (diff|log|show|status)|wc|nl)\b"
)
READ_TOOLS = {"read", "read_file", "view"}
SEARCH_TOOLS = {"grep", "glob", "search", "find", "list", "ls"}
OUTCOME = re.compile(r"passed|failed|error|FAIL|OK\b")
EXPLORATION_SHARE = 0.5
SUMMARY_HEADER = "[Summary of your earlier work, written by the harness]"


def turns(chat: "list[dict]") -> "tuple[int, list[tuple[int, int]]]":
    """``(index of the first assistant message, [(start, end), ...])`` of the turns; ``end`` is
    exclusive."""
    starts = [
        i
        for i, message in enumerate(chat)
        if message.get("role") == "assistant" and (i == 0 or chat[i - 1].get("role") != "assistant")
    ]
    if not starts:
        return len(chat), []
    ranges = [
        (s, starts[k + 1] if k + 1 < len(starts) else len(chat)) for k, s in enumerate(starts)
    ]
    return starts[0], ranges


def command_of(args: dict) -> str:
    for key in ("command", "cmd"):
        value = args.get(key)
        if isinstance(value, list):
            return " ".join(str(v) for v in value)
        if isinstance(value, str):
            return value
    return ""


def content_of(output: str) -> str:
    """The text of a tool result that a harness wrapped as JSON, else the result itself."""
    try:
        value = json.loads(output)
    except (ValueError, TypeError):
        return output
    if isinstance(value, dict):
        for key in ("content", "output"):
            if isinstance(value.get(key), str):
                return value[key]
    return output


def normalized(line: str) -> str:
    return re.sub(r"\s+", " ", LINE_NUMBER.sub("", line)).strip()


def short_path(path: str) -> str:
    return "/".join(path.replace("/testbed/", "").replace("/app/", "").lstrip("./").split("/")[-2:])


def argument_text(call: dict) -> str:
    return "\n".join(str(v) for v in call["args"].values())


def output_of(call: dict) -> str:
    return content_of(call["out"] or "") or ""


def _shell_label(command: str) -> str:
    if SETUP.search(command):
        return "setup"
    if CHECK.search(command):
        return "test"
    if LOOK.match(command):
        reads_file = PATH.search(command) and re.match(
            r"\s*(cd \S+ && )?(cat|sed -n|head|tail|nl)\b", command
        )
        return "read" if reads_file else "search"
    return "run"


def label(call: dict) -> str:
    """read, search, edit, revert, setup, test, run or submit."""
    name = call["name"].lower().rsplit("__", 1)[-1]
    command = command_of(call["args"])
    if name in EDIT_TOOLS or (name in SHELL_TOOLS and WRITE.search(command)):
        return "revert" if REVERT.search(command) else "edit"
    if name in READ_TOOLS:
        return "read"
    if name in SEARCH_TOOLS:
        return "search"
    if name.startswith("submit"):
        return "submit"
    return _shell_label(command) if name in SHELL_TOOLS else "run"


def target_paths(call: dict) -> set:
    target = call["args"].get("file_path") or call["args"].get("path")
    named = {short_path(p) for p in PATH.findall(argument_text(call))}
    return ({short_path(str(target))} if target else set()) | named


def turn_class(calls: list, by_turn: dict, turn: int) -> "str | None":
    labels = collections.Counter(label(calls[i]) for i in by_turn.get(turn, []))
    if not labels:
        return None
    if labels["setup"]:
        return "setup"
    if labels["edit"] or labels["revert"] or labels["test"] or labels["run"]:
        return "work"
    return "explore"


def segments(calls: list, by_turn: dict, turn_indexes: list) -> "list[list[int]]":
    """Contiguous segments of *turn_indexes*: one ends after a test that follows an edit in it, or
    where the turn class changes."""
    found, current, current_class, edited = [], [], None, False
    for turn in turn_indexes:
        turn_kind = turn_class(calls, by_turn, turn)
        class_changed = (
            current
            and turn_kind is not None
            and current_class is not None
            and turn_kind != current_class
            and not (current_class == "work" and turn_kind == "explore" and not edited)
        )
        if class_changed:
            found.append(current)
            current, edited = [], False
        current.append(turn)
        if turn_kind is not None:
            current_class = turn_kind
        labels = [label(calls[i]) for i in by_turn.get(turn, [])]
        edited |= "edit" in labels
        if edited and "test" in labels:
            found.append(current)
            current, current_class, edited = [], None, False
    if current:
        found.append(current)
    return found


def is_exploration(calls: list, indexes: list) -> bool:
    labels = [label(calls[i]) for i in indexes]
    if not labels or "edit" in labels or "revert" in labels:
        return False
    return sum(x in ("read", "search") for x in labels) / len(labels) >= EXPLORATION_SHARE


def name_index(texts: list) -> str:
    """Paths, names defined in the texts, and names seen 3 or more times."""
    joined = "\n".join(texts)
    count = collections.Counter(IDENT.findall(joined))
    defined = set(IDENT.findall("\n".join(DEFINITION.findall(joined))))
    names = {short_path(p) for p in PATH.findall(joined)} | defined
    names |= {word for word, n in count.items() if n >= 3}
    return " ".join(sorted(names))


def facts(calls: list, indexes: list) -> str:
    """The edits (at most 300 characters each, 1,500 in all) and the last test's result lines."""
    edit_lines = [
        f"{c['args'].get('file_path') or c['args'].get('path') or ''}: {argument_text(c)[:300]}"
        for c in (calls[i] for i in indexes)
        if label(c) in ("edit", "revert")
    ]
    edits = "\n".join(edit_lines)[:1500]
    tests = [i for i in indexes if label(calls[i]) == "test"]
    test = ""
    if tests:
        last = calls[tests[-1]]
        outcome = [x for x in output_of(last).splitlines() if OUTCOME.search(x)][-5:]
        test = f"$ {command_of(last['args'])[:160]}\n" + "\n".join(outcome)
    return (
        ("Edits:\n" + edits if edits else "Edits: none")
        + "\n"
        + ("Last test:\n" + test if test else "Last test: none")
    )


def re_fetch_commands(calls: list, indexes: list) -> str:
    """For each removed read or search, the command that brings it back (at most 30)."""
    commands = []
    for i in indexes:
        call = calls[i]
        if label(call) not in ("read", "search"):
            continue
        args = call["args"]
        if call["name"].lower() in READ_TOOLS:
            window = "".join(
                f" {k} {args[k]}" for k in ("offset", "limit") if args.get(k) is not None
            )
            commands.append(f"{call['name']} {args.get('file_path') or args.get('path')}{window}")
        else:
            commands.append((command_of(args) or json.dumps(args))[:160])
    return "\n".join(dict.fromkeys(commands[-30:]))


def commands_run(calls: list, indexes: list) -> str:
    """One line (80 characters at most) per distinct removed call."""
    lines = []
    for i in indexes:
        call = calls[i]
        args = call["args"]
        fallback = f"{call['name']} {args.get('file_path') or args.get('path') or ''}"
        lines.append((command_of(args) or fallback)[:80])
    return "\n".join(dict.fromkeys(lines))

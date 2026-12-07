"""Rule-based output type of one tool output, from the tool name, the command and a look at the text."""

import re

_CD = re.compile(r"^\s*((cd|source|export|set) [^;&|]*\s*(&&|;)\s*)+")
_TEXT_RULES = [
    (
        "stack trace",
        re.compile(
            r"Traceback \(most recent call last\)|^\s+at [\w$.]+\(.*:\d+\)|^goroutine \d+ \[|panicked at",
            re.M,
        ),
    ),
    ("diff", re.compile(r"\A(diff --git|--- a/|Index: )", re.M)),
    ("json/yaml", re.compile(r"\A\s*[\[{]\s*[\"{\[\d]")),
    ("table", re.compile(r"^[┌+][─\-+┬]+[┐+]$|^\|.*\|.*\|$", re.M)),
]
_CMD_RULES = [
    (
        "test run",
        r"pytest|runtests|unittest|\bgo test\b|jest|mocha|vitest|(npm|yarn|pnpm) (run )?test|cargo test|"
        r"mvn .*test|gradle.* test|ctest|rspec|phpunit|tox\b|make (test|check)",
    ),
    (
        "build/compile",
        r"\bgo (build|vet)\b|\btsc\b|cargo (build|check|clippy)|\bgcc\b|\bg\+\+|\bclang|\bjavac\b|"
        r"\bmvn\b|gradle|\bmake\b|cmake|ninja|npm run build|yarn build|rustc",
    ),
    ("lint/typecheck", r"eslint|prettier|gofmt|mypy|flake8|ruff|pylint|black --check|pyright"),
    (
        "install",
        r"pip3? install|uv (pip|add|sync)|npm (i|install|ci)\b|yarn (add|install)|pnpm (i|install|add)|"
        r"apt(-get)? install|cargo install|go (get|mod)|conda install|brew install|poetry install",
    ),
    ("git", r"^git (log|diff|show|status|blame|stash|branch|checkout|reset)"),
    ("search hits", r"^(grep|rg|git grep|ag|ack)\b|\|\s*(grep|rg)\b"),
    ("file listing", r"^(ls|find|tree|du|fd)\b"),
    ("file read", r"^(cat|sed -n|head|tail|nl|awk|less|more|bat|view)\b"),
    ("file edit", r"sed -i|cat >|tee |patch -p|git apply|<<-?'?EOF'?|>\s*\S+\.\w+\s*$"),
    (
        "script run",
        r"python[0-9.]*|\bnode\b|\bgo run\b|bash \S+\.sh|\./\S+|ruby|java -|deno|bun run|npx",
    ),
    ("network", r"curl|wget|http"),
    (
        "process/system",
        r"^(ps|kill|pkill|nvidia-smi|df|free|top|sleep|wait|which|echo|pwd|env|whoami|uname|date)\b",
    ),
]
_CMD_RULES = [(t, re.compile(rx, re.M)) for t, rx in _CMD_RULES]
_READ_TOOLS = {
    "read",
    "read_file",
    "view",
    "view_file",
    "open",
    "readfile",
    "notebookread",
    "cat",
    "read_skill",
}
_SEARCH_TOOLS = {
    "grep",
    "search",
    "search_files",
    "glob_search",
    "codebase_search",
    "ripgrep",
    "find_in_files",
}
_LIST_TOOLS = {"glob", "ls", "list_dir", "list_directory", "list_files", "find_file"}
_EDIT_TOOLS = {
    "edit",
    "write",
    "multiedit",
    "str_replace",
    "write_file",
    "create",
    "apply_patch",
    "replace",
    "edit_file",
    "notebookedit",
    "insert",
    "replace_file_content",
    "write_to_file",
    "multi_replace_file_content",
}
_WEB_TOOLS = {
    "webfetch",
    "web_fetch",
    "fetch",
    "websearch",
    "web_search",
    "browser",
    "search_web",
    "synthetic_web_search",
    "tavily_search",
    "read_url_content",
}
_WAIT_TOOLS = {
    "write_stdin",
    "wait",
    "waitfor",
    "sleep",
    "taskoutput",
    "bashoutput",
    "get_command_or_subagent_output",
    "manage_task",
    "command_status",
    "send_command_input",
}
_META_TOOLS = {
    "todowrite",
    "todoread",
    "task",
    "agent",
    "think",
    "update_plan",
    "submit_output",
    "finish",
    "submit",
    "exitplanmode",
    "askuserquestion",
    "skill",
    "toolsearch",
    "todolist",
    "schedule",
}


def classify(tool, command, text):  # noqa: PLR0911
    t = (tool or "").lower()
    if t == "str_replace_editor":
        verb = (command or "").split(" ", 1)[0]
        return "file read" if verb == "view" else "file edit"
    if t in _READ_TOOLS:
        return "file read"
    if t in _SEARCH_TOOLS:
        return "search hits"
    if t in _LIST_TOOLS:
        return "file listing"
    if t in _EDIT_TOOLS:
        return "file edit"
    if t in _WEB_TOOLS:
        return "web"
    if t in _WAIT_TOOLS:
        return "poll/wait on background job"
    if t in _META_TOOLS:
        return "agent meta"
    head = text[:3000] if text else ""
    for name, rx in _TEXT_RULES[:2]:
        if rx.search(head):
            return name
    c = _CD.sub("", command or "")
    for name, rx in _CMD_RULES:
        if rx.search(c):
            return name
    for name, rx in _TEXT_RULES[2:]:
        if rx.search(head):
            return name
    return (
        "other shell"
        if t
        in (
            "bash",
            "shell",
            "exec_command",
            "execute_bash",
            "run",
            "terminal",
            "exec",
            "run_command",
            "run_terminal_command",
            "",
        )
        else "other tool"
    )

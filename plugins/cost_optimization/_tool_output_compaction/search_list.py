"""Search hits grouped by file, a step of M3."""

from __future__ import annotations

import re

from .base import Ctx

HIT = re.compile(
    r"^(\.?/?[\w./@+-]+\.\w+|[\w./@+-]+/[\w.@+-]+):(\d+)[:-]"
)  # sysprof line_kinds.HIT

MAX_CHARS = 2_000_000

_SEP = r"(?:^|[;&|(]\s*|&&\s*|\n\s*)"
_SEARCH_CMD = re.compile(_SEP + r"(?:git\s+(?:-\S+\s+)*grep|grep|egrep|fgrep|zgrep|rg|ag|ack)\b")
_NO_FIRE_KINDS = {"file read", "file edit"}
_CTX = re.compile(r"^(\.?/?[\w./@+-]+\.\w+|[\w./@+-]+/[\w.@+-]+)-(\d+)-")


def _cmd(ctx: Ctx) -> str:
    return (ctx.command or "").split("<<", 1)[0]


def _is_search(ctx: Ctx) -> bool:
    if ctx.kind in _NO_FIRE_KINDS:
        return False
    return ctx.kind == "search hits" or bool(_SEARCH_CMD.search(_cmd(ctx)))


def _parse_hit(line: str):
    """(path, num, is_match, rest) for a grep -n hit or context line, else None."""
    m = HIT.match(line)
    if m and line[m.end() - 1] == ":":
        return m.group(1), m.group(2), True, line[m.end() :]
    m = _CTX.match(line)
    if m:
        return m.group(1), m.group(2), False, line[m.end() :]
    return None


def _hit_runs(lines):
    """Index ranges (start, end) of consecutive hit/context lines and `--` separators, with parsed hits per index."""
    parsed = [_parse_hit(l) for l in lines]
    n = len(lines)
    ok = [False] * n
    i = 0
    while i < n:
        if parsed[i] is None:
            i += 1
            continue
        j, has_hit = i, False
        while j < n and parsed[j] is not None and parsed[j][0] == parsed[i][0]:
            has_hit |= parsed[j][2]
            j += 1
        if has_hit:
            ok[i:j] = [True] * (j - i)
        i = j
    for i in range(1, n - 1):
        if lines[i] == "--" and ok[i - 1] and ok[i + 1]:
            ok[i] = True
    runs, i = [], 0
    while i < n:
        if ok[i]:
            j = i
            while j < n and ok[j]:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs, parsed


_GROUP_MARK = "[hits grouped by file ("


def _length(lines) -> int:
    return sum(len(line) + 1 for line in lines)


def _group_run(lines, parsed, a, b):
    groups = []
    for i in range(a, b):
        if lines[i] == "--":
            groups.append(None)
            continue
        path, num, is_match, rest = parsed[i]
        if not groups or groups[-1] is None or groups[-1][0] != path:
            groups.append((path, []))
        groups[-1][1].append((num, is_match, rest))
    out = []
    for g in groups:
        if g is None:
            if out and out[-1] != "--":
                out.append("--")
            continue
        out.append(g[0] + ":")
        for num, is_match, rest in g[1]:
            out.append(f"  {num}{':' if is_match else '-'}{' ' + rest if rest else ''}")
    while out and out[-1] == "--":
        out.pop()
    return out


def group_hits(text: str, ctx: Ctx) -> str:
    """`path:N:text` hits and `path-N-` context under one `path:` line."""
    if len(text) > MAX_CHARS or not _is_search(ctx) or _GROUP_MARK in text:
        return text
    lines = text.split("\n")
    runs, parsed = _hit_runs(lines)
    if not runs:
        return text
    out, pos, changed = [], 0, False
    for a, b in runs:
        out.extend(lines[pos:a])
        pos = b
        body = _group_run(lines, parsed, a, b)
        block = [f"{_GROUP_MARK}{len(body)} lines)]", *body]
        if _length(block) < _length(lines[a:b]):
            out.extend(block)
            changed = True
        else:
            out.extend(lines[a:b])
    out.extend(lines[pos:])
    return "\n".join(out) if changed else text


_ENTRY = re.compile(r"^  (\d+)([:-]) ?(.*)$")
_GROUP_MARK_RE = re.compile(r"^\[hits grouped by file \((\d+) lines\)\]$")


def group_hits_inverse(text: str, ctx: Ctx) -> str:
    lines = text.split("\n")
    out, i = [], 0
    while i < len(lines):
        m = _GROUP_MARK_RE.match(lines[i])
        if not m:
            out.append(lines[i])
            i += 1
            continue
        body = lines[i + 1 : i + 1 + int(m.group(1))]
        i += 1 + len(body)
        path = None
        for l in body:
            if l == "--":
                out.append(l)
                continue
            e = _ENTRY.match(l)
            if e:
                sep = f"{path}:{e.group(1)}:" if e.group(2) == ":" else f"{path}-{e.group(1)}-"
                out.append(sep + e.group(3))
            else:
                path = l[:-1]
    return "\n".join(out)

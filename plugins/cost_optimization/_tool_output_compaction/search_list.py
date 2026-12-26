"""OM17-OM19: search-hit trimming, hits grouped by file with licence headers dropped, compact directory listings."""

from __future__ import annotations

import re

from .base import REGISTRY, Ctx, ntok, technique

_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_LONG_LINE = 240


def _search_trim(output, call):
    # same logic as sysprof compressors.search_trim
    seen, out = set(), []
    for line in "\n".join(l.rstrip() for l in _ANSI.sub("", output).split("\n")).split("\n"):
        if line and line in seen:
            continue
        seen.add(line)
        if len(line) > _LONG_LINE:
            line = line[:_LONG_LINE] + f" …[+{len(line) - _LONG_LINE} chars]"
        out.append(line)
    return "\n".join(out)


HIT = re.compile(
    r"^(\.?/?[\w./@+-]+\.\w+|[\w./@+-]+/[\w.@+-]+):(\d+)[:-]"
)  # sysprof line_kinds.HIT

MAX_CHARS = 2_000_000
CAP_HITS = 20
MIN_LIST_SAVING = 0.15
TREE_CAP, TREE_KEEP = 30, 20
STRIP_LICENCE_HEADERS = True

_SEP = r"(?:^|[;&|(]\s*|&&\s*|\n\s*)"
_SEARCH_CMD = re.compile(_SEP + r"(?:git\s+(?:-\S+\s+)*grep|grep|egrep|fgrep|zgrep|rg|ag|ack)\b")
_LIST_CMD = re.compile(_SEP + r"(?:ls|find|fd|fdfind|tree|git\s+ls-files|glob)\b")
_NO_FIRE_KINDS = {"file read", "file edit"}
_CTX = re.compile(r"^(\.?/?[\w./@+-]+\.\w+|[\w./@+-]+/[\w.@+-]+)-(\d+)-")

_LIC_HEAD = re.compile(
    r"^\s*(?:(?://|#|/\*+|\*+|--|;+|\"\"\"|''')\s*)?"
    r"(?:copyright\b|\(c\)|licen[sc]ed\b|licen[sc]e\b|spdx-license|all rights reserved|permission is hereby|"
    r"unless required|you may not use|without warranty|distributed under|http://www\.apache\.org|"
    r"this (?:file|program|library|software) is (?:free|part|distributed|licensed)|redistribution)",
    re.I,
)
_LIC_BARE = re.compile(r"^\s*(?:/\*+|\*+/?|//+|#+|#!\S.*)\s*$")
_LIC_CMD = re.compile(r"(?i)copyright|licen[sc]e|spdx|warrant|#!|apache|permission")
_LIC_MAX_LINE = 60
_LIC_MARK = "[licence/copyright header hits omitted for "


def _cmd(ctx: Ctx) -> str:
    return (ctx.command or "").split("<<", 1)[0]


def _is_search(ctx: Ctx) -> bool:
    if ctx.kind in _NO_FIRE_KINDS:
        return False
    return ctx.kind == "search hits" or bool(_SEARCH_CMD.search(_cmd(ctx)))


def _is_listing(ctx: Ctx) -> bool:
    if ctx.kind in _NO_FIRE_KINDS:
        return False
    return ctx.kind == "file listing" or bool(_LIST_CMD.search(_cmd(ctx)))


def _ntok(text: str) -> int:
    return ntok(text)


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


@technique(
    "OM17",
    "Search trimming",
    note="wraps compressors.search_trim on runs of grep -n hit lines (dedupe, cut lines >240 chars "
    "with a marker) and caps hits per file at 20 with a count of the rest; lossy; non-hit lines are never touched",
)
def search_trim(text: str, ctx: Ctx) -> str:
    if len(text) > MAX_CHARS or not _is_search(ctx):
        return text
    lines = text.split("\n")
    runs, parsed = _hit_runs(lines)
    if not runs:
        return text
    out, pos = [], 0
    for a, b in runs:
        out.extend(lines[pos:a])
        pos = b
        chunk = _search_trim("\n".join(lines[a:b]), {"name": "grep"}).split("\n")
        totals = {}
        for l in chunk:
            p = _parse_hit(l)
            if p and p[2]:
                totals[p[0]] = totals.get(p[0], 0) + 1
        seen, capped = {}, set()
        for l in chunk:
            p = _parse_hit(l)
            if p is None:
                out.append(l)
                continue
            path = p[0]
            if path in capped:
                continue
            if p[2]:
                seen[path] = seen.get(path, 0) + 1
                out.append(l)
                if seen[path] == CAP_HITS and totals[path] > CAP_HITS:
                    out.append(
                        f"{path}: [+{totals[path] - CAP_HITS} more hits in this file not shown]"
                    )
                    capped.add(path)
            else:
                out.append(l)
    out.extend(lines[pos:])
    res = "\n".join(out)
    return res if len(res) < len(text) else text


_GROUP_MARK = "[hits grouped by file ("


def _is_lic_hit(num: str, rest: str) -> bool:
    return int(num) <= _LIC_MAX_LINE and bool(_LIC_HEAD.match(rest) or _LIC_BARE.match(rest))


def _group_run(lines, parsed, a, b, strip, stats):
    groups = []
    for i in range(a, b):
        if lines[i] == "--":
            groups.append(None)
            continue
        path, num, is_match, rest = parsed[i]
        if not groups or groups[-1] is None or groups[-1][0] != path:
            groups.append((path, []))
        groups[-1][1].append((num, is_match, rest))
    if strip:
        files = [g for g in groups if g]
        drop = [g for g in files if all(_is_lic_hit(n, r) for n, m, r in g[1] if m)]
        if drop and len(drop) < len(files):
            ids = {id(g) for g in drop}
            groups = [g for g in groups if g is None or id(g) not in ids]
            stats[0] += len(drop)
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


@technique(
    "OM18",
    "Grep hits grouped by file + licence headers stripped",
    lossless=False,
    note=(
        "groups `path:N:text` hits under one `path:` line (inverse restores them exactly, also `path-N-` context and `--`); "
        "LOSSY part: files whose only hits are licence/copyright/shebang header lines (line<=60) are dropped with a count "
        "(file names lost); skipped if the grep pattern mentions licence/copyright or every file would be dropped. "
        "Set STRIP_LICENCE_HEADERS=False for a lossless variant"
    ),
)
def group_hits(text: str, ctx: Ctx) -> str:
    if len(text) > MAX_CHARS or not _is_search(ctx) or _GROUP_MARK in text or _LIC_MARK in text:
        return text
    lines = text.split("\n")
    runs, parsed = _hit_runs(lines)
    if not runs:
        return text
    strip = STRIP_LICENCE_HEADERS and not _LIC_CMD.search(ctx.command or "")
    out, pos, changed = [], 0, False
    for a, b in runs:
        out.extend(lines[pos:a])
        pos = b
        stats = [0]
        body = _group_run(lines, parsed, a, b, strip, stats)
        if stats[0]:
            body.append(f"{_LIC_MARK}{stats[0]} files]")
        if stats[0] or sum(len(l) + 1 for l in body) + 40 < sum(len(l) + 1 for l in lines[a:b]):
            out.append(f"{_GROUP_MARK}{len(body)} lines)]")
            out.extend(body)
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
            if l.startswith(_LIC_MARK):
                continue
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


REGISTRY["OM18"].inverse = group_hits_inverse

_LS_DATE = (
    r"(?:[A-Z][a-z]{2}\s+\d{1,2}\s+(?:\d{2}:\d{2}|\d{4})"
    r"|\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?: ?[+-]\d{4})?)?)"
)
_LS_LONG = re.compile(
    r"^([-dl])[rwxsStTl-]{9}[.+@]?\s+\d+\s+\S+\s+\S+\s+(\d+|[\d.]+[KMGTPE]i?B?)\s+"
    + _LS_DATE
    + r"\s(.+)$"
)
_LS_MARK = (
    "[ls -l condensed to `name  size` (dirs end in /); permissions, owner, group, dates dropped]"
)
_PATH_MARK = "[paths grouped by directory ("
_PATH_MARK_RE = re.compile(r"^\[paths grouped by directory \((\d+) lines\):")
_PATHLIKE = re.compile(
    r"^[^\s<>\[\]:*?\"|#'`$()\\/-][^\s:<>*?\"|\\]*$|^/[^\s:<>*?\"|\\/][^\s:<>*?\"|\\]*$"
)
_TREE_LINE = re.compile(r"^((?:(?:│|\|)   |    )*)(?:├|└|\||`)(?:──|--) (.*)$")
MIN_PATHS = 6


def _ls_long(lines):
    out, i, n, any_run = [], 0, len(lines), False
    while i < n:
        if not _LS_LONG.match(lines[i]):
            out.append(lines[i])
            i += 1
            continue
        j = i
        while j < n and _LS_LONG.match(lines[j]):
            j += 1
        if j - i < 3:
            out.extend(lines[i:j])
        else:
            if out and re.match(r"^total \d+$", out[-1]):
                out.pop()
            if not any_run:
                out.append(_LS_MARK)
                any_run = True
            for l in lines[i:j]:
                kind, size, name = _LS_LONG.match(l).groups()
                if name in (".", ".."):
                    continue
                out.append(
                    name + "/" if kind == "d" else name if kind == "l" else f"{name}  {size}"
                )
        i = j
    return out


def _is_path(l):
    return (
        bool(_PATHLIKE.match(l))
        and "/" in l
        and not l.endswith("/")
        and "//" not in l.lstrip("/")
        and not l.startswith("//")
    )


def _paths_to_tree(paths):
    out, stack = [], []
    for i, p in enumerate(paths):
        comps = p.split("/")
        listed_dir = i + 1 < len(paths) and paths[i + 1].startswith(p + "/")
        dirs = comps if listed_dir else comps[:-1]
        pos = j = 0
        while j < len(stack) and dirs[pos : pos + len(stack[j])] == stack[j]:
            pos += len(stack[j])
            j += 1
        if listed_dir and pos == len(dirs):
            listed_dir, dirs = False, comps[:-1]
            pos = j = 0
            while j < len(stack) and dirs[pos : pos + len(stack[j])] == stack[j]:
                pos += len(stack[j])
                j += 1
        del stack[j:]
        if listed_dir:
            out.append("  " * j + "/".join(dirs[pos:]) + "/.")
            stack.append(dirs[pos:])
            continue
        if pos < len(dirs):
            out.append("  " * j + "/".join(dirs[pos:]) + "/")
            stack.append(dirs[pos:])
        out.append("  " * len(stack) + comps[-1])
    return out


def _find_tree(lines):
    out, i, n = [], 0, len(lines)
    while i < n:
        if not _is_path(lines[i]):
            out.append(lines[i])
            i += 1
            continue
        j = i
        while j < n and _is_path(lines[j]):
            j += 1
        if j - i >= MIN_PATHS:
            body = _paths_to_tree(lines[i:j])
            if sum(len(l) for l in body) + 80 < sum(len(l) for l in lines[i:j]):
                out.append(
                    f"{_PATH_MARK}{len(body)} lines): indented under `dir/` prefixes, `dir/.` = dir itself listed]"
                )
                out.extend(body)
                i = j
                continue
        out.extend(lines[i:j])
        i = j
    return out


def _tree_cap(lines):
    out, i, n = [], 0, len(lines)
    while i < n:
        if not _TREE_LINE.match(lines[i]):
            out.append(lines[i])
            i += 1
            continue
        j = i
        while j < n and _TREE_LINE.match(lines[j]):
            j += 1
        out.extend(_cap_block(lines[i:j]))
        i = j
    return out


def _cap_block(block):
    parsed = [_TREE_LINE.match(l) for l in block]
    depth = [len(m.group(1)) // 4 for m in parsed]

    def rec(a, b, d):
        kids = [k for k in range(a, b) if depth[k] == d]
        res = []
        for idx, k in enumerate(kids):
            if idx == TREE_KEEP and len(kids) > TREE_CAP:
                prefix = parsed[k].group(1)
                res.append(f"{prefix}└── [{b - k} more entries]")
                return res
            end = kids[idx + 1] if idx + 1 < len(kids) else b
            res.append(block[k])
            res.extend(rec(k + 1, end, d + 1))
        return res

    return rec(0, len(block), min(depth))


@technique(
    "OM19",
    "Compressed directory listings",
    lossless=False,
    note=(
        "find/fd/Glob path lists become an indented directory tree (inverse restores exactly); LOSSY: `ls -l` rows drop "
        "permissions/owner/group/dates and `.`/`..`; `tree` directories over 30 entries are cut to 20 plus `[N more entries]`. "
        "ls -R is left alone (already grouped). Fires only if >=15% of the tokens are saved"
    ),
)
def compact_listing(text: str, ctx: Ctx) -> str:
    if len(text) > MAX_CHARS or not _is_listing(ctx) or _PATH_MARK in text or _LS_MARK in text:
        return text
    lines = text.split("\n")
    new = _tree_cap(_find_tree(_ls_long(lines)))
    res = "\n".join(new)
    if res == text:
        return text
    before = _ntok(text)
    return res if before and (before - _ntok(res)) / before >= MIN_LIST_SAVING else text


def compact_listing_inverse(text: str, ctx: Ctx) -> str:
    lines = text.split("\n")
    out, i = [], 0
    while i < len(lines):
        m = _PATH_MARK_RE.match(lines[i])
        if not m:
            out.append(lines[i])
            i += 1
            continue
        body = lines[i + 1 : i + 1 + int(m.group(1))]
        i += 1 + len(body)
        stack = []
        for l in body:
            name = l.lstrip(" ")
            d = (len(l) - len(name)) // 2
            del stack[d:]
            if name.endswith("/."):
                stack.append(name[:-2])
                out.append("/".join(stack))
            elif name.endswith("/"):
                stack.append(name[:-1])
            else:
                out.append("/".join(stack + [name]))
    return "\n".join(out)


REGISTRY["OM19"].inverse = compact_listing_inverse

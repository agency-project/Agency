"""OM13-OM16: source-code reads and diffs.

OM13 code-read compaction, OM14 tree-sitter outline elision (with `fetch`), OM15 zero-context diffs,
OM16 structural diff post-processing. All deterministic; the only module state is a cache of tree-sitter parsers.
"""

from __future__ import annotations

import re
from functools import lru_cache

from .base import Ctx, ntok, technique

MAX_CHARS = 400_000
MAX_LINE = 2000

_LANG_EXT = {
    "py": "python",
    "pyi": "python",
    "js": "javascript",
    "jsx": "javascript",
    "mjs": "javascript",
    "cjs": "javascript",
    "ts": "typescript",
    "mts": "typescript",
    "cts": "typescript",
    "tsx": "tsx",
    "go": "go",
    "java": "java",
    "rs": "rust",
    "c": "c",
    "h": "cpp",
    "cc": "cpp",
    "cpp": "cpp",
    "cxx": "cpp",
    "hpp": "cpp",
    "hh": "cpp",
    "hxx": "cpp",
}
_CODE_EXT = set(_LANG_EXT) | {
    "sh",
    "bash",
    "rb",
    "php",
    "swift",
    "kt",
    "kts",
    "scala",
    "cs",
    "lean",
    "sql",
    "css",
    "scss",
    "html",
    "vue",
    "svelte",
    "lua",
    "pl",
    "r",
    "hs",
    "ex",
    "exs",
    "clj",
    "dart",
    "zig",
    "m",
    "mm",
    "jl",
    "ml",
    "erl",
    "proto",
    "gradle",
}
_PATH_RE = re.compile(
    r"(?<![\w.])[\w@%+~./\-]*\.("
    + "|".join(sorted(_CODE_EXT, key=len, reverse=True))
    + r")(?![\w/\-])"
)
_ANY_PATH_RE = re.compile(r"(?<![\w.])[\w@%+~./\-]*\.[A-Za-z0-9]{1,6}(?![\w/\-])")

_NUM_STYLES = [
    re.compile(r"^(\s*\d+\t)(.*)$", re.S),
    re.compile(r"^(\s*\d+→)(.*)$", re.S),
    re.compile(r"^(\d+\|)(.*)$", re.S),
    re.compile(r"^(\d+: )(.*)$", re.S),
]
_NUM_PREFIX = re.compile(r"\s*(\d+)")
_TAIL_MARK = re.compile(
    r"^(\[The command completed|\[Current working|\[Command finished|\[Python interpreter|"
    r"</output>|<system-reminder>)"
)
_SKIP_HEAD = re.compile(r"^(Script completed|Chunk ID|Wall time|Process exited|Output:|\{\")")
_SED_RE = re.compile(r"sed\s+-n\s+'?\"?\s*(\d+)\s*,\s*(\d+)\s*p")
_HEAD_RE = re.compile(r"\bhead\s+(?:-n\s*)?-?(\d+)\b")


def _paths(command: str, head: str, pat=_PATH_RE) -> list:
    seen = []
    for m in pat.finditer(command + "\n" + head):
        if m.group(0) not in seen:
            seen.append(m.group(0))
    return seen


def _ext(path: str) -> str:
    return path.rsplit(".", 1)[-1].lower()


def _split(text: str):
    """Split a file-read output into (head, rows, tail, numbered); rows are (num|None, prefix, content)."""
    lines = text.split("\n")
    n = len(lines)
    for style in _NUM_STYLES:
        for i in range(n - 2):
            m0, m1, m2 = (style.match(lines[i + k]) for k in range(3))
            if not (m0 and m1 and m2):
                continue
            a, b, c = (int(_NUM_PREFIX.match(m.group(1)).group(1)) for m in (m0, m1, m2))
            if not (b == a + 1 and c == b + 1):
                continue
            rows, j, prev = [], i, a - 1
            while j < n:
                m = style.match(lines[j])
                if not m:
                    break
                num = int(_NUM_PREFIX.match(m.group(1)).group(1))
                if num != prev + 1:
                    break
                rows.append((num, m.group(1), m.group(2)))
                prev = num
                j += 1
            return lines[:i], rows, lines[j:], True
        # a different style may match later; only the first style with a run wins
    i = 0
    if lines and lines[0].startswith("<returncode>"):
        for k in range(min(4, n)):
            if lines[k] == "<output>":
                i = k + 1
                break
    if i < n and _SKIP_HEAD.match(lines[i]):
        return None
    k = n
    for t in range(max(i, n - 12), n):
        if _TAIL_MARK.match(lines[t]):
            k = t
            break
    if k == n and n > i and lines[-1] == "":
        k = n - 1
    return lines[:i], [(None, "", ln) for ln in lines[i:k]], lines[k:], False


def _join(head, rows, tail):
    return "\n".join(head + [p + c for _, p, c in rows] + tail)


def _range(command: str):
    """(start, end) of the requested line range, or None when the whole file is read."""
    seds = _SED_RE.findall(command)
    if len(seds) == 1 and "sed -n" in command and command.count("sed -n") == 1:
        return int(seds[0][0]), int(seds[0][1])
    if not seds and re.search(r"\btail\b", command):
        return (0, 0)
    m = _HEAD_RE.search(command) if re.search(r"(^|[;&|]\s*)head\b", command) else None
    if m and not seds:
        return 1, int(m.group(1))
    return None


def _base(command: str, numbered: bool):
    if numbered:
        return None
    r = _range(command)
    if r is None:
        return 1
    return r[0] if r[0] > 0 else None


# ---------------------------------------------------------------- OM13

_LICENSE_RE = re.compile(
    r"copyright|\(c\)\s*\d{4}|spdx-license|licensed under|permission is hereby granted|"
    r"all rights reserved|redistribution and use|free software|apache license|mit license|"
    r"gnu (lesser |affero )?general public|@license",
    re.I,
)
_LINE_COMMENT = re.compile(r"^\s*(//|#(?!!)|--|;|%)")


def _license_end(contents):
    """Return (start, end_exclusive) of a leading license header block, or None."""
    s = 0
    while s < len(contents) and (
        contents[s].startswith("#!")
        or re.match(r"^#.*coding[:=]", contents[s])
        or contents[s].strip() in ("<?php", "")
    ):
        s += 1
        if s > 3:
            return None
    if s >= len(contents):
        return None
    first = contents[s].lstrip()
    e = s
    if first.startswith("/*"):
        while e < len(contents) and "*/" not in contents[e]:
            e += 1
        e += 1
    elif first.startswith(('"""', "'''")):
        q = first[:3]
        if first.count(q) >= 2 and len(first) > 3:
            e = s + 1
        else:
            e = s + 1
            while e < len(contents) and q not in contents[e]:
                e += 1
            e += 1
    elif _LINE_COMMENT.match(contents[s]):
        while e < len(contents) and _LINE_COMMENT.match(contents[e]):
            e += 1
    else:
        return None
    if e > len(contents) or e - s < 3 or e - s > 45:
        return None
    if not _LICENSE_RE.search("\n".join(contents[s:e])):
        return None
    return s, e


@technique(
    "OM13",
    "code-read compaction",
    note=(
        "Lossy but code-preserving: strips a leading license/copyright block (only when the read starts at line 1), "
        "collapses blank-line runs to one (also inside multi-line strings) and strips trailing whitespace. Line numbers, "
        "code, comments and indentation are kept; numbered outputs show the removed span as a gap in the numbers. "
        "Does not fire on non-code extensions or JSON-wrapped outputs."
    ),
)
def code_read_compaction(text: str, ctx: Ctx) -> str:
    if ctx.kind != "file read" or len(text) > MAX_CHARS or len(text) < 200:
        return text
    sp = _split(text)
    if sp is None:
        return text
    head, rows, tail, numbered = sp
    if len(rows) < 5 or not _paths(ctx.command, "\n".join(head)):
        return text
    if any(len(c) > MAX_LINE for _, _, c in rows):
        return text
    first = rows[0][0] if numbered else _base(ctx.command, False)
    rows = [(n, p, c.rstrip(" \t\r")) for n, p, c in rows]
    contents = [c for _, _, c in rows]
    out, i = [], 0
    lic = _license_end(contents) if first == 1 else None
    prev_blank = False
    while i < len(rows):
        if lic and i == lic[0]:
            k = lic[1] - lic[0]
            out.append((None, "", f"[license header, {k} lines, removed]"))
            i = lic[1]
            prev_blank = False
            continue
        blank = rows[i][2] == "" if not numbered else rows[i][2].strip() == ""
        if blank and prev_blank:
            i += 1
            continue
        prev_blank = blank
        out.append(rows[i])
        i += 1
    res = _join(head, out, tail)
    return res if len(res) < len(text) else text


# ---------------------------------------------------------------- OM14

_FUNC_TYPES = {
    "python": {"function_definition"},
    "javascript": {
        "function_declaration",
        "generator_function_declaration",
        "method_definition",
        "arrow_function",
        "function_expression",
        "function",
    },
    "go": {"function_declaration", "method_declaration"},
    "java": {"method_declaration", "constructor_declaration"},
    "rust": {"function_item"},
    "c": {"function_definition"},
    "cpp": {"function_definition"},
}
_FUNC_TYPES["typescript"] = _FUNC_TYPES["tsx"] = _FUNC_TYPES["javascript"]
_EXPR_FUNCS = {"arrow_function", "function_expression", "function"}
_EXPR_PARENTS = {
    "variable_declarator",
    "assignment_expression",
    "pair",
    "public_field_definition",
    "field_definition",
    "export_statement",
    "property_assignment",
}
_NARROW = 150
_MIN_BODY = 8
_MIN_TOKENS = 1200


@lru_cache(maxsize=None)
def _parser(lang: str):
    from tree_sitter_language_pack import get_parser

    return get_parser(lang)


def _guess_lang(contents):
    sample = "\n".join(contents[:60])
    if (
        re.search(r"^#!.*python", sample)
        or re.search(r"^(def |class |from \w[\w.]* import |import \w)", sample, re.M)
        and not re.search(r"[;{]\s*$", sample, re.M)
    ):
        return "python"
    if re.search(r"^package \w+\s*$", sample, re.M) and re.search(r"^(func|import) ", sample, re.M):
        return "go"
    if re.search(r"^package [\w.]+;", sample, re.M):
        return "java"
    if re.search(r"^use [\w:]+", sample, re.M) and re.search(r"^\s*(pub )?fn ", sample, re.M):
        return "rust"
    if re.search(r"^#include\s*[<\"]", sample, re.M):
        return "cpp"
    return None


def _detect_lang(ctx: Ctx, head, contents):
    paths = _paths(ctx.command, "\n".join(head))
    exts = {_ext(p) for p in paths if _ext(p) in _LANG_EXT}
    other = [
        p for p in _paths(ctx.command, "\n".join(head), _ANY_PATH_RE) if _ext(p) not in _CODE_EXT
    ]
    if len(paths) > 1:
        return None
    if len(exts) == 1 and not other:
        return _LANG_EXT[next(iter(exts))]
    if len(exts) > 1 or other:
        return None
    return _guess_lang(contents)


def _doc_line(node, body, lang, lines_b, sig_row=0):  # noqa: PLR0911
    """First docstring/comment line of a body as plain text, or ''."""
    if lang == "python":
        kids = [c for c in body.children if c.is_named]
        if not kids:
            return ""
        k = kids[0]
        if k.type == "expression_statement" and k.children and k.children[0].type == "string":
            k = k.children[0]
        if k.type == "string":
            raw = k.text.decode("utf8", "replace")
            raw = re.sub(r"^[rRuUbBfF]*(\"\"\"|'''|\"|')", "", raw)
            raw = re.sub(r"(\"\"\"|'''|\"|')$", "", raw)
            ls = [x.strip() for x in raw.split("\n") if x.strip()]
            if not ls:
                return ""
            t = ls[0][:100]
            return f'"""{t}{" ..." if len(ls) > 1 else ""}"""'
        a = sig_row + 1
        for r in range(a, min(a + 2, len(lines_b))):
            t = lines_b[r].decode("utf8", "replace").strip()
            if t:
                return t[:120] if t.startswith("#") else ""
        return ""
    a = body.start_point[0] + 1
    for r in range(a, min(a + 2, len(lines_b))):
        s = lines_b[r].decode("utf8", "replace").strip()
        if not s:
            continue
        if s.startswith("//"):
            return s[:120]
        if s.startswith("/*") or s.startswith("*"):
            t = s.lstrip("/*").rstrip("*/").strip()
            return ("// " + t[:100]) if t else ""
        return ""
    return ""


def _plan_ast(contents):
    """Python plan from the stdlib ast (the sandbox has no tree-sitter grammars); same shape as _plan."""
    import ast

    try:
        tree = ast.parse("\n".join(contents))
    except (SyntaxError, ValueError, RecursionError):
        return None
    plans = []

    def visit(node):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)) and ch.body:
                a, b = ch.body[0].lineno - 1, ch.end_lineno - 1
                sig = a - 1
                if (
                    sig >= ch.lineno - 1
                    and contents[sig].split("#")[0].rstrip().endswith(":")
                    and b - a + 1 >= _MIN_BODY
                ):
                    doc = ast.get_docstring(ch, clean=True)
                    ls = [x.strip() for x in (doc or "").split("\n") if x.strip()]
                    d = f'"""{ls[0][:100]}{" ..." if len(ls) > 1 else ""}"""' if ls else ""
                    plans.append({"sig": sig, "a": a, "b": b, "doc": d})
                    continue
            visit(ch)

    visit(tree)
    plans.sort(key=lambda p: p["a"])
    return plans


def _plan(rows, lang):
    """List of elisions: dicts with sig (row of the signature's last line), a..b (elided rows), doc."""
    contents = [c for _, _, c in rows]
    if lang == "python":
        return _plan_ast(contents)
    try:
        parser = _parser(lang)
    except Exception:  # swallow-ok: no tree-sitter grammar for this language; the caller falls back
        return None
    src = "\n".join(contents).encode("utf8")
    lines_b = src.split(b"\n")
    tree = parser.parse(src)
    root = tree.root_node
    if root.has_error:
        return None
    ftypes = _FUNC_TYPES[lang]
    plans, stack = [], [root]
    while stack:
        node = stack.pop()
        if node.type in ftypes:
            body = node.child_by_field_name("body")
            ok = body is not None and body.type in (
                "block",
                "statement_block",
                "compound_statement",
            )
            if (
                ok
                and node.type in _EXPR_FUNCS
                and (node.parent is None or node.parent.type not in _EXPR_PARENTS)
            ):
                ok = False
            if ok:
                er = body.end_point[0] - (1 if body.end_point[1] == 0 else 0)
                if lang == "python":
                    prev = body.prev_sibling
                    while prev is not None and prev.type == "comment":
                        prev = prev.prev_sibling
                    sig = prev.end_point[0] if prev is not None else body.start_point[0] - 1
                    a, b = sig + 1, er
                    ok = body.start_point[0] > sig
                else:
                    sig = body.start_point[0]
                    a, b = sig + 1, er - 1
                    ok = (
                        body.end_point[0] > sig
                        and lines_b[sig][body.start_point[1] : body.start_point[1] + 1] == b"{"
                        and not lines_b[sig][body.start_point[1] + 1 :].strip()
                        and not lines_b[er][: body.end_point[1] - 1].strip()
                    )
                if ok and b - a + 1 >= _MIN_BODY:
                    plans.append(
                        {
                            "sig": sig,
                            "a": a,
                            "b": b,
                            "doc": _doc_line(node, body, lang, lines_b, sig),
                        }
                    )
                    continue
        stack.extend(reversed(node.children))
    plans.sort(key=lambda p: p["a"])
    return plans


def _prepare(text: str, ctx: Ctx):  # noqa: PLR0911
    if ctx.kind != "file read" or len(text) > MAX_CHARS or len(text) < 2400:
        return None
    sp = _split(text)
    if sp is None:
        return None
    head, rows, tail, numbered = sp
    if len(rows) < 40 or any(len(c) > MAX_LINE for _, _, c in rows):
        return None
    contents = [c for _, _, c in rows]
    lang = _detect_lang(ctx, head, contents)
    if lang is None:
        return None
    base = rows[0][0] if numbered else _base(ctx.command, False)
    if base is None:
        return None
    rng = _range(ctx.command)
    if rng is not None and rng[0] > 0:
        if rng[1] - rng[0] + 1 <= _NARROW:
            return None
    elif (rng is not None or base > 1) and len(rows) <= _NARROW:
        return None
    if ntok("\n".join(contents)) <= _MIN_TOKENS:
        return None
    nums = [r[0] if numbered else base + i for i, r in enumerate(rows)]
    return head, rows, tail, numbered, lang, nums


def _comment_for(lang):
    return "#" if lang == "python" else "//"


def _marker(lang, a, b):
    return f"{_comment_for(lang)} lines {a}-{b} [elided, {b - a + 1} lines]"


def _render(rows, nums, lang, plans):
    out, i, pi = [], 0, 0
    cm = _comment_for(lang)
    n_el = 0
    sig_to_plan = {p["sig"]: p for p in plans}
    while i < len(rows):
        if pi < len(plans) and i == plans[pi]["a"]:
            i = plans[pi]["b"] + 1
            pi += 1
            continue
        num, pre, c = rows[i]
        p = sig_to_plan.get(i)
        if p is None:
            out.append((num, pre, c))
            i += 1
            continue
        mk = _marker(lang, nums[p["a"]], nums[p["b"]])
        n_el += p["b"] - p["a"] + 1
        own = cm in c or (lang != "python" and "/*" in c)
        indent_src = rows[p["a"]][2]
        ind = re.match(r"\s*", indent_src if indent_src.strip() else c).group(0)
        if not indent_src.strip():
            ind = re.match(r"\s*", c).group(0) + "    "
        if own:
            out.append((num, pre, c))
            out.append((None, "", f"{ind}{mk}"))
        else:
            out.append((num, pre, f"{c}  {mk}"))
        if p["doc"]:
            out.append((None, "", f"{ind}{p['doc']}"))
        i += 1
    return out, n_el


@technique(
    "OM14",
    "reversible outline elision",
    note=(
        "Replaces function/method bodies of 8+ lines in large (>1200 token) code reads with signature, first docstring/"
        "comment line and `lines A-B [elided]` (tree-sitter outline; python, js/ts/tsx, go, java, rust, c/cpp). "
        "Does not fire when the read is a narrow range (sed -n a,bp of <=150 lines), on multi-file reads, or when the "
        "parse has errors. The agent must be given a `show_elided` tool (start, end line numbers) that returns the "
        "original lines, i.e. `fetch` below; an offline replay cannot know how often the agent would call it, so the "
        "cost of those follow-up fetches must be priced separately."
    ),
)
def outline_elision(text: str, ctx: Ctx) -> str:
    prep = _prepare(text, ctx)
    if prep is None:
        return text
    head, rows, tail, numbered, lang, nums = prep
    plans = _plan(rows, lang)
    if not plans:
        return text
    out, _ = _render(rows, nums, lang, plans)
    res = _join(head, out, tail)
    return res if len(res) < len(text) else text


def elisions(text: str, ctx: Ctx):
    """Elided (start, end) line-number ranges outline_elision would produce, for tests and the runner."""
    prep = _prepare(text, ctx)
    if prep is None:
        return []
    plans = _plan(prep[1], prep[4]) or []
    nums = prep[5]
    return [(nums[p["a"]], nums[p["b"]]) for p in plans]


def fetch(original: str, start: int, end: int, base: int = 1) -> str:
    """Original lines numbered start..end (inclusive) of a file-read output, as they appeared (with number prefixes
    when the output was numbered). `base` is the file line number of the first line of an unnumbered output."""
    sp = _split(original)
    if sp is None:
        return ""
    _, rows, _, numbered = sp
    got = []
    for i, (num, pre, c) in enumerate(rows):
        n = num if numbered else base + i
        if start <= n <= end:
            got.append(pre + c)
    return "\n".join(got)


# ---------------------------------------------------------------- diff parsing (OM15, OM16)

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_GIT_RE = re.compile(r"^diff --git a/(.*) b/(.*)$")


class _Hunk:
    __slots__ = ("header", "old", "new", "ocount", "ncount", "body", "path")

    def __init__(self, header, old, new, ocount, ncount, path):
        self.header, self.old, self.new, self.ocount, self.ncount, self.path = (
            header,
            old,
            new,
            ocount,
            ncount,
            path,
        )
        self.body = []


def _parse_diff(text: str):
    """Items are raw lines (str) or _Hunk. Returns None when the text has no valid unified-diff hunk."""
    lines = text.split("\n")
    n = len(lines)
    items, i, path, seen, found, minus_path = [], 0, "", False, False, ""
    while i < n:
        ln = lines[i]
        g = _GIT_RE.match(ln)
        if g:
            path, seen = g.group(2), True
        elif ln.startswith("--- "):
            minus_path = ln[4:].split("\t")[0]
            minus_path = minus_path[2:] if minus_path.startswith("a/") else minus_path
            if not path or not seen:
                path = minus_path
        elif ln.startswith("+++ ") and i > 0 and lines[i - 1].startswith("--- "):
            p = ln[4:].split("\t")[0]
            seen = True
            path = (p[2:] if p.startswith("b/") else p) if p != "/dev/null" else minus_path
        m = _HUNK_RE.match(ln) if seen else None
        if not m:
            items.append(ln)
            i += 1
            continue
        oc = int(m.group(2)) if m.group(2) is not None else 1
        nc = int(m.group(4)) if m.group(4) is not None else 1
        h = _Hunk(ln, int(m.group(1)), int(m.group(3)), oc, nc, path)
        i += 1
        while i < n and (oc > 0 or nc > 0):
            b = lines[i]
            c = b[:1]
            if c == " " or (b == "" and i < n - 1):
                oc -= 1
                nc -= 1
            elif c == "-":
                oc -= 1
            elif c == "+":
                nc -= 1
            elif c == "\\":
                pass
            else:
                break
            if oc < 0 or nc < 0:
                break
            h.body.append(b)
            i += 1
        while i < n and lines[i].startswith("\\"):
            h.body.append(lines[i])
            i += 1
        items.append(h)
        found = True
    return items if found else None


def _emit(items):
    out = []
    for it in items:
        if isinstance(it, str):
            out.append(it)
        else:
            out.append(it.header)
            out.extend(it.body)
    return "\n".join(out)


def _diffable(text: str):
    if len(text) > MAX_CHARS or "@@ " not in text:
        return None
    return _parse_diff(text)


@technique(
    "OM15",
    "zero-context diffs",
    note=(
        "Lossy: drops unchanged context lines inside unified-diff hunks (diff --git / ---,+++ headers plus @@ counted "
        "hunks only; commit messages and other text are untouched). File and hunk headers stay byte-identical; an "
        "interior run of dropped context shows as `[N unchanged lines]`, leading/trailing context is dropped silently. "
        "Replaces compressors.diff_zero, which also deleted every space-indented non-diff line (git show messages)."
    ),
)
def zero_context_diff(text: str, ctx: Ctx) -> str:
    items = _diffable(text)
    if items is None:
        return text
    for it in items:
        if isinstance(it, str):
            continue
        out, gap, seen_change = [], 0, False
        for b in it.body:
            if b[:1] == " " or b == "":
                gap += 1
                continue
            if gap and seen_change:
                out.append(f"[{gap} unchanged lines]" if gap > 1 else "[1 unchanged line]")
            gap = 0
            seen_change = True
            out.append(b)
        it.body = out
    res = _emit(items)
    return res if len(res) < len(text) else text


_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_INDENT_PATHS = re.compile(
    r"(\.(py|pyi|ya?ml|mk|hs|coffee|nim|pug|haml|slim|rst|md)|(^|/)Makefile)$"
)
_IMPORT_RE = re.compile(
    r"^\s*(import\s|from\s+\S+\s+import\s|#include\s|use\s+[\w:{}, *]+;|"
    r"(const|let|var)\s+\w+\s*=\s*require\(|export\s+.*\sfrom\s|using\s+[\w.]+;)"
)
_MEANINGFUL = re.compile(r"[A-Za-z0-9_]{2,}")


def _changes(h):
    rem = [b[1:] for b in h.body if b[:1] == "-"]
    add = [b[1:] for b in h.body if b[:1] == "+"]
    return rem, add


def _whitespace_only(h) -> bool:
    rem, add = _changes(h)
    if not rem and not add:
        return False
    indent_sensitive = bool(_INDENT_PATHS.search(h.path))
    if indent_sensitive:
        r = [x.rstrip() for x in rem if x.strip()]
        a = [x.rstrip() for x in add if x.strip()]
        return r == a
    r = [x.strip() for x in rem if x.strip()]
    a = [x.strip() for x in add if x.strip()]
    if r == a:
        return True
    if any(q in x for x in rem + add for q in "'\"`"):
        return False
    tr = [t for x in r for t in _TOKEN_RE.findall(x)]
    ta = [t for x in a for t in _TOKEN_RE.findall(x)]
    return tr == ta


def _import_reorder(h) -> bool:
    rem, add = _changes(h)
    if len(rem) < 2 or len(rem) != len(add):
        return False
    r = [x.strip() for x in rem]
    a = [x.strip() for x in add]
    return (
        sorted(r) == sorted(a)
        and r != a
        and all(_IMPORT_RE.match(x) for x in r)
        and len(set(r)) == len(r)
    )


def _span(h, new=True):
    s, c = (h.new, h.ncount) if new else (h.old, h.ocount)
    return f"{h.path}:{s}-{s + max(c, 1) - 1}"


def _find_moves(hunks):
    """Matches of 3+ identical (modulo indentation) lines between a removed run and an added run."""
    runs = []
    for hi, h in enumerate(hunks):
        cur, start = None, 0
        for bi, b in enumerate(h.body + [" "]):
            kind = b[:1] if b[:1] in ("+", "-") else None
            if kind != cur:
                if cur is not None:
                    runs.append((hi, cur, start, bi))
                cur, start = kind, bi
    norm = {}
    nums = {}
    for hi, h in enumerate(hunks):
        o, nw = h.old, h.new
        for bi, b in enumerate(h.body):
            c = b[:1]
            if c == "-":
                nums[(hi, bi)] = o
                o += 1
            elif c == "+":
                nums[(hi, bi)] = nw
                nw += 1
            elif c == " " or b == "":
                o += 1
                nw += 1
            norm[(hi, bi)] = b[1:].strip()
    plus_runs = [r for r in runs if r[1] == "+"]
    minus_runs = [r for r in runs if r[1] == "-"]
    if len(plus_runs) > 400 or len(minus_runs) > 400:
        return [], nums
    windows = {}
    for ri, (hi, _, s, e) in enumerate(plus_runs):
        for k in range(s, e - 2):
            key = tuple(norm[(hi, k + j)] for j in range(3))
            windows.setdefault(key, []).append((ri, k))
    seen_minus = {}
    for hi, _, s, e in minus_runs:
        for k in range(s, e - 2):
            key = tuple(norm[(hi, k + j)] for j in range(3))
            seen_minus[key] = seen_minus.get(key, 0) + 1
    used, matches = set(), []
    for hi, _, s, e in minus_runs:
        k = s
        while k < e - 2:
            key = tuple(norm[(hi, k + j)] for j in range(3))
            best = None
            cands = windows.get(key, ())
            if len(cands) != 1 or seen_minus.get(key, 0) != 1:
                k += 1
                continue
            for ri, pk in cands:
                phi, _, ps, pe = plus_runs[ri]
                if phi == hi and (pe == s or e == ps):
                    continue
                length = 0
                while (
                    k + length < e
                    and pk + length < pe
                    and norm[(hi, k + length)] == norm[(phi, pk + length)]
                    and (phi, pk + length) not in used
                ):
                    length += 1
                if length >= 3 and (best is None or length > best[0]):
                    best = (length, phi, pk)
            if best:
                length, phi, pk = best
                if sum(1 for j in range(length) if _MEANINGFUL.search(norm[(hi, k + j)])) >= 3:
                    matches.append((hi, k, phi, pk, length))
                    for j in range(length):
                        used.add((phi, pk + j))
                    k += length
                    continue
            k += 1
    return matches, nums


@technique(
    "OM16",
    "structural diff post-processing",
    note=(
        "Lossy, text-level: drops whitespace-only hunks (indentation, blank lines, and, for non-indent-sensitive files "
        "without quotes on the changed lines, pure line re-wrapping) as `[whitespace-only change in file:lines]`; drops "
        "pure import-reorder hunks; collapses a 3+ line block removed in one place and added verbatim (modulo indentation) "
        "in another into one `[moved N lines from A to B]` at the first occurrence. Hunk header counts no longer match "
        "after edits. True AST diffing (GumTree/difftastic) needs both file versions, which an offline replay lacks."
    ),
)
def structural_diff(text: str, ctx: Ctx) -> str:
    items = _diffable(text)
    if items is None:
        return text
    hunks = [it for it in items if not isinstance(it, str)]
    if len(hunks) > 2000 or sum(len(h.body) for h in hunks) > 30000:
        return text
    marks = {}
    for h in hunks:
        if _whitespace_only(h):
            marks[id(h)] = f"[whitespace-only change in {_span(h)}]"
        elif _import_reorder(h):
            marks[id(h)] = f"[import reordering only in {_span(h)}]"
    live = [h for h in hunks if id(h) not in marks]
    matches, nums = _find_moves(live)
    repl, drop = {}, set()
    for hi, k, phi, pk, length in matches:
        hm, hp = live[hi], live[phi]
        src = f"{hm.path}:{nums[(hi, k)]}-{nums[(hi, k + length - 1)]}"
        dst = f"{hp.path}:{nums[(phi, pk)]}-{nums[(phi, pk + length - 1)]}"
        same = all(hm.body[k + j][1:] == hp.body[pk + j][1:] for j in range(length))
        label = (
            f"[moved {length} lines from {src} to {dst}{'' if same else ', indentation changed'}]"
        )
        first = (hi, k) if hunks.index(hm) < hunks.index(hp) or (hm is hp and k < pk) else (phi, pk)
        for j in range(length):
            drop.add((hi, k + j))
            drop.add((phi, pk + j))
        drop.discard(first)
        repl[first] = label
    if not marks and not matches:
        return text
    li = {id(h): i for i, h in enumerate(live)}
    out = []
    for it in items:
        if isinstance(it, str):
            out.append(it)
        elif id(it) in marks:
            out.append(marks[id(it)])
        else:
            i = li[id(it)]
            out.append(it.header)
            for bi, b in enumerate(it.body):
                if (i, bi) in repl:
                    out.append(repl[(i, bi)])
                elif (i, bi) not in drop:
                    out.append(b)
    res = "\n".join(out)
    return res if len(res) < len(text) else text

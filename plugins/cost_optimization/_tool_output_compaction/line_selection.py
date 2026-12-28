"""OM6 query-biased MMR line selection: keeps the lines of a long log that matter to what the agent
was doing, within a token budget, and omits the rest behind markers."""

from __future__ import annotations

import json
import math
import re

from .base import Ctx, ntok, technique

M6_BLOCKED_KINDS = {"file_read", "file_edit", "diff", "json_yaml", "table", "agent_meta"}

M6_MIN_TOKENS = 1500
BUDGET_TOKENS = 800
MANDATORY_CAP_TOKENS = 2 * BUDGET_TOKENS
HEAD_LINES = 5
TAIL_LINES = 15
MMR_LAMBDA = 0.7

_MASKS = [
    ("URL", r"https?://[^\s\"'<>)\]]+"),
    ("UUID", r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"),
    ("DATE", r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)"),
    ("TIME", r"(?<!\d)\d{1,2}:\d{2}:\d{2}(?!\d)"),
    ("HEX", r"\b0x[0-9a-fA-F]+\b|\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,64}\b"),
    (
        "PATH",
        r"(?<![\w/.~-])(?:~|\.{1,2})?/[\w.@+\-~%=,:]+(?:/[\w.@+\-~%=,:]*)*|"
        r"(?<![\w/.-])[\w.-]+(?:/[\w.@+\-~%=,:]*)+",
    ),
    ("NUM", r"\d+(?:\.\d+)*"),
]
_VAR_RE = re.compile("|".join(f"(?:{rx})" for _, rx in _MASKS))

_KEEP_RE = re.compile(
    r"\b(error|errors|fail|failed|failure|failures|fatal|exception|traceback|panic|panicked|warning|warnings|"
    r"warn|assert|assertion|denied|segfault|aborted|killed)\b|exit[ _]?code|returncode|exit status|^E\s{2,}",
    re.I,
)
_TRACE_LINE = re.compile(
    r'^\s+File ".*", line \d+|^\s+at .*\(.*:\d+\)|^\s+at \S+:\d+|^goroutine \d+ \[|^\s+from .*:\d+:in|'
    r"^Traceback \(most recent call last\)|^\s+\.\.\. \d+ more$"
)
_DIFF_RE = re.compile(r"^(diff --git |Index: |@@ -\d+(?:,\d+)? \+\d+)", re.M)
_JSON_KEY = re.compile(r'^\s*"[^"\n]*"\s*:')
_TABLE_LINE = re.compile(r"^\s*(?:\|.*\|.*\||[+┌├└][-─═+┬┼┴┐┤┘]{3,}|[-=─]{8,}\s*$)")
_CODE_LINE = re.compile(
    r"^\s*(?:def |class |import |from \S+ import |function\b|const |let |var |#include|#define|package |public |private |"
    r"protected |return\b|if\s*\(|for\s*\(|while\s*\(|else\b|elif |try:|except\b|@\w+|using |fn |impl\b|struct |"
    r"interface |enum |switch\b|case .*:|//|/\*|\*/|#!|type \w+ |func\b|\}|\)\)?\s*\{)|[{};]\s*$|:= |=> "
)
_WRITES_FILE = re.compile(r"<<-?\s*['\"]?\w+|\bcat\s*>|\btee\s+\S|\bpatch\b|\bgit apply\b")
_LINENO_PREFIX = re.compile(r"^\s*\d+[\t:|→ ]")
_TEMPLATE_MARK = "[template table:"


def _norm_kind(kind: str) -> str:
    return re.sub(r"\W+", "_", (kind or "").lower()).strip("_")


def _is_structured(text: str, lines: list[str], command: str = "") -> bool:  # noqa: PLR0911
    """True for source code, diffs, JSON and tables, which the log techniques must not touch."""
    if _WRITES_FILE.search(command[:2000]) and len(lines) > 5:
        return True
    if len(_DIFF_RE.findall(text)) >= 2 or ("\n--- " in text and "\n+++ " in text):
        return True
    s = text.strip()
    if s[:1] in "{[" and len(s) < 2_000_000:
        try:
            json.loads(s)
            return True
        except ValueError:
            pass
    body = [ln for ln in lines[:3000] if ln.strip()]
    if not body:
        return False
    n = len(body)
    if sum(1 for ln in body if _JSON_KEY.match(ln)) >= 0.4 * n:
        return True
    if sum(1 for ln in body if _TABLE_LINE.match(ln)) >= 0.3 * n:
        return True
    code = sum(1 for ln in body if _CODE_LINE.search(_LINENO_PREFIX.sub("", ln, count=1)))
    return code >= 0.25 * n


def _trace_flags(lines: list[str]) -> list[bool]:
    """Mark traceback blocks: the header, its indented frames and the line that follows them."""
    flags = [False] * len(lines)
    i = 0
    while i < len(lines):
        ln = lines[i]
        if _TRACE_LINE.match(ln):
            j = i
            while j < len(lines) and (
                _TRACE_LINE.match(lines[j]) or (lines[j][:1] in " \t" and lines[j].strip())
            ):
                flags[j] = True
                j += 1
            if j < len(lines) and lines[j].strip():
                flags[j] = True
                j += 1
            i = j
        else:
            i += 1
    return flags


_STOP = {
    "the",
    "and",
    "for",
    "with",
    "cd",
    "echo",
    "bash",
    "cat",
    "grep",
    "head",
    "tail",
    "run",
    "then",
    "this",
    "that",
    "from",
    "not",
    "are",
    "dev",
    "null",
    "usr",
    "bin",
    "tmp",
    "sleep",
    "exec",
    "ls",
    "sed",
    "awk",
    "xargs",
    "true",
    "false",
    "all",
    "you",
    "can",
    "will",
    "let",
    "now",
    "out",
    "use",
    "using",
    "new",
    "its",
    "has",
    "was",
}
_WORD = re.compile(r"[a-z][a-z0-9]+")


def _terms(s: str) -> list[str]:
    return _WORD.findall(s.lower())


def _query_weights(ctx: Ctx) -> dict[str, float]:
    w: dict[str, float] = {}
    for src in (ctx.command or "", ctx.query or ""):
        for t in _terms(src):
            if t not in _STOP and len(t) > 2:
                w[t] = w.get(t, 0.0) + 1.0
    return w


def _shorten(ln: str) -> str:
    if len(ln) <= 1500 or _KEEP_RE.search(ln):
        return ln
    return f"{ln[:600]} […{len(ln) - 900} chars omitted] {ln[-300:]}"


@technique(
    "OM6",
    "query-biased MMR line selection",
    note=(
        f"Lossy and statistical but deterministic: TF-IDF overlap of each line with ctx.query + ctx.command (command only "
        f"when the query is empty), plus a line-rarity prior, MMR (lambda {MMR_LAMBDA}) under a ~{BUDGET_TOKENS}-token "
        f"budget (BUDGET_TOKENS). Always keeps the first {HEAD_LINES} / last {TAIL_LINES} lines and error/warning/exit-code "
        "lines (thinned to distinct ones if they exceed 2x budget). Only for outputs over 1,500 tokens that are not code, "
        "diffs, JSON or tables. Omitted stretches become [… N lines omitted]."
    ),
)
def query_mmr(text: str, ctx: Ctx) -> str:
    kind = _norm_kind(ctx.kind)
    if kind in M6_BLOCKED_KINDS or len(text) < 3000:
        return text
    trailing = text.endswith("\n")
    lines = (text[:-1] if trailing else text).split("\n")
    n = len(lines)
    if n <= HEAD_LINES + TAIL_LINES + 5 or n > 200000 or text.startswith(_TEMPLATE_MARK):
        return text
    if _is_structured(text, lines, ctx.command or ""):
        return text
    orig_tok = ntok(text)
    if orig_tok <= M6_MIN_TOKENS:
        return text

    lines = [_shorten(ln) for ln in lines]
    cost = [ntok(ln) + 1 for ln in lines]
    must = set(range(min(HEAD_LINES, n))) | set(range(max(0, n - TAIL_LINES), n))
    trace = _trace_flags(lines)
    err = []
    for i, ln in enumerate(lines):
        if i in must:
            continue
        if _KEEP_RE.search(ln) or (
            trace[i]
            and (
                i == 0
                or not trace[i - 1]
                or i == n - 1
                or not trace[i + 1]
                or (i + 2 < n and not trace[i + 2])
            )
        ):
            err.append(i)
    base = sum(cost[i] for i in must)
    if base + sum(cost[i] for i in err) > MANDATORY_CAP_TOKENS:
        seen, thin = set(), []
        for i in err:
            sig = _VAR_RE.sub("<*>", lines[i])
            if sig not in seen:
                seen.add(sig)
                thin.append(i)
        err = thin
    used = base
    for i in err:
        if used + cost[i] > MANDATORY_CAP_TOKENS:
            break
        must.add(i)
        used += cost[i]

    toks = [set(_terms(ln)) for ln in lines]
    df: dict[str, int] = {}
    for ts in toks:
        for t in ts:
            df[t] = df.get(t, 0) + 1
    idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
    qw = _query_weights(ctx)
    rel = [sum(qw[t] * idf[t] for t in ts if t in qw) for ts in toks]
    nov = [sum(idf[t] for t in ts) / len(ts) if ts else 0.0 for ts in toks]
    rmax, nmax = max(rel) or 1.0, max(nov) or 1.0
    wq = 0.75 if max(rel) > 0 else 0.0
    score = [wq * rel[i] / rmax + (1 - wq) * nov[i] / nmax for i in range(n)]
    norm = [math.sqrt(sum(idf[t] ** 2 for t in ts)) or 1.0 for ts in toks]
    postings: dict[str, list[int]] = {}
    for i, ts in enumerate(toks):
        for t in ts:
            postings.setdefault(t, []).append(i)

    maxsim = [0.0] * n

    def absorb(j: int) -> None:
        acc: dict[int, float] = {}
        for t in toks[j]:
            w = idf[t] ** 2
            for i in postings[t]:
                acc[i] = acc.get(i, 0.0) + w
        for i, d in acc.items():
            s = d / (norm[i] * norm[j])
            if s > maxsim[i]:
                maxsim[i] = s

    for j in sorted(must):
        absorb(j)
    remaining = BUDGET_TOKENS - sum(cost[i] for i in must) - 30
    cand = [
        i for i in range(n) if i not in must and lines[i].strip() and cost[i] <= max(remaining, 0)
    ]
    if len(cand) > 3000:
        cand = sorted(sorted(cand, key=lambda i: (-score[i], i))[:3000])
    alive = set(cand)
    while remaining > 0 and alive:
        best, bv = -1, -1e9
        for i in cand:
            if i in alive:
                v = MMR_LAMBDA * score[i] - (1 - MMR_LAMBDA) * maxsim[i]
                if v > bv:
                    best, bv = i, v
        if cost[best] > remaining:
            alive.discard(best)
            continue
        must.add(best)
        alive.discard(best)
        remaining -= cost[best]
        absorb(best)
        alive = {i for i in alive if cost[i] <= remaining}

    for i in range(1, n - 1):
        if i not in must and i - 1 in must and i + 1 in must and cost[i] <= 8:
            must.add(i)

    def mark(k):
        return f"[… {k} lines omitted]" if k > 1 else "[… 1 line omitted]"

    out, gap = [], 0
    for i, ln in enumerate(lines):
        if i in must:
            if gap:
                out.append(mark(gap))
                gap = 0
            out.append(ln)
        else:
            gap += 1
    if gap:
        out.append(mark(gap))
    res = "\n".join(out) + ("\n" if trailing else "")
    return res if ntok(res) <= 0.8 * orig_tok else text

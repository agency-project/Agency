"""M1 layout cleanup, M2 cross-output repeated lines, M3 repeated multi-line blocks (lossless)."""

from __future__ import annotations

import re
from collections import defaultdict

from .base import Ctx, technique

ANSI = re.compile(r"\x1b\[[0-9;:?<=>]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]")
SOURCE_KINDS = {"file_read", "diff", "json_yaml", "file_edit"}


def _kind(ctx: Ctx) -> str:
    # classify.py kinds use spaces ("file read"); the checks here were written with underscores
    return (ctx.kind or "").replace(" ", "_").replace("/", "_")


READ_CMD = re.compile(
    r"^\s*(?:cd [^;&|]*(?:&&|;)\s*)?(?:cat|head|tail|sed|nl|bat|less|more|awk|git\s+(?:diff|show|log\s+-p)|diff)\b"
)
CODE_LINE = re.compile(
    r"^\s*(?:def |class |import |from \w[\w.]* import |function |const |let |var |#include|public |private |package |fn |impl |use \w|@@ |diff --git |\+\+\+ |--- )"
)
NOPAD_CHARS = re.compile(r"[\^~{};=<>\"'`│├└─┬┌┐┘┤┴┼║═]")
NOPAD_START = re.compile(r"^\s*(?:E\s|>\s|[-+]\S|\d*\s*\|)")
MAKEFILE = re.compile(r"(^|[\s/])(?:[Mm]akefile|GNUmakefile|[\w.-]+\.mk)\b")
PAD = re.compile(r" {3,}")
MAX_CHARS = 600_000


def _verbatim(text: str, ctx: Ctx) -> bool:
    cmd = ctx.command or ""
    if _kind(ctx) in SOURCE_KINDS or READ_CMD.match(cmd) or MAKEFILE.search(cmd):
        return True
    n = 0
    for line in text.split("\n"):
        if CODE_LINE.match(line):
            n += 1
            if n >= 3:
                return True
    return False


def _collapse_cr(line: str) -> str:
    parts = [p for p in line.split("\r") if p.strip()]
    return parts[-1] if parts else ""


@technique(
    "M1",
    "layout cleanup",
    note="lossy: ANSI codes, overwritten CR progress states, extra blank lines, trailing "
    "whitespace and 3+ space padding inside log-like lines (never leading whitespace); skips file reads, diffs, "
    "json/yaml, cat/sed/git-diff style commands and outputs that contain code",
)
def layout_cleanup(text: str, ctx: Ctx) -> str:
    if not text or len(text) > MAX_CHARS or _kind(ctx) == "file_read":
        return text
    out = ANSI.sub("", text) if "\x1b" in text else text
    if _verbatim(out, ctx):
        return out
    if "\r" in out:
        out = out.replace("\r\n", "\n")
        if "\r" in out:
            out = "\n".join(_collapse_cr(x) if "\r" in x else x for x in out.split("\n"))
    res, blank = [], False
    for line in out.split("\n"):
        line = line.rstrip()
        if not line:
            if blank:
                continue
            blank = True
            res.append(line)
            continue
        blank = False
        if (
            "   " in line
            and not NOPAD_START.match(line)
            and not NOPAD_CHARS.search(line)
            and not line.endswith((":", ","))
        ):
            body = line.lstrip(" ")
            line = line[: len(line) - len(body)] + PAD.sub("  ", body)
        res.append(line)
    return "\n".join(res)


TRIVIAL = re.compile(r"^\W*$")
PROTECT = re.compile(
    r"error|exception|traceback|fail|exit (?:code|status)|assert|panic|fatal", re.I
)


def _nontrivial(line: str) -> bool:
    s = line.strip()
    return len(s) >= 4 and not TRIVIAL.match(s) and len(set(s)) > 2


def _short(cmd: str, n: int = 50) -> str:
    cmd = " ".join((cmd or "").split())
    return cmd if len(cmd) <= n else cmd[: n - 3] + "..."


@technique(
    "M2",
    "cross-output repeated lines",
    note="lossy only in that repeated runs point to an earlier output; "
    "output numbers are 1-based positions in ctx.prior; lines with error/fail keywords are never folded "
    "(except in file reads)",
)
def cross_repeats(text: str, ctx: Ctx) -> str:
    prior = ctx.prior[-40:] if ctx.prior else []
    if not prior or not text or len(text) > MAX_CHARS:
        return text
    base = len(ctx.prior) - len(prior)
    protect = _kind(ctx) != "file_read" and not READ_CMD.match(ctx.command or "")
    plines, index, total = [], defaultdict(list), 0
    for pi, p in enumerate(prior):
        ls = (p.get("text") or "").split("\n")
        total += len(ls)
        if total > 40_000:
            break
        plines.append(ls)
        for ln, line in enumerate(ls):
            if _nontrivial(line) and len(line) < 2000:
                index[line].append((pi, ln))
    if not index:
        return text
    cur = text.split("\n")
    n, out, i = len(cur), [], 0
    while i < n:
        line = cur[i]
        cands = (
            index.get(line)
            if _nontrivial(line) and not (protect and PROTECT.search(line))
            else None
        )
        best = None
        if cands:
            for pi, ln in reversed(cands[-100:]):
                ls = plines[pi]
                k, nt = 0, 0
                while i + k < n and ln + k < len(ls) and cur[i + k] == ls[ln + k]:
                    if protect and PROTECT.search(cur[i + k]):
                        break
                    nt += _nontrivial(cur[i + k])
                    k += 1
                while k and not _nontrivial(cur[i + k - 1]):
                    k -= 1
                if k >= 3 and nt >= 3 and (best is None or (nt, k) > best[:2]):
                    best = (nt, k, pi, ln)
        if best:
            _, k, pi, ln = best
            run = cur[i : i + k]
            cmd = _short(prior[pi].get("command", ""))
            where = f" ({cmd})" if cmd else ""
            marker = f"[same {k} lines as output #{base + pi + 1}{where}, lines {ln + 1}-{ln + k}]"
            if sum(map(len, run)) > len(marker) + 20:
                out.append(marker)
                i += k
                continue
        out.append(line)
        i += 1
    return "\n".join(out)


BLOCK_DEF = re.compile(
    r"^\[block R(\d+) \((\d+) lines\): first copy below; later copies appear as \[R\d+ ×n\]\]$"
)
BLOCK_REP = re.compile(r"^\[R(\d+) ×(\d+)\]$")
BLOCK_ANY = re.compile(r"^\[(?:block R\d+ \(|R\d+ ×)")
MAX_BLOCK = 60
MAX_LINES = 5000
MAX_ROUNDS = 8


def _find_blocks(lines: list):
    intern, ids = {}, []
    for line in lines:
        ids.append(intern.setdefault(line, len(intern)))
    texts, blocks, uniq = list(intern), [], -1
    for _ in range(MAX_ROUNDS):
        counts = defaultdict(int)
        for x in ids:
            counts[x] += 1
        res = _best_block(ids, counts, texts)
        if not res:
            break
        blocks.append(res)
        key, occ = res
        for s in occ:
            for t in range(s, s + len(key)):
                ids[t] = uniq
                uniq -= 1
    return blocks


def _best_block(ids, counts, texts):
    n = len(ids)
    freq = [counts.get(x, 0) >= 3 and x >= 0 for x in ids]
    cand = defaultdict(list)
    i = 0
    while i < n:
        if not freq[i]:
            i += 1
            continue
        j = i
        while j < n and freq[j]:
            j += 1
        for L in range(2, min(MAX_BLOCK, j - i) + 1):
            for s in range(i, j - L + 1):
                cand[tuple(ids[s : s + L])].append(s)
        i = j
    best = None
    for key, pos in cand.items():
        if len(pos) < 3:
            continue
        L, last, occ = len(key), -1, []
        for p in pos:
            if p >= last:
                occ.append(p)
                last = p + L
        if len(occ) < 3:
            continue
        size = sum(len(texts[x]) + 1 for x in key)
        if sum(len(texts[x].strip()) for x in key) < 12:
            continue
        score = ((len(occ) - 1) * size - 120, -occ[0], -L)
        if score[0] > 0 and (best is None or score > best[0]):
            best = (score, key, occ)
    return (best[1], best[2]) if best else None


def _repeat_compress(text: str, ctx: Ctx) -> str:
    if _kind(ctx) in ("file_read", "diff") or not text or len(text) > MAX_CHARS:
        return text
    lines = text.split("\n")
    if len(lines) < 8 or len(lines) > MAX_LINES or any(BLOCK_ANY.match(x) for x in lines):
        return text
    blocks = _find_blocks(lines)
    start = {}
    for bi, (key, occ) in enumerate(blocks):
        for s in occ:
            start[s] = (bi, len(key))
    if sum(len(k) * len(o) for k, o in blocks) < 0.3 * len(lines):
        return text
    out, defined, i, n = [], set(), 0, len(lines)
    while i < n:
        if i not in start:
            out.append(lines[i])
            i += 1
            continue
        bi, L = start[i]
        c = 1
        while start.get(i + c * L, (None,))[0] == bi:
            c += 1
        name = f"R{bi + 1}"
        rest = c
        if bi not in defined:
            defined.add(bi)
            out.append(
                f"[block {name} ({L} lines): first copy below; later copies appear as [{name} ×n]]"
            )
            out.extend(lines[i : i + L])
            rest -= 1
        if rest:
            out.append(f"[{name} ×{rest}]")
        i += c * L
    res = "\n".join(out)
    return res if len(res) < len(text) else text


def repeat_inverse(compressed: str, ctx: Ctx) -> str:
    out, defs, lines, i = [], {}, compressed.split("\n"), 0
    while i < len(lines):
        m = BLOCK_DEF.match(lines[i])
        if m:
            L = int(m.group(2))
            blk = lines[i + 1 : i + 1 + L]
            defs[m.group(1)] = blk
            out.extend(blk)
            i += 1 + L
            continue
        m = BLOCK_REP.match(lines[i])
        if m and m.group(1) in defs:
            out.extend(defs[m.group(1)] * int(m.group(2)))
        else:
            out.append(lines[i])
        i += 1
    return "\n".join(out)


technique(
    "M3",
    "repeated multi-line blocks",
    lossless=True,
    inverse=repeat_inverse,
    note="deterministic greedy repeat discovery over lines (blocks of 2-60 lines, 3+ non-overlapping copies, "
    "up to 8 blocks); first copy stays in place, later copies become [Rn ×k]; fires only when repeats "
    "cover 30%+ of lines; unchanged if the text already contains marker-like lines",
)(_repeat_compress)

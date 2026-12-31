"""M1 layout cleanup and M4 repeated content (blocks within one output, lines of earlier outputs)."""

from __future__ import annotations

import itertools
import re
from collections import defaultdict

from .base import Ctx, technique
from .structured import COMPACTION_HEADERS

ANSI = re.compile(r"\x1b\[[0-9;:?<=>]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]")


def _kind(ctx: Ctx) -> str:
    # classify.py kinds use spaces ("file read"); the checks here were written with underscores
    return (ctx.kind or "").replace(" ", "_").replace("/", "_")


READ_CMD = re.compile(
    r"^\s*(?:cd [^;&|]*(?:&&|;)\s*)?(?:cat|head|tail|sed|nl|bat|less|more|awk|git\s+(?:diff|show|log\s+-p)|diff)\b"
)
MAX_CHARS = 600_000


def _drop_covered_states(line: str) -> str:
    """*line* without the carriage-return states a terminal would hide entirely, which are those
    that the next state is at least as long as. A closing "\\r" of a "\\r\\n" ending stays."""
    ending = "\r" if line.endswith("\r") else ""
    parts = [part for part in line.split("\r") if part]
    kept = [
        part
        for i, part in enumerate(parts)
        if not (i + 1 < len(parts) and len(parts[i + 1]) >= len(part))
    ]
    return "\r".join(kept) + ending


@technique(
    "M1",
    "layout cleanup",
    note="lossy: removes ANSI codes and the carriage-return states that a later state covers; "
    "whitespace and line endings are kept",
)
def layout_cleanup(text: str, ctx: Ctx) -> str:
    out = ANSI.sub("", text) if "\x1b" in text else text
    if "\r" in out:
        out = "\n".join(_drop_covered_states(x) if "\r" in x else x for x in out.split("\n"))
    return out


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


def cross_repeats(text: str, ctx: Ctx) -> str:
    """Runs of lines an earlier output holds become pointers to it, numbered from 1 in ctx.prior.
    Lines with error/fail keywords stay, except in file reads."""
    prior = ctx.prior[-40:] if ctx.prior else []
    # Do not reinterpret literal markers or generate pointers to other pointers.
    # The plugin must be able to restore a range verbatim when history shrinks.
    if not prior or not text or len(text) > MAX_CHARS or "[same " in text:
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
        kept = line in COMPACTION_HEADERS or (protect and PROTECT.search(line))
        cands = index.get(line) if _nontrivial(line) and not kept else None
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
                if k and (best is None or (nt, k) > best[:2]):
                    best = (nt, k, pi, ln)
        if best:
            _, k, pi, ln = best
            run = cur[i : i + k]
            cmd = _short(prior[pi].get("command", ""))
            where = f" ({cmd})" if cmd else ""
            marker = f"[same {k} lines as output #{base + pi + 1}{where}, lines {ln + 1}-{ln + k}]"
            if len("\n".join(run)) > len(marker):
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


def _header(name: str, length: int) -> str:
    return f"[block {name} ({length} lines): first copy below; later copies appear as [{name} ×n]]"


def _saving(size: int, length: int, occurrences: list) -> int:
    """Characters saved by writing a block once, after its header, and counting the later copies."""
    adjacent = [1]
    for previous, start in zip(occurrences, occurrences[1:]):
        if start == previous + length:
            adjacent[-1] += 1
        else:
            adjacent.append(1)
    adjacent[0] -= 1
    added = len(_header("R1", length)) + 1 + sum(len(f"[R1 ×{c}]") + 1 for c in adjacent if c)
    return (len(occurrences) - 1) * size - added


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
    freq = [counts.get(x, 0) >= 2 and x >= 0 for x in ids]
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
    total = list(itertools.accumulate((len(texts[x]) + 1 if x >= 0 else 0 for x in ids), initial=0))
    best = None
    for key, pos in cand.items():
        if len(pos) < 2:
            continue
        L, last, occ = len(key), -1, []
        for p in pos:
            if p >= last:
                occ.append(p)
                last = p + L
        if len(occ) < 2:
            continue
        size = total[occ[0] + L] - total[occ[0]]
        if best and (len(occ) - 1) * size <= best[0][0]:
            continue
        score = (_saving(size, L, occ), -occ[0], -L)
        if score[0] > 0 and (best is None or score > best[0]):
            best = (score, key, occ)
    return (best[1], best[2]) if best else None


def _repeat_compress(text: str, ctx: Ctx) -> str:
    if _kind(ctx) in ("file_read", "diff") or not text or len(text) > MAX_CHARS:
        return text
    lines = text.split("\n")
    if len(lines) > MAX_LINES or any(BLOCK_ANY.match(x) for x in lines):
        return text
    blocks = _find_blocks(lines)
    start = {}
    for bi, (key, occ) in enumerate(blocks):
        for s in occ:
            start[s] = (bi, len(key))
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
            out.append(_header(name, L))
            out.extend(lines[i : i + L])
            rest -= 1
        if rest:
            out.append(f"[{name} ×{rest}]")
        i += c * L
    return "\n".join(out)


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


@technique(
    "M4",
    "repeated content",
    note="folds blocks of 2-60 lines repeated within one output, then points runs of lines at the "
    "earlier output that holds them",
)
def repeated_content(text: str, ctx: Ctx) -> str:
    for step in (_repeat_compress, cross_repeats):
        out = step(text, ctx)
        if len(out) < len(text):
            text = out
    return text

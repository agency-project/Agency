"""OM7 run-output compaction, and M2 test and build output: compiler messages, stack traces, alike
failures and passing tests, applied in that order. All lossy, deterministic and text-only."""

from __future__ import annotations

import re

from .base import Ctx, technique
from .canonicalize import canonicalize_run
from .classify import _READ_TOOLS

MAX_CHARS = 600_000
MAX_LINE = 20_000
RUN_KINDS = {"test_run", "build_compile", "script_run", "lint_typecheck", "install"}
READ_CMD = re.compile(
    r"^(?:cat(?!\s*>)|head|tail|sed|nl|bat|less|more|awk|grep|egrep|rg|ag|git\s+(?:diff|show|log|grep)|diff|gofmt\s+-d|"
    r"ls(?!\s*=)|find|tree|vim|nano|view)\b"
)
CD_PREFIX = re.compile(
    r"^\s*(?:(?:cd|source|export|set|unset)\s[^;&|]*?\s*(?:&&|;)\s*|\w+=\S*\s+)+"
)
SEGMENT = re.compile(r"&&|\|\||;|\n")
QUOTED = re.compile(r"\"(?:\\.|[^\"\\])*\"|'[^']*'")
QUERY_CMD = re.compile(r"duckdb|\bselect\b", re.I)


def _kind(ctx: Ctx) -> str:
    return (ctx.kind or "").lower().replace(" ", "_").replace("/", "_")


def _core_cmd(command: str) -> str:
    return CD_PREFIX.sub("", command or "", count=1).strip()


def _is_read(ctx: Ctx) -> bool:
    """Any command in the && / ; chain (before a heredoc) starts as a file view, search, listing or query."""
    cmd = QUOTED.sub('""', (ctx.command or "").split("<<", 1)[0])
    if QUERY_CMD.search(cmd):
        return True
    return any(READ_CMD.match(_core_cmd(seg)) for seg in SEGMENT.split(cmd))


def _sane(text: str) -> bool:
    return 0 < len(text) <= MAX_CHARS and max(map(len, text.split("\n"))) <= MAX_LINE


def _is_run(ctx: Ctx) -> bool:
    return _kind(ctx) in RUN_KINDS and not _is_read(ctx)


# --- OM7 ---------------------------------------------------------------------------------------------------------


@technique(
    "OM7",
    "run-output compaction",
    note="Wraps agency canonicalize_run (repeated-shape blocks, head/tail and error lines kept, rest omitted) "
    "but only on run/test/build/script/lint/install kinds whose command is not a read or query. "
    "Drops middle lines of outputs over 60 lines or 4000 chars; ANSI codes and CR progress are cleaned.",
)
def run_output(text: str, ctx: Ctx) -> str:
    if not _is_run(ctx) or not _sane(text):
        return text
    out = canonicalize_run(text)[0]
    return out if "[... " in out and len(out) < len(text) else text


# --- test-report detection --------------------------------------------------------------------------------------

_STRONG = re.compile(
    "|".join(
        [
            r"^=+ (?:test session starts|.*\b(?:passed|failed|errors?|no tests ran|skipped|deselected)\b.*) =+$",
            r"^\d+ (?:passed|failed|skipped|errors?)\b.* in [\d.]+s",
            r"^Ran \d+ tests? in [\d.]+s",
            r"^Tests:\s+.*\btotal\b|^Test Suites:\s",
            r"^\s+\d+ (?:passing|failing)\b",
            r"^(?:ok|FAIL)\s+\S+\s+(?:[\d.]+s|\(cached\)|\[no test files\])",
            r"^\s*--- (?:FAIL|PASS): \S+ \(",
            r"^=== RUN\s+\S+",
            r"^(?:\[\w+\] )?Tests run: \d+, Failures: \d+",
            r"^test result: (?:ok|FAILED)\.|^running \d+ tests?$",
            r"^(?:FAILED|ERROR|PASSED) \S+\.py::\S+|^\S+\.py::\S+ (?:PASSED|FAILED|ERROR|SKIPPED)",
        ]
    ),
    re.M,
)


def looks_like_test_report(text: str) -> bool:
    return bool(_STRONG.search(text))


# --- passing tests ---------------------------------------------------------------------------------------------------------

_PASS_LINE = re.compile(
    "|".join(
        [
            r"^\S+\.py [.sxX]+(?:\s+\[\s*\d+%\])?$",
            r"^[.sxX]+(?:\s+\[\s*\d+%\])?$",
            r"^(?:PASSED )?\S+\.py::\S+(?: PASSED)?(?: +\[\s*\d+%\])?$",
            r"^.*\.\.\. ok$",
            r"^=== (?:RUN|PAUSE|CONT|NAME)\s",
            r"^\s*--- PASS: ",
            r"^\s*[✓✔√] ",
            r"^PASS \S+(?: \([\d.]+ ?m?s\))?$",
        ]
    )
)
_PASSED_ITEM = re.compile(r"^(?:PASSED )?\S+\.py::\S+(?: PASSED)?(?: +\[\s*\d+%\])?$")
_MVN_RUN = re.compile(r"^(?:\[INFO\] )?Running \S+$")
_MVN_OK = re.compile(
    r"^(?:\[\w+\] )?Tests run: \d+, Failures: 0, Errors: 0, Skipped: \d+, Time elapsed: [\d.]+ ?s(?:ec)?(?: - in \S+)?$"
)


def _droppable(line: str) -> bool:
    if not _PASS_LINE.match(line):
        return False
    if "::" in line and not (
        line.startswith("PASSED ")
        or line.rstrip().endswith("PASSED")
        or re.search(r"PASSED +\[", line)
    ):
        return False
    return True


def _passing_tests(text: str) -> str:
    if not looks_like_test_report(text):
        return text
    lines = text.split("\n")
    n = len(lines)
    drop = [False] * n
    for i, line in enumerate(lines):
        if _MVN_RUN.match(line) and i + 1 < n and _MVN_OK.match(lines[i + 1]):
            drop[i] = drop[i + 1] = True
        elif _MVN_OK.match(line) or _droppable(line):
            drop[i] = True
    out, i, dropped = [], 0, 0
    while i < n:
        j = i
        while drop[i] and j < n and drop[j]:
            j += 1
        if j - i >= 3:
            out.append(f"[{j - i} passing-test lines omitted]")
            dropped += j - i
            i = j
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out) if dropped else text


# --- alike failures ---------------------------------------------------------------------------------------------------------

_PY_HDR = re.compile(r"^_{2,} (.+?) _{2,}$")
_SECTION = re.compile(r"^={3,} .* ={3,}$")
_UT_SEP = re.compile(r"^={60,}$")
_UT_HDR = re.compile(r"^(?:FAIL|ERROR): (.+)$")
_UT_DASH = re.compile(r"^-{60,}$")
_GO_HDR = re.compile(r"^--- FAIL: (\S+)")
_JEST_HDR = re.compile(r"^\s*● (?!Console\b)(.+)$")
_JEST_END = re.compile(
    r"^(?:Test Suites|Tests|Snapshots|Time):|^(?:PASS|FAIL) \S|^Summary of all failing|^-{5,}\|"
)
_JU_HDR = re.compile(
    r"^\s*(?:\[ERROR\]\s+)?(\S+?)(?:\(([\w.$]+)\))?\s+Time elapsed: [\d.]+ ?s(?:ec)?\s*<<<\s*(?:FAILURE|ERROR)!"
)
_JU_END = re.compile(r"^\[(?:INFO|ERROR|WARNING)\]|^Results\b|^Tests run:")
_MOCHA_HDR = re.compile(r"^  (\d+)\) (.+)$")
_LOCATION = re.compile(r"(?<![\w.\-/])[\w.\-/]*[\w\-]\.[A-Za-z]\w*:\d+(?=:)")
_HEX = re.compile(r"\b0x[0-9a-fA-F]+\b")
_ID = re.compile(
    r"\b(?=[0-9a-f]*\d)[0-9a-f]{8,}\b|\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"
)
_PATH = re.compile(r"(?:[A-Za-z]:)?(?:/[\w.@+\-]+){2,}")
_NUM = re.compile(r"\d+")


def _mask(s: str) -> str:
    s = _HEX.sub("0x#", s)
    s = _ID.sub("<id>", s)
    s = _PATH.sub("<path>", s)
    return _NUM.sub("#", s)


def _pytest_blocks(lines):
    res, starts = [], []
    sect = [i for i, l in enumerate(lines) if _SECTION.match(l)]
    in_fail = False
    for i, l in enumerate(lines):
        if _SECTION.match(l):
            in_fail = bool(re.search(r"\b(?:FAILURES|ERRORS)\b", l))
        elif in_fail and _PY_HDR.match(l):
            starts.append(i)
    for k, s in enumerate(starts):
        nxt = starts[k + 1] if k + 1 < len(starts) else len(lines)
        end = min([e for e in sect if e > s] + [nxt])
        res.append((s, end, _PY_HDR.match(lines[s]).group(1), s + 1))
    return res


def _unittest_blocks(lines):
    res, n = [], len(lines)
    i = 0
    while i < n - 2:
        m = _UT_HDR.match(lines[i + 1]) if _UT_SEP.match(lines[i]) else None
        if m and _UT_DASH.match(lines[i + 2]):
            j = i + 3
            while (
                j < n
                and not _UT_SEP.match(lines[j])
                and not (_UT_DASH.match(lines[j]) and j + 1 < n and lines[j + 1].startswith("Ran "))
            ):
                j += 1
            res.append((i, j, m.group(1), i + 3))
            i = j
        else:
            i += 1
    return res


def _go_blocks(lines):
    res, i, n, floor = [], 0, len(lines), 0
    while i < n:
        m = _GO_HDR.match(lines[i])
        if not m:
            i += 1
            continue
        j = i + 1
        while j < n and lines[j][:1] in (" ", "\t"):
            j += 1
        run = f"=== RUN   {m.group(1)}"
        start = i
        for k in range(i - 1, floor - 1, -1):
            if lines[k].rstrip() == run or lines[k].startswith(run + " "):
                start = k
                break
            if lines[k].startswith("--- "):
                break
        res.append((start, j, m.group(1), start + 1 if start < i else i + 1))
        floor = i = j
    return res


def _jest_blocks(lines):
    heads = [i for i, l in enumerate(lines) if _JEST_HDR.match(l)]
    res = []
    for k, s in enumerate(heads):
        e = heads[k + 1] if k + 1 < len(heads) else len(lines)
        for j in range(s + 1, e):
            if _JEST_END.match(lines[j]):
                e = j
                break
        res.append((s, e, _JEST_HDR.match(lines[s]).group(1).strip(), s + 1))
    return res


def _junit_blocks(lines):
    res, n, i = [], len(lines), 0
    while i < n:
        m = _JU_HDR.match(lines[i])
        if m:
            j = i + 1
            while (
                j < n
                and lines[j].strip()
                and not _JU_END.match(lines[j])
                and not _JU_HDR.match(lines[j])
            ):
                j += 1
            res.append((i, j, m.group(1), i + 1))
            i = j
        else:
            i += 1
    return res


def _mocha_blocks(lines):
    start = next((i for i, l in enumerate(lines) if re.match(r"^\s+\d+ failing\b", l)), None)
    if start is None:
        return []
    heads = [i for i in range(start, len(lines)) if _MOCHA_HDR.match(lines[i])]
    res = []
    for k, s in enumerate(heads):
        e = heads[k + 1] if k + 1 < len(heads) else len(lines)
        for j in range(s + 1, e):
            if lines[j] and lines[j][0] not in (" ", "\t"):
                e = j
                break
        res.append((s, e, _MOCHA_HDR.match(lines[s]).group(2).strip(), s + 1))
    return res


_SPLITTERS = (
    _pytest_blocks,
    _unittest_blocks,
    _go_blocks,
    _jest_blocks,
    _junit_blocks,
    _mocha_blocks,
)


def _crash_location_and_errors(body: list) -> "tuple[str | None, list[str]]":
    """Where a failure was raised (the last ``path:line:`` of its block) and its error lines: the
    ``E`` lines, or else the lines that name that location."""
    location = None
    for line in body:
        for found in _LOCATION.findall(line):
            location = found
    errors = [line.strip() for line in body if re.match(r"^\s*E\s", line)]
    if not errors and location:
        errors = [line.strip() for line in body if f"{location}:" in line]
    return location, errors


def _alike_failures(text: str) -> str:
    """Failures raised at one crash location with the same error lines, numbers aside, keep the
    first block; each other one is listed by name, with its error lines where they differ."""
    if not looks_like_test_report(text):
        return text
    lines = text.split("\n")
    blocks = []
    for splitter in _SPLITTERS:
        blocks = splitter(lines)
        if len(blocks) >= 2:
            break
    if len(blocks) < 2 or len({block[2] for block in blocks}) < len(blocks):
        return text
    groups: dict = {}
    for index, (_start, end, _name, body_start) in enumerate(blocks):
        body = [line for line in lines[body_start:end] if not _GO_HDR.match(line)]
        location, errors = _crash_location_and_errors(body)
        key = index if location is None else (location, tuple(_mask(line) for line in errors))
        groups.setdefault(key, []).append((index, location, errors))
    drop, notes = set(), {}
    for members in groups.values():
        if len(members) < 2:
            continue
        first, location, first_errors = members[0]
        note = [f"[+{len(members) - 1} more failures at {location} with a similar error]"]
        for index, _location, errors in members[1:]:
            start, end, name, _body_start = blocks[index]
            note.append(name if errors == first_errors else f"{name}: " + "\n    ".join(errors))
            drop.update(range(start, end))
        notes[blocks[first][1]] = note
    if not drop:
        return text
    out = []
    for i, line in enumerate(lines):
        out.extend(notes.get(i, ()))
        if i not in drop:
            out.append(line)
    out.extend(notes.get(len(lines), ()))
    return "\n".join(out)


# --- compiler messages --------------------------------------------------------------------------------------------------------

_GCC = re.compile(
    r"^(?P<file>[^\s:][^:]*?):(?P<line>\d+):(?:(?P<col>\d+):)?\s*(?P<sev>fatal error|error|warning|note)\s*:\s*(?P<msg>.*)$"
)
_TSC1 = re.compile(
    r"^(?P<file>.+?)\((?P<line>\d+),(?P<col>\d+)\): (?P<sev>error|warning) (?P<msg>TS\d+:.*)$"
)
_TSC2 = re.compile(
    r"^(?P<file>[^\s:]+):(?P<line>\d+):(?P<col>\d+) - (?P<sev>error|warning) (?P<msg>TS\d+: .*)$"
)
_GOB = re.compile(r"^(?P<file>\S+\.go):(?P<line>\d+):(?P<col>\d+): (?P<msg>.*)$")
_RUSTC = re.compile(r"^(?P<sev>error|warning)(?:\[\w+\])?: (?P<msg>.*)$")
_RUST_SUM = re.compile(
    r"^(?:aborting due to|could not compile|Could not compile|build failed|\d+ warnings? emitted|\d+ previous errors?)",
    re.I,
)
_RUST_LOC = re.compile(r"^\s*--> (?P<file>[^:]+):(?P<line>\d+):\d+")
_PRE = re.compile(
    r"^(?:In file included from |\s+from \S+:\d+|\S[^:]*: In (?:instantiation|function|member function|constructor|destructor|"
    r"static member function|lambda|substitution)|In (?:instantiation|function)|\S[^:]*:\d+(?::\d+)?:\s+(?:recursively )?required from)"
)
_SRC_LINE = re.compile(r"^\d+ \|")
_COUNT_LINE = re.compile(r"\b\d+ (?:errors?|warnings?)\b|Found \d+ errors?|aborting due to", re.I)
_NOTE_RS = re.compile(r"^\s*= (?:note|help):")
MAX_ATTACH = 10


class _Entry:
    __slots__ = ("sev", "loc", "msg", "head", "body", "pre", "notes", "dups", "rust")

    def __init__(self, sev, loc, msg, head, rust=False):
        self.sev, self.loc, self.msg, self.head = sev, loc, msg, head
        self.body, self.pre, self.notes, self.dups, self.rust = [], [], [], 0, rust


def _parse_header(line):
    for rx in (_GCC, _TSC1, _TSC2):
        m = rx.match(line)
        if m:
            return m["sev"].replace("fatal error", "error"), (m["file"], m["line"]), m["msg"]
    m = _GOB.match(line)
    if m and not line.startswith("vet:"):
        sev = "warning" if m["msg"].startswith("warning") else "error"
        return sev, (m["file"], m["line"]), m["msg"]
    return None


def _body_line(line):
    return bool(line) and (line[0] in " \t|^~" or _SRC_LINE.match(line)) and not _PRE.match(line)


def _parse_diag(lines):
    items, pre, i, n = [], [], 0, len(lines)
    last = None
    while i < n:
        line = lines[i]
        h = _parse_header(line)
        if h is None and _PRE.match(line):
            pre.append(line)
            i += 1
            continue
        rust = False
        if h is None:
            m = _RUSTC.match(line)
            if m and not _RUST_SUM.match(m["msg"]):
                loc = _RUST_LOC.match(lines[i + 1]) if i + 1 < n else None
                loc = loc or (_RUST_LOC.match(lines[i + 2]) if i + 2 < n else None)
                if loc:
                    h, rust = (m["sev"], (loc["file"], loc["line"]), m["msg"]), True
        if h is None:
            items.extend(pre)
            pre = []
            items.append(line)
            last = None
            i += 1
            continue
        sev, loc, msg = h
        j = i + 1
        if rust:
            while j < n and lines[j].strip() and not _RUSTC.match(lines[j]):
                j += 1
        else:
            while j < n and _body_line(lines[j]) and _parse_header(lines[j]) is None:
                j += 1
        if sev == "note" and last is not None and not pre:
            last.notes.append(lines[i:j])
            i = j
            continue
        e = _Entry(sev, loc, msg, line, rust)
        e.pre, pre = pre, []
        e.body = lines[i + 1 : j]
        items.append(e)
        last = e
        i = j
    items.extend(pre)
    return items


def _render_entry(e, prev_pre):
    out = []
    pre = e.pre
    if pre:
        if prev_pre is not None and pre == prev_pre and any("instantiation" in l for l in pre):
            out.append('[same "In instantiation of" chain as the previous diagnostic]')
        elif len(pre) > MAX_ATTACH:
            out += (
                pre[: MAX_ATTACH // 2]
                + [f"[{len(pre) - MAX_ATTACH} backtrace lines omitted]"]
                + pre[-(MAX_ATTACH // 2) :]
            )
        else:
            out += pre
    out.append(e.head)
    body = e.body
    if e.rust:
        keep, k = [], 0
        for l in body:
            if _NOTE_RS.match(l):
                k += 1
                if k > MAX_ATTACH:
                    continue
            keep.append(l)
        if k > MAX_ATTACH:
            keep.append(f"  = [{k - MAX_ATTACH} more notes omitted]")
        body = keep
    out += body
    for note in e.notes[:MAX_ATTACH]:
        out += note
    if len(e.notes) > MAX_ATTACH:
        out.append(f"[{len(e.notes) - MAX_ATTACH} more notes omitted]")
    if e.dups:
        out.append(f"[identical diagnostic repeated {e.dups} more time{'s' if e.dups > 1 else ''}]")
    return out


def _compiler_messages(text: str) -> str:
    if "\n" not in text:
        return text
    lines = text.split("\n")
    items = _parse_diag(lines)
    entries = [x for x in items if isinstance(x, _Entry)]
    if len(entries) < 2 and not any(
        len(e.notes) > MAX_ATTACH or len(e.pre) > MAX_ATTACH for e in entries
    ):
        return text
    first, seen, dropped = {}, {}, set()
    for e in entries:
        exact = (e.sev, e.loc, e.msg)
        if exact in seen:
            seen[exact].dups += 1
            dropped.add(id(e))
        else:
            seen[exact] = e
            if e.sev == "error" and e.loc in first:
                e.body = [line for line in e.body if e.rust and _RUST_LOC.match(line)]
            elif e.sev == "error":
                first[e.loc] = e
    out, prev_pre = [], None
    for x in items:
        if isinstance(x, _Entry):
            if id(x) in dropped:
                continue
            out += _render_entry(x, prev_pre)
            prev_pre = x.pre or None
        else:
            out.append(x)
    res = "\n".join(out)
    if res == text:
        return text
    if not _COUNT_LINE.search(text):
        ne = sum(e.sev == "error" for e in entries)
        nw = sum(e.sev == "warning" for e in entries)
        res += f"\n[diagnostic count before compaction: {ne} errors, {nw} warnings]"
    return res if len(res) < len(text) else text


# --- stack traces --------------------------------------------------------------------------------------------------------

TOP_N = 6
_PY_FRAME = re.compile(r'^  File "([^"]*)", line (\d+)(?:, in (.*))?$')
_PY_LIB = re.compile(r"/lib(?:64)?/python|site-packages|dist-packages|^<frozen |/usr/lib/|\.egg/")
_AT = re.compile(r"^(\s+)at\s+\S")
_JAVA_LIB = re.compile(
    r"^\s+at\s+(?:[\w.]+/)?(?:java|javax|jdk|sun|com\.sun|kotlin|kotlinx|scala|android|org\.junit|org\.testng|org\.apache\.(?:maven|tools\.ant)|"
    r"org\.gradle|org\.springframework\.test)\."
)
_NODE_LIB = re.compile(
    r"node_modules|\(?node:|\binternal/|\(native\)|<anonymous>\)?$|^\s+at (?:async )?(?:Module|Object\.Module)\._|\bprocess\.processTicks"
)
_GO_GR = re.compile(r"^goroutine \d+ \[.*\]:$")
_GO_LIBFN = re.compile(
    r"^(?:runtime|testing|reflect|sync|net/http|os/signal|os|syscall|internal/\S+)[./(]|^panic\(|^created by (?:runtime|testing)\."
)
_GO_LIBFILE = re.compile(r"/usr/local/go/|/usr/lib/go|/go/src/|/pkg/mod/|^\s+\S*/runtime/")


def _collapse(keys, is_lib):
    """Items for a frame list: ('f', i) or ('rep', first_i, period, total, lib) for runs repeating >= 3 times."""
    items, i, n = [], 0, len(keys)
    while i < n:
        for p in (1, 2, 3, 4):
            if i + 2 * p > n or keys[i : i + p] != keys[i + p : i + 2 * p]:
                continue
            r = 2
            while i + (r + 1) * p <= n and keys[i + r * p : i + (r + 1) * p] == keys[i : i + p]:
                r += 1
            if r >= 3:
                items.append(("rep", i, p, r, all(is_lib[i : i + p])))
                i += r * p
                break
        else:
            items.append(("f", i))
            i += 1
    return items


def _filter_frames(keys, is_lib, innermost_last, render, marker_indent):
    """Frames -> output lines: skip library frames, keep TOP_N user frames, collapse recursion."""
    items = _collapse(keys, is_lib)
    lib = [it[0] == "rep" and it[4] or it[0] == "f" and is_lib[it[1]] for it in items]
    user_idx = [k for k, l in enumerate(lib) if not l]
    keep_user = set(user_idx[-TOP_N:] if innermost_last else user_idx[:TOP_N])
    if not user_idx:
        keep_user = set(range(len(items))[-2:] if innermost_last else range(len(items))[:2])
        lib = [False if k in keep_user else l for k, l in enumerate(lib)]
    out, pl, pu, held = [], 0, 0, []

    def flush():
        nonlocal pl, pu, held
        if pl == 1 and not pu and held[0][0] == "f":
            out.extend(render(held[0][1]))
        elif pl:
            out.append(f"{marker_indent}[{pl} library frames skipped]")
        if pu:
            out.append(f"{marker_indent}[{pu} more frames skipped]")
        pl = pu = 0
        held = []

    for k, it in enumerate(items):
        size = it[3] * it[2] if it[0] == "rep" else 1
        if lib[k]:
            pl += size
            held.append(it)
        elif k not in keep_user:
            pu += size
        else:
            flush()
            if it[0] == "rep":
                names = "; ".join(keys[it[1] : it[1] + it[2]])
                out.append(f"{marker_indent}[frame {names} repeated {it[3]} times]")
            else:
                out.extend(render(it[1]))
    flush()
    return out


def _py_tracebacks(lines):
    out, i, n, changed = [], 0, len(lines), False
    while i < n:
        if lines[i].startswith("Traceback (most recent call last):"):
            j, frames = i + 1, []
            while j < n and _PY_FRAME.match(lines[j]):
                k = j + 1
                while k < n and (lines[k].startswith("    ") or lines[k].startswith("  [")):
                    k += 1
                frames.append(lines[j:k])
                j = k
            if frames:
                keys = [f[0].strip() for f in frames]
                lib = [bool(_PY_LIB.search(_PY_FRAME.match(f[0]).group(1))) for f in frames]
                new = _filter_frames(keys, lib, True, lambda ix: frames[ix], "  ")
                flat = [l for f in frames for l in f]
                out.append(lines[i])
                out.extend(new)
                changed |= new != flat
                i = j
                continue
        out.append(lines[i])
        i += 1
    return out, changed


def _at_blocks(lines):
    out, i, n, changed = [], 0, len(lines), False
    while i < n:
        m = _AT.match(lines[i])
        if not m:
            out.append(lines[i])
            i += 1
            continue
        j = i
        while j < n and _AT.match(lines[j]):
            j += 1
        blk = lines[i:j]
        is_lib = [bool(_JAVA_LIB.match(l) or _NODE_LIB.search(l)) for l in blk]
        keys = [l.strip()[3:] for l in blk]
        new = _filter_frames(keys, is_lib, False, lambda ix: [blk[ix]], m.group(1))
        changed |= new != blk
        out.extend(new)
        i = j
    return out, changed


def _go_goroutines(lines):
    out, i, n, changed = [], 0, len(lines), False
    while i < n:
        out.append(lines[i])
        if not _GO_GR.match(lines[i]):
            i += 1
            continue
        i += 1
        frames = []
        while (
            i + 1 < n
            and lines[i]
            and lines[i][0] not in " \t"
            and lines[i + 1].startswith("\t")
            and not lines[i].startswith("...")
        ):
            frames.append((lines[i], lines[i + 1]))
            i += 2
        if frames:
            keys = [
                re.sub(r"\(.*$", "", f) + " " + re.sub(r" \+0x[0-9a-f]+$", "", s.strip())
                for f, s in frames
            ]
            lib = [bool(_GO_LIBFN.match(f) or _GO_LIBFILE.search(s)) for f, s in frames]
            new = _filter_frames(keys, lib, False, lambda ix: list(frames[ix]), "")
            changed |= new != [l for f in frames for l in f]
            out.extend(new)
    return out, changed


def _stack_traces(text: str) -> str:
    if (
        "Traceback (most" not in text
        and "goroutine " not in text
        and not re.search(r"^\s+at \S", text, re.M)
    ):
        return text
    lines, changed = text.split("\n"), False
    for fn in (_py_tracebacks, _at_blocks, _go_goroutines):
        lines, c = fn(lines)
        changed |= c
    out = "\n".join(lines)
    return out if changed and len(out) < len(text) else text


# --- M2 ---------------------------------------------------------------------------------------------------------

_LOG_FILE = re.compile(r"\.(?:log|out|txt)\b")
_ONE_FILE_VIEW = re.compile(r"^(?:cat|head|tail|nl|less|more|bat|view|sed -n)\b[^<>|;&\n]*$")


def _is_file_content(ctx: Ctx) -> bool:
    """Whether the output is the content of one file that is not a log."""
    command = (ctx.command or "").strip()
    if _LOG_FILE.search(command):
        return False
    return (ctx.tool or "").lower() in _READ_TOOLS or bool(_ONE_FILE_VIEW.match(command))


@technique(
    "M2",
    "test and build output",
    note="lossy: counts repeated compiler messages, skips library stack frames, merges failures "
    "raised at one location and drops passing-test lines",
)
def test_and_build_output(text: str, ctx: Ctx) -> str:
    if _is_file_content(ctx):
        return text
    for step in (_compiler_messages, _stack_traces, _alike_failures, _passing_tests):
        out = step(text)
        if len(out) < len(text):
            text = out
    return text

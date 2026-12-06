"""M7 run-output compaction, M8 test-summary compactor, M9 failure clustering, M10 diff against last passing run,
M11 compiler diagnostics, M12 stack-trace filtering. All lossy, deterministic and text-only."""

from __future__ import annotations

import re

from .base import Ctx, technique
from .canonicalize import canonicalize_run

MAX_CHARS = 600_000
MAX_LINE = 20_000
RUN_KINDS = {"test_run", "build_compile", "script_run", "lint_typecheck", "install"}
LOG_KINDS = RUN_KINDS | {"other_shell", "stack_trace", "other_tool", ""}
READ_CMD = re.compile(
    r"^(?:cat(?!\s*>)|head|tail|sed|nl|bat|less|more|awk|grep|egrep|rg|ag|git\s+(?:diff|show|log|grep)|diff|gofmt\s+-d|"
    r"ls(?!\s*=)|find|tree|vim|nano|view)\b"
)
CD_PREFIX = re.compile(
    r"^\s*(?:(?:cd|source|export|set|unset)\s[^;&|]*?\s*(?:&&|;)\s*|\w+=\S*\s+)+"
)
SEGMENT = re.compile(r"&&|\|\||;|\n")
QUOTED = re.compile(r"\"(?:\\.|[^\"\\])*\"|'[^']*'")
LOG_TARGET = re.compile(r"\.(?:log|out|txt)\b|stderr|stdout")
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


def _is_log(ctx: Ctx, logs_ok: bool = False) -> bool:
    """The output of running something, not the content of a file, search or listing (logs count if logs_ok)."""
    if _kind(ctx) not in LOG_KINDS:
        return False
    return not _is_read(ctx) or (logs_ok and bool(LOG_TARGET.search(ctx.command or "")))


def _is_run(ctx: Ctx) -> bool:
    return _kind(ctx) in RUN_KINDS and not _is_read(ctx)


# --- M7 ---------------------------------------------------------------------------------------------------------


@technique(
    "M7",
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


# --- M8 ---------------------------------------------------------------------------------------------------------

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


@technique(
    "M8",
    "test-summary compactor",
    note="Fires only when the output has a test-runner report (pytest, unittest, jest/mocha, go test, JUnit, cargo). "
    "Drops only passing-test lines (progress dots, PASSED/ok/check-mark lines, go === RUN, passing JUnit classes) "
    "behind a count marker; failures, tracebacks and every summary line are kept verbatim.",
)
def test_summary(text: str, ctx: Ctx) -> str:
    if not _is_log(ctx) or not _sane(text) or not looks_like_test_report(text):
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


# --- M9 ---------------------------------------------------------------------------------------------------------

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
_FINAL = re.compile(r"\b\w*(?:Error|Exception|Failure)\b|assert|panic|[Ee]xpect|FAIL|Timeout")
_HEX = re.compile(r"\b0x[0-9a-fA-F]+\b")
_ID = re.compile(
    r"\b(?=[0-9a-f]*\d)[0-9a-f]{8,}\b|\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"
)
_PATH = re.compile(r"(?:[A-Za-z]:)?(?:/[\w.@+\-]+){2,}")
_NUM = re.compile(r"\d+")
_WORD = re.compile(r"\w+|[^\w\s]")
MAX_NAMES = 25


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


def _final_line(body):
    nz = [l.strip() for l in body if l.strip()]
    e_lines = [l for l in nz if re.match(r"^E\s", l)]
    if e_lines:
        return e_lines[-1]
    for l in reversed(nz):
        if _FINAL.search(l):
            return l
    return nz[-1] if nz else ""


def _shingles(body, name=""):
    text = "\n".join(body)
    base = re.split(r"[\[( ]", name, 1)[0].rsplit("/", 1)[-1]
    if len(base) > 3:
        text = text.replace(base, "<T>")
    words = _WORD.findall(_mask(text))
    if len(words) < 3:
        return frozenset([tuple(words)])
    return frozenset(tuple(words[i : i + 3]) for i in range(len(words) - 2))


def _jaccard(a, b):
    return len(a & b) / len(a | b) if a or b else 1.0


def cluster_blocks(blocks, lines):
    """Group (start, end, name, body_start) blocks into clusters of near-identical failures; returns lists of block indices."""
    info = []
    for s, e, name, bs in blocks:
        body = [l for l in lines[bs:e] if not _GO_HDR.match(l)]
        if not any(l.strip() for l in body):
            info.append((f"\x00{len(info)}", frozenset()))
            continue
        base = re.split(r"[\[( ]", name, 1)[0].rsplit("/", 1)[-1]
        fin = _final_line(body)
        info.append(
            (_mask(fin.replace(base, "<T>") if len(base) > 3 else fin), _shingles(body, name))
        )
    clusters, reps = [], []

    for i, (fin, sh) in enumerate(info):
        placed = False
        for c, r in zip(clusters, reps):
            if info[r][0] != fin:
                continue
            if sh == info[r][1] or (_jaccard(sh, info[r][1]) >= 0.8):
                c.append(i)
                placed = True
                break
        if not placed:
            clusters.append([i])
            reps.append(i)
    return clusters


@technique(
    "M9",
    "failure-block clustering",
    note="Splits pytest/unittest/go/jest/mocha/JUnit failure blocks, clusters blocks with the same masked final "
    "exception line and word-3-shingle Jaccard >= 0.8 (exact), keeps one example "
    "and lists the other test names. Loses the bodies of the other cluster members (numbers, paths, ids masked "
    "when comparing, so differing values in an assertion message can be merged).",
)
def failure_clusters(text: str, ctx: Ctx) -> str:
    if not _is_log(ctx) or not _sane(text) or not looks_like_test_report(text):
        return text
    lines = text.split("\n")
    blocks = []
    for sp in _SPLITTERS:
        blocks = sp(lines)
        if len(blocks) >= 2:
            break
    if len(blocks) < 2 or len({b[2] for b in blocks}) < len(blocks) or len(blocks) > 2000:
        return text
    clusters = cluster_blocks(blocks, lines)
    drop, notes = set(), {}
    for c in clusters:
        if len(c) < 2:
            continue
        names = [blocks[i][2] for i in c[1:]]
        shown = ", ".join(names[:MAX_NAMES]) + (
            f", ... (+{len(names) - MAX_NAMES} more)" if len(names) > MAX_NAMES else ""
        )
        notes[blocks[c[0]][1]] = f"[+{len(names)} more failures with the same traceback: {shown}]"
        for i in c[1:]:
            drop.update(range(blocks[i][0], blocks[i][1]))
    if not drop:
        return text
    out = []
    for i, l in enumerate(lines):
        if i in notes:
            out.append(notes[i])
        if i not in drop:
            out.append(l)
    if len(lines) in notes:
        out.append(notes[len(lines)])
    return "\n".join(out)


# --- M10 --------------------------------------------------------------------------------------------------------

_TAIL_HEAD = re.compile(r"\s*\|\s*(?:tail|head)\b[^|;&]*$")
_REDIR = re.compile(r"\s*2>&1")
_ZERO = re.compile(
    r"\b0 (?:failed|failures?|errors?)\b|\b(?:failures|errors|failed)[=:] ?0\b|\bno (?:errors|failures)\b|Errors: 0|Failures: 0",
    re.I,
)
_BAD = re.compile(
    r"\b(?:FAIL(?:ED|URES?)?|ERROR|Error|Traceback|Exception|panic|fatal|Segmentation|AssertionError|Killed)\b|✕|✗|\berror:|"
    r"\b[1-9]\d* (?:failed|failures?|errors?)\b|timed out|command not found|No such file",
    re.I,
)
_EXIT = re.compile(r"<returncode>(\d+)|[Ee]xit code:? (\d+)|\"exit_code\": (\d+)|exit status (\d+)")
_KEEP_CASE = re.compile(
    r"FAIL|ERROR|Error|Exception|Traceback|panic|✕|✗|error:|fatal|^\s*(?:E|>)\s"
)
_KEEP_COUNT = re.compile(
    r"\d+\s+(?:passed|failed|failures?|errors?|warnings?|skipped|tests?|passing|failing|deselected)\b|"
    r"\b(?:passed|failed|failures|errors|warnings|skipped|total)\s*[:=]\s*\d+|Tests run:|OK \(|\bexit|return ?code|^Ran \d+",
    re.I,
)
_WRAP = re.compile(
    r"^</?(?:output|returncode|exception|stdout|stderr)\b|^\[(?:stdout|stderr|metadata)\]"
)
_TS = re.compile(
    r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:[.,]\d+)?(?:Z|[+-]\d\d:?\d\d)?|\b\d\d:\d\d:\d\d(?:[.,]\d+)?\b"
)
_HASH = re.compile(r"\b[0-9a-f]{7,64}\b")
HEADER_LINES = 2
MIN_RUN = 3


def normalize_command(command: str) -> str:
    c = _core_cmd(command)
    while True:
        c2 = _TAIL_HEAD.sub("", c)
        if c2 == c:
            break
        c = c2
    return re.sub(r"\s+", " ", _REDIR.sub("", c)).strip()


def is_passing(text: str) -> bool:
    """No failure/error marker (zero-count phrases such as '0 failed' ignored) and no non-zero exit code shown."""
    for m in _EXIT.finditer(text):
        if int(next(g for g in m.groups() if g is not None)) != 0:
            return False
    return not _BAD.search(_ZERO.sub("", text))


def find_baseline(ctx: Ctx):
    """Most recent earlier output of the same normalized command that passes, or None."""
    key = normalize_command(ctx.command)
    if not key:
        return None
    for p in reversed(ctx.prior or []):
        if normalize_command(p.get("command", "")) == key and is_passing(p.get("text", "")):
            return p["text"]
    return None


def _mask_line(line: str) -> str:
    s = _TS.sub("<ts>", line.strip())
    s = _HEX.sub("0x#", s)
    s = _HASH.sub(
        lambda m: (
            "<h>" if re.search(r"\d", m.group()) and re.search(r"[a-f]", m.group()) else m.group()
        ),
        s,
    )
    return _NUM.sub("#", _PATH.sub("<path>", s))


@technique(
    "M10",
    "diff against last passing run",
    note="Needs an earlier output of the same normalized command in ctx.prior. 'Passing' = no failure/error marker "
    "(zero-count phrases ignored) and no non-zero exit code (<returncode>, Exit code, exit_code). Drops current "
    "lines whose masked text (numbers, hashes, addresses, paths, timestamps) occurs in the baseline, never lines "
    "with failure markers or counts; keeps 2 header lines. Often no baseline offline.",
)
def diff_last_pass(text: str, ctx: Ctx) -> str:
    if not _is_run(ctx) or not _sane(text):
        return text
    base = find_baseline(ctx)
    if base is None:
        return text
    seen = {_mask_line(l) for l in base.split("\n") if l.strip()}
    lines = text.split("\n")
    cand = []
    for i, l in enumerate(lines):
        if not l.strip():
            cand.append(None)
        elif i < HEADER_LINES or _WRAP.match(l) or _KEEP_CASE.search(l) or _KEEP_COUNT.search(l):
            cand.append(False)
        else:
            cand.append(_mask_line(l) in seen)
    out, i, n, dropped = [], 0, len(lines), 0
    while i < n:
        if cand[i]:
            j = i
            while j < n and cand[j] is not False:
                j += 1
            end = j
            while end > i and cand[end - 1] is None:
                end -= 1
            if sum(1 for k in range(i, end) if cand[k]) >= MIN_RUN:
                out.append(f"[{end - i} lines identical to the last passing run of this command]")
                dropped += end - i
                i = end
                continue
        out.append(lines[i])
        i += 1
    return "\n".join(out) if dropped else text


# --- M11 --------------------------------------------------------------------------------------------------------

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
    __slots__ = ("sev", "loc", "msg", "head", "body", "pre", "notes", "extra", "dups", "rust")

    def __init__(self, sev, loc, msg, head, rust=False):
        self.sev, self.loc, self.msg, self.head = sev, loc, msg, head
        self.body, self.pre, self.notes, self.extra, self.dups, self.rust = [], [], [], [], 0, rust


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
    if e.extra:
        msgs = " | ".join(m if len(m) <= 100 else m[:100] + "..." for m in e.extra[:5])
        more = f" (+{len(e.extra) - 5} more)" if len(e.extra) > 5 else ""
        out.append(
            f"[+{len(e.extra)} more error{'s' if len(e.extra) > 1 else ''} at {e.loc[0]}:{e.loc[1]} omitted: {msgs}{more}]"
        )
    return out


@technique(
    "M11",
    "compiler diagnostics",
    note="Parses gcc/clang/javac/mypy, tsc, rustc and go build text diagnostics. Keeps the first error per file:line "
    "(the messages of later ones are listed in a marker), collapses exact repeats, caps notes and backtraces at 10 "
    "and repeated instantiation chains; every line that is not a diagnostic (counts, make lines) is kept and a "
    "counts line is appended if the output had none.",
)
def compiler_diagnostics(text: str, ctx: Ctx) -> str:
    if not _is_log(ctx, logs_ok=True) or not _sane(text) or "\n" not in text:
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
        elif e.sev == "error" and e.loc in first:
            first[e.loc].extra.append(e.msg)
            dropped.add(id(e))
        else:
            seen[exact] = e
            if e.sev == "error":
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


# --- M12 --------------------------------------------------------------------------------------------------------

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


@technique(
    "M12",
    "stack-trace filtering",
    note="Python tracebacks, Java/Kotlin and Node 'at' stacks, Go goroutine stacks. Skips library frames (marker with "
    "count), keeps the 6 innermost user frames (earlier ones counted in a marker), collapses recursion, and keeps "
    "exception lines, chained-exception and Caused by lines untouched. Loses library frame details and outer user frames.",
)
def stack_filter(text: str, ctx: Ctx) -> str:
    if not _is_log(ctx, logs_ok=True) or not _sane(text):
        return text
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

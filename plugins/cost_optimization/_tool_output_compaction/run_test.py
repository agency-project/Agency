"""M2 test and build output: stack traces, then passing tests. Lossy, deterministic and text-only."""

from __future__ import annotations

import re

from .base import Ctx, technique
from .classify import _READ_TOOLS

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
        marker = f"[{j - i} passing-test lines omitted]"
        if drop[i] and len("\n".join(lines[i:j])) > len(marker):
            out.append(marker)
            dropped += j - i
            i = j
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out) if dropped else text


# --- stack traces --------------------------------------------------------------------------------------------------------

TOP_N = 6
INNERMOST_LIBRARY_FRAMES_KEPT = 2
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
    """Frames -> output lines: keep TOP_N user frames and the innermost library frames, skip the
    rest, collapse recursion."""
    items = _collapse(keys, is_lib)
    lib = [it[0] == "rep" and it[4] or it[0] == "f" and is_lib[it[1]] for it in items]
    user_idx = [k for k, l in enumerate(lib) if not l]
    lib_idx = [k for k, l in enumerate(lib) if l]
    count = INNERMOST_LIBRARY_FRAMES_KEPT
    keep = set(user_idx[-TOP_N:] if innermost_last else user_idx[:TOP_N])
    keep |= set(lib_idx[-count:] if innermost_last else lib_idx[:count])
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
        if k in keep:
            flush()
            if it[0] == "rep":
                names = "; ".join(keys[it[1] : it[1] + it[2]])
                out.append(f"{marker_indent}[frame {names} repeated {it[3]} times]")
            else:
                out.extend(render(it[1]))
        elif lib[k]:
            pl += size
            held.append(it)
        else:
            pu += size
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
    return out if changed else text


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
    note="lossy: skips library stack frames other than the innermost two and drops passing-test lines",
)
def test_and_build_output(text: str, ctx: Ctx) -> str:
    if _is_file_content(ctx):
        return text
    for step in (_stack_traces, _passing_tests):
        out = step(text)
        if len(out) < len(text):
            text = out
    return text

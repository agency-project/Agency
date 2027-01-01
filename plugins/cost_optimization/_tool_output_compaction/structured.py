"""M3 structured data: JSON/YAML and tables as rows, search hits grouped by file."""

from __future__ import annotations

import json
import re

from .base import Ctx, technique
from .search_list import group_hits

MAX_CHARS = 2_000_000
JSON_COMPACTION_HEADER = "[JSON Compacted. Use cat on the file to view the full file]"
YAML_COMPACTION_HEADER = "[YAML Compacted. Use cat on the file to view the full file]"
COMPACTION_HEADERS = (JSON_COMPACTION_HEADER, YAML_COMPACTION_HEADER)


def _kind(ctx: Ctx) -> str:
    return (ctx.kind or "").replace("_", " ").lower()


# ---------------------------------------------------------------- tables

_SKIP_TABLE_KINDS = {"diff", "search hits", "stack trace", "file edit", "test run", "build/compile"}
_DOC_CMD = re.compile(r"\.(md|markdown|txt|rst|csv|tsv)\b")
_FIXED_KINDS = {"table", "process/system", "other shell", "script run", ""}
_GRID_BORDER = re.compile(r"^(\s*)\+[-=]+(\+[-=]+)*\+\s*$")
_PSQL_RULE = re.compile(r"^\s*[-─]+([+┼][-─]+)+\s*$")
_MD_SEP = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")
_DASH_GROUPS = re.compile(r"-+")
_FENCE = re.compile(r"^\s*(```|~~~)")
_DIFFISH = re.compile(r"^(diff --git |@@ -\d|--- a/|\+\+\+ b/)", re.M)


_BOX_TOP_RE = re.compile(r"^\s*┌[─┬]+┐$")
_BOX_RULE_RE = re.compile(r"^\s*├[─┼┬┴]+┤$")
_BOX_BOTTOM_RE = re.compile(r"^\s*└[─┴]+┘$")


def _box_cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip()[1:-1].split("│")]


def _table_rows(body: list[str]) -> "list[str] | None":
    """A box table's inner lines as `a | b` rows, or None if it isn't one we understand."""
    rules = [k for k, line in enumerate(body) if _BOX_RULE_RE.match(line)]
    if not rules or any(
        not line.strip().startswith("│") for k, line in enumerate(body) if k not in rules
    ):
        return None
    head = [_box_cells(line) for line in body[: rules[0]]]
    if len(head) == 2 and len(head[0]) == len(head[1]):
        rows = [
            " | ".join(name if name == kind else f"{name} ({kind})" for name, kind in zip(*head))
        ]
    else:
        rows = [" | ".join(cells) for cells in head]
    footer = False
    for k in range(rules[0] + 1, len(body)):
        if k in rules:
            # A rule closing the columns (├──┴──┤) starts a free-text footer.
            footer = footer or "┴" in body[k]
            continue
        row = " ".join(body[k].strip()[1:-1].split()) if footer else " | ".join(_box_cells(body[k]))
        if not (rows and row == rows[-1] and set(row) <= {"·", "|", " "}):
            rows.append(row)
    return rows


def _split_md(line: str) -> list[str]:
    s = line.strip()
    s = s[1:] if s.startswith("|") else s
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    cells, cur, i = [], [], 0
    while i < len(s):
        c = s[i]
        if c == "\\" and i + 1 < len(s):
            cur.append(s[i : i + 2])
            i += 2
            continue
        if c == "|":
            cells.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
        i += 1
    cells.append("".join(cur).strip())
    return cells


def _md_table(lines: list[str], i: int):
    head = lines[i]
    if not head.lstrip().startswith("|") or i + 1 >= len(lines) or "-" not in lines[i + 1]:
        return None
    if not _MD_SEP.match(lines[i + 1]) or "|" not in lines[i + 1]:
        return None
    hc = _split_md(head)
    if len(hc) < 2 or len(_split_md(lines[i + 1])) != len(hc):
        return None
    rows, j = [hc], i + 2
    while j < len(lines) and lines[j].lstrip().startswith("|"):
        cells = _split_md(lines[j])
        if len(cells) != len(hc):
            return None
        rows.append(cells)
        j += 1
    indent = head[: len(head) - len(head.lstrip())]
    return [indent + " | ".join(r) for r in rows], j


def _grid_table(lines: list[str], i: int):
    m = _GRID_BORDER.match(lines[i])
    if not m:
        return None
    ncols = lines[i].count("+") - 1
    indent = m.group(1)
    rows, j, borders = [], i + 1, 1
    while j < len(lines):
        ln = lines[j]
        if _GRID_BORDER.match(ln):
            if ln.count("+") - 1 != ncols:
                return None
            borders += 1
            j += 1
            if j >= len(lines) or not lines[j].lstrip().startswith(("|", "+")):
                break
            continue
        s = ln.strip()
        if not (s.startswith("|") and s.endswith("|")):
            break
        cells = [c.strip() for c in s[1:-1].split("|")]
        if len(cells) != ncols:
            return None
        rows.append(cells)
        j += 1
    if borders < 2 or len(rows) < 2:
        return None
    return [indent + " | ".join(r) for r in rows], j


def _psql_table(lines: list[str], i: int):
    if i + 1 >= len(lines) or not _PSQL_RULE.match(lines[i + 1]):
        return None
    sep = "|" if "|" in lines[i] else "│" if "│" in lines[i] else None
    if sep is None:
        return None
    ncols = len(re.findall(r"[+┼]", lines[i + 1])) + 1
    rows, j = [], i
    while j < len(lines):
        ln = lines[j]
        if j == i + 1:
            j += 1
            continue
        if not ln.strip() or re.match(r"^\(\d+ rows?\)", ln.strip()) or ln.count(sep) + 1 != ncols:
            break
        if ln.rstrip().endswith(("+", "↵")) and ln.rstrip()[-2:-1] == " ":
            return None
        rows.append([c.strip() for c in ln.split(sep)])
        j += 1
    if len(rows) < 2:
        return None
    return [" | ".join(r) for r in rows], j


def _dash_table(lines: list[str], i: int):  # noqa: PLR0911
    if i + 1 >= len(lines):
        return None
    rule = lines[i + 1]
    if not rule.strip() or set(rule.strip()) != {"-", " "} or not lines[i].strip():
        return None
    spans = [m.span() for m in _DASH_GROUPS.finditer(rule)]
    if len(spans) < 2:
        return None
    rows, j = [], i
    while j < len(lines):
        if j == i + 1:
            j += 1
            continue
        ln = lines[j]
        if not ln.strip():
            break
        cells = []
        for k, (a, b) in enumerate(spans):
            end = len(ln) if k == len(spans) - 1 else b
            if k < len(spans) - 1 and ln[b : spans[k + 1][0]].strip():
                return None
            cells.append(ln[a:end].strip())
        if ln[: spans[0][0]].strip():
            return None
        rows.append(cells)
        j += 1
    if len(rows) < 2 or any(not c for c in rows[0]):
        return None
    return [" | ".join(r) for r in rows], j


def _box_table(lines: list[str], i: int):
    if not _BOX_TOP_RE.match(lines[i]):
        return None
    j = i + 1
    while j < len(lines) and not _BOX_BOTTOM_RE.match(lines[j]):
        j += 1
    if j >= len(lines):
        return None
    ncols = lines[i].count("┬") + 1
    body = lines[i + 1 : j]
    if ncols < 2 or any(
        not _BOX_RULE_RE.match(b)
        and not (
            b.strip().startswith("│") and b.strip().endswith("│") and b.count("│") == ncols + 1
        )
        for b in body
    ):
        return None
    rows = _table_rows(body)
    return (rows, j + 1) if rows else None


_HEAD_WORD = re.compile(r"^[A-Z%][A-Za-z0-9%_/-]*$")


def _fixed_table(lines: list[str], i: int):
    head = lines[i]
    if not head.strip() or head[0] == " " or "  " not in head:
        return None
    starts = [m.start() for m in re.finditer(r"(?<=\s{2})\S|^\S", head)]
    if not 3 <= len(starts) <= 12:
        return None
    names = [head[a:b].strip() for a, b in zip(starts, starts[1:] + [len(head)])]
    if not all(all(_HEAD_WORD.match(w) for w in n.split(" ")) for n in names):
        return None
    rows, j = [], i + 1
    while j < len(lines) and lines[j].strip():
        ln = lines[j]
        if any(p < len(ln) and ln[p - 1] != " " for p in starts[1:]):
            break
        if (
            len(ln) <= starts[-1]
            or any(ch in ln for ch in "{};")
            or ln.lstrip().startswith(("+", "-", "@"))
        ):
            break
        rows.append([ln[a:b].strip() for a, b in zip(starts, starts[1:] + [len(ln)])])
        j += 1
    if len(rows) < 3 or any("" in r[:1] for r in rows):
        return None
    return [" | ".join(names)] + [" | ".join(r) for r in rows], j


def _compact_tables(text: str, ctx: Ctx) -> str:
    """Box, grid, psql, markdown, dashed and header-aligned tables as a header plus ' | ' rows."""
    kind = _kind(ctx)
    if len(text) > MAX_CHARS or kind in _SKIP_TABLE_KINDS or _DIFFISH.search(text):
        return text
    if kind == "file read" and not _DOC_CMD.search(ctx.command or ""):
        return text
    lines = text.split("\n")
    out, i, fence, changed = [], 0, False, False
    detectors = [_box_table, _grid_table, _md_table, _psql_table, _dash_table]
    if kind in _FIXED_KINDS:
        detectors.append(_fixed_table)
    while i < len(lines):
        ln = lines[i]
        if _FENCE.match(ln):
            fence = not fence
        if fence or not ln.strip() or len(ln) > 2000:
            out.append(ln)
            i += 1
            continue
        res = None
        c = ln.lstrip()[:1]
        for det in detectors:
            if det is _box_table and c != "┌":
                continue
            if det is _grid_table and c != "+":
                continue
            if det is _md_table and c != "|":
                continue
            if det is _psql_table and "|" not in ln and "│" not in ln:
                continue
            if det is _dash_table and c != "" and not (ln[:1].isalnum() or ln[:1] in "_#%"):
                continue
            res = det(lines, i)
            if res:
                break
        if res:
            rows, j = res
            out.extend(rows)
            i, changed = j, True
        else:
            out.append(ln)
            i += 1
    return "\n".join(out) if changed else text


# ---------------------------------------------------------------- JSON and YAML

_UNSAFE = re.compile(r'[,"\[\]{}\\\x00-\x1f\x7f  ]|^\s|\s$')
_NUMLIKE = "-0123456789tfnNI"
_ROWS_HDR = re.compile(
    r'^(\s*)((?:"(?:[^"\\]|\\.)*": )?)@(rows|jsonl|yaml|part)\[(\d+)\]\{(.*)\}:(,?)$'
)
_JSON_HDR = re.compile(r'^(\s*)((?:"(?:[^"\\]|\\.)*": )?)@json\[(\d+)\]:$')
_ENV_GUARD = ("@rows[", "@jsonl[", "@yaml[", "@json[", "@@B", "@part[")


def _jsonable(s: str) -> bool:
    if s[0] not in _NUMLIKE:
        return False
    try:
        json.loads(s)
        return True
    except ValueError:
        return False


def _cell(v, typed: bool = True) -> str:
    if isinstance(v, str):
        if v and not _UNSAFE.search(v) and not (typed and _jsonable(v)):
            return v
        return json.dumps(v, ensure_ascii=False)
    return json.dumps(v, ensure_ascii=False, separators=(",", ":"))


def _uncell(c: str, typed: bool = True):
    if c[:1] in ('"', "[", "{") or (typed and c[:1] in _NUMLIKE and _jsonable(c)):
        return json.loads(c)
    return c


def _split(row: str) -> list[str]:
    cells, depth, instr, esc, start = [], 0, False, False, 0
    for i, ch in enumerate(row):
        if instr:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                instr = False
        elif ch == '"':
            instr = True
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        elif ch == "," and depth == 0:
            cells.append(row[start:i])
            start = i + 1
    cells.append(row[start:])
    return cells


def _uniform(arr) -> list[str] | None:
    if len(arr) < 2 or not all(isinstance(x, dict) for x in arr):
        return None
    keys = list(arr[0])
    if not keys:
        return None
    ks = set(keys)
    return keys if all(len(x) == len(ks) and ks.issuperset(x) for x in arr) else None


def _rows(arr, keys) -> list[str]:
    return [",".join(_cell(x[k]) for k in keys) for x in arr]


def _compact(v) -> str:
    return json.dumps(v, ensure_ascii=False, separators=(",", ":"))


def _row_block(arr, keys, tag="rows") -> list[str]:
    return [f"@{tag}[{len(arr)}]{{{','.join(_cell(k) for k in keys)}}}:"] + _rows(arr, keys)


class _Doc:
    def __init__(self):
        self.blocks: list[list[str]] = []

    def walk(self, v, depth=0):  # noqa: PLR0911
        if depth > 40:
            return v
        if isinstance(v, list):
            keys = _uniform(v)
            if keys:
                blk = _row_block(v, keys)
                if sum(map(len, blk)) + len(blk) < len(_compact(v)):
                    return self.add(blk)
            return [self.walk(x, depth + 1) for x in v]
        if isinstance(v, dict):
            return {k: self.walk(x, depth + 1) for k, x in v.items()}
        if isinstance(v, str) and v.lstrip()[:1] in "{[":
            try:
                inner = json.loads(v)
            except ValueError:
                return v
            if isinstance(inner, (dict, list)):
                sub = _Doc()
                lines = sub.render(inner)
                if lines and len("\n".join(lines)) < len(json.dumps(v, ensure_ascii=False)):
                    self.blocks.append([f"@json[{len(lines)}]:"] + lines)
                    return f"@@B{len(self.blocks) - 1}@@"
        return v

    def add(self, blk):
        self.blocks.append(blk)
        return f"@@B{len(self.blocks) - 1}@@"

    def render(self, value) -> list[str] | None:
        tree = self.walk(value)
        if not self.blocks:
            return None
        out = []
        for ln in _pretty(tree).split("\n"):
            m = re.match(r'^(\s*)((?:"(?:[^"\\]|\\.)*": )?)"@@B(\d+)@@",?$', ln)
            if not m:
                out.append(ln)
                continue
            ind, pre, idx = m.group(1), m.group(2), int(m.group(3))
            blk = self.blocks[idx]
            out.append(ind + pre + blk[0])
            out.extend(ind + " " + b for b in blk[1:])
        return out


def _pretty(v) -> str:
    return json.dumps(v, indent=1, ensure_ascii=False)


def _jsonl_values(text: str):
    lines = [ln for ln in text.strip().split("\n") if ln.strip()]
    if len(lines) < 2 or not all(ln.lstrip().startswith("{") for ln in lines):
        return None
    vals = []
    for ln in lines:
        try:
            v = json.loads(ln)
        except ValueError:
            return None
        if not isinstance(v, dict):
            return None
        vals.append(v)
    return vals


def _find_spans(text: str):
    """Top-level JSON values that start a line and end a line: (start, end, value)."""
    dec = json.JSONDecoder()
    spans, pos, tries = [], 0, 0
    n = len(text)
    while pos < n and tries < 200:
        if text[pos] in "{[":
            tries += 1
            try:
                v, end = dec.raw_decode(text, pos)
            except ValueError:
                v = None
            if (
                v is not None
                and isinstance(v, (dict, list))
                and (end >= n or text[end:].split("\n", 1)[0].strip() == "")
            ):
                spans.append((pos, end, v))
                pos = end
                continue
        nl = text.find("\n", pos)
        if nl < 0:
            break
        pos = nl + 1
    return spans


_ARR_OPEN = re.compile(r'^[ \t]*(?:"(?:[^"\\]|\\.)*":[ \t]*)?\[[ \t]*$', re.M)


def _partial_runs(text: str, spans):
    """Runs of >=2 uniform complete objects at the head of an array in truncated JSON: (start, end, rows, keys)."""
    dec = json.JSONDecoder()
    runs, n, floor = [], len(text), 0
    for m in list(_ARR_OPEN.finditer(text))[:60]:
        if m.start() < floor or any(a <= m.start() < b for a, b, _ in spans):
            continue
        pos, elems, ends = m.end(), [], []
        while len(elems) < 100000:
            while pos < n and text[pos] in " \t\r\n":
                pos += 1
            if pos >= n or text[pos] != "{":
                break
            try:
                v, end = dec.raw_decode(text, pos)
            except ValueError:
                break
            if not elems:
                first = pos
            elems.append(v)
            ends.append(end)
            p2 = end
            while p2 < n and text[p2] in " \t\r\n":
                p2 += 1
            if p2 < n and text[p2] == ",":
                pos = p2 + 1
            else:
                break
        if len(elems) < 2 or text[text.rfind("\n", 0, first) + 1 : first].strip():
            continue
        keys = list(elems[0])
        ks = set(keys)
        k = 0
        while k < len(elems) and len(elems[k]) == len(ks) and ks.issuperset(elems[k]):
            k += 1
        if k < 2 or not keys:
            continue
        end = ends[k - 1]
        rest = text[end:]
        comma = rest.startswith(",")
        if comma:
            rest = rest[1:]
            end += 1
        if rest and not rest.startswith("\n") or not comma and rest.lstrip().startswith("{"):
            continue
        runs.append((first, end, elems[:k], keys, comma and not rest.lstrip().startswith("{")))
        floor = end
    return runs


def _yaml_block(text: str):
    """Runs of >=2 `- k: v` items with identical flat keys become one rows block (exactly invertible)."""
    lines = text.split("\n")
    start = re.compile(r"^(\s*)- ([A-Za-z_][\w.-]*): (\S.*)$")
    out, i, changed = [], 0, False
    while i < len(lines):
        m = start.match(lines[i])
        if not m:
            out.append(lines[i])
            i += 1
            continue
        ind = m.group(1)
        cont = re.compile("^" + re.escape(ind) + r"  ([A-Za-z_][\w.-]*): (\S.*)$")
        items, j = [], i
        while j < len(lines):
            m0 = start.match(lines[j])
            if not m0 or m0.group(1) != ind:
                break
            item = {m0.group(2): m0.group(3)}
            j += 1
            while j < len(lines):
                mc = cont.match(lines[j])
                if not mc or mc.group(1) in item:
                    break
                item[mc.group(1)] = mc.group(2)
                j += 1
            items.append(item)
        keys = list(items[0])
        block = None
        if len(items) >= 2 and all(list(it) == keys for it in items):
            block = [f"{ind}@yaml[{len(items)}]{{{','.join(_cell(k, False) for k in keys)}}}:"]
            block += [ind + " " + ",".join(_cell(it[k], False) for k in keys) for it in items]
        if block and sum(map(len, block)) + len(block) < sum(map(len, lines[i:j])) + j - i:
            out.extend(block)
            changed = True
        else:
            out.extend(lines[i:j])
        i = j
    return "\n".join(out) if changed else None


def _compress(text: str, ctx: Ctx) -> str:  # noqa: PLR0911
    kind = _kind(ctx)
    if kind in ("diff", "file read", "file edit", "stack trace") or len(text) > MAX_CHARS:
        return text
    if any(g in text for g in _ENV_GUARD):
        return text
    vals = _jsonl_values(text)
    if vals is not None:
        keys = _uniform(vals)
        return "\n".join(_row_block(vals, keys, "jsonl")) if keys else text
    spans = _find_spans(text)
    edits = []
    for a, b, v in spans:
        lines = _Doc().render(v)
        if lines and len("\n".join(lines)) < b - a:
            edits.append((a, b, "\n".join(lines)))
    if len(text) < 400_000:
        for a, b, elems, keys, flag in _partial_runs(text, spans):
            ind = text[text.rfind("\n", 0, a) + 1 : a]
            blk = _row_block(elems, keys, "part")
            new = blk[0] + ("," if flag else "") + "".join("\n" + ind + " " + r for r in blk[1:])
            if len(new) < b - a:
                edits.append((a, b, new))
    if edits:
        edits.sort()
        out, last = [], 0
        for a, b, new in edits:
            out += [text[last:a], new]
            last = b
        out.append(text[last:])
        return "".join(out)
    if not spans:
        y = _yaml_block(text)
        if y is not None:
            return y
    return text


def json_and_yaml_inverse(text: str, ctx: Ctx) -> str:
    lines = text.split("\n")
    if lines[0] in COMPACTION_HEADERS:
        lines = lines[1:]
    out, i = [], 0
    while i < len(lines):
        ln = lines[i]
        m = _ROWS_HDR.match(ln)
        mj = None if m else _JSON_HDR.match(ln)
        if not m and not mj:
            out.append(ln)
            i += 1
            continue
        if m:
            ind, pre, tag, n, keyspec = (
                m.group(1),
                m.group(2),
                m.group(3),
                int(m.group(4)),
                m.group(5),
            )
            typed = tag != "yaml"
            keys = [_uncell(c, typed) for c in _split(keyspec)]
            body = [r.lstrip(" ") for r in lines[i + 1 : i + 1 + n]]
            recs = [dict(zip(keys, (_uncell(c, typed) for c in _split(r)))) for r in body]
            i += 1 + n
            if tag == "yaml":
                for rec in recs:
                    for k, (key, val) in enumerate(rec.items()):
                        out.append(f"{ind}- {key}: {val}" if k == 0 else f"{ind}  {key}: {val}")
                continue
            if tag == "part":
                nxt = lines[i] if i < len(lines) else ""
                out.append(
                    ind
                    + ",".join(_compact(r) for r in recs)
                    + ("," if m.group(6) or nxt.lstrip().startswith("{") else "")
                )
                continue
            if tag == "jsonl":
                out.extend(_compact(r) for r in recs)
                continue
            rep = _compact(recs)
        else:
            ind, pre, n = mj.group(1), mj.group(2), int(mj.group(3))
            inner = json_and_yaml_inverse(
                "\n".join(r[len(ind) + 1 :] for r in lines[i + 1 : i + 1 + n]), ctx
            )
            rep = json.dumps(_compact(json.loads(inner)), ensure_ascii=False)
            i += 1 + n
        nxt = lines[i] if i < len(lines) else None
        root = ind == "" and pre == ""
        comma = "" if root or nxt is None or nxt.lstrip().startswith(("}", "]")) else ","
        out.append(ind + pre + rep + comma)
    return "\n".join(out)


def _compact_json_and_yaml(text: str, ctx: Ctx) -> str:
    """Uniform JSON arrays, JSON lines and flat YAML lists as rows, under a header naming the format."""
    out = _compress(text, ctx)
    if out == text:
        return out
    # _compress leaves inputs that already hold a "@yaml[" marker alone, so the marker is its own.
    header = YAML_COMPACTION_HEADER if "@yaml[" in out else JSON_COMPACTION_HEADER
    return f"{header}\n{out}"


# ---------------------------------------------------------------- M3

_SHELL_KINDS = {
    "script run",
    "other shell",
    "process/system",
    "poll/wait on background job",
    "network",
    "other tool",
}

# The steps in run order, each with the output kinds it runs on.
_STEPS = (
    (_compact_json_and_yaml, {"json/yaml", "file read", "web"} | _SHELL_KINDS),
    (_compact_tables, {"table", "json/yaml"} | _SHELL_KINDS),
    (group_hits, {"search hits"}),
)


@technique(
    "M3",
    "structured data",
    note="keeps every value: JSON/YAML lists and tables become rows and search hits are grouped by "
    "file; the original formatting is lost",
)
def structured_data(text: str, ctx: Ctx) -> str:
    for step, kinds in _STEPS:
        if ctx.kind in kinds:
            out = step(text, ctx)
            if len(out) < len(text):
                text = out
    return text

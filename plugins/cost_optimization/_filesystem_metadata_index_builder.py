"""An in-memory SQLite index of a task's code: metadata about the files under its work directory,
never their text. It is built without an LLM and without seeing the task.

Tables:
    files(path, language, n_lines)                                    one row per source or text file
    definitions(path, name, kind, parent, line_start, line_end)       one row per class, function,
        method (Python) or func, method, type (Go)

Python definitions come from the standard library's ast (exact line ranges, decorators included).
Go ones come from gofmt's layout: a top-level ``func`` or ``type`` line, ending at the next line
that is a lone closing brace (or on the same line). Other languages get files only. Paths are
relative to the root; line numbers are 1-based and inclusive.

The index lives in one SQLite connection in the host process, shared by the threads that update it
and the threads that query it, which take turns under a lock. A query runs read-only, with limits
on the work it may do and on the size of its answer.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import re
import sqlite3
import tarfile
import threading

SCHEMA_VERSION = 2
DATABASE_NAME = "code.db"
SKIP_DIRECTORIES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        "env",
        "site-packages",
        "vendor",
        "build",
        "dist",
        ".tox",
        ".nox",
        ".mypy_cache",
        ".pytest_cache",
        ".eggs",
        "target",
        ".idea",
        ".vscode",
    }
)
SKIP_DIRECTORY_SUFFIXES = (".egg-info",)
LANGUAGES = {
    ".py": "python",
    ".pyi": "python",
    ".go": "go",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".rs": "rust",
    ".java": "java",
    ".rb": "ruby",
    ".ml": "ocaml",
    ".mli": "ocaml",
    ".scm": "scheme",
    ".lisp": "lisp",
    ".sh": "shell",
    ".pl": "perl",
    ".php": "php",
    ".cs": "csharp",
    ".kt": "kotlin",
    ".swift": "swift",
    ".scala": "scala",
    ".lua": "lua",
    ".r": "r",
    ".cob": "cobol",
    ".cbl": "cobol",
    ".f90": "fortran",
    ".sql": "sql",
    ".html": "html",
    ".css": "css",
    ".md": "markdown",
    ".rst": "rst",
    ".txt": "text",
    ".toml": "toml",
    ".cfg": "config",
    ".ini": "config",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".xml": "xml",
    ".proto": "protobuf",
    ".tex": "tex",
    ".mk": "make",
}
NAMED_FILES = {
    "Makefile": "make",
    "Dockerfile": "docker",
    "CMakeLists.txt": "cmake",
    "go.mod": "go-module",
}
MAX_FILE_BYTES = 2_000_000

MAXIMUM_QUERY_CHARACTERS = 10_000
MAXIMUM_QUERY_STEPS = 5_000_000
_PROGRESS_STEP_INTERVAL = 1_000
_VALUE_LENGTH_LIMIT = 1_000_000

_SCHEMA = (
    "CREATE TABLE files (path TEXT PRIMARY KEY, language TEXT, n_lines INTEGER);"
    "CREATE TABLE definitions (path TEXT, name TEXT, kind TEXT, parent TEXT, "
    "line_start INTEGER, line_end INTEGER);"
    "CREATE INDEX definitions_name ON definitions(name);"
    "CREATE INDEX definitions_path ON definitions(path);"
)

_GO_FUNCTION = re.compile(
    r"^func\s+(?:\(\s*(?:\w+\s+)?\*?\s*([A-Za-z_]\w*)(?:\[[^\]]*\])?\s*\)\s*)?([A-Za-z_]\w*)"
)
_GO_TYPE = re.compile(r"^type\s+([A-Za-z_]\w*)\b")
_GO_TYPE_IN_GROUP = re.compile(r"^\t([A-Za-z_]\w*)\s+\S")

DESCRIPTION_TEMPLATE = (
    "A code index is available through the `{tool}` tool: it runs one read-only SQLite SELECT "
    "and returns the rows (at most {max_rows}), so one query can tell you where a definition is "
    "instead of several searches. It holds metadata about the files under {root}, not their text, "
    "and it is brought up to date after every tool call. Paths are relative to {root}; line "
    "numbers are 1-based and inclusive. Tables:\n"
    "- files(path, language, n_lines): one row per source or text file\n"
    "- definitions(path, name, kind, parent, line_start, line_end): one row per class, function "
    "and method (Python) and func, method and type (Go); parent is the enclosing class, function "
    "or receiver type, NULL at the top level\n"
)


def describe_index(tool: str, root: str, max_rows: int) -> str:
    return DESCRIPTION_TEMPLATE.format(tool=tool, root=root, max_rows=max_rows)


def language_of(file_name: str) -> "str | None":
    return NAMED_FILES.get(file_name) or LANGUAGES.get(os.path.splitext(file_name)[1].lower())


def listing_digest(entries: "list[tuple[str, int, str]]") -> str:
    """A key for an index: the schema version and the (relative path, size, modification time)
    of every indexed file, in path order."""
    hasher = hashlib.sha256(f"schema={SCHEMA_VERSION}\n".encode())
    for relative_path, size, modified in sorted(entries):
        hasher.update(f"{relative_path}\t{size}\t{modified}\n".encode())
    return hasher.hexdigest()[:16]


def python_definitions(text: str) -> "list[tuple]":
    """(name, kind, parent, line_start, line_end) of every class, function and method; nothing
    if the file does not parse."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return []
    definitions = []

    def visit(node, parent: "str | None", in_class: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                start = min([child.lineno] + [d.lineno for d in child.decorator_list])
                if isinstance(child, ast.ClassDef):
                    kind = "class"
                else:
                    kind = "method" if in_class else "function"
                definitions.append(
                    (child.name, kind, parent, start, child.end_lineno or child.lineno)
                )
                qualified = f"{parent}.{child.name}" if parent else child.name
                visit(child, qualified, isinstance(child, ast.ClassDef))
            else:
                visit(child, parent, in_class)

    visit(tree, None, False)
    return definitions


def go_definitions(lines: "list[str]") -> "list[tuple]":
    """Top-level func, method and type declarations of gofmt'd Go, each ending at the next lone
    closing line."""
    definitions = []

    def end_line(index: int) -> int:
        if not lines[index].rstrip().endswith(("{", "(")):
            return index + 1
        for later in range(index + 1, len(lines)):
            if lines[later].rstrip() in ("}", ")"):
                return later + 1
        return len(lines)

    in_group = False
    for index, line in enumerate(lines):
        if in_group:
            if line.rstrip() == ")":
                in_group = False
            elif match := _GO_TYPE_IN_GROUP.match(line):
                stop = index + 1
                if line.rstrip().endswith("{"):
                    stop = next(
                        (
                            later + 1
                            for later in range(index + 1, len(lines))
                            if lines[later].rstrip() == "\t}"
                        ),
                        len(lines),
                    )
                definitions.append((match.group(1), "type", None, index + 1, stop))
            continue
        if line.startswith("type ("):
            in_group = True
        elif match := _GO_FUNCTION.match(line):
            kind = "method" if match.group(1) else "func"
            definitions.append((match.group(2), kind, match.group(1), index + 1, end_line(index)))
        elif match := _GO_TYPE.match(line):
            definitions.append((match.group(1), "type", None, index + 1, end_line(index)))
    return definitions


def texts_of_archive(archive: bytes) -> "dict[str, str]":
    """The regular files of a tar archive held in memory, by relative path. Members that are not
    regular files, or whose names leave the tree, are skipped; nothing is written to disk."""
    texts: "dict[str, str]" = {}
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar:
            name = member.name.removeprefix("./")
            if not member.isfile() or name.startswith("/") or ".." in name.split("/"):
                continue
            handle = tar.extractfile(member)
            if handle is not None:
                texts[name] = handle.read().decode("utf-8", errors="replace")
    return texts


class CodeIndexQueryError(ValueError):
    """A query the index refused or could not finish; the message says why."""


def _read_only_authorizer(action, *_unused) -> int:
    allowed = (
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    )
    return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY


def _jsonable(value):
    if isinstance(value, (bytes, bytearray)):
        return value.hex()
    return value


class CodeIndex:
    """One index, in memory. Every method takes the index's lock, so updates and queries from
    different threads never see each other half done."""

    def __init__(self, serialized: "bytes | None" = None) -> None:
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(":memory:", check_same_thread=False)
        self._connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, _VALUE_LENGTH_LIMIT)
        if serialized is None:
            self._connection.executescript(_SCHEMA)
        else:
            self._connection.deserialize(serialized)

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    def replace_file(self, relative_path: str, text: str) -> int:
        """Index *text* as the content of *relative_path*, replacing what was indexed for it.
        Returns the number of definitions found."""
        lines = text.splitlines()
        language = language_of(os.path.basename(relative_path))
        if language == "python":
            definitions = python_definitions(text)
        elif language == "go":
            definitions = go_definitions(lines)
        else:
            definitions = []
        with self._lock:
            self._delete(relative_path)
            self._connection.execute(
                "INSERT INTO files VALUES (?, ?, ?)", (relative_path, language, len(lines))
            )
            self._connection.executemany(
                "INSERT INTO definitions VALUES (?, ?, ?, ?, ?, ?)",
                [(relative_path, *definition) for definition in definitions],
            )
            self._connection.commit()
        return len(definitions)

    def remove_file(self, relative_path: str) -> None:
        with self._lock:
            self._delete(relative_path)
            self._connection.commit()

    def _delete(self, relative_path: str) -> None:
        self._connection.execute("DELETE FROM definitions WHERE path = ?", (relative_path,))
        self._connection.execute("DELETE FROM files WHERE path = ?", (relative_path,))

    def counts(self) -> dict:
        with self._lock:
            (files,) = self._connection.execute("SELECT COUNT(*) FROM files").fetchone()
            (definitions,) = self._connection.execute("SELECT COUNT(*) FROM definitions").fetchone()
        return {"n_files": files, "n_definitions": definitions}

    def serialize(self) -> bytes:
        with self._lock:
            return self._connection.serialize()

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def query(self, sql: str, *, max_rows: int, max_characters: int) -> dict:
        """Run one SELECT and return ``columns``, ``rows``, ``row_count`` and ``truncated``.
        Anything that is not a single read-only statement, or that works for too long, raises
        ``CodeIndexQueryError``. The answer stops at *max_rows* rows or *max_characters*
        characters of JSON, whichever comes first."""
        if not isinstance(sql, str) or not sql.strip():
            raise CodeIndexQueryError("give the SELECT statement to run in `sql`")
        if len(sql) > MAXIMUM_QUERY_CHARACTERS:
            raise CodeIndexQueryError(
                f"the statement is longer than {MAXIMUM_QUERY_CHARACTERS} characters"
            )
        steps = 0

        def stop_when_too_long() -> int:
            nonlocal steps
            steps += _PROGRESS_STEP_INTERVAL
            return 1 if steps > MAXIMUM_QUERY_STEPS else 0

        with self._lock:
            connection = self._connection
            connection.execute("PRAGMA query_only = ON")
            connection.set_authorizer(_read_only_authorizer)
            connection.set_progress_handler(stop_when_too_long, _PROGRESS_STEP_INTERVAL)
            try:
                cursor = connection.execute(sql)
                columns = [description[0] for description in cursor.description or ()]
                fetched = cursor.fetchmany(max_rows + 1)
            except sqlite3.Error as error:
                if "interrupted" in str(error):
                    raise CodeIndexQueryError(
                        "the query needed too much work and was stopped; make it more specific"
                    ) from error
                raise CodeIndexQueryError(f"{type(error).__name__}: {error}") from error
            except ValueError as error:
                raise CodeIndexQueryError(str(error)) from error
            finally:
                connection.set_progress_handler(None, 0)
                connection.set_authorizer(None)
                connection.execute("PRAGMA query_only = OFF")
        truncated = len(fetched) > max_rows
        rows: "list[list]" = []
        used = 0
        for row in fetched[:max_rows]:
            converted = [_jsonable(value) for value in row]
            used += len(json.dumps(converted, default=str))
            if used > max_characters:
                truncated = True
                break
            rows.append(converted)
        return {"columns": columns, "rows": rows, "row_count": len(rows), "truncated": truncated}

"""A read-only SQLite index of a task's code: metadata about the files under its work directory,
never their text. It is built without an LLM and without seeing the task.

Tables:
    files(path, language, n_lines)                                    one row per source or text file
    definitions(path, name, kind, parent, line_start, line_end)       one row per class, function,
        method (Python) or func, method, type (Go)

Python definitions come from the standard library's ast (exact line ranges, decorators included).
Go ones come from gofmt's layout: a top-level ``func`` or ``type`` line, ending at the next line
that is a lone closing brace (or on the same line). Other languages get files only. Paths are
relative to the root; line numbers are 1-based and inclusive.
"""

from __future__ import annotations

import ast
import hashlib
import os
import re
import sqlite3
import tarfile
import tempfile
from pathlib import Path

SCHEMA_VERSION = 1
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

_GO_FUNCTION = re.compile(
    r"^func\s+(?:\(\s*(?:\w+\s+)?\*?\s*([A-Za-z_]\w*)(?:\[[^\]]*\])?\s*\)\s*)?([A-Za-z_]\w*)"
)
_GO_TYPE = re.compile(r"^type\s+([A-Za-z_]\w*)\b")
_GO_TYPE_IN_GROUP = re.compile(r"^\t([A-Za-z_]\w*)\s+\S")

DESCRIPTION_TEMPLATE = (
    "A read-only SQLite index of the code is at {mount}/{database} (open it with `sqlite3 "
    "-readonly {mount}/{database}`, or from Python with "
    "`sqlite3.connect('file:{mount}/{database}?mode=ro', uri=True)`). It holds metadata about "
    "the files under {root}, not their text, as they were at the start of the task: files you "
    "change are not updated in it, so read those directly. Paths are relative to {root}; line "
    "numbers are 1-based and inclusive. Tables:\n"
    "- files(path, language, n_lines): one row per source or text file\n"
    "- definitions(path, name, kind, parent, line_start, line_end): one row per class, function "
    "and method (Python) and func, method and type (Go); parent is the enclosing class, function "
    "or receiver type, NULL at the top level\n"
)


def describe_index(mount: str, root: str) -> str:
    return DESCRIPTION_TEMPLATE.format(mount=mount, database=DATABASE_NAME, root=root)


def language_of(file_name: str) -> "str | None":
    return NAMED_FILES.get(file_name) or LANGUAGES.get(os.path.splitext(file_name)[1].lower())


def is_skipped_directory(directory_name: str) -> bool:
    return directory_name in SKIP_DIRECTORIES or directory_name.endswith(SKIP_DIRECTORY_SUFFIXES)


def indexed_files(root: Path) -> "list[Path]":
    """The regular files under *root* that are indexed, sorted by relative path: a known
    language, no symlink, at most ``MAX_FILE_BYTES``, outside the skipped directories."""
    found = []
    for directory, subdirectories, file_names in os.walk(root):
        subdirectories[:] = sorted(d for d in subdirectories if not is_skipped_directory(d))
        for file_name in file_names:
            path = Path(directory) / file_name
            if (
                language_of(file_name)
                and path.is_file()
                and not path.is_symlink()
                and path.stat().st_size <= MAX_FILE_BYTES
            ):
                found.append(path)
    return sorted(found, key=lambda path: path.relative_to(root).as_posix())


def listing_digest(entries: "list[tuple[str, int, int]]") -> str:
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


def build_index(root: Path, database: Path) -> dict:
    """Write the index of the files under *root* to *database*, replacing it atomically and
    leaving it read-only. Returns the counts."""
    files = indexed_files(root)
    database.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(dir=database.parent, suffix=".tmp")
    os.close(descriptor)
    temporary = Path(temporary_name)
    connection = sqlite3.connect(temporary)
    try:
        connection.executescript(
            "CREATE TABLE files (path TEXT PRIMARY KEY, language TEXT, n_lines INTEGER);"
            "CREATE TABLE definitions (path TEXT, name TEXT, kind TEXT, parent TEXT, "
            "line_start INTEGER, line_end INTEGER);"
        )
        definition_count = 0
        for path in files:
            relative_path = path.relative_to(root).as_posix()
            text = path.read_text(errors="replace")
            lines = text.splitlines()
            language = language_of(path.name)
            connection.execute(
                "INSERT INTO files VALUES (?, ?, ?)", (relative_path, language, len(lines))
            )
            if language == "python":
                definitions = python_definitions(text)
            elif language == "go":
                definitions = go_definitions(lines)
            else:
                definitions = []
            connection.executemany(
                "INSERT INTO definitions VALUES (?, ?, ?, ?, ?, ?)",
                [(relative_path, *definition) for definition in definitions],
            )
            definition_count += len(definitions)
        connection.executescript(
            "CREATE INDEX definitions_name ON definitions(name);"
            "CREATE INDEX definitions_path ON definitions(path);"
        )
        connection.commit()
        connection.execute("VACUUM")
    except BaseException:
        connection.close()
        temporary.unlink(missing_ok=True)
        raise
    connection.close()
    os.chmod(temporary, 0o444)
    temporary.replace(database)
    return {
        "n_files": len(files),
        "n_definitions": definition_count,
        "db_bytes": database.stat().st_size,
    }


def extract_tar_safely(archive: Path, destination: Path) -> None:
    """Unpack *archive* into *destination*, skipping members the extraction filter refuses
    (links out of the tree, device files)."""

    def refuse_unsafe(member, path):
        try:
            return tarfile.data_filter(member, path)
        except tarfile.FilterError:
            return None

    with tarfile.open(archive) as tar:
        tar.extractall(destination, filter=refuse_unsafe)

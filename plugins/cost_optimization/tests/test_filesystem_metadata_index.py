"""Filesystem metadata index: the in-memory indexer, and the plugin that builds it from a sandbox,
keeps it current after every tool call and offers it to the model as a query tool."""

from __future__ import annotations

import io
import os
import subprocess
import tarfile
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from agency.agdata import agdata
from agency.configs.agconfig import agconfig
from agency.llm.message_store import split_request_envelope
from agency.plugin_infra import PluginRegistry, PluginRuntime
from plugins.cost_optimization import _filesystem_metadata_index_builder as builder
from plugins.cost_optimization import plugin_filesystem_metadata_index as plugin_module
from plugins.cost_optimization.plugin_filesystem_metadata_index import (
    QUERY_TOOL_NAME,
    FilesystemMetadataIndex,
    FilesystemMetadataIndexOptions,
)
from tests.engine.host_servers_tests.test_llm_handler_unusable_responses import (
    GOOD_TOOL,
    server_with,
)
from tests.plugin_infra.test_wiring import RecordingBackend

SKILL_PROMPT = "Fix the failing test in the repository."
SECRET_TEXT = "the_text_of_a_file_must_never_reach_the_index"

PYTHON_SOURCE = f'''"""{SECRET_TEXT}"""
import functools


@functools.lru_cache
def helper(value):
    return value


class Repository:
    """Holds things."""

    def open(self):
        def inner():
            return 1
        return inner

    @property
    def size(self):
        return 0

    class Nested:
        async def fetch(self):
            return None
'''

GO_SOURCE = """package store

import "fmt"

type Entry struct {
	Key string
}

type Shape interface {
	Area() float64
}

type (
	Alias int
	Config struct {
		Name string
	}
)

type Small int

func New() *Entry {
	return &Entry{}
}

func (e *Entry) Describe() string {
	return fmt.Sprint(e.Key)
}

func (s Stack[T]) Push(value T) {
	_ = value
}
"""


# -- the indexer ------------------------------------------------------------------------------


def test_languages_are_known_by_extension_case_insensitively_and_some_by_name():
    assert builder.language_of("module.py") == "python"
    assert builder.language_of("MODULE.PY") == "python"
    assert builder.language_of("stubs.pyi") == "python"
    assert builder.language_of("main.go") == "go"
    assert builder.language_of("Makefile") == "make"
    assert builder.language_of("Dockerfile") == "docker"
    assert builder.language_of("go.mod") == "go-module"
    assert builder.language_of("picture.png") is None
    assert builder.language_of("noextension") is None


def test_python_definitions_have_exact_ranges_kinds_and_qualified_parents():
    definitions = builder.python_definitions(PYTHON_SOURCE)
    by_name = {name: rest for name, *rest in definitions}
    assert by_name["helper"] == ["function", None, 5, 7]  # the decorator line starts it
    assert by_name["Repository"] == ["class", None, 10, 24]
    assert by_name["open"] == ["method", "Repository", 13, 16]
    assert by_name["inner"] == ["function", "Repository.open", 14, 15]
    assert by_name["size"] == ["method", "Repository", 18, 20]
    assert by_name["Nested"] == ["class", "Repository", 22, 24]
    assert by_name["fetch"] == ["method", "Repository.Nested", 23, 24]
    assert len(definitions) == 7


def test_a_python_file_that_does_not_parse_has_no_definitions():
    assert builder.python_definitions("def broken(:\n    pass\n") == []
    assert builder.python_definitions("x = 1\x00") == []


def test_go_definitions_follow_gofmt_layout():
    definitions = builder.go_definitions(GO_SOURCE.splitlines())
    by_name = {name: rest for name, *rest in definitions}
    assert by_name["Entry"] == ["type", None, 5, 7]
    assert by_name["Shape"] == ["type", None, 9, 11]
    assert by_name["Alias"] == ["type", None, 14, 14]
    assert by_name["Config"] == ["type", None, 15, 17]
    assert by_name["Small"] == ["type", None, 20, 20]
    assert by_name["New"] == ["func", None, 22, 24]
    assert by_name["Describe"] == ["method", "Entry", 26, 28]
    assert by_name["Push"] == ["method", "Stack", 30, 32]


def ask(index, sql, max_rows=200, max_characters=100_000):
    return index.query(sql, max_rows=max_rows, max_characters=max_characters)


def filled_index():
    index = builder.CodeIndex()
    index.replace_file("pkg/module.py", PYTHON_SOURCE)
    index.replace_file("pkg/store.go", GO_SOURCE)
    index.replace_file("docs/guide.md", "# Guide\n\ntext\n")
    return index


def test_the_index_has_the_files_and_the_definitions_and_never_a_files_text():
    index = filled_index()
    files = {row[0]: row[1:] for row in ask(index, "SELECT * FROM files")["rows"]}
    assert files["pkg/module.py"] == ["python", len(PYTHON_SOURCE.splitlines())]
    assert files["pkg/store.go"] == ["go", len(GO_SOURCE.splitlines())]
    assert files["docs/guide.md"] == ["markdown", 3]
    result = ask(
        index,
        "SELECT name, kind, parent, line_start, line_end FROM definitions WHERE path = "
        "'pkg/module.py' AND name = 'helper'",
    )
    assert result["columns"] == ["name", "kind", "parent", "line_start", "line_end"]
    assert result["rows"] == [["helper", "function", None, 5, 7]]
    assert index.counts() == {"n_files": 3, "n_definitions": 7 + 8}
    assert SECRET_TEXT.encode() not in index.serialize()


def test_replacing_a_file_swaps_its_rows_and_removing_it_drops_them():
    index = filled_index()
    index.replace_file("pkg/module.py", "def only():\n    return 1\n")
    rows = ask(index, "SELECT name FROM definitions WHERE path = 'pkg/module.py'")["rows"]
    assert rows == [["only"]]
    assert ask(index, "SELECT n_lines FROM files WHERE path = 'pkg/module.py'")["rows"] == [[2]]
    index.remove_file("pkg/module.py")
    assert ask(index, "SELECT COUNT(*) FROM files WHERE path = 'pkg/module.py'")["rows"] == [[0]]
    assert ask(index, "SELECT COUNT(*) FROM definitions WHERE path = 'pkg/module.py'")["rows"] == [
        [0]
    ]


def test_a_serialized_index_loads_into_a_new_one_that_can_be_changed():
    loaded = builder.CodeIndex(filled_index().serialize())
    assert loaded.counts() == {"n_files": 3, "n_definitions": 15}
    loaded.replace_file("added.py", "def added():\n    pass\n")
    assert ask(loaded, "SELECT name FROM definitions WHERE path = 'added.py'")["rows"] == [
        ["added"]
    ]


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO files VALUES ('x', 'y', 1)",
        "UPDATE files SET n_lines = 0",
        "DELETE FROM files",
        "DROP TABLE files",
        "CREATE TABLE extra (x)",
        "ATTACH DATABASE ':memory:' AS other",
        "PRAGMA query_only = OFF",
        "SELECT 1; DELETE FROM files",
    ],
)
def test_a_statement_that_is_not_one_select_is_refused_and_changes_nothing(statement):
    index = filled_index()
    with pytest.raises(builder.CodeIndexQueryError):
        ask(index, statement)
    assert index.counts()["n_files"] == 3


def test_a_refused_statement_leaves_the_index_writable_for_the_next_update():
    index = filled_index()
    with pytest.raises(builder.CodeIndexQueryError):
        ask(index, "DELETE FROM files")
    index.replace_file("later.py", "def later():\n    pass\n")
    assert index.counts()["n_files"] == 4


def test_a_query_that_is_wrong_says_what_is_wrong():
    index = filled_index()
    with pytest.raises(builder.CodeIndexQueryError, match="no such table"):
        ask(index, "SELECT * FROM nowhere")
    with pytest.raises(builder.CodeIndexQueryError, match="sql"):
        ask(index, "   ")
    with pytest.raises(builder.CodeIndexQueryError, match="characters"):
        ask(index, "SELECT 1 " + " " * builder.MAXIMUM_QUERY_CHARACTERS)


def test_an_answer_stops_at_the_row_cap_and_says_it_was_cut():
    index = builder.CodeIndex()
    for number in range(30):
        index.replace_file(f"f{number:02d}.py", "x = 1\n")
    answer = ask(index, "SELECT path FROM files ORDER BY path", max_rows=10)
    assert answer["row_count"] == 10 and answer["truncated"] is True
    assert answer["rows"][0] == ["f00.py"] and answer["rows"][-1] == ["f09.py"]
    whole = ask(index, "SELECT path FROM files", max_rows=30)
    assert whole["row_count"] == 30 and whole["truncated"] is False


def test_an_answer_stops_at_the_character_cap_and_says_it_was_cut():
    index = builder.CodeIndex()
    for number in range(30):
        index.replace_file(f"directory/with/a/long/name/f{number:02d}.py", "x = 1\n")
    answer = ask(index, "SELECT path FROM files", max_characters=300)
    assert answer["truncated"] is True and 0 < answer["row_count"] < 30


def test_a_query_that_needs_too_much_work_is_stopped(monkeypatch):
    monkeypatch.setattr(builder, "MAXIMUM_QUERY_STEPS", 20_000)
    index = filled_index()
    endless = (
        "WITH RECURSIVE count(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM count) "
        "SELECT MAX(n) FROM count"
    )
    with pytest.raises(builder.CodeIndexQueryError, match="too much work"):
        ask(index, endless)
    assert ask(index, "SELECT COUNT(*) FROM files")["rows"] == [[3]]


def test_updates_and_queries_from_many_threads_never_see_a_half_updated_file():
    index = builder.CodeIndex()
    stop = threading.Event()
    problems: "list[str]" = []

    def writer():
        number = 0
        while not stop.is_set():
            number += 1
            index.replace_file("same.py", "def one():\n    pass\n\n\ndef two():\n    pass\n")
            index.replace_file("same.py", "def three():\n    pass\n")

    def reader():
        for _ in range(300):
            rows = ask(index, "SELECT name FROM definitions WHERE path = 'same.py'")["rows"]
            names = sorted(row[0] for row in rows)
            if names not in ([], ["one", "two"], ["three"]):
                problems.append(str(names))

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        readers = [threading.Thread(target=reader) for _ in range(3)]
        for each in readers:
            each.start()
        for each in readers:
            each.join()
    finally:
        stop.set()
        thread.join()
    assert problems == []


def test_the_listing_key_depends_on_every_path_size_and_modification_time_and_not_on_order():
    entries = [("a.py", 10, "100.5"), ("b.py", 20, "200.5")]
    key = builder.listing_digest(entries)
    assert builder.listing_digest(list(reversed(entries))) == key
    assert builder.listing_digest([("a.py", 11, "100.5"), ("b.py", 20, "200.5")]) != key
    assert builder.listing_digest([("a.py", 10, "100.6"), ("b.py", 20, "200.5")]) != key
    assert builder.listing_digest([("c.py", 10, "100.5"), ("b.py", 20, "200.5")]) != key
    assert builder.listing_digest(entries[:1]) != key


def test_the_description_names_the_tool_the_root_the_row_cap_and_both_tables():
    text = builder.describe_index("query_code_index", "/workspace/repo", 200)
    assert "`query_code_index`" in text and "/workspace/repo" in text and "200" in text
    assert "after every tool call" in text
    assert "files(path, language, n_lines)" in text
    assert "definitions(path, name, kind, parent, line_start, line_end)" in text
    assert "not their text" in text and text.endswith("NULL at the top level\n")


def archive_of(members: "dict[str, bytes]", extra=None) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name, content in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
        for info in extra or ():
            tar.addfile(info)
    return buffer.getvalue()


def test_the_texts_of_an_archive_skip_members_that_are_not_files_or_leave_the_tree():
    link = tarfile.TarInfo("escape.py")
    link.type = tarfile.SYMTYPE
    link.linkname = "../../outside"
    archive = archive_of(
        {"inside.py": b"x = 1\n", "dir/inner.py": b"y = 2\n", "../up.py": b"no", "/abs.py": b"no"},
        extra=[link],
    )
    assert builder.texts_of_archive(archive) == {"inside.py": "x = 1\n", "dir/inner.py": "y = 2\n"}


# -- a sandbox the plugin can be run against ----------------------------------------------------


def make_repository(root: Path, extra_files: int = 0) -> Path:
    files = {
        "pkg/__init__.py": "",
        "pkg/module.py": PYTHON_SOURCE,
        "pkg/store.go": GO_SOURCE,
        "docs/guide.md": "# Guide\n\ntext\n",
        "setup.cfg": "[metadata]\nname = x\n",
        "Makefile": "all:\n\ttrue\n",
        "data/blob.png": "not indexed",
        ".git/config": "skipped",
        "node_modules/lib/index.js": "skipped",
        "pkg/__pycache__/module.cpython-312.pyc": "skipped",
        "thing.egg-info/PKG-INFO": "skipped",
        "build/output.py": "skipped",
    }
    for index in range(extra_files):
        files[f"filler/file_{index:03d}.txt"] = f"line one\nline two\nfile {index}\n"
    for relative_path, content in files.items():
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    (root / "link.py").symlink_to(root / "pkg" / "module.py")
    (root / "huge.json").write_bytes(b"0" * (builder.MAX_FILE_BYTES + 1))
    return root


class LocalShellSandbox:
    """A sandbox whose commands run on this host, so listing, archiving and decoding are the
    real ones. It keeps every command it ran and every file written into it."""

    def __init__(self):
        self.commands: "list[str]" = []
        self.written: "list[str]" = []
        self.fail_listing_after: "int | None" = None

    def exec(self, command, workdir="/", timeout=60):
        self.commands.append(command)
        if self.fail_listing_after is not None and "find -H" in command:
            if len(self.listing_commands()) > self.fail_listing_after:
                raise RuntimeError("the sandbox stopped answering")
        completed = subprocess.run(
            ["sh", "-c", command], capture_output=True, text=True, cwd="/", check=False
        )
        return completed.stdout + completed.stderr, completed.returncode

    def write_file_bytes(self, path, data):
        self.written.append(path)

    def write_file(self, path, content):
        self.written.append(path)

    def listing_commands(self):
        return [command for command in self.commands if "find -H" in command]

    def fetch_commands(self):
        return [command for command in self.commands if "tar -cf -" in command]


@pytest.fixture
def workspace(tmp_path):
    return SimpleNamespace(
        root=make_repository(tmp_path / "repo", extra_files=60),
        cache=tmp_path / "cache",
        tmp=tmp_path,
    )


def options_for(workspace, **overrides):
    return {"root": str(workspace.root), "cache_dir": str(workspace.cache), **overrides}


def make_runtime(workspace, sandbox, plugin_options=None, server=None, **options):
    plugin = FilesystemMetadataIndex({**options_for(workspace), **(plugin_options or {})})
    skill = SimpleNamespace(prompt=SKILL_PROMPT)
    runtime = PluginRuntime(
        [plugin],
        registry=PluginRegistry(),
        sandbox=sandbox,
        skill=skill,
        llm_handler_server=server,
        data_logger=server._data_logger if server is not None else None,
        **options,
    )
    events: list = []
    runtime.handle.record_event = lambda kind, payload, call_label=None: events.append(
        (kind, payload)
    )
    runtime.recorded = events
    return runtime, plugin


def start_run(runtime, sandbox):
    runtime.attach()
    runtime.apply_sandbox_engine_start(sandbox, agconfig(), runtime.handle.skill)
    runtime.query_tool = {tool.name: tool for tool in runtime.collect_host_tools()}[QUERY_TOOL_NAME]


def query(runtime, sql) -> dict:
    return runtime.query_tool(agdata(sql=sql)).to_dict()


def rows(runtime, sql) -> list:
    answer = query(runtime, sql)
    assert "error" not in answer, answer
    return answer["rows"]


def events_of(runtime, kind) -> list:
    return [payload for recorded, payload in runtime.recorded if recorded == kind]


# -- building the index at the start of a run ---------------------------------------------------


def test_a_run_gets_an_index_of_its_code_that_the_model_queries_through_a_tool(workspace):
    sandbox = LocalShellSandbox()
    runtime, _plugin = make_runtime(workspace, sandbox)
    start_run(runtime, sandbox)
    paths = {row[0] for row in rows(runtime, "SELECT path FROM files")}
    assert "pkg/module.py" in paths and "filler/file_059.txt" in paths
    assert not any(path.startswith((".git", "node_modules", "build")) for path in paths)
    assert "link.py" not in paths and "huge.json" not in paths and "data/blob.png" not in paths
    assert ["Repository", "class", None, 10, 24] in rows(
        runtime,
        "SELECT name, kind, parent, line_start, line_end FROM definitions "
        "WHERE path = 'pkg/module.py'",
    )
    assert rows(runtime, "SELECT name FROM definitions WHERE name = 'Describe'") == [["Describe"]]


def test_the_tool_is_declared_with_a_sql_argument(workspace):
    runtime, _plugin = make_runtime(workspace, LocalShellSandbox())
    (tool,) = runtime.collect_host_tools()
    assert tool.name == QUERY_TOOL_NAME == "query_code_index"
    assert tool.params["required"] == ["sql"]
    assert "files(path, language, n_lines)" in tool.description


def test_nothing_is_written_into_the_sandbox_and_the_commands_it_runs_only_read(workspace):
    sandbox = LocalShellSandbox()
    runtime, _plugin = make_runtime(workspace, sandbox)
    start_run(runtime, sandbox)
    runtime.tool_call_completed("bash", "call_1", "success")
    runtime.detach()
    assert sandbox.written == []
    assert sandbox.commands
    for command in sandbox.commands:
        assert command.startswith(("test -d ", "find -H ", "cd ")), command
        assert " rm " not in command and "chmod" not in command and "mkdir" not in command


def test_the_tool_refuses_a_statement_that_would_change_the_index(workspace):
    sandbox = LocalShellSandbox()
    runtime, _plugin = make_runtime(workspace, sandbox)
    start_run(runtime, sandbox)
    assert "error" in query(runtime, "DELETE FROM files")
    assert "error" in query(runtime, "SELECT 1; SELECT 2")
    assert "no such table" in query(runtime, "SELECT * FROM nowhere")["error"]
    assert rows(runtime, "SELECT COUNT(*) FROM files") == [[66]]


def test_the_tool_answers_are_capped_by_the_options(workspace):
    sandbox = LocalShellSandbox()
    runtime, _plugin = make_runtime(workspace, sandbox, {"max_rows": 5})
    start_run(runtime, sandbox)
    answer = query(runtime, "SELECT path FROM files")
    assert answer["row_count"] == 5 and answer["truncated"] is True


def test_the_run_reports_what_it_built_and_whether_the_cache_was_used(workspace):
    sandbox = LocalShellSandbox()
    runtime, _plugin = make_runtime(workspace, sandbox)
    start_run(runtime, sandbox)
    details = events_of(runtime, "plugin_applied")[0]["details"]
    assert details["indexed_files"] == 66 and details["n_files"] == 66
    assert details["cache_hit"] is False and details["db_bytes"] > 0
    assert details["n_definitions"] >= 15
    assert (workspace.cache / next(workspace.cache.iterdir()).name / "meta.json").is_file()


def test_a_second_run_over_unchanged_code_loads_the_cached_index_without_copying_the_code(
    workspace,
):
    first_sandbox = LocalShellSandbox()
    first, _plugin = make_runtime(workspace, first_sandbox)
    start_run(first, first_sandbox)
    assert len(first_sandbox.fetch_commands()) >= 1
    first.detach()
    second_sandbox = LocalShellSandbox()
    second, _plugin = make_runtime(workspace, second_sandbox)
    start_run(second, second_sandbox)
    assert second_sandbox.fetch_commands() == []
    assert events_of(second, "plugin_applied")[0]["details"]["cache_hit"] is True
    assert rows(second, "SELECT COUNT(*) FROM files") == [[66]]
    assert ["Repository", "class", None, 10, 24] in rows(
        second,
        "SELECT name, kind, parent, line_start, line_end FROM definitions "
        "WHERE path = 'pkg/module.py'",
    )
    assert len(list(workspace.cache.iterdir())) == 1


def test_a_cached_index_that_cannot_be_read_is_built_again(workspace):
    first_sandbox = LocalShellSandbox()
    first, _plugin = make_runtime(workspace, first_sandbox)
    start_run(first, first_sandbox)
    first.detach()
    (database,) = workspace.cache.glob("*/code.db")
    database.write_bytes(b"this is not a database")
    second_sandbox = LocalShellSandbox()
    second, _plugin = make_runtime(workspace, second_sandbox)
    start_run(second, second_sandbox)
    assert len(second_sandbox.fetch_commands()) >= 1
    assert rows(second, "SELECT COUNT(*) FROM files") == [[66]]


def test_changes_made_during_a_run_do_not_reach_the_cache_of_the_start(workspace):
    sandbox = LocalShellSandbox()
    first, _plugin = make_runtime(workspace, sandbox)
    start_run(first, sandbox)
    (workspace.root / "added.py").write_text("def added():\n    return 1\n")
    first.tool_call_completed("bash", "call_1", "success")
    assert rows(first, "SELECT name FROM definitions WHERE path = 'added.py'") == [["added"]]
    first.detach()
    (workspace.root / "added.py").unlink()
    second, _plugin = make_runtime(workspace, LocalShellSandbox())
    start_run(second, LocalShellSandbox())
    assert rows(second, "SELECT COUNT(*) FROM definitions WHERE path = 'added.py'") == [[0]]


def test_changed_code_gets_a_new_index_even_when_a_files_size_stays_the_same(workspace):
    sandbox = LocalShellSandbox()
    first, _plugin = make_runtime(workspace, sandbox)
    start_run(first, sandbox)
    module = workspace.root / "pkg" / "module.py"
    original = module.read_text()
    module.write_text(original.replace("helper", "helpar"))
    os.utime(module, (1_900_000_000, 1_900_000_000))
    second, _plugin = make_runtime(workspace, sandbox)
    start_run(second, sandbox)
    assert rows(second, "SELECT name FROM definitions WHERE name = 'helpar'") == [["helpar"]]
    assert len(list(workspace.cache.iterdir())) == 2


def test_the_files_are_fetched_in_batches_that_fit_one_command(workspace, monkeypatch):
    monkeypatch.setattr(plugin_module, "_FETCH_BATCH_COMMAND_CHARACTERS", 400)
    sandbox = LocalShellSandbox()
    runtime, _plugin = make_runtime(workspace, sandbox)
    start_run(runtime, sandbox)
    assert len(sandbox.fetch_commands()) > 3
    assert max(len(command) for command in sandbox.fetch_commands()) < 1_000
    assert rows(runtime, "SELECT COUNT(*) FROM files") == [[66]]


def test_a_tree_with_too_few_files_gets_no_index_no_description_and_a_tool_that_says_so(workspace):
    small = workspace.tmp / "small_repo"
    small.mkdir()
    (small / "only.py").write_text("x = 1\n")
    sandbox = LocalShellSandbox()
    runtime, _plugin = make_runtime(workspace, sandbox, {"root": str(small)})
    start_run(runtime, sandbox)
    assert runtime.state.plugin_run_state("filesystem_metadata_index")["index_ready"] is False
    assert "no code index" in query(runtime, "SELECT 1")["error"]
    assert sandbox.fetch_commands() == []


def test_the_default_minimum_is_fifty_files(workspace):
    assert FilesystemMetadataIndexOptions().min_files == 50
    sandbox = LocalShellSandbox()
    just_under = workspace.tmp / "just_under"
    just_under.mkdir()
    for index in range(49):
        (just_under / f"f{index}.py").write_text("x = 1\n")
    runtime, _plugin = make_runtime(workspace, sandbox, {"root": str(just_under)})
    start_run(runtime, sandbox)
    assert runtime.state.plugin_run_state("filesystem_metadata_index")["index_ready"] is False
    (just_under / "f49.py").write_text("x = 1\n")
    again, _plugin = make_runtime(workspace, sandbox, {"root": str(just_under)})
    start_run(again, sandbox)
    assert rows(again, "SELECT COUNT(*) FROM files") == [[50]]


def test_a_missing_root_is_recorded_as_a_plugin_error_and_the_run_goes_on(workspace):
    sandbox = LocalShellSandbox()
    runtime, _plugin = make_runtime(workspace, sandbox, {"root": str(workspace.tmp / "absent")})
    start_run(runtime, sandbox)
    errors = events_of(runtime, "plugin_error")
    assert len(errors) == 1 and errors[0]["point"] == "sandbox_engine_start"
    assert runtime.state.plugin_run_state("filesystem_metadata_index")["index_ready"] is False


def test_the_index_is_closed_when_the_run_detaches(workspace):
    sandbox = LocalShellSandbox()
    runtime, _plugin = make_runtime(workspace, sandbox)
    start_run(runtime, sandbox)
    assert rows(runtime, "SELECT COUNT(*) FROM files") == [[66]]
    runtime.detach()
    assert "no code index" in query(runtime, "SELECT 1")["error"]


def test_options_are_checked_when_the_plugin_is_built():
    with pytest.raises(ValueError, match="prompt_target"):
        FilesystemMetadataIndex({"prompt_target": "nowhere"})
    with pytest.raises(ValueError, match="min_files"):
        FilesystemMetadataIndex({"min_files": 0})
    with pytest.raises(ValueError, match="max_rows"):
        FilesystemMetadataIndex({"max_rows": 0})


def test_the_listing_leaves_out_skipped_directories_links_large_files_and_unknown_types(
    workspace,
):
    sandbox = LocalShellSandbox()
    plugin = FilesystemMetadataIndex(options_for(workspace))
    found = plugin._list_files(sandbox)
    assert "pkg/module.py" in found and "Makefile" in found and "setup.cfg" in found
    for left_out in (
        "link.py",
        "huge.json",
        "data/blob.png",
        ".git/config",
        "node_modules/lib/index.js",
        "build/output.py",
        "thing.egg-info/PKG-INFO",
    ):
        assert left_out not in found
    size, modified = found["pkg/module.py"]
    assert size == len(PYTHON_SOURCE) and "." in modified


# -- keeping the index current after every tool call ---------------------------------------------


def test_after_a_tool_call_the_index_follows_new_changed_and_removed_files(workspace):
    sandbox = LocalShellSandbox()
    runtime, _plugin = make_runtime(workspace, sandbox)
    start_run(runtime, sandbox)
    (workspace.root / "added.py").write_text("def added():\n    return 1\n")
    (workspace.root / "pkg" / "module.py").write_text("def rewritten():\n    return 2\n")
    (workspace.root / "docs" / "guide.md").unlink()
    runtime.tool_call_completed("bash", "call_1", "success")
    assert rows(runtime, "SELECT name FROM definitions WHERE path = 'added.py'") == [["added"]]
    assert rows(runtime, "SELECT name FROM definitions WHERE path = 'pkg/module.py'") == [
        ["rewritten"]
    ]
    assert rows(runtime, "SELECT COUNT(*) FROM files WHERE path = 'docs/guide.md'") == [[0]]
    assert rows(runtime, "SELECT COUNT(*) FROM files") == [[66]]  # one added, one removed


def test_only_the_new_and_changed_files_are_read_from_the_sandbox(workspace):
    sandbox = LocalShellSandbox()
    runtime, _plugin = make_runtime(workspace, sandbox)
    start_run(runtime, sandbox)
    before = len(sandbox.fetch_commands())
    (workspace.root / "added.py").write_text("def added():\n    return 1\n")
    (workspace.root / "pkg" / "__init__.py").write_text("VALUE = 1\n")
    runtime.tool_call_completed("bash", "call_1", "success")
    fetched = sandbox.fetch_commands()[before:]
    assert len(fetched) == 1
    assert "added.py" in fetched[0] and "pkg/__init__.py" in fetched[0]
    assert "module.py" not in fetched[0] and "store.go" not in fetched[0]


def test_a_tool_call_that_changed_no_file_lists_the_files_and_reads_none(workspace):
    sandbox = LocalShellSandbox()
    runtime, _plugin = make_runtime(workspace, sandbox)
    start_run(runtime, sandbox)
    fetches, listings = len(sandbox.fetch_commands()), len(sandbox.listing_commands())
    runtime.tool_call_completed("bash", "call_1", "success")
    assert len(sandbox.fetch_commands()) == fetches
    assert len(sandbox.listing_commands()) == listings + 1
    assert events_of(runtime, "filesystem_metadata_index_refresh") == []


def test_a_refresh_that_changed_something_is_recorded_with_its_counts(workspace):
    sandbox = LocalShellSandbox()
    runtime, _plugin = make_runtime(workspace, sandbox)
    start_run(runtime, sandbox)
    (workspace.root / "added.py").write_text("def added():\n    return 1\n")
    (workspace.root / "setup.cfg").unlink()
    runtime.tool_call_completed("edit", "call_1", "success")
    (refresh,) = events_of(runtime, "filesystem_metadata_index_refresh")
    assert refresh["plugin"] == "filesystem_metadata_index" and refresh["tool_name"] == "edit"
    assert refresh["files_indexed"] == 1 and refresh["files_removed"] == 1
    assert refresh["unreadable"] == 0


def test_a_call_of_the_index_tool_itself_does_not_trigger_a_refresh(workspace):
    sandbox = LocalShellSandbox()
    runtime, _plugin = make_runtime(workspace, sandbox)
    start_run(runtime, sandbox)
    listings = len(sandbox.listing_commands())
    runtime.tool_call_completed(f"mcp__agency__{QUERY_TOOL_NAME}", "call_1", "success")
    runtime.tool_call_admitted(QUERY_TOOL_NAME, "call_2")
    assert len(sandbox.listing_commands()) == listings
    assert runtime.state.plugin_run_state("filesystem_metadata_index")["stale"] is False


def test_a_query_made_while_a_tool_call_is_running_first_brings_the_index_up_to_date(workspace):
    sandbox = LocalShellSandbox()
    runtime, _plugin = make_runtime(workspace, sandbox)
    start_run(runtime, sandbox)
    runtime.tool_call_admitted("bash", "call_1")
    (workspace.root / "added.py").write_text("def added():\n    return 1\n")
    assert rows(runtime, "SELECT name FROM definitions WHERE path = 'added.py'") == [["added"]]
    assert runtime.state.plugin_run_state("filesystem_metadata_index")["stale"] is False


def test_a_query_with_no_tool_call_in_flight_does_not_list_the_files(workspace):
    sandbox = LocalShellSandbox()
    runtime, _plugin = make_runtime(workspace, sandbox)
    start_run(runtime, sandbox)
    runtime.tool_call_admitted("bash", "call_1")
    runtime.tool_call_completed("bash", "call_1", "success")
    listings = len(sandbox.listing_commands())
    rows(runtime, "SELECT COUNT(*) FROM files")
    rows(runtime, "SELECT COUNT(*) FROM files")
    assert len(sandbox.listing_commands()) == listings


def test_a_refresh_that_fails_is_a_plugin_error_the_index_stays_and_the_next_query_retries(
    workspace,
):
    sandbox = LocalShellSandbox()
    runtime, _plugin = make_runtime(workspace, sandbox)
    start_run(runtime, sandbox)
    sandbox.fail_listing_after = len(sandbox.listing_commands())
    (workspace.root / "added.py").write_text("def added():\n    return 1\n")
    runtime.tool_call_admitted("bash", "call_1")
    runtime.tool_call_completed("bash", "call_1", "success")
    errors = events_of(runtime, "plugin_error")
    assert len(errors) == 1 and "stopped answering" in errors[0]["error"]
    assert rows(runtime, "SELECT COUNT(*) FROM files") == [[66]]
    assert len(events_of(runtime, "plugin_error")) == 2  # the query tried again and failed again
    sandbox.fail_listing_after = None
    assert rows(runtime, "SELECT name FROM definitions WHERE path = 'added.py'") == [["added"]]


# -- the description in the prompt ------------------------------------------------------------


def system_with_schema():
    return f"{SKILL_PROMPT}\nInput JSON format:\n" + '{"repo_path": "str"}'


def request_messages(system_text=None):
    return [
        {
            "role": "system",
            "blocks": [{"type": "text", "text": system_text or system_with_schema()}],
        },
        {"role": "user", "blocks": [{"type": "text", "text": "[HARNESS SYSTEM] New Skill Input"}]},
    ]


def make_prompt_server(workspace, sandbox, plugin_options=None):
    server, _ = server_with([[]])
    backend = RecordingBackend([GOOD_TOOL])
    server._backend = backend
    runtime, plugin = make_runtime(workspace, sandbox, plugin_options, server=server)
    server._plugin_runtime = runtime
    return server, backend, runtime


def sent_text(backend, index=-1):
    chat = split_request_envelope(backend.requests[index]["messages"])[0]
    return [[block.get("text") for block in message["blocks"]] for message in chat]


def expected_description(workspace, max_rows=200):
    return builder.describe_index(QUERY_TOOL_NAME, str(workspace.root), max_rows)


def test_the_description_goes_right_after_the_skills_prompt(workspace):
    sandbox = LocalShellSandbox()
    server, backend, runtime = make_prompt_server(workspace, sandbox)
    start_run(runtime, sandbox)
    server.dispatch({"messages": request_messages()})
    system, user = sent_text(backend)
    assert system == [
        f"{SKILL_PROMPT}\n\n{expected_description(workspace)}\nInput JSON format:\n"
        + '{"repo_path": "str"}'
    ]
    assert user == ["[HARNESS SYSTEM] New Skill Input"]


def test_the_description_names_the_tool_and_the_root_of_the_run(workspace):
    sandbox = LocalShellSandbox()
    server, backend, runtime = make_prompt_server(workspace, sandbox)
    start_run(runtime, sandbox)
    server.dispatch({"messages": request_messages()})
    system_text = sent_text(backend)[0][0]
    assert f"`{QUERY_TOOL_NAME}`" in system_text and f"under {workspace.root}" in system_text


def test_the_description_appears_once_on_every_request_and_the_record_is_untouched(workspace):
    sandbox = LocalShellSandbox()
    server, backend, runtime = make_prompt_server(workspace, sandbox)
    start_run(runtime, sandbox)
    for _ in range(3):
        server.dispatch({"messages": request_messages()})
    description = expected_description(workspace)
    assert [sent_text(backend, i)[0][0].count(description) for i in range(3)] == [1, 1, 1]
    hashes = server._transcript[-1]["harness_message_hashes"]
    recorded = [
        payload.get("text")
        for digest in hashes
        for _hash, payload in server.message_store.payloads(digest)
    ]
    assert recorded[0] == system_with_schema()


def test_without_an_index_the_prompt_is_not_touched(workspace):
    sandbox = LocalShellSandbox()
    small = workspace.tmp / "small_repo"
    small.mkdir()
    (small / "only.py").write_text("x = 1\n")
    server, backend, runtime = make_prompt_server(workspace, sandbox, {"root": str(small)})
    start_run(runtime, sandbox)
    server.dispatch({"messages": request_messages()})
    assert sent_text(backend)[0] == [system_with_schema()]
    assert server.message_store.message_patch_lookup == {}


def test_before_the_engine_has_started_the_run_nothing_is_added(workspace):
    sandbox = LocalShellSandbox()
    server, backend, _runtime = make_prompt_server(workspace, sandbox)
    server.dispatch({"messages": request_messages()})
    assert sent_text(backend)[0] == [system_with_schema()]


def test_a_prompt_the_harness_does_not_carry_gets_the_description_in_the_first_user_message(
    workspace,
):
    sandbox = LocalShellSandbox()
    server, backend, runtime = make_prompt_server(workspace, sandbox)
    start_run(runtime, sandbox)
    server.dispatch({"messages": request_messages("A different system prompt.")})
    system, user = sent_text(backend)
    assert system == ["A different system prompt."]
    assert user == ["[HARNESS SYSTEM] New Skill Input", expected_description(workspace)]


def test_the_first_user_message_can_be_chosen_as_the_place(workspace):
    sandbox = LocalShellSandbox()
    server, backend, runtime = make_prompt_server(
        workspace, sandbox, {"prompt_target": "first_user_message"}
    )
    start_run(runtime, sandbox)
    server.dispatch({"messages": request_messages()})
    system, user = sent_text(backend)
    assert system == [system_with_schema()]
    assert user[-1] == expected_description(workspace)


def test_the_description_follows_the_prompt_when_the_cli_puts_it_in_a_user_block(workspace):
    sandbox = LocalShellSandbox()
    server, backend, runtime = make_prompt_server(workspace, sandbox)
    start_run(runtime, sandbox)
    messages = [
        {"role": "user", "blocks": [{"type": "text", "text": f"Context\n\n{system_with_schema()}"}]}
    ]
    server.dispatch({"messages": messages})
    assert sent_text(backend)[0] == [
        f"Context\n\n{SKILL_PROMPT}\n\n{expected_description(workspace)}\nInput JSON format:\n"
        + '{"repo_path": "str"}'
    ]

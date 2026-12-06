"""Filesystem metadata index: the indexer, and the plugin that puts an index into a sandbox."""

from __future__ import annotations

import os
import sqlite3
import stat
import subprocess
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from agency.configs.agconfig import agconfig
from agency.llm.message_store import split_request_envelope
from agency.plugin_infra import PluginRegistry, PluginRuntime
from plugins.cost_optimization import _filesystem_metadata_index_builder as builder
from plugins.cost_optimization.filesystem_metadata_index import (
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


def test_the_indexed_files_leave_out_skipped_directories_links_large_files_and_unknown_types(
    tmp_path,
):
    root = make_repository(tmp_path / "repo")
    found = [path.relative_to(root).as_posix() for path in builder.indexed_files(root)]
    assert found == [
        "Makefile",
        "docs/guide.md",
        "pkg/__init__.py",
        "pkg/module.py",
        "pkg/store.go",
        "setup.cfg",
    ]


def test_the_index_has_the_files_and_the_definitions_and_never_a_files_text(tmp_path):
    root = make_repository(tmp_path / "repo")
    database = tmp_path / "out" / builder.DATABASE_NAME
    counts = builder.build_index(root, database)
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    files = dict(
        (path, (language, n_lines))
        for path, language, n_lines in connection.execute("SELECT * FROM files")
    )
    assert files["pkg/module.py"] == ("python", len(PYTHON_SOURCE.splitlines()))
    assert files["pkg/store.go"] == ("go", len(GO_SOURCE.splitlines()))
    assert files["Makefile"] == ("make", 2)
    assert "data/blob.png" not in files and "link.py" not in files
    definitions = connection.execute(
        "SELECT name, kind, parent, line_start, line_end FROM definitions WHERE path = ?",
        ("pkg/module.py",),
    ).fetchall()
    assert ("helper", "function", None, 5, 7) in definitions
    assert counts["n_files"] == 6 and counts["n_definitions"] == 7 + 8
    assert counts["db_bytes"] == database.stat().st_size
    indexes = {row[1] for row in connection.execute("PRAGMA index_list(definitions)")}
    assert indexes == {"definitions_name", "definitions_path"}
    connection.close()
    assert SECRET_TEXT.encode() not in database.read_bytes()


def test_the_index_file_is_read_only_and_no_temporary_file_is_left(tmp_path):
    root = make_repository(tmp_path / "repo")
    database = tmp_path / "out" / builder.DATABASE_NAME
    builder.build_index(root, database)
    assert stat.S_IMODE(database.stat().st_mode) == 0o444
    assert [path.name for path in database.parent.iterdir()] == [builder.DATABASE_NAME]


def test_the_listing_key_depends_on_every_path_size_and_modification_time_and_not_on_order():
    entries = [("a.py", 10, 100), ("b.py", 20, 200)]
    key = builder.listing_digest(entries)
    assert builder.listing_digest(list(reversed(entries))) == key
    assert builder.listing_digest([("a.py", 11, 100), ("b.py", 20, 200)]) != key
    assert builder.listing_digest([("a.py", 10, 101), ("b.py", 20, 200)]) != key
    assert builder.listing_digest([("c.py", 10, 100), ("b.py", 20, 200)]) != key
    assert builder.listing_digest(entries[:1]) != key


def test_the_description_names_the_database_the_root_and_both_tables():
    text = builder.describe_index("/index", "/workspace/repo")
    assert "/index/code.db" in text and "/workspace/repo" in text
    assert "sqlite3 -readonly /index/code.db" in text
    assert "files(path, language, n_lines)" in text
    assert "definitions(path, name, kind, parent, line_start, line_end)" in text
    assert "not their text" in text and text.endswith("NULL at the top level\n")


def test_extraction_skips_members_that_would_leave_the_tree(tmp_path):
    archive = tmp_path / "tree.tar"
    inside = tmp_path / "inside.py"
    inside.write_text("x = 1\n")
    with tarfile.open(archive, "w") as tar:
        tar.add(inside, arcname="inside.py")
        escaping = tarfile.TarInfo("escape.py")
        escaping.type = tarfile.SYMTYPE
        escaping.linkname = "../../outside"
        tar.addfile(escaping)
    destination = tmp_path / "tree"
    destination.mkdir()
    builder.extract_tar_safely(archive, destination)
    assert [path.name for path in destination.iterdir()] == ["inside.py"]


# -- the plugin -------------------------------------------------------------------------------


class LocalShellSandbox:
    """A sandbox whose commands run on this host, so listing, copying and permissions are
    the real ones."""

    def __init__(self):
        self.commands: "list[str]" = []

    def exec(self, command, workdir="/", timeout=60):
        self.commands.append(command)
        completed = subprocess.run(
            ["sh", "-c", command], capture_output=True, text=True, cwd="/", check=False
        )
        return completed.stdout + completed.stderr, completed.returncode

    def read_file_bytes(self, path):
        return Path(path).read_bytes()

    def write_file_bytes(self, path, data):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(data)

    def archive_commands(self):
        return [command for command in self.commands if command.startswith("tar ")]


@pytest.fixture
def workspace(tmp_path):
    yield SimpleNamespace(
        root=make_repository(tmp_path / "repo", extra_files=60),
        mount=tmp_path / "sandbox_index",
        cache=tmp_path / "cache",
        tmp=tmp_path,
    )
    subprocess.run(["chmod", "-R", "u+w", str(tmp_path)], check=False)


def options_for(workspace, **overrides):
    return {
        "root": str(workspace.root),
        "mount": str(workspace.mount),
        "cache_dir": str(workspace.cache),
        **overrides,
    }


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
    return runtime, plugin


def start_run(runtime, sandbox):
    runtime.attach()
    runtime.apply_sandbox_engine_start(sandbox, agconfig(), runtime.handle.skill)


def query(workspace, sql, *parameters):
    connection = sqlite3.connect(f"file:{workspace.mount}/code.db?mode=ro", uri=True)
    try:
        return connection.execute(sql, parameters).fetchall()
    finally:
        connection.close()


def test_a_run_gets_an_index_of_its_code_in_the_sandbox(workspace):
    sandbox = LocalShellSandbox()
    runtime, _plugin = make_runtime(workspace, sandbox)
    start_run(runtime, sandbox)
    paths = {row[0] for row in query(workspace, "SELECT path FROM files")}
    assert "pkg/module.py" in paths and "filler/file_059.txt" in paths
    assert not any(path.startswith((".git", "node_modules", "build")) for path in paths)
    assert "link.py" not in paths and "huge.json" not in paths and "data/blob.png" not in paths
    assert ("Repository", "class", None, 10, 24) in query(
        workspace,
        "SELECT name, kind, parent, line_start, line_end FROM definitions WHERE path = ?",
        "pkg/module.py",
    )
    assert query(workspace, "SELECT name FROM definitions WHERE name = 'Describe'") == [
        ("Describe",)
    ]


def test_the_index_in_the_sandbox_is_read_only_and_holds_no_file_text(workspace):
    sandbox = LocalShellSandbox()
    runtime, _plugin = make_runtime(workspace, sandbox)
    start_run(runtime, sandbox)
    database = workspace.mount / "code.db"
    assert stat.S_IMODE(database.stat().st_mode) == 0o444
    assert stat.S_IMODE(workspace.mount.stat().st_mode) == 0o555
    assert SECRET_TEXT.encode() not in database.read_bytes()
    with pytest.raises(sqlite3.OperationalError):
        connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
        connection.execute("INSERT INTO files VALUES ('x', 'y', 1)")


def test_the_run_reports_what_it_built_and_whether_the_cache_was_used(workspace):
    sandbox = LocalShellSandbox()
    runtime, _plugin = make_runtime(workspace, sandbox)
    events = []
    runtime.handle.record_event = lambda kind, payload, call_label=None: events.append(
        (kind, payload)
    )
    start_run(runtime, sandbox)
    details = next(payload for kind, payload in events if kind == "plugin_applied")["details"]
    assert details["indexed_files"] == 66
    assert details["cache_hit"] is False and details["db_bytes"] > 0
    assert (workspace.cache / next(workspace.cache.iterdir()).name / "meta.json").is_file()


def test_a_second_run_over_unchanged_code_reuses_the_cached_index_without_copying_the_code(
    workspace,
):
    first_sandbox = LocalShellSandbox()
    first, _plugin = make_runtime(workspace, first_sandbox)
    start_run(first, first_sandbox)
    assert len(first_sandbox.archive_commands()) == 1
    first.detach()
    second_sandbox = LocalShellSandbox()
    second, _plugin = make_runtime(workspace, second_sandbox)
    start_run(second, second_sandbox)
    assert second_sandbox.archive_commands() == []
    assert second.plugins[0].options.cache_dir == str(workspace.cache)
    assert query(workspace, "SELECT COUNT(*) FROM files") == [(66,)]
    assert len(list(workspace.cache.iterdir())) == 1


def test_the_installed_index_replaces_the_one_of_an_earlier_run(workspace):
    sandbox = LocalShellSandbox()
    first, _plugin = make_runtime(workspace, sandbox)
    start_run(first, sandbox)
    first_bytes = (workspace.mount / "code.db").read_bytes()
    (workspace.root / "added.py").write_text("def added():\n    return 1\n")
    second, _plugin = make_runtime(workspace, sandbox)
    start_run(second, sandbox)
    assert (workspace.mount / "code.db").read_bytes() != first_bytes
    assert query(workspace, "SELECT name FROM definitions WHERE path = 'added.py'") == [("added",)]


def test_changed_code_gets_a_new_index_even_when_a_files_size_stays_the_same(workspace):
    sandbox = LocalShellSandbox()
    first, _plugin = make_runtime(workspace, sandbox)
    start_run(first, sandbox)
    target = workspace.root / "pkg" / "__init__.py"
    target.write_text("")
    module = workspace.root / "pkg" / "module.py"
    original = module.read_text()
    module.write_text(original.replace("helper", "helpar"))
    os.utime(module, (1_900_000_000, 1_900_000_000))
    second, _plugin = make_runtime(workspace, sandbox)
    start_run(second, sandbox)
    assert query(workspace, "SELECT name FROM definitions WHERE name = 'helpar'") == [("helpar",)]
    assert len(list(workspace.cache.iterdir())) == 2


def test_a_tree_with_too_few_files_gets_no_index_and_no_description(workspace):
    small = workspace.tmp / "small_repo"
    small.mkdir()
    (small / "only.py").write_text("x = 1\n")
    sandbox = LocalShellSandbox()
    runtime, _plugin = make_runtime(workspace, sandbox, {"root": str(small)})
    start_run(runtime, sandbox)
    assert not workspace.mount.exists()
    assert runtime.state.plugin_run_state("filesystem_metadata_index")["index_ready"] is False


def test_the_default_minimum_is_fifty_files(workspace):
    options = FilesystemMetadataIndexOptions()
    assert options.min_files == 50 and options.mount == "/index"
    sandbox = LocalShellSandbox()
    just_under = workspace.tmp / "just_under"
    just_under.mkdir()
    for index in range(49):
        (just_under / f"f{index}.py").write_text("x = 1\n")
    runtime, _plugin = make_runtime(workspace, sandbox, {"root": str(just_under)})
    start_run(runtime, sandbox)
    assert not workspace.mount.exists()
    (just_under / "f49.py").write_text("x = 1\n")
    again, _plugin = make_runtime(workspace, sandbox, {"root": str(just_under)})
    start_run(again, sandbox)
    assert (workspace.mount / "code.db").is_file()


def test_a_stale_index_is_removed_when_the_tree_no_longer_qualifies(workspace):
    sandbox = LocalShellSandbox()
    first, _plugin = make_runtime(workspace, sandbox)
    start_run(first, sandbox)
    assert workspace.mount.exists()
    small = workspace.tmp / "small_repo"
    small.mkdir()
    (small / "only.py").write_text("x = 1\n")
    second, _plugin = make_runtime(workspace, sandbox, {"root": str(small)})
    start_run(second, sandbox)
    assert not workspace.mount.exists()


def test_a_missing_root_is_recorded_as_a_plugin_error_and_the_run_goes_on(workspace):
    sandbox = LocalShellSandbox()
    events = []
    runtime, _plugin = make_runtime(workspace, sandbox, {"root": str(workspace.tmp / "absent")})
    runtime.handle.record_event = lambda kind, payload, call_label=None: events.append(
        (kind, payload)
    )
    start_run(runtime, sandbox)
    errors = [payload for kind, payload in events if kind == "plugin_error"]
    assert len(errors) == 1 and errors[0]["point"] == "sandbox_engine_start"
    assert runtime.state.plugin_run_state("filesystem_metadata_index")["index_ready"] is False
    assert not workspace.mount.exists()


def test_the_index_is_removed_from_the_sandbox_when_the_run_detaches(workspace):
    sandbox = LocalShellSandbox()
    runtime, _plugin = make_runtime(workspace, sandbox)
    start_run(runtime, sandbox)
    assert workspace.mount.exists()
    runtime.detach()
    assert not workspace.mount.exists()


def test_the_index_can_be_left_in_the_sandbox_when_the_run_detaches(workspace):
    sandbox = LocalShellSandbox()
    runtime, _plugin = make_runtime(workspace, sandbox, {"remove_on_detach": False})
    start_run(runtime, sandbox)
    runtime.detach()
    assert (workspace.mount / "code.db").is_file()


def test_options_are_checked_when_the_plugin_is_built():
    with pytest.raises(ValueError, match="prompt_target"):
        FilesystemMetadataIndex({"prompt_target": "nowhere"})
    with pytest.raises(ValueError, match="min_files"):
        FilesystemMetadataIndex({"min_files": 0})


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


def test_the_description_goes_right_after_the_skills_prompt(workspace):
    sandbox = LocalShellSandbox()
    server, backend, runtime = make_prompt_server(workspace, sandbox)
    start_run(runtime, sandbox)
    server.dispatch({"messages": request_messages()})
    description = builder.describe_index(str(workspace.mount), str(workspace.root))
    system, user = sent_text(backend)
    assert system == [
        f"{SKILL_PROMPT}\n\n{description}\nInput JSON format:\n" + '{"repo_path": "str"}'
    ]
    assert user == ["[HARNESS SYSTEM] New Skill Input"]


def test_the_description_names_the_mount_and_the_root_of_the_run(workspace):
    sandbox = LocalShellSandbox()
    server, backend, runtime = make_prompt_server(workspace, sandbox)
    start_run(runtime, sandbox)
    server.dispatch({"messages": request_messages()})
    system_text = sent_text(backend)[0][0]
    assert f"{workspace.mount}/code.db" in system_text and f"under {workspace.root}" in system_text


def test_the_description_appears_once_on_every_request_and_the_record_is_untouched(workspace):
    sandbox = LocalShellSandbox()
    server, backend, runtime = make_prompt_server(workspace, sandbox)
    start_run(runtime, sandbox)
    for _ in range(3):
        server.dispatch({"messages": request_messages()})
    description = builder.describe_index(str(workspace.mount), str(workspace.root))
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
    description = builder.describe_index(str(workspace.mount), str(workspace.root))
    system, user = sent_text(backend)
    assert system == ["A different system prompt."]
    assert user == ["[HARNESS SYSTEM] New Skill Input", description]


def test_the_first_user_message_can_be_chosen_as_the_place(workspace):
    sandbox = LocalShellSandbox()
    server, backend, runtime = make_prompt_server(
        workspace, sandbox, {"prompt_target": "first_user_message"}
    )
    start_run(runtime, sandbox)
    server.dispatch({"messages": request_messages()})
    description = builder.describe_index(str(workspace.mount), str(workspace.root))
    system, user = sent_text(backend)
    assert system == [system_with_schema()]
    assert user[-1] == description


def test_the_description_follows_the_prompt_when_the_cli_puts_it_in_a_user_block(workspace):
    sandbox = LocalShellSandbox()
    server, backend, runtime = make_prompt_server(workspace, sandbox)
    start_run(runtime, sandbox)
    messages = [
        {"role": "user", "blocks": [{"type": "text", "text": f"Context\n\n{system_with_schema()}"}]}
    ]
    server.dispatch({"messages": messages})
    description = builder.describe_index(str(workspace.mount), str(workspace.root))
    assert sent_text(backend)[0] == [
        f"Context\n\n{SKILL_PROMPT}\n\n{description}\nInput JSON format:\n" + '{"repo_path": "str"}'
    ]

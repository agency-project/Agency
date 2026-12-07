"""Filesystem metadata index: an in-memory SQLite index of the task's code, queried through a tool.

At the start of a run the plugin lists the code under ``root`` in the sandbox, builds an index of
it in the host process (the files with their line counts, and the classes, functions and methods
of Python and Go with their line ranges, never any file's text) and offers the model a host tool,
``query_code_index``, that runs one read-only SELECT on it. The model is told about the tool in the
task's prompt, so it can look up where a definition is with one query instead of searching with
several commands. Nothing is written into the sandbox.

After every tool call the plugin lists the files again, reads only those that are new or changed
since the index last saw them, and drops the rows of files that are gone, so the index follows
the model's own edits. A query made while a tool call is still running first brings the index up
to date.

Indexes of a tree that has not changed are cached on the host by a key over the listing (every
indexed file's relative path, size and modification time, and the schema version): a task whose
code did not change loads the cached index into memory and only the listing is read from the
sandbox. A tree with fewer than ``min_files`` indexed files gets no index and no prompt text.
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import shlex
import sqlite3
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

from agency.agdata import agerror
from agency.plugin_infra import Plugin, host_tool, llm_egress, observe_event, sandbox_engine_start

from . import _filesystem_metadata_index_builder as builder

PROMPT_TARGETS = ("skill_prompt", "first_user_message")
QUERY_TOOL_NAME = "query_code_index"

_FETCH_BATCH_BYTES = 4_000_000
_FETCH_BATCH_COMMAND_CHARACTERS = 60_000
_REFRESH_EVENT = "filesystem_metadata_index_refresh"


@dataclass
class FilesystemMetadataIndexOptions:
    root: str = "/workspace"
    """The directory in the sandbox whose code is indexed."""

    min_files: int = 50
    """Fewer indexed files than this: no index and no prompt text."""

    cache_dir: "str | None" = None
    """Where indexes are cached on the host; None is ``agency/filesystem_metadata_index`` under
    the user's cache directory."""

    prompt_target: str = "skill_prompt"
    """``skill_prompt`` puts the description right after the skill's prompt, wherever that text
    is in the request, and falls back to the first user message when it is nowhere.
    ``first_user_message`` always uses the first user message."""

    max_rows: int = 200
    """The most rows one query returns."""

    max_output_characters: int = 20_000
    """The most characters of JSON one query returns."""

    command_timeout_s: int = 600

    def __post_init__(self) -> None:
        if self.prompt_target not in PROMPT_TARGETS:
            raise ValueError(
                f"prompt_target is one of {list(PROMPT_TARGETS)}, not {self.prompt_target!r}"
            )
        if self.min_files < 1:
            raise ValueError("min_files must be at least 1")
        if self.max_rows < 1 or self.max_output_characters < 1:
            raise ValueError("max_rows and max_output_characters must be at least 1")


_QUERY_PARAMETERS = {
    "type": "object",
    "properties": {
        "sql": {
            "type": "string",
            "description": "One SQLite SELECT statement over the tables files and definitions.",
        }
    },
    "required": ["sql"],
}


class FilesystemMetadataIndex(Plugin):
    name = "filesystem_metadata_index"
    options_type = FilesystemMetadataIndexOptions

    # -- the sandbox, without its lock ----------------------------------------------

    def _exec(self, sandbox, command: str) -> "tuple[str, int]":
        """Run a command in the sandbox. The sandbox facade serializes its callers on a lock the
        engine holds for the whole run, so this goes to the backend, which a host server thread
        may use while the harness runs."""
        backend = getattr(sandbox, "_backend", sandbox)
        return backend.exec(command, workdir="/", timeout=self.options.command_timeout_s)

    def _list_files(self, sandbox) -> "dict[str, tuple[int, str]]":
        """Relative path to (size, modification time) of every indexed file under the root, as the
        sandbox has it. Skipped directories are pruned, symlinks and files over the size limit
        are left out, and files of no known language are dropped here."""
        root = shlex.quote(self.options.root)
        output, return_code = self._exec(sandbox, f"test -d {root}")
        if return_code != 0:
            raise RuntimeError(f"`test -d {root}` failed with status {return_code}: {output}")
        names = [f"-name {shlex.quote(name)}" for name in sorted(builder.SKIP_DIRECTORIES)]
        names += [
            f"-name {shlex.quote('*' + suffix)}" for suffix in builder.SKIP_DIRECTORY_SUFFIXES
        ]
        pruned = " -o ".join(names)
        output, return_code = self._exec(
            sandbox,
            f"find -H {root} -mindepth 1 \\( -type d \\( {pruned} \\) -prune \\) -o "
            f"-type f -size -{builder.MAX_FILE_BYTES + 1}c -printf '%P\\t%s\\t%T@\\n' 2>/dev/null",
        )
        entries: "dict[str, tuple[int, str]]" = {}
        for line in output.splitlines():
            fields = line.split("\t")
            if len(fields) != 3 or not builder.language_of(os.path.basename(fields[0])):
                continue
            try:
                entries[fields[0]] = (int(fields[1]), fields[2])
            except ValueError:
                continue
        if return_code != 0 and not entries:
            raise RuntimeError(f"listing {self.options.root} failed with status {return_code}")
        return entries

    def _batches(self, entries: dict, paths: "list[str]") -> "list[list[str]]":
        """*paths* in groups small enough for one command and one reply."""
        batches: "list[list[str]]" = [[]]
        size = characters = 0
        for path in paths:
            file_size, quoted = entries[path][0], len(shlex.quote(path)) + 1
            if batches[-1] and (
                size + file_size > _FETCH_BATCH_BYTES
                or characters + quoted > _FETCH_BATCH_COMMAND_CHARACTERS
            ):
                batches.append([])
                size = characters = 0
            batches[-1].append(path)
            size += file_size
            characters += quoted
        return [batch for batch in batches if batch]

    def _fetch_texts(self, sandbox, entries: dict, paths: "list[str]") -> "dict[str, str]":
        """The text of each of *paths* that could be read. The files travel as one tar archive in
        base64 per batch, so nothing is written into the sandbox."""
        root = shlex.quote(self.options.root)
        texts: "dict[str, str]" = {}
        for batch in self._batches(entries, paths):
            names = " ".join(shlex.quote(path) for path in batch)
            output, _return_code = self._exec(
                sandbox, f"cd {root} && tar -cf - -- {names} 2>/dev/null | base64 -w0"
            )
            if not output.strip():
                continue
            try:
                archive = base64.b64decode(output.strip(), validate=True)
            except (binascii.Error, ValueError) as error:
                raise RuntimeError(
                    f"reading files from the sandbox failed: {output[:200]}"
                ) from error
            texts.update(builder.texts_of_archive(archive))
        return texts

    # -- the index --------------------------------------------------------------------

    @sandbox_engine_start()
    def build_index(self, context) -> None:
        state = context.plugin_run_state
        state["index_ready"] = False
        options = self.options
        entries = self._list_files(context.sandbox)
        if len(entries) < options.min_files:
            context.report.update(indexed_files=len(entries), index="skipped: too few files")
            return
        listing = [(path, size, modified) for path, (size, modified) in entries.items()]
        cache_entry = self._cache_directory() / builder.listing_digest(listing)
        index, cache_hit = self._load_cached(cache_entry), True
        if index is None:
            cache_hit = False
            index = builder.CodeIndex()
            texts = self._fetch_texts(context.sandbox, entries, sorted(entries))
            with index.lock:
                for path, text in texts.items():
                    index.replace_file(path, text)
            self._save_cached(cache_entry, index)
            known = {path: entries[path] for path in texts}
        else:
            known = dict(entries)
        state.update(
            index=index,
            files=known,
            stale=False,
            refresh_lock=threading.Lock(),
            description=builder.describe_index(QUERY_TOOL_NAME, options.root, options.max_rows),
            index_ready=True,
        )
        context.report.update(
            indexed_files=len(entries),
            cache_hit=cache_hit,
            db_bytes=len(index.serialize()),
            **index.counts(),
        )

    def detach(self, run) -> None:
        state = run.state.plugin_run_state(self.instance_name)
        index = state.pop("index", None)
        state["index_ready"] = False
        if index is not None:
            index.close()

    def _cache_directory(self) -> Path:
        if self.options.cache_dir:
            return Path(self.options.cache_dir)
        base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
        return Path(base) / "agency" / "filesystem_metadata_index"

    @staticmethod
    def _load_cached(cache_entry: Path) -> "builder.CodeIndex | None":
        database = cache_entry / builder.DATABASE_NAME
        if not database.is_file():
            return None
        try:
            index = builder.CodeIndex(database.read_bytes())
            index.counts()  # a file that is not a database only fails when first read
        except (OSError, sqlite3.Error):
            return None
        return index

    @staticmethod
    def _save_cached(cache_entry: Path, index: "builder.CodeIndex") -> None:
        cache_entry.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(dir=cache_entry, suffix=".tmp")
        try:
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(index.serialize())
            os.replace(temporary_name, cache_entry / builder.DATABASE_NAME)
        except BaseException:
            Path(temporary_name).unlink(missing_ok=True)
            raise
        (cache_entry / "meta.json").write_text(
            json.dumps({"schema_version": builder.SCHEMA_VERSION, **index.counts()}, indent=1)
            + "\n"
        )

    # -- keeping the index current ------------------------------------------------------

    def _refresh(self, context) -> "dict | None":
        """Bring the index up to date with the sandbox. Returns what changed, or None when
        nothing did."""
        state = context.plugin_run_state
        index = state.get("index")
        sandbox = context.run.sandbox
        if index is None or sandbox is None:
            return None
        with state["refresh_lock"]:
            entries = self._list_files(sandbox)
            known = state["files"]
            changed = sorted(path for path, value in entries.items() if known.get(path) != value)
            removed = sorted(path for path in known if path not in entries)
            if not changed and not removed:
                state["stale"] = False
                return None
            texts = self._fetch_texts(sandbox, entries, changed) if changed else {}
            with index.lock:
                for path, text in texts.items():
                    index.replace_file(path, text)
                    known[path] = entries[path]
                for path in removed:
                    index.remove_file(path)
                    known.pop(path, None)
            unreadable = len(changed) - len(texts)
            state["stale"] = unreadable > 0
        return {
            "files_indexed": len(texts),
            "files_removed": len(removed),
            "unreadable": unreadable,
        }

    @observe_event("tool_call_admitted")
    def note_tool_call_started(self, context) -> None:
        if context.plugin_run_state.get("index_ready") and not _is_index_tool(context.event):
            context.plugin_run_state["stale"] = True

    @observe_event("tool_call_completed")
    def refresh_after_tool_call(self, context) -> None:
        if not context.plugin_run_state.get("index_ready") or _is_index_tool(context.event):
            return
        changes = self._refresh(context)
        if changes is not None:
            context.run.record_event(
                _REFRESH_EVENT,
                {
                    "plugin": self.instance_name,
                    "tool_name": context.event.payload.get("tool_name"),
                    **changes,
                },
            )

    # -- the tool -------------------------------------------------------------------------

    @host_tool(
        name=QUERY_TOOL_NAME,
        description=(
            "Run one read-only SQLite SELECT on the index of the task's code and return the "
            "rows. Tables: files(path, language, n_lines) and definitions(path, name, kind, "
            "parent, line_start, line_end). The index holds no file text."
        ),
        parameters=_QUERY_PARAMETERS,
    )
    def query_code_index(self, context, arguments: dict):
        state = context.plugin_run_state
        index = state.get("index")
        if index is None:
            return agerror(
                f"there is no code index in this run (fewer than {self.options.min_files} "
                "indexed files, or the index could not be built)"
            )
        if state.get("stale"):
            try:
                self._refresh(context)
            except Exception as exc:  # noqa: BLE001 - answer from the index as it is
                context.run.emit(
                    "plugin_error",
                    {
                        "plugin": self.instance_name,
                        "point": f"host_tool:{QUERY_TOOL_NAME}",
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
        try:
            return index.query(
                arguments.get("sql"),
                max_rows=self.options.max_rows,
                max_characters=self.options.max_output_characters,
            )
        except builder.CodeIndexQueryError as error:
            return agerror(str(error))

    # -- the description in the prompt -------------------------------------------------

    @llm_egress()
    def describe_index(self, context) -> None:
        state = context.plugin_run_state
        description = state.get("description")
        if not state.get("index_ready") or not description:
            return
        views = context.blocks()
        if any(description in view.shown_text for view in views):
            return
        skill_prompt = getattr(context.run.skill, "prompt", "") or ""
        if self.options.prompt_target == "skill_prompt" and skill_prompt:
            for view in views:
                text = view.shown_text
                if skill_prompt in text and self._is_single_text_block(view):
                    context.replace_text(
                        view, text.replace(skill_prompt, f"{skill_prompt}\n\n{description}", 1)
                    )
                    context.report["target"] = "skill_prompt"
                    return
        first_user = next((view for view in views if view.role == "user"), None)
        if first_user is None:
            return
        last = [view for view in views if view.message_index == first_user.message_index][-1]
        context.insert_after(last, {"type": "text", "text": description})
        context.report["target"] = "first_user_message"

    @staticmethod
    def _is_single_text_block(view) -> bool:
        return len(view.shown) == 1 and isinstance(view.shown[0].get("text"), str)


def _is_index_tool(event) -> bool:
    """Whether a tool event is the index's own tool, which changes no file."""
    return str(event.payload.get("tool_name") or "").endswith(QUERY_TOOL_NAME)

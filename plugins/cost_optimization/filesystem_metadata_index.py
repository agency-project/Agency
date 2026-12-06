"""Filesystem metadata index: a read-only SQLite file about the task's code, inside the sandbox.

At the start of a run the plugin lists the code under ``root`` in the sandbox, builds an index of
it on the host (the files with their line counts, and the classes, functions and methods of
Python and Go with their line ranges, never any file's text) and writes it to
``<mount>/code.db`` in the sandbox. The model is told about it in the task's prompt, so it can
look up where a definition is with one query instead of searching with several commands.

Indexes are cached on the host by a key over the listing (every indexed file's relative path,
size and modification time, and the schema version), so a task whose code did not change reuses
the index and only the listing is read from the sandbox. A tree with fewer than ``min_files``
indexed files gets no index and no prompt text.

The index is made read-only by permissions: a sandbox that exists already cannot take a new
read-only mount. It is removed when the run detaches.
"""

from __future__ import annotations

import json
import os
import shlex
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from agency.plugin_infra import Plugin, llm_egress, sandbox_engine_start

from . import _filesystem_metadata_index_builder as builder

PROMPT_TARGETS = ("skill_prompt", "first_user_message")


@dataclass
class FilesystemMetadataIndexOptions:
    root: str = "/workspace"
    """The directory in the sandbox whose code is indexed."""

    mount: str = "/index"
    """The sandbox directory that holds ``code.db``."""

    min_files: int = 50
    """Fewer indexed files than this: no index and no prompt text."""

    cache_dir: "str | None" = None
    """Where indexes are cached on the host; None is ``agency/filesystem_metadata_index`` under
    the user's cache directory."""

    prompt_target: str = "skill_prompt"
    """``skill_prompt`` puts the description right after the skill's prompt, wherever that text
    is in the request, and falls back to the first user message when it is nowhere.
    ``first_user_message`` always uses the first user message."""

    remove_on_detach: bool = True
    """Remove the index from the sandbox when the run ends."""

    command_timeout_s: int = 600

    def __post_init__(self) -> None:
        if self.prompt_target not in PROMPT_TARGETS:
            raise ValueError(
                f"prompt_target is one of {list(PROMPT_TARGETS)}, not {self.prompt_target!r}"
            )
        if self.min_files < 1:
            raise ValueError("min_files must be at least 1")


class FilesystemMetadataIndex(Plugin):
    name = "filesystem_metadata_index"
    options_type = FilesystemMetadataIndexOptions

    # -- the index in the sandbox -----------------------------------------------------

    @sandbox_engine_start()
    def mount_index(self, context) -> None:
        state = context.plugin_run_state
        state["index_ready"] = False
        options = self.options
        entries = self._list_indexed_files(context)
        if len(entries) < options.min_files:
            self._remove_index(context.sandbox)
            context.report.update(indexed_files=len(entries), index="skipped: too few files")
            return
        cache_entry = self._cache_directory() / builder.listing_digest(entries)
        database = cache_entry / builder.DATABASE_NAME
        cache_hit = database.is_file()
        if not cache_hit:
            self._build_cached_index(context, entries, cache_entry)
        self._install_index(context, database)
        state["index_ready"] = True
        state["description"] = builder.describe_index(options.mount, options.root)
        context.report.update(
            indexed_files=len(entries), cache_hit=cache_hit, db_bytes=database.stat().st_size
        )

    def detach(self, run) -> None:
        if not self.options.remove_on_detach or run.sandbox is None:
            return
        if not run.state.plugin_run_state(self.instance_name).get("index_ready"):
            return
        self._remove_index(run.sandbox)

    def _command(self, context, command: str) -> str:
        output, return_code = context.run_command(
            command, workdir="/", timeout=self.options.command_timeout_s
        )
        if return_code != 0:
            raise RuntimeError(f"`{command}` failed with status {return_code}: {output}")
        return output

    def _list_indexed_files(self, context) -> "list[tuple[str, int, int]]":
        """(relative path, size, modification time) of every indexed file under the root, as
        the sandbox has it. Skipped directories are pruned, symlinks and files over the size
        limit are left out, and files of no known language are dropped here."""
        root = shlex.quote(self.options.root)
        self._command(context, f"test -d {root}")
        names = [f"-name {shlex.quote(name)}" for name in sorted(builder.SKIP_DIRECTORIES)]
        names += [
            f"-name {shlex.quote('*' + suffix)}" for suffix in builder.SKIP_DIRECTORY_SUFFIXES
        ]
        pruned = " -o ".join(names)
        output, return_code = context.run_command(
            f"find -H {root} -mindepth 1 \\( -type d \\( {pruned} \\) -prune \\) -o "
            f"-type f -size -{builder.MAX_FILE_BYTES + 1}c -printf '%P\\t%s\\t%T@\\n' 2>/dev/null",
            workdir="/",
            timeout=self.options.command_timeout_s,
        )
        entries = []
        for line in output.splitlines():
            fields = line.split("\t")
            if len(fields) != 3 or not builder.language_of(os.path.basename(fields[0])):
                continue
            try:
                entries.append((fields[0], int(fields[1]), int(float(fields[2]))))
            except ValueError:
                continue
        if return_code != 0 and not entries:
            raise RuntimeError(f"listing {self.options.root} failed with status {return_code}")
        return entries

    def _build_cached_index(self, context, entries, cache_entry: Path) -> None:
        """Copy the indexed files out of the sandbox, build their index and keep it in the
        cache."""
        root = shlex.quote(self.options.root)
        token = uuid.uuid4().hex
        list_path = f"/tmp/.agency_metadata_index_{token}.list"
        archive_path = f"/tmp/.agency_metadata_index_{token}.tar"
        context.write_file_bytes(
            list_path, b"\0".join(path.encode() for path, _size, _modified in entries)
        )
        try:
            self._command(context, f"tar -C {root} --null -T {list_path} -cf {archive_path}")
            archive_bytes = context.sandbox.read_file_bytes(archive_path)
        finally:
            context.run_command(f"rm -f {list_path} {archive_path}", workdir="/", timeout=60)
        with tempfile.TemporaryDirectory() as scratch:
            archive = Path(scratch) / "tree.tar"
            tree = Path(scratch) / "tree"
            tree.mkdir()
            archive.write_bytes(archive_bytes)
            builder.extract_tar_safely(archive, tree)
            counts = builder.build_index(tree, cache_entry / builder.DATABASE_NAME)
        (cache_entry / "meta.json").write_text(
            json.dumps(
                {"root": self.options.root, "schema_version": builder.SCHEMA_VERSION, **counts},
                indent=1,
            )
            + "\n"
        )

    def _install_index(self, context, database: Path) -> None:
        mount = shlex.quote(self.options.mount)
        target = f"{self.options.mount}/{builder.DATABASE_NAME}"
        self._command(
            context, f"mkdir -p {mount} && chmod u+w {mount} && rm -f {shlex.quote(target)}"
        )
        context.write_file_bytes(target, database.read_bytes())
        self._command(context, f"chmod 0444 {shlex.quote(target)} && chmod 0555 {mount}")

    def _remove_index(self, sandbox) -> None:
        if sandbox is None:
            return
        mount = shlex.quote(self.options.mount)
        sandbox.exec(
            f"chmod -R u+w {mount} 2>/dev/null; rm -rf {mount}",
            workdir="/",
            timeout=self.options.command_timeout_s,
        )

    def _cache_directory(self) -> Path:
        if self.options.cache_dir:
            return Path(self.options.cache_dir)
        base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
        return Path(base) / "agency" / "filesystem_metadata_index"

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

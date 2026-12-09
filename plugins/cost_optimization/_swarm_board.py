"""The shared board of a swarm: one append-only event log, written and read by peer agents.

A port of the shared context and task queue of DeLM ("Decentralized Multi-Agent Systems with
Shared Context", arXiv 2606.10662; research code at github.com/yuzhenmao/DeLM, MIT), kept in the
host process instead of SQLite: every peer of an Agency swarm is an agent of the same Python
process, so one locked log serves them all.

Entries are ``session`` (a peer's run started or ended), ``status``, ``item`` (a piece of work),
``claim``, ``done``, ``note`` (a FACT or a FAIL), ``body`` (the files behind a done or a note)
and a ``read`` record for every view served. Ownership is derived from the log: the first claim
wins and a peer holds at most one unfinished item. A view is incremental: an active item the
reader has already seen is listed by identity, subject, state and owner only, and notes and
statuses appear once. A waiting read blocks until a peer publishes or a peer's session ends, for
at most ``wait_cap_s``.

Nothing here knows about sandboxes or harnesses; the plugin reads and writes files and passes
their contents and hashes in.
"""

from __future__ import annotations

import difflib
import hashlib
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import PurePosixPath

NOTE_TYPES = ("FACT", "FAIL")
SYSTEM = "system"
# Peer entries that end a waiting read; a status never does.
WAKE_KINDS = ("item", "note", "body", "done")
# What a notice tells a peer about; a body is named by the done or note it belongs to.
NOTICE_KINDS = ("item", "claim", "done", "note")
COMPACT_FIELDS = ("id", "subject", "state", "owner", "files", "publication_id")


class BoardError(ValueError):
    """A request the board refuses; the message says why and goes back to the model."""


@dataclass(frozen=True)
class FileLimits:
    files: int = 40
    file_bytes: int = 200_000
    total_bytes: int = 400_000


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalized(subject: str) -> str:
    """Ignore case and extra whitespace, so one piece of work has one subject."""
    return " ".join(subject.lower().split())


def required_text(name: str, value) -> str:
    if not isinstance(value, str) or not value.strip():
        raise BoardError(f"{name} must be non-empty text")
    return value


def check_path(path) -> str:
    """A path relative to the workspace, without ``..``."""
    if not isinstance(path, str) or not path or path != path.strip():
        raise BoardError("every attached file needs a path")
    pure = PurePosixPath(path)
    if pure.is_absolute():
        raise BoardError(f"{path}: use a path relative to your workspace")
    if ".." in pure.parts or pure.name in ("", ".", ".."):
        raise BoardError(f"{path}: path must not contain '..'")
    return path


def check_paths(paths, limits: FileLimits) -> "list[str]":
    if not isinstance(paths, list) or not paths:
        raise BoardError("files must be a non-empty list of paths")
    if len(paths) > limits.files:
        raise BoardError(f"{len(paths)} files attached; at most {limits.files} allowed")
    checked = [check_path(p) for p in paths]
    if len(set(checked)) != len(checked):
        raise BoardError("a file is attached twice")
    return checked


@dataclass
class AttachedFile:
    """One file behind a publication, with the task's original version when it is known."""

    path: str
    content: str
    sha256: str
    original: "str | None" = None
    original_sha256: "str | None" = None
    original_known: bool = True

    @property
    def change(self) -> str:
        if not self.original_known:
            return "unknown"
        if self.original_sha256 is None:
            return "new"
        return "unchanged" if self.original_sha256 == self.sha256 else "modified"

    def metadata(self) -> dict:
        return {"path": self.path, "bytes": len(self.content.encode()), "change": self.change}


@dataclass
class _Body:
    actor: str
    registered_at: int
    files: "list[AttachedFile]"


@dataclass
class _Event:
    sequence: int
    actor: str
    kind: str
    payload: dict
    time_ns: int = field(default_factory=time.monotonic_ns)


class SwarmBoard:
    """The board one swarm shares. Every method is safe to call from any thread."""

    def __init__(
        self,
        *,
        roster: "list[str] | None" = None,
        wait_cap_s: float = 25.0,
        limits: "FileLimits | None" = None,
    ) -> None:
        self._fixed_roster = roster is not None
        self.actors: "list[str]" = list(roster or [])
        self.wait_cap_s = wait_cap_s
        self.limits = limits or FileLimits()
        self._events: "list[_Event]" = []
        self._bodies: "dict[str, _Body]" = {}
        self._publication_of_item: "dict[str, str]" = {}
        self._replays: "dict[tuple[str, str], tuple[str, dict]]" = {}
        self._noticed: "dict[str, int]" = {}
        self._lock = threading.RLock()
        self._changed = threading.Condition(self._lock)
        self._stopping = False

    # -- the log ---------------------------------------------------------------------

    def _append(self, actor: str, kind: str, payload: dict) -> _Event:
        event = _Event(len(self._events) + 1, actor, kind, payload)
        self._events.append(event)
        self._changed.notify_all()
        return event

    def _of(self, *kinds: str) -> "list[_Event]":
        return [e for e in self._events if e.kind in kinds]

    @property
    def sequence(self) -> int:
        with self._lock:
            return len(self._events)

    def export(self) -> "list[dict]":
        with self._lock:
            return [
                {
                    "sequence": e.sequence,
                    "actor": e.actor,
                    "kind": e.kind,
                    "payload": dict(e.payload),
                }
                for e in self._events
            ]

    # -- peers -----------------------------------------------------------------------

    def join(self, actor: str, parent: "str | None" = None) -> None:
        """Admit *actor* and mark its session running. A fixed roster admits only its own names
        and the conversations a harness of one of them starts (*parent* names that peer)."""
        with self._lock:
            if actor not in self.actors:
                if self._fixed_roster and not (parent is not None and parent in self.actors):
                    raise BoardError(f"{actor!r} is not in the swarm's roster {self.actors}")
                self.actors.append(actor)
            self._session(actor, "running")

    def leave(self, actor: str) -> None:
        """The peer's run ended. A peer may run again later; its claims stay its own."""
        with self._lock:
            if actor in self.actors:
                self._session(actor, "ended")

    def _session(self, actor: str, state: str) -> None:
        if self.session_states().get(actor) != state:
            self._append(SYSTEM, "session", {"actor": actor, "state": state})

    def session_states(self) -> "dict[str, str]":
        with self._lock:
            states = dict.fromkeys(self.actors, "starting")
            for event in self._of("session"):
                states[event.payload["actor"]] = event.payload["state"]
            return states

    def role_of(self, actor: str) -> int:
        """The peer's position in the roster: the first peer splits the work."""
        with self._lock:
            return self.actors.index(actor) if actor in self.actors else -1

    def stop(self) -> None:
        """Release every waiting read."""
        with self._lock:
            self._stopping = True
            self._changed.notify_all()

    def _check_actor(self, actor: str) -> None:
        if actor not in self.actors:
            raise BoardError(f"{actor!r} is not a peer of this swarm")

    # -- derived state ---------------------------------------------------------------

    def queue_state(self) -> "list[dict]":
        with self._lock:
            items: "dict[str, dict]" = {}
            for event in self._of("item", "claim", "done"):
                payload = event.payload
                if event.kind == "item":
                    items[payload["id"]] = {**payload, "state": "open"}
                elif event.kind == "claim":
                    items[payload["item"]].update(state="claimed", owner=event.actor)
                elif payload["item"] in items:
                    items[payload["item"]].update(
                        state="done",
                        owner=event.actor,
                        summary=payload["summary"],
                        publication_id=payload["publication_id"],
                    )
            for item in items.values():
                body = self._bodies.get(item.get("publication_id", ""))
                if body is not None:
                    item["files"] = [f.metadata() for f in body.files]
            return list(items.values())

    def _last_read(self, actor: str) -> int:
        for event in reversed(self._events):
            if event.actor == actor and event.kind == "read":
                return event.sequence
        return 0

    def _current_status(self, actor: str) -> "str | None":
        for event in reversed(self._events):
            if event.actor == actor and event.kind == "status":
                return event.payload["text"]
        return None

    def _view(self, reader: str) -> dict:
        statuses = {e.actor: e.payload["text"] for e in self._of("status")}
        notes = []
        for event in self._of("note"):
            note = {**event.payload, "actor": event.actor}
            body = self._bodies.get(note["id"])
            if body is not None:
                note["files"] = [f.metadata() for f in body.files]
            notes.append(note)
        sessions = self.session_states()
        return {
            "reader": reader,
            "peers": [
                {
                    "actor": a,
                    "session": sessions[a],
                    **({"status": statuses[a]} if a in statuses else {}),
                }
                for a in self.actors
            ],
            "queue": self.queue_state(),
            "notes": notes,
            "sequence": self.sequence,
        }

    def _served(self, actor: str, via: str, full: bool = False) -> dict:
        """Active work plus what changed since this peer's last served view; records the read."""
        view = self._view(actor)
        previous = self._last_read(actor)
        view["full"] = full or previous == 0
        if not view["full"]:
            changed: "set[str]" = set()
            statuses: "set[str]" = set()
            for event in self._events[previous:]:
                if event.kind in ("item", "note"):
                    changed.add(event.payload["id"])
                elif event.kind in ("claim", "done"):
                    changed.add(event.payload["item"])
                elif event.kind == "body":
                    changed.add(event.payload["id"])
                    changed.add(event.payload.get("item", ""))
                elif event.kind == "status":
                    statuses.add(event.actor)
            listed = via in ("read", "wait")
            view["queue"] = [
                item
                if item["id"] in changed
                else {k: v for k, v in item.items() if k in COMPACT_FIELDS}
                for item in view["queue"]
                if item["id"] in changed or (listed and item["state"] != "done")
            ]
            view["notes"] = [n for n in view["notes"] if n["id"] in changed]
            for peer in view["peers"]:
                if peer["actor"] not in statuses:
                    peer.pop("status", None)
        self._append(actor, "read", {"via": via})
        return view

    def take_peer_notice(self, actor: str) -> "list[dict]":
        """The peer claims, publications and session endings this peer has neither been served
        in a view nor told about in an earlier notice, in short form. It records no read, so the
        next view still shows those entries in full; it only moves the notice cursor."""
        with self._lock:
            start = max(self._last_read(actor), self._noticed.get(actor, 0))
            self._noticed[actor] = len(self._events)
            subjects = {e.payload["id"]: e.payload["subject"] for e in self._of("item")}
            updates = []
            for event in self._events[start:]:
                if event.kind == "session":
                    if event.payload["actor"] != actor and event.payload["state"] == "ended":
                        updates.append({"actor": event.payload["actor"], "kind": "ended"})
                    continue
                if event.actor in (actor, SYSTEM) or event.kind not in NOTICE_KINDS:
                    continue
                payload = event.payload
                about = payload.get("subject") or payload.get("text")
                if event.kind in ("claim", "done"):
                    about = subjects.get(payload["item"])
                update = {"actor": event.actor, "kind": event.kind}
                if event.kind == "note":
                    update["type"] = payload["type"]
                if about:
                    update["about"] = about[:120]
                updates.append(update)
            return updates

    # -- writes ----------------------------------------------------------------------

    def status(self, actor: str, text: str) -> dict:
        with self._lock:
            self._check_actor(actor)
            self._append(actor, "status", {"text": required_text("status", text)})
            return {"saved": True, "view": self._served(actor, "status")}

    def _write_item(self, actor: str, subject: str, detail: str) -> dict:
        item = {"id": uuid.uuid4().hex[:12], "subject": subject, "detail": detail}
        self._append(actor, "item", item)
        return {**item, "state": "open"}

    def publish(self, actor: str, items) -> dict:
        """Add work to the queue; a subject already there keeps its state."""
        if not isinstance(items, list) or not items:
            raise BoardError("publish needs a non-empty list of items")
        checked = []
        for item in items:
            if not isinstance(item, dict):
                raise BoardError("each item needs a subject and a detail")
            checked.append(
                (
                    required_text("subject", item.get("subject")),
                    required_text("detail", item.get("detail")),
                )
            )
        with self._lock:
            self._check_actor(actor)
            known = {normalized(i["subject"]): i for i in self.queue_state()}
            result = []
            for subject, detail in checked:
                existing = known.get(normalized(subject))
                created = existing is None
                if created:
                    existing = self._write_item(actor, subject, detail)
                    known[normalized(subject)] = existing
                result.append(
                    {
                        "id": existing["id"],
                        "state": existing["state"],
                        "created": created,
                        **({"owner": existing["owner"]} if "owner" in existing else {}),
                    }
                )
            return {"items": result, "view": self._served(actor, "publish")}

    def _held(self, actor: str, queue: "list[dict]") -> "dict | None":
        return next((i for i in queue if i["state"] == "claimed" and i.get("owner") == actor), None)

    def claim(self, actor: str, item_id: str) -> dict:
        with self._lock:
            self._check_actor(actor)
            queue = self.queue_state()
            target = next((i for i in queue if i["id"] == item_id), None)
            if target is None:
                raise BoardError(f"no item {item_id!r}")
            if target["state"] != "open":
                return {
                    "item": item_id,
                    "owner": target.get("owner"),
                    "state": target["state"],
                    "won": False,
                    "view": self._served(actor, "claim"),
                }
            held = self._held(actor, queue)
            if held is not None:
                raise BoardError(f"you already hold an unfinished item: {held['id']}")
            self._append(actor, "claim", {"item": item_id})
            self._append(actor, "status", {"text": target["subject"], "auto": True})
            return {
                "item": item_id,
                "owner": actor,
                "state": "claimed",
                "won": True,
                "view": self._served(actor, "claim"),
            }

    def reserve(self, actor: str, subject: str, detail: str) -> dict:
        """Create and claim one scope at once; a subject already claimed or done is reported."""
        subject = required_text("subject", subject)
        detail = required_text("detail", detail)
        with self._lock:
            self._check_actor(actor)
            queue = self.queue_state()
            target = next(
                (i for i in queue if normalized(i["subject"]) == normalized(subject)), None
            )
            if target is not None and target["state"] != "open":
                answer = {
                    "item": target["id"],
                    "owner": target.get("owner"),
                    "state": target["state"],
                    "won": target["state"] == "claimed" and target.get("owner") == actor,
                    "created": False,
                    "view": self._served(actor, "reserve"),
                }
                if target["state"] == "done":
                    answer["publication_id"] = target["publication_id"]
                    answer["summary"] = target["summary"]
                return answer
            held = self._held(actor, queue)
            if held is not None:
                raise BoardError(f"you already hold an unfinished item: {held['id']}")
            created = target is None
            if created:
                target = self._write_item(actor, subject, detail)
            self._append(actor, "claim", {"item": target["id"]})
            self._append(actor, "status", {"text": subject, "auto": True})
            return {
                "item": target["id"],
                "owner": actor,
                "state": "claimed",
                "won": True,
                "created": created,
                "view": self._served(actor, "reserve"),
            }

    def _replayed(self, actor: str, request_id: "str | None", fingerprint: str) -> "dict | None":
        if request_id is None:
            return None
        previous = self._replays.get((actor, request_id))
        if previous is None:
            return None
        if previous[0] != fingerprint:
            raise BoardError("request_id was already used for a different publication")
        return previous[1]

    def _register(
        self, actor: str, publication_id: str, files: "list[AttachedFile]", item: str = ""
    ) -> None:
        total = sum(len(f.content.encode()) for f in files)
        if total > self.limits.total_bytes:
            raise BoardError(
                f"attached files total {total:,} bytes; at most {self.limits.total_bytes:,} allowed"
            )
        self._bodies[publication_id] = _Body(actor, time.monotonic_ns(), files)
        self._append(
            actor,
            "body",
            {"id": publication_id, "item": item, "files": [f.metadata() for f in files]},
        )

    def done(
        self,
        actor: str,
        item_id: str,
        summary: str,
        files: "list[AttachedFile] | None" = None,
        request_id: "str | None" = None,
    ) -> dict:
        """Complete a held item and publish the files behind it, at once."""
        summary = required_text("summary", summary)
        fingerprint = sha256(
            repr(("done", item_id, summary, [(f.path, f.sha256) for f in files or []])).encode()
        )
        with self._lock:
            self._check_actor(actor)
            previous = self._replayed(actor, request_id, fingerprint)
            if previous is not None:
                return {**previous, "view": self._served(actor, "done")}
            target = next((i for i in self.queue_state() if i["id"] == item_id), None)
            if target is None:
                raise BoardError(f"no item {item_id!r}")
            if target["state"] != "claimed" or target.get("owner") != actor:
                raise BoardError("only the peer holding this item may complete it")
            publication_id = uuid.uuid4().hex[:12]
            if files:
                self._register(actor, publication_id, files, item_id)
            self._append(
                actor,
                "done",
                {"item": item_id, "summary": summary, "publication_id": publication_id},
            )
            self._publication_of_item[item_id] = publication_id
            self._append(actor, "status", {"text": "done: " + target["subject"], "auto": True})
            answer = {
                "publication_id": publication_id,
                "item": item_id,
                "queue_empty": all(i["state"] == "done" for i in self.queue_state()),
            }
            if request_id is not None:
                self._replays[(actor, request_id)] = (fingerprint, answer)
            return {**answer, "view": self._served(actor, "done")}

    def note(
        self,
        actor: str,
        note_type: str,
        text: str,
        scope: str,
        basis: str,
        files: "list[AttachedFile] | None" = None,
        request_id: "str | None" = None,
    ) -> dict:
        """Publish a FACT (a finding a peer can rely on) or a FAIL (a defect to resolve)."""
        note_type = str(note_type or "").upper()
        if note_type not in NOTE_TYPES:
            raise BoardError("a note's type is FACT or FAIL")
        payload = {
            "type": note_type,
            "text": required_text("text", text),
            "scope": required_text("scope", scope),
            "basis": required_text("basis", basis),
        }
        fingerprint = sha256(
            repr(
                ("note", sorted(payload.items()), [(f.path, f.sha256) for f in files or []])
            ).encode()
        )
        with self._lock:
            self._check_actor(actor)
            previous = self._replayed(actor, request_id, fingerprint)
            if previous is not None:
                return {**previous, "view": self._served(actor, "note")}
            publication_id = uuid.uuid4().hex[:12]
            if files:
                self._register(actor, publication_id, files)
            self._append(actor, "note", {**payload, "id": publication_id})
            answer = {"publication_id": publication_id}
            if request_id is not None:
                self._replays[(actor, request_id)] = (fingerprint, answer)
            return {**answer, "view": self._served(actor, "note")}

    # -- reads -----------------------------------------------------------------------

    def _wake_reason(self, actor: str, previous: int, target: "str | None") -> "dict | None":
        woken: "list[dict]" = []
        for event in self._events[previous:]:
            if event.kind == "session":
                if event.payload["state"] == "ended" and event.payload["actor"] != actor:
                    woken.append({"actor": event.payload["actor"], "kind": "ended"})
            elif event.actor not in (actor, SYSTEM) and event.kind in WAKE_KINDS:
                woken.append({"actor": event.actor, "kind": event.kind})
        if woken:
            by = "update" if any(w["kind"] != "ended" for w in woken) else "peer-ended"
            return {"by": by, "events": woken}
        sessions = self.session_states()
        peers = [a for a in self.actors if a != actor]
        if peers and all(sessions.get(a) == "ended" for a in peers):
            return {"by": "peer-ended", "events": []}
        if target:
            for event in self._of("done", "note"):
                payload = event.payload
                if target in (
                    payload.get("item"),
                    payload.get("id"),
                    payload.get("publication_id"),
                ):
                    return {"by": "already", "events": []}
        return None

    def read(
        self,
        actor: str,
        *,
        full: bool = False,
        wait_seconds: float = 0,
        target: "str | None" = None,
    ) -> dict:
        """A view now, or as soon as a peer publishes or ends (``wait_seconds`` > 0, capped).
        A wait that times out serves nothing and leaves the read cursor where it was."""
        with self._lock:
            self._check_actor(actor)
            if not wait_seconds:
                return self._served(actor, "read", full=full)
            wait = min(float(wait_seconds), self.wait_cap_s)
            previous = self._last_read(actor)
            if target and self._current_status(actor) != f"waiting for {target}":
                self._append(actor, "status", {"text": f"waiting for {target}", "auto": True})
            started = time.monotonic()
            woke = self._wake_reason(actor, previous, target)
            while woke is None and not self._stopping:
                remaining = wait - (time.monotonic() - started)
                if remaining <= 0:
                    break
                self._changed.wait(remaining)
                woke = self._wake_reason(actor, previous, target)
            waited = round(time.monotonic() - started, 3)
            self._append(
                actor,
                "wait",
                {"target": target, "waited": waited, "woke_by": woke["by"] if woke else "timeout"},
            )
            if woke is None:
                return {
                    "updates": False,
                    "waited": waited,
                    "woke_by": "timeout",
                    "peers": self._view(actor)["peers"],
                }
            view = self._served(actor, "wait", full=full)
            view.update(updates=True, waited=waited, woke_by=woke["by"], woken=woke["events"])
            return view

    # -- files -----------------------------------------------------------------------

    def _body(self, entry_id: str) -> _Body:
        body = self._bodies.get(self._publication_of_item.get(entry_id, entry_id))
        if body is None:
            raise BoardError(f"no files are attached to {entry_id!r}")
        return body

    @staticmethod
    def _select(files: "list[AttachedFile]", paths) -> "list[AttachedFile]":
        if not paths:
            return files
        by_path = {f.path: f for f in files}
        missing = [p for p in paths if p not in by_path]
        if missing:
            raise BoardError(f"no attached file named {', '.join(missing)}")
        return [by_path[p] for p in paths]

    def attached_paths(self, entry_id: str) -> "list[str]":
        with self._lock:
            return [f.path for f in self._body(entry_id).files]

    def expand(self, actor: str, entry_id: str, paths=None) -> dict:
        """The files behind an entry: diffs against the task's originals, or named files in full."""
        with self._lock:
            self._check_actor(actor)
            body = self._body(entry_id)
            rendered = []
            for f in self._select(body.files, paths):
                if paths or f.original is None:
                    text, shown = f.content, "full"
                else:
                    text = "".join(
                        difflib.unified_diff(
                            f.original.splitlines(True),
                            f.content.splitlines(True),
                            "original/" + f.path,
                            f"{body.actor}/{f.path}",
                        )
                    )
                    shown = "diff"
                rendered.append({**f.metadata(), "shown": shown, "text": text})
            self._append(actor, "expand", {"id": entry_id, "files": [r["path"] for r in rendered]})
            return {"id": entry_id, "author": body.actor, "files": rendered}

    def _peer_versions(self, path: str, actor: str) -> "dict[str, int]":
        """Every version of *path* other peers published: content hash to registration time.
        A copy equal to one of them came from an apply, so a peer version may replace it."""
        versions: "dict[str, int]" = {}
        for body in self._bodies.values():
            if body.actor == actor:
                continue
            for f in body.files:
                if f.path == path:
                    versions[f.sha256] = max(versions.get(f.sha256, 0), body.registered_at)
        return versions

    def plan_apply(
        self, actor: str, entry_id: str, local: "dict[str, str | None]", paths=None
    ) -> dict:
        """Decide, per attached file, whether the caller's copy may be overwritten.

        *local* maps each attached path to the sha256 of the caller's current file, or None when
        it is absent. A copy equal to the original or to a version a peer published is written
        (``write``), unless that peer version is newer than this one (``kept``); a copy equal to
        the attached one is left (``unchanged``); anything else is the caller's own work
        (``conflict``) and refuses the whole apply."""
        with self._lock:
            self._check_actor(actor)
            body = self._body(entry_id)
            decisions: "dict[str, str]" = {}
            granted: "list[AttachedFile]" = []
            for f in self._select(body.files, paths):
                current = local.get(f.path)
                peers = self._peer_versions(f.path, actor)
                if current == f.sha256:
                    decisions[f.path] = "unchanged"
                elif current in peers and peers[current] > body.registered_at:
                    decisions[f.path] = "kept"
                elif (
                    current is None
                    or (f.original_known and current == f.original_sha256)
                    or current in peers
                ):
                    decisions[f.path] = "write"
                    granted.append(f)
                else:
                    decisions[f.path] = "conflict"
            applied = "conflict" not in decisions.values()
            self._append(
                actor, "apply", {"id": entry_id, "decisions": decisions, "applied": applied}
            )
            return {
                "id": entry_id,
                "author": body.actor,
                "applied": applied,
                "decisions": decisions,
                "files": granted if applied else [],
            }

    def apply_result(
        self, actor: str, entry_id: str, written: "list[str]", error: "str | None"
    ) -> dict:
        with self._lock:
            payload = {"id": entry_id, "written": written}
            if error:
                payload["error"] = error[:500]
            self._append(actor, "apply_result", payload)
            return {"view": self._served(actor, "apply")}

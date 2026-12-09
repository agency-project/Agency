"""Swarm coordination: peers share a task queue and a context instead of a parent relaying.

DeLM ("Decentralized Multi-Agent Systems with Shared Context", arXiv 2606.10662; research code at
github.com/yuzhenmao/DeLM, MIT) runs peers that each own a workspace and a full solution, and
coordinate only through a shared, append-only context and a task queue: they claim work (first claim wins), publish findings and failures, and
import each other's files. The paper reports it cheaper per task than the native subagent modes
of Codex and Claude Code, and more accurate, on Terminal-Bench 4.0. This plugin brings that
coordination to Agency, for two kinds of peer at once:

* **Agency agents**, typically ``agent.fork`` of one agent, each in its own sandbox. A peer is
  named after its agent.
* **A harness's own subagents** (Claude Code's ``Agent`` tool, Codex's spawned agents, ...), in
  the sandbox of the agent whose harness started them. Every conversation a harness holds sends
  its requests through Agency's LLM handler server, so the plugin tells them apart there, with
  no help from the harness: the first conversation of a run that is offered tools is
  the agent itself, and every other one is a subagent, a peer named ``<agent>/sub-<n>``. A
  request offered no tools at all is a side request (a title, a summary) and nobody's.

  A request continues the conversation whose last response it answers: it carries results for
  that response's tool calls. Tool call ids survive the rewrites harnesses make to earlier
  messages (moving cache markers), and they tell a subagent forked with a copy of its parent's
  history (Codex's ``fork_context``) from the parent: the fork's copy was taken before the
  spawn call was answered. A request sent again unchanged is the same conversation's; so is a
  request with its first user message that answers no tool call at all (a harness restarting
  a subagent from scratch, as Antigravity does) or that follows a response which called none.
  A subagent joins the board when one of its responses first calls a tool, so a harness's side
  request that copies a conversation and is answered in text is never a peer.

**Who is calling.** A host tool call carries no conversation. On the way back from the model the
plugin writes the conversation's peer name into the ``swarm_actor`` argument of every swarm tool
call in the response, before the harness sees it, and the tool reads it there; a name the model
wrote itself is overwritten, and an unknown one falls back to the agent.

**Sharing one board.** Agency agents reach one board by sharing one plugin instance (the
configuration they are forked from keeps it as the same object across ``agent.fork``) or by
naming the same ``swarm_id``. The subagents of one agent always share that agent's board.

The plugin does four things:

* **Host tools** (``swarm_read``, ``swarm_publish``, ``swarm_reserve``, ``swarm_claim``,
  ``swarm_done``, ``swarm_note``, ``swarm_status``, ``swarm_expand``, ``swarm_apply``) on the
  board, reaching every harness through the host MCP server. File publications read the caller's
  sandbox; an apply writes into it and refuses to overwrite the caller's own work. Subagents
  share their agent's workspace, so between them a publication's files are already in place and
  an apply reports them unchanged.
* **The policy** at the end of each conversation's first user message: how to split, claim,
  publish, wait and finish, with the peer's role. An agent is also told that subagents it starts
  join the board, so it publishes items for them instead of restating the work.
* **Peer notices**: when a peer claimed, published or ended since this peer last read the
  board, a one-line notice is appended to the next tool result it gets, so it learns of the
  change without polling. The DeLM ablations attribute most of its speedup to this awareness
  of peer status and to early sharing.

* **Bookkeeping without model calls** for subagents: the open item a subagent's task names is
  claimed for it when it starts, and what it holds is marked done with its final answer when it
  ends (a text answer right after its tool results). Each would otherwise be a model call that
  resends the subagent's whole context, and the claim/read/done round trips cost more than
  the coordination saved on short tasks.

Limits: a harness that compacts an agent's conversation into a new first message makes it a
new peer.
"""

from __future__ import annotations

import base64
import json
import shlex
import threading
from dataclasses import dataclass

from agency.agdata import agerror
from agency.llm.message_store import split_request_envelope
from agency.plugin_infra import (
    Plugin,
    host_tool,
    llm_egress,
    llm_ingress,
    tool_input_admission,
    tool_output,
)

from ._swarm_board import AttachedFile, BoardError, FileLimits, SwarmBoard, check_paths, sha256

TOOL_NAMES = (
    "swarm_read",
    "swarm_publish",
    "swarm_reserve",
    "swarm_claim",
    "swarm_done",
    "swarm_note",
    "swarm_status",
    "swarm_expand",
    "swarm_apply",
)
ACTOR_ARGUMENT = "swarm_actor"

WORKER_POLICY = """You are {actor}, one of the peers working on this one request as a swarm
(peers so far: {roster}). The team owes one complete result. There is no manager: coordinate
only through the swarm board tools: swarm_read, swarm_publish, swarm_reserve, swarm_claim,
swarm_done, swarm_note, swarm_status, swarm_expand and swarm_apply (your harness may show them
with a prefix, such as mcp__agency__swarm_read, and may need you to load them before the first
use, as it does for other deferred tools).

Start useful implementation promptly. Inspect just enough to find independent, reasonably
sized pieces of work, publish the small interface actually needed between them, and claim
before substantial work (swarm_reserve creates and claims one scope; swarm_claim takes a
published item; the first claim wins and you hold at most one unfinished item). Keep
remaining independent work visible as items rather than reserving most of the request.

Publish useful findings and files early with swarm_done or swarm_note (FACT for a finding a
peer can rely on, FAIL for a demonstrated defect), and import compatible peer work promptly
with swarm_expand and swarm_apply. Do not reproduce a peer's work, findings, integration or
full test pass: read the board before exploring what a peer may already have explored. Read
the board when coordination can change your next action, not continually. If blocked on a
peer, first look for useful independent work; only then call swarm_read with wait_seconds and
the item or publication you need. Never use shell sleeps to wait for a peer.

Run focused checks alongside implementation. Resolve open FAIL notes before you finish.
Any peer can assemble the final result: when assembling, reserve an item for the integration
so only one peer does it.

{role}"""

ROLE_SPLITTER = """Your role: you split the work. Read the board, then publish actionable,
non-overlapping items for your peers with their inputs, interfaces and first usable
dependency, reserve your own scope, and implement it in this same session."""

ROLE_EXPLORER = """Your role: explore the entry point and environment the solution runs in
and share concrete findings (swarm_note FACT) that change the implementation. When an item is
actionable, claim it and implement it in this same session. You may also reserve distinct
required work yourself."""

ROLE_LEAD = """Your role: you split the work. Read the board, then publish actionable,
non-overlapping items with their inputs, interfaces and first usable dependency."""

LEAD_DELEGATION = """If you start subagents, each one joins this board as a peer and shares your
workspace. Publish all the items in one swarm_publish call, then start one subagent per item,
all at once, giving each only its item id and anything the item does not say. A subagent's
item is claimed for it when it starts and marked done with its final answer, so neither of you
calls swarm_claim or swarm_done for it. Reserve and implement only work you keep for yourself.
Work beside your subagents rather than waiting; take their results from the board instead of
redoing them."""

SUBAGENT_POLICY = """You are {actor}, a subagent {parent} started; you share its workspace and its
swarm board (peers so far: {roster}). If an earlier message in this conversation named you
{parent}, that was {parent}'s own policy, copied with its history. The board tools are
swarm_read, swarm_note, swarm_reserve, swarm_expand and swarm_apply (your harness may show them
with a prefix, such as mcp__agency__swarm_read, and may need you to load them first).

{item}

Build on findings already published rather than rediscovering them. Peers' claims and results
are reported to you inside your tool results, so read the board only when you need a peer's
result, and never poll it. Publish a finding a peer would otherwise rediscover with swarm_note
(FACT, or FAIL for a demonstrated defect). Do not submit the run's output (submit_output):
{parent} does, once the work is assembled. End with a short final answer saying what you
changed and checked: it becomes your item's summary on the board."""

SUBAGENT_ITEM = """Your work is item {item} ({subject}). The board claimed it for you and marks it
done with your final answer: do not call swarm_claim, swarm_done or swarm_status for it."""

SUBAGENT_NO_ITEM = """You were given no board item: reserve your scope with swarm_reserve before
substantial work. The board marks it done with your final answer."""

_ACTOR_PROPERTY = {
    "type": "string",
    "description": "Filled in by the runtime; leave it out.",
}
_FILES = {
    "type": "array",
    "items": {"type": "string"},
    "description": "Paths relative to your workspace whose current content to publish.",
}
_REQUEST_ID = {
    "type": "string",
    "description": "A key of your own for this publication; repeat it only to retry the same one.",
}


def swarm_tool(*, name: str, description: str, parameters: dict):
    """``host_tool`` with the ``swarm_actor`` argument the runtime fills in."""
    properties = {**parameters.get("properties", {}), ACTOR_ARGUMENT: _ACTOR_PROPERTY}
    return host_tool(
        name=name, description=description, parameters={**parameters, "properties": properties}
    )


_BOARDS: "dict[str, SwarmBoard]" = {}
_BOARDS_LOCK = threading.Lock()


def board_for(swarm_id: str, **board_options) -> SwarmBoard:
    """The board this process keeps for *swarm_id*, made on first use."""
    with _BOARDS_LOCK:
        board = _BOARDS.get(swarm_id)
        if board is None:
            board = _BOARDS[swarm_id] = SwarmBoard(**board_options)
        return board


def forget_board(swarm_id: str) -> None:
    """Drop the board of *swarm_id*, releasing any read still waiting on it."""
    with _BOARDS_LOCK:
        board = _BOARDS.pop(swarm_id, None)
    if board is not None:
        board.stop()


@dataclass
class SwarmCoordinationOptions:
    swarm_id: "str | None" = None
    """Agents with the same id share one board in this process. None: the board of this plugin
    instance, shared by the agents that share the instance."""

    roster: "list[str] | None" = None
    """The agent names of the peers, in role order. None admits every agent whose run attaches
    the plugin, in the order they attach. The subagents of a peer are always admitted."""

    subagents: bool = True
    """Make the other conversations a harness holds peers of their own. Without it every request
    of a run speaks for its agent."""

    workspace: str = "/workspace"
    """The directory in each peer's sandbox that published paths are relative to."""

    wait_cap_s: float = 25.0
    """The longest one waiting ``swarm_read`` blocks."""

    peer_notices: bool = True
    """Append a one-line notice of unseen peer activity to the next tool result."""

    worker_policy: bool = True
    """Add the policy and the peer's role to each conversation's first user message."""

    settle_subagents: bool = True
    """Claim the board item a subagent's task names when it starts, and mark what it holds done
    with its final answer when it ends, instead of a model call for each."""

    max_files: int = 40
    max_file_bytes: int = 200_000
    max_total_bytes: int = 400_000
    command_timeout_s: int = 60

    def __post_init__(self) -> None:
        if self.roster is not None and len(set(self.roster)) != len(self.roster):
            raise ValueError("the roster names a peer twice")
        if self.wait_cap_s <= 0:
            raise ValueError("wait_cap_s must be positive")


class SwarmCoordination(Plugin):
    name = "swarm_coordination"
    options_type = SwarmCoordinationOptions

    def __init__(self, options=None, *, instance_name=None) -> None:
        super().__init__(options, instance_name=instance_name)
        board_options = {
            "roster": self.options.roster,
            "wait_cap_s": self.options.wait_cap_s,
            "limits": FileLimits(
                self.options.max_files, self.options.max_file_bytes, self.options.max_total_bytes
            ),
        }
        if self.options.swarm_id is None:
            self.board = SwarmBoard(**board_options)
        else:
            self.board = board_for(self.options.swarm_id, **board_options)

    # -- who is who --------------------------------------------------------------------

    @staticmethod
    def _lead(run) -> str:
        """The peer an agent's own conversation is: the agent's name."""
        name = getattr(run.state, "agent_name", "") or ""
        if not name:
            raise BoardError("this run has no agent name to join the swarm under")
        return name

    def _identities(self, run) -> dict:
        """This run's conversations: ``conversations`` (one record each, see ``_continued``),
        ``calls`` (call label to peer), ``records`` (call label to conversation record) and
        ``actors`` (every peer of this run)."""
        state = run.state.plugin_run_state(self.instance_name)
        with self._identity_lock(state):
            if "actors" not in state:
                state.update(
                    conversations=[],
                    calls={},
                    records={},
                    actors=[self._lead(run)],
                    policies={},
                    subagent_tool_calls={},
                )
        return state

    @staticmethod
    def _identity_lock(state: dict) -> threading.Lock:
        return state.setdefault("_lock", threading.Lock())

    def _conversation(self, context) -> "str | None":
        """The peer this request speaks for, or None for a request offered no tools at all (a
        harness's side request: a title, a summary). The swarm tools need not be among the
        offered ones: a harness may defer MCP tools until the model looks them up (Claude Code's
        ToolSearch). Recorded under the request's call label for the response and the tool
        results that come back with its label."""
        _chat, envelope = split_request_envelope(list(context.harness_messages))
        if not envelope.get("tools"):
            return None
        identities = self._identities(context.run)
        lead = identities["actors"][0]
        if not self.options.subagents:
            identities["calls"][context.call_label] = lead
            return lead
        with self._identity_lock(identities):
            actor = identities["calls"].get(context.call_label)
            if actor is not None:
                return actor  # the request's hooks resolve it more than once
            views = context.blocks()
            key = _first_user_key(views)
            fingerprint = tuple(context.harness_message_hashes)
            record = self._continued(identities["conversations"], key, fingerprint, views)
            if record is None:
                conversations = identities["conversations"]
                actor = lead if not conversations else f"{lead}/sub-{len(conversations)}"
                record = {"actor": actor, "key": key, "pending": set(), "responded": False}
                conversations.append(record)
                if actor not in identities["actors"]:
                    identities["actors"].append(actor)
            record["last"] = fingerprint
            record["fresh"] = _is_fresh(views)
            record["last_role"] = views[-1].role if views else None
            actor = record["actor"]
            identities["calls"][context.call_label] = actor
            identities["records"][context.call_label] = record
        return actor

    @staticmethod
    def _continued(conversations: list, key: str, fingerprint: tuple, views) -> "dict | None":
        """The conversation a request continues, or None for a new one.

        A record holds the conversation's peer (``actor``), first-user-message ``key``, the
        tool call ids of its last response (``pending``), whether it has had a response
        (``responded``), its last request's message hashes (``last``) and whether that request
        was still a first turn, with no tool call in it (``fresh``).

        A fresh request with a record's first user message restarts that record only while
        the record is itself on its first turn (Antigravity restarts a subagent's first turn).
        Past it, the request is a child started from the record's opening messages (Codex's
        spawn_agent copies them without the tool history), which is a peer of its own.
        """
        for record in conversations:
            if record.get("last") == fingerprint:
                return record  # the same request again
        answered = {_result_id(view.original) for view in views} - {None}
        answering = [record for record in conversations if record["pending"] & answered]
        if answering:
            # Ids collide only across conversations with identical responses: prefer the one
            # with this request's first user message.
            return next((r for r in answering if r["key"] == key), answering[0])
        fresh = _is_fresh(views)
        return next(
            (
                record
                for record in conversations
                if record["key"] == key
                and (
                    (fresh and record.get("fresh"))
                    or (not fresh and record["responded"] and not record["pending"])
                )
            ),
            None,
        )

    def _actor_of_call(self, run, call_label: "str | None") -> "str | None":
        return self._identities(run)["calls"].get(call_label)

    def _tool_actor(self, context, arguments: dict) -> str:
        """The peer a host tool call came from: the name written into it on the way back from
        the model when it is one of this run's peers, else the agent."""
        identities = self._identities(context.run)
        claimed = arguments.get(ACTOR_ARGUMENT)
        return claimed if claimed in identities["actors"] else identities["actors"][0]

    # -- membership -------------------------------------------------------------------

    def attach(self, run) -> None:
        self.board.join(self._lead(run))

    def detach(self, run) -> None:
        for actor in reversed(self._identities(run)["actors"]):
            self.board.leave(actor)

    # -- requests and responses --------------------------------------------------------

    @llm_egress(priority=-100)
    def coordinate(self, context) -> None:
        """Know whose request this is, and give a conversation its policy once."""
        actor = self._conversation(context)
        if actor is None or not self.options.worker_policy:
            return
        identities = self._identities(context.run)
        views = context.blocks()
        policy = identities["policies"].get(actor)
        if policy is None:
            record = identities["records"].get(context.call_label)
            if actor != identities["actors"][0] and record is not None:
                record.setdefault("item", self._item_named(views))
            policy = identities["policies"][actor] = self._policy(identities, actor, record)
        if any(policy in view.shown_text for view in views):
            return
        user_messages = sorted({view.message_index for view in views if view.role == "user"})
        if not user_messages:
            return
        # A patch shows on every request that carries its block. A subagent forked with a copy
        # of its parent's history shares the parent's first user message, which already shows
        # the parent's policy: its own goes on its latest user message, which is its alone.
        anchor = user_messages[0]
        if any(_POLICY_MARK in v.shown_text for v in views if v.message_index == anchor):
            anchor = user_messages[-1]
        message_views = [view for view in views if view.message_index == anchor]
        context.insert_after(message_views[-1], {"type": "text", "text": policy})
        context.report.update(actor=actor)

    def _policy(self, identities: dict, actor: str, record: "dict | None" = None) -> str:
        lead = identities["actors"][0]
        roster = list(self.options.roster or self.board.actors)
        if actor not in roster:
            roster.append(actor)
        if actor != lead:
            item = (record or {}).get("item")
            subject = next(
                (i["subject"] for i in self.board.queue_state() if i["id"] == item), None
            )
            return SUBAGENT_POLICY.format(
                actor=actor,
                parent=lead,
                roster=", ".join(roster),
                item=(
                    SUBAGENT_ITEM.format(item=item, subject=subject)
                    if subject
                    else SUBAGENT_NO_ITEM
                ),
            )
        first = self.board.role_of(lead) == 0
        if self.options.subagents:
            role = f"{ROLE_LEAD if first else ROLE_EXPLORER}\n\n{LEAD_DELEGATION}"
        else:
            role = ROLE_SPLITTER if first else ROLE_EXPLORER
        return WORKER_POLICY.format(actor=actor, roster=", ".join(roster), role=role)

    def _item_named(self, views) -> "str | None":
        """The open board item a subagent's task names: the subagent's own (latest) user
        message is searched first, as a fork also carries its parent's."""
        open_items = [i["id"] for i in self.board.queue_state() if i["state"] == "open"]
        if not open_items:
            return None
        users = sorted({v.message_index for v in views if v.role == "user"}, reverse=True)
        for index in users:
            text = " ".join(v.shown_text for v in views if v.message_index == index)
            named = next((item for item in open_items if item in text), None)
            if named:
                return named
        return None

    def _settle_subagent(self, actor: str, record: dict, calls: set, context) -> None:
        """Claim a subagent's item when it starts, and finish what it holds when it ends.

        The claim and the done are bookkeeping that costs a model call each when the model
        makes it. A subagent ends when it answers in text right after its tool results;
        a harness's side request built on a copy of its history ends on a user message
        instead, and is not taken for the end."""
        if calls and record.get("item") and not record.get("claimed"):
            record["claimed"] = True
            try:
                self.board.claim(actor, record["item"])
            except BoardError:
                pass
        if calls or not record.get("joined") or record.get("last_role") != "tool":
            return
        summary = " ".join(
            str(block.get("text") or "").strip()
            for block in context.blocks
            if block.get("type") == "text"
        ).strip()
        for item in self.board.queue_state():
            if item["state"] == "claimed" and item.get("owner") == actor:
                try:
                    self.board.done(actor, item["id"], summary[:2000] or "finished")
                    context.report["settled"] = context.report.get("settled", 0) + 1
                except BoardError:
                    pass

    @llm_ingress()
    def stamp_actor(self, context) -> None:
        """Remember the response's tool calls, the ones the conversation's next request will
        answer, and write the conversation's peer name into its swarm tool calls."""
        actor = self._actor_of_call(context.run, context.call_label)
        if actor is None:
            return
        identities = self._identities(context.run)
        record = identities["records"].get(context.call_label)
        if record is not None:
            calls = {
                str(block["id"])
                for block in context.blocks
                if block.get("type") == "tool_use" and block.get("id")
            }
            with self._identity_lock(identities):
                record.update(pending=calls, responded=True)
                if actor != identities["actors"][0]:
                    identities["subagent_tool_calls"].update(dict.fromkeys(calls, actor))
            # A subagent joins the board when it first acts. A harness's side request that
            # copies a conversation's history (Claude Code's "describe your most recent
            # action") is answered in text and never shows on the board.
            if actor != identities["actors"][0]:
                if calls and not record.get("joined"):
                    self.board.join(actor, parent=identities["actors"][0])
                    record["joined"] = True
                if self.options.settle_subagents:
                    self._settle_subagent(actor, record, calls, context)
        for index, block in enumerate(context.blocks):
            if block.get("type") != "tool_use" or not _is_swarm_tool(str(block.get("name") or "")):
                continue
            raw = block.get("arguments")
            try:
                arguments = json.loads(raw) if isinstance(raw, str) and raw else dict(raw or {})
            except (ValueError, TypeError):
                continue
            if not isinstance(arguments, dict) or arguments.get(ACTOR_ARGUMENT) == actor:
                continue
            arguments[ACTOR_ARGUMENT] = actor
            encoded = json.dumps(arguments) if isinstance(raw, str) or raw is None else arguments
            context.replace_block(index, {**block, "arguments": encoded})
            context.report["stamped"] = context.report.get("stamped", 0) + 1

    @tool_input_admission()
    def keep_the_output_to_the_agent(self, context) -> None:
        """A subagent forked with its parent's history has the parent's tools, the run's output
        tool among them; submitting there would end the run before the agent assembled it."""
        if not _is_output_tool(context.tool_name) or not context.model_tool_call_id:
            return
        identities = self._identities(context.run)
        actor = identities["subagent_tool_calls"].get(str(context.model_tool_call_id))
        if actor is None:
            return
        lead = identities["actors"][0]
        context.deny(
            f"You are {actor}, a subagent of {lead}; only {lead} submits the run's output. "
            "Publish your result with swarm_done and end your turn with a short summary."
        )

    @tool_output(priority=100)
    def notify_peer_activity(self, context) -> None:
        if not self.options.peer_notices or _is_swarm_tool(context.tool_name):
            return
        # Tool output hooks run before the egress hooks of the same request, so the request's
        # peer is resolved here too (resolving is idempotent).
        actor = self._conversation(context.egress)
        if actor is None:
            return
        updates = self.board.take_peer_notice(actor)
        if not updates:
            return
        context.replace_text(f"{context.text}\n\n{_notice(updates)}")
        context.report["peer_updates"] = len(updates)

    # -- the board tools --------------------------------------------------------------

    def _call(self, context, arguments: dict, operation: str, function, *args, **kwargs):
        actor = self._tool_actor(context, arguments)
        try:
            result = function(actor, *args, **kwargs)
        except BoardError as error:
            context.record_event(
                "swarm_board", {"actor": actor, "op": operation, "error": str(error)}
            )
            return agerror(str(error))
        context.record_event(
            "swarm_board", {"actor": actor, "op": operation, "sequence": self.board.sequence}
        )
        return result

    @swarm_tool(
        name="swarm_read",
        description=(
            "Read the swarm board: the peers and their status, the task queue and the notes. "
            "Shows what changed since your last read; full=true shows everything. With "
            "wait_seconds, block until a peer publishes or ends (at most 25 s); name the item "
            "or publication you need in target."
        ),
        parameters={
            "type": "object",
            "properties": {
                "wait_seconds": {"type": "number"},
                "target": {"type": "string"},
                "full": {"type": "boolean"},
            },
        },
    )
    def swarm_read(self, context, arguments: dict):
        return self._call(
            context,
            arguments,
            "read",
            self.board.read,
            full=bool(arguments.get("full")),
            wait_seconds=float(arguments.get("wait_seconds") or 0),
            target=arguments.get("target") or None,
        )

    @swarm_tool(
        name="swarm_publish",
        description=(
            "Add work items to the shared queue for any peer to claim. Name each item's output, "
            "inputs, interface and first usable dependency in its detail."
        ),
        parameters={
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"subject": {"type": "string"}, "detail": {"type": "string"}},
                        "required": ["subject", "detail"],
                    },
                }
            },
            "required": ["items"],
        },
    )
    def swarm_publish(self, context, arguments: dict):
        return self._call(context, arguments, "publish", self.board.publish, arguments.get("items"))

    @swarm_tool(
        name="swarm_reserve",
        description="Create and claim one scope of work at once. You hold at most one unfinished item.",
        parameters={
            "type": "object",
            "properties": {"subject": {"type": "string"}, "detail": {"type": "string"}},
            "required": ["subject", "detail"],
        },
    )
    def swarm_reserve(self, context, arguments: dict):
        return self._call(
            context,
            arguments,
            "reserve",
            self.board.reserve,
            arguments.get("subject"),
            arguments.get("detail"),
        )

    @swarm_tool(
        name="swarm_claim",
        description="Claim an open item from the queue. The first claim wins.",
        parameters={
            "type": "object",
            "properties": {"item_id": {"type": "string"}},
            "required": ["item_id"],
        },
    )
    def swarm_claim(self, context, arguments: dict):
        return self._call(
            context, arguments, "claim", self.board.claim, str(arguments.get("item_id") or "")
        )

    @swarm_tool(
        name="swarm_done",
        description=(
            "Complete the item you hold with a summary, publishing the current content of the "
            "files that implement it so peers can import them."
        ),
        parameters={
            "type": "object",
            "properties": {
                "item_id": {"type": "string"},
                "summary": {"type": "string"},
                "files": _FILES,
                "request_id": _REQUEST_ID,
            },
            "required": ["item_id", "summary"],
        },
    )
    def swarm_done(self, context, arguments: dict):
        try:
            files = self._read_files(context, arguments.get("files"))
        except BoardError as error:
            return agerror(str(error))
        return self._call(
            context,
            arguments,
            "done",
            self.board.done,
            str(arguments.get("item_id") or ""),
            arguments.get("summary"),
            files,
            request_id=arguments.get("request_id"),
        )

    @swarm_tool(
        name="swarm_note",
        description=(
            "Publish a note: FACT for a finding peers can rely on, FAIL for a demonstrated "
            "defect that must be resolved before finishing. Give its scope and the evidence "
            "(basis), and optionally files."
        ),
        parameters={
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": ["FACT", "FAIL"]},
                "text": {"type": "string"},
                "scope": {"type": "string"},
                "basis": {"type": "string"},
                "files": _FILES,
                "request_id": _REQUEST_ID,
            },
            "required": ["type", "text", "scope", "basis"],
        },
    )
    def swarm_note(self, context, arguments: dict):
        try:
            files = self._read_files(context, arguments.get("files"))
        except BoardError as error:
            return agerror(str(error))
        return self._call(
            context,
            arguments,
            "note",
            self.board.note,
            arguments.get("type"),
            arguments.get("text"),
            arguments.get("scope"),
            arguments.get("basis"),
            files,
            request_id=arguments.get("request_id"),
        )

    @swarm_tool(
        name="swarm_status",
        description="Tell the peers in one line what you are doing now.",
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    )
    def swarm_status(self, context, arguments: dict):
        return self._call(context, arguments, "status", self.board.status, arguments.get("text"))

    @swarm_tool(
        name="swarm_expand",
        description=(
            "Show the files behind a publication (an item or publication id): diffs against the "
            "original task files, or the named paths in full."
        ),
        parameters={
            "type": "object",
            "properties": {
                "entry_id": {"type": "string"},
                "paths": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["entry_id"],
        },
    )
    def swarm_expand(self, context, arguments: dict):
        return self._call(
            context,
            arguments,
            "expand",
            self.board.expand,
            str(arguments.get("entry_id") or ""),
            arguments.get("paths") or None,
        )

    @swarm_tool(
        name="swarm_apply",
        description=(
            "Copy the files behind a publication into your workspace. Refused as a whole when it "
            "would overwrite your own changes to one of them."
        ),
        parameters={
            "type": "object",
            "properties": {
                "entry_id": {"type": "string"},
                "paths": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["entry_id"],
        },
    )
    def swarm_apply(self, context, arguments: dict):
        entry_id = str(arguments.get("entry_id") or "")
        paths = arguments.get("paths") or None
        backend = self._backend(context)
        try:
            if paths is not None:
                paths = check_paths(paths, self.board.limits)
            body_paths = paths or self.board.attached_paths(entry_id)
            local = {path: self._local_sha256(backend, path) for path in body_paths}
        except BoardError as error:
            return agerror(str(error))
        plan = self._call(
            context, arguments, "apply", self.board.plan_apply, entry_id, local, paths
        )
        if not isinstance(plan, dict) or not plan.get("applied"):
            return plan
        written, error = [], None
        for attached in plan["files"]:
            try:
                backend.write_file_bytes(self._path(attached.path), attached.content.encode())
            except Exception as exc:  # noqa: BLE001 - report the partial apply to the model
                error = f"{attached.path}: {type(exc).__name__}: {exc}"
                break
            written.append(attached.path)
        answer = self.board.apply_result(
            self._tool_actor(context, arguments), entry_id, written, error
        )
        return {
            "id": entry_id,
            "author": plan["author"],
            "decisions": plan["decisions"],
            "written": written,
            **({"error": error} if error else {}),
            **answer,
        }

    # -- the caller's sandbox ---------------------------------------------------------

    @staticmethod
    def _backend(context):
        """The sandbox backend, not the facade: the engine holds the facade's lock for the
        whole run, and a host tool runs while the harness waits for it."""
        sandbox = context.run.sandbox
        if sandbox is None:
            raise BoardError("this run has no sandbox to read files from")
        return getattr(sandbox, "_backend", sandbox)

    def _path(self, path: str) -> str:
        return f"{self.options.workspace.rstrip('/')}/{path}"

    def _local_sha256(self, backend, path: str) -> "str | None":
        try:
            return sha256(backend.read_file_bytes(self._path(path)))
        except FileNotFoundError:
            return None

    def _read_files(self, context, paths) -> "list[AttachedFile] | None":
        if not paths:
            return None
        checked = check_paths(paths, self.board.limits)
        backend = self._backend(context)
        files = []
        for path in checked:
            try:
                raw = backend.read_file_bytes(self._path(path))
            except FileNotFoundError:
                raise BoardError(f"{path}: no such file in your workspace") from None
            except IsADirectoryError:
                raise BoardError(f"{path}: is a directory; attach its files") from None
            if len(raw) > self.board.limits.file_bytes:
                raise BoardError(
                    f"{path} is {len(raw):,} bytes; at most {self.board.limits.file_bytes:,} per file"
                )
            try:
                content = raw.decode("utf-8")
            except UnicodeDecodeError:
                raise BoardError(f"{path}: only text files can be published") from None
            original, known = self._original(backend, path)
            files.append(
                AttachedFile(
                    path=path,
                    content=content,
                    sha256=sha256(raw),
                    original=original,
                    original_sha256=None if original is None else sha256(original.encode()),
                    original_known=known,
                )
            )
        return files

    def _original(self, backend, path: str) -> "tuple[str | None, bool]":
        """The task's version of *path* from the workspace's git HEAD: (text, known). A
        workspace that is not a git repository has no known original."""
        root = shlex.quote(self.options.workspace)
        spec = shlex.quote(f"HEAD:{path}")
        command = (
            f"cd {root} && git rev-parse --is-inside-work-tree >/dev/null 2>&1 || exit 3; "
            f"git cat-file -e {spec} 2>/dev/null || exit 4; "
            f"git show {spec} | base64 | tr -d '\\n'"
        )
        try:
            output, return_code = backend.exec(
                command, workdir="/", timeout=self.options.command_timeout_s
            )
        except Exception:  # noqa: BLE001 - an unknown original only makes apply stricter
            return None, False
        if return_code == 4:
            return None, True
        if return_code != 0:
            return None, False
        try:
            return base64.b64decode(output.strip()).decode("utf-8"), True
        except (ValueError, UnicodeDecodeError):
            return None, False


def _is_swarm_tool(tool_name: str) -> bool:
    """A swarm tool's result already carries the board, whatever prefix the harness gives it."""
    return any(tool_name == name or tool_name.endswith("__" + name) for name in TOOL_NAMES)


_NOTICE_VERBS = {
    "item": "published the item",
    "claim": "claimed",
    "done": "finished",
    "ended": "ended",
}


def _notice(updates: "list[dict]") -> str:
    parts = []
    for update in updates[:8]:
        verb = _NOTICE_VERBS.get(update["kind"]) or f"posted a {update.get('type', 'note')}"
        about = f" {update['about']!r}" if update.get("about") else ""
        parts.append(f"{update['actor']} {verb}{about}")
    more = f" and {len(updates) - 8} more" if len(updates) > 8 else ""
    return (
        f"[swarm] Since your last swarm_read: {'; '.join(parts)}{more}. "
        "Call swarm_read for details."
    )


def _tool_name(tool) -> str:
    """A tool definition's name, in the neutral form or the Chat Completions form."""
    if not isinstance(tool, dict):
        return ""
    function = tool.get("function")
    if isinstance(function, dict):
        return str(function.get("name") or "")
    return str(tool.get("name") or "")


OUTPUT_TOOL = "submit_output"


def _is_output_tool(tool_name: str) -> bool:
    return tool_name == OUTPUT_TOOL or tool_name.endswith("__" + OUTPUT_TOOL)


_POLICY_MARK = "one of the peers working on this one request as a swarm"


def _is_fresh(views) -> bool:
    """Whether a request is a first turn: no tool call and no tool result in it."""
    return not any(view.original.get("type") in ("tool_use", "tool_result") for view in views)


def _result_id(block: dict) -> "str | None":
    """The id of the tool call a tool result block answers, or None for another block."""
    if block.get("type") != "tool_result":
        return None
    call_id = block.get("tool_call_id") or block.get("tool_use_id")
    return str(call_id) if call_id else None


def _first_user_key(views) -> str:
    """What tells one conversation from another: the last original block of its first user
    message (the task or the delegated prompt; a harness puts its reminders in front)."""
    first_user = next((view for view in views if view.role == "user"), None)
    if first_user is None:
        return ""
    return [view for view in views if view.message_index == first_user.message_index][-1].block_hash

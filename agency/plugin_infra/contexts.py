"""The context a handler receives at each hook point.

Every context carries the run's live objects (``run``: the engine, sandbox, servers and
message store) and some convenience operations. The operations are optional: a handler may
use the live objects directly. An operation records that it changed something, which is what
decides whether the runtime logs a ``plugin_applied`` event for the handler; a handler that
changes things by other means can call ``mark_modified``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

from ..llm.message_store import REQUEST_ENVELOPE_ROLE, MessageBlock, block_of, split_cache_marker

if TYPE_CHECKING:
    from ..llm.message_store import MessageStore
    from .events import RunEvent
    from .plugin import Plugin
    from .runtime import PluginRuntime
    from .state import RunState


@dataclass
class RunHandle:
    """What a plugin can reach of the run it is attached to. Fields not available in a given
    setting (a test, a direct caller) are ``None``."""

    runtime: "PluginRuntime"
    state: "RunState"
    agent: Any = None
    engine: Any = None
    sandbox: Any = None
    skill: Any = None
    agconfig: Any = None
    llm_handler_server: Any = None
    interaction_server: Any = None
    data_logger: Any = None

    def emit(self, event_name: str, payload: "dict | None" = None) -> "RunEvent":
        """Publish a registered event."""
        return self.runtime.publish(event_name, payload)

    def add_plugin(self, reference: Any, **options: Any) -> "Plugin":
        """Add a plugin to this run (``PluginRuntime.add_plugin``)."""
        return self.runtime.add_plugin(reference, **options)

    def remove_plugin(self, instance_name: str, **options: Any) -> int:
        """Remove a plugin from this run (``PluginRuntime.remove_plugin``)."""
        return self.runtime.remove_plugin(instance_name, **options)

    def replace_plugin(self, instance_name: str, reference: Any, **options: Any) -> "Plugin":
        """Replace a plugin of this run (``PluginRuntime.replace_plugin``)."""
        return self.runtime.replace_plugin(instance_name, reference, **options)

    def plugin_names(self) -> "list[str]":
        return self.runtime.plugin_names()

    def record_event(self, type: str, payload: dict, call_label: "str | None" = None) -> None:
        """Write an event to the agent's data log, if there is one."""
        if self.data_logger is not None:
            safe = json.loads(json.dumps(payload, default=str))
            self.data_logger.record_event(
                type=type, payload=safe, call_label=call_label, print_to_terminal=False
            )


class PluginContext:
    """What every context has: the run, the plugin the handler belongs to, and a report."""

    def __init__(self, run: RunHandle, plugin: "Plugin") -> None:
        self.run = run
        self.plugin = plugin
        self.report: dict = {}
        """Details the handler adds for the ``plugin_applied`` event."""
        self.modified = False

    @property
    def state(self) -> "RunState":
        return self.run.state

    @property
    def origin(self) -> str:
        return self.plugin.origin

    @property
    def plugin_run_state(self) -> dict:
        """A dictionary private to this plugin, living as long as the run."""
        return self.run.state.plugin_run_state(self.plugin.instance_name)

    @property
    def plugin_agent_state(self) -> dict:
        """A dictionary private to this plugin, living as long as the agent."""
        return self.run.state.plugin_agent_state(self.plugin.instance_name)

    def emit(self, event_name: str, payload: "dict | None" = None) -> "RunEvent":
        return self.run.emit(event_name, payload)

    def mark_modified(self) -> None:
        self.modified = True

    @property
    def data_logger(self) -> Any:
        """The agent's data logger, or ``None`` when the run has none."""
        return self.run.data_logger

    def record_event(self, type: str, payload: dict, call_label: "str | None" = None) -> None:
        """Write an event of this plugin to the agent's data log, if there is one. The payload
        carries the plugin's instance name under ``plugin`` unless it names one."""
        self.run.record_event(type, {"plugin": self.plugin.instance_name, **payload}, call_label)


# -- LLM egress and tool output --------------------------------------------------------


@dataclass(frozen=True)
class BlockView:
    """One block of a request, as the harness sent it and as the model would see it now.

    ``original`` is the block the harness sent; ``shown`` is what the patches made so far
    (by earlier plugins or the operator) leave in its place. A patch replaces every copy of
    a block that appears more than once in a request. Views use patch keys, so moving
    a cache marker does not make a tool result new. The store restores the marker
    when it builds the outgoing messages.
    """

    message_index: int
    block_index: int
    role: str
    block_hash: str
    original: dict
    shown: "tuple[dict, ...]"
    patch_origin: "str | None" = None

    @property
    def patched(self) -> bool:
        return self.patch_origin is not None

    @property
    def shown_text(self) -> str:
        return "".join(
            str(block["text"]) for block in self.shown if isinstance(block.get("text"), str)
        )


@dataclass
class LlmRequestView:
    """One request the harness made, shared by the contexts of every hook that handles it."""

    store: "MessageStore"
    harness_messages: "list[dict]"
    harness_message_hashes: "tuple[str, ...]"
    call_label: str
    internal_kind: "str | None" = None

    def _view(self, message_index: int, block_index: int, role: str, block_hash: str) -> BlockView:
        store = self.store
        key = store.patch_key(block_hash)
        if key != block_hash and key not in store.message_block_lookup:
            # A marked result can be the only copy we have seen so far.
            original, _ = split_cache_marker(block_of(store.message_block_lookup[block_hash]))
            store.add_block(MessageBlock(role, original))
        block_hash = key
        shown_hashes = store.message_patch_lookup.get(block_hash)
        patched = shown_hashes is not None
        return BlockView(
            message_index=message_index,
            block_index=block_index,
            role=role,
            block_hash=block_hash,
            original=block_of(store.message_block_lookup[block_hash]),
            shown=tuple(
                block_of(store.message_block_lookup[h])
                for h in (shown_hashes if patched else [block_hash])
            ),
            patch_origin=store.patch_origin(block_hash) if patched else None,
        )

    def blocks(self) -> "list[BlockView]":
        """Every block of the conversation messages, in order, with the request envelope left out."""
        store = self.store
        views: "list[BlockView]" = []
        with store:
            for message_index, digest in enumerate(self.harness_message_hashes):
                record = store.message_structure_lookup[digest]
                if "opaque" in record or record.get("role") == REQUEST_ENVELOPE_ROLE:
                    continue
                for block_index, block_hash in enumerate(record["blocks"]):
                    views.append(self._view(message_index, block_index, record["role"], block_hash))
        return views

    def refresh(self, view: BlockView) -> BlockView:
        """*view* with what is shown now: patches made since it was taken are reflected."""
        with self.store:
            return self._view(view.message_index, view.block_index, view.role, view.block_hash)


class LlmEgressContext(PluginContext):
    """A request the harness made, before it goes to the LLM backend.

    Operations write patches into the run's message store, tagged with this plugin's origin.
    The originals stay recorded, and every later request is patched the same way, so the
    prompt prefix changes only where a patch was added.
    """

    def __init__(self, run: RunHandle, plugin: "Plugin", request: LlmRequestView) -> None:
        super().__init__(run, plugin)
        self.request = request
        self._undo: dict[str, tuple] = {}

    def _remember(self, key: str) -> None:
        # Called under the store lock. Keep the first patch this handler saw.
        self._undo.setdefault(
            key, (self.store.message_patch_lookup.get(key), self.store.patch_origin(key))
        )

    def _rollback(self) -> None:
        """Undo edits made through this context without reverting another writer."""
        store = self.store
        with store:
            for key, (previous, origin) in self._undo.items():
                if key in store.message_patch_lookup and store.patch_origin(key) != self.origin:
                    continue
                if previous is None:
                    store.remove_patch(key)
                else:
                    store.add_patch(key, previous, origin=origin)

    @property
    def store(self) -> "MessageStore":
        return self.request.store

    @property
    def call_label(self) -> str:
        return self.request.call_label

    @property
    def internal_kind(self) -> "str | None":
        return self.request.internal_kind

    @property
    def harness_messages(self) -> "list[dict]":
        return self.request.harness_messages

    @property
    def harness_message_hashes(self) -> "tuple[str, ...]":
        return self.request.harness_message_hashes

    def blocks(self) -> "list[BlockView]":
        return self.request.blocks()

    def shown_messages(self) -> "list[dict]":
        """The messages as the model would see them now, with the patches applied."""
        return self.store.materialize(self.request.harness_message_hashes)

    def _view(self, block: "BlockView | str") -> BlockView:
        """The current view of *block*, a ``BlockView`` taken earlier or a block hash."""
        if isinstance(block, BlockView):
            return self.request.refresh(block)
        for view in self.request.blocks():
            if view.block_hash == block:
                return view
        raise LookupError(f"no block {block!r} in this request")

    def replace_block(self, block: "BlockView | str", replacement: "dict | Sequence[dict]") -> None:
        """Show *replacement* (one block or a list) where *block* is. An empty list removes it."""
        view = self._view(block)
        blocks = [replacement] if isinstance(replacement, dict) else list(replacement)
        store = self.store
        with store:
            hashes = [store.add_block(MessageBlock(view.role, new)) for new in blocks]
            self._remember(view.block_hash)
            store.add_patch(view.block_hash, hashes, origin=self.origin)
        self.modified = True

    def remove_block(self, block: "BlockView | str") -> None:
        self.replace_block(block, [])

    def insert_after(self, block: "BlockView | str", new_blocks: "dict | Sequence[dict]") -> None:
        """Show *new_blocks* right after what is shown where *block* is."""
        view = self._view(block)
        added = [new_blocks] if isinstance(new_blocks, dict) else list(new_blocks)
        self.replace_block(view, [*view.shown, *added])

    def insert_before(self, block: "BlockView | str", new_blocks: "dict | Sequence[dict]") -> None:
        view = self._view(block)
        added = [new_blocks] if isinstance(new_blocks, dict) else list(new_blocks)
        self.replace_block(view, [*added, *view.shown])

    def replace_text(self, block: "BlockView | str", text: str) -> None:
        """Change the text of a block that is shown as exactly one text-carrying block."""
        view = self._view(block)
        if len(view.shown) != 1 or not isinstance(view.shown[0].get("text"), str):
            raise ValueError("replace_text needs a block shown as exactly one block with text")
        self.replace_block(view, {**view.shown[0], "text": text})

    def withdraw(self, block: "BlockView | str") -> bool:
        """Remove this plugin's own patch of *block*; another origin's patch is left alone."""
        view = self._view(block)
        store = self.store
        with store:
            if (
                view.block_hash in store.message_patch_lookup
                and store.patch_origin(view.block_hash) == self.origin
            ):
                self._remember(view.block_hash)
                store.remove_patch(view.block_hash)
                self.modified = True
                return True
        return False

    def call_model(
        self,
        extra_messages: "Sequence[dict]",
        *,
        kind: str,
        tool_choice: Any = "none",
    ) -> dict:
        """Ask the model once more, on this request's messages and tools plus *extra_messages*,
        as a call Agency makes itself: it does not count as a turn, runs no egress hooks, and a
        forced tool choice is relaxed to *tool_choice*. Returns the response dictionary."""
        server = self.run.llm_handler_server
        if server is None:
            raise RuntimeError("this run has no LLM handler server to call")
        return server.dispatch_internal(
            self.request.harness_messages, extra_messages, kind=kind, tool_choice=tool_choice
        )


class ToolOutputContext(PluginContext):
    """A tool result about to go to the model. ``text`` is what the model would see now."""

    def __init__(
        self,
        egress: LlmEgressContext,
        view: BlockView,
        tool_use: "dict | None",
        age_in_turns: int,
    ) -> None:
        super().__init__(egress.run, egress.plugin)
        self.egress = egress
        self.block = view
        self.tool_use = tool_use
        self.age_in_turns = age_in_turns

    @property
    def tool_name(self) -> str:
        return str((self.tool_use or {}).get("name") or "")

    @property
    def tool_call_id(self) -> str:
        return str(self.block.original.get("tool_call_id") or "")

    @property
    def tool_arguments(self) -> dict:
        raw = (self.tool_use or {}).get("arguments")
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
        except (ValueError, TypeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}

    @property
    def is_error(self) -> bool:
        return bool(self.block.original.get("is_error"))

    @property
    def original_text(self) -> str:
        text = self.block.original.get("text")
        return text if isinstance(text, str) else ""

    @property
    def text(self) -> str:
        return self.block.shown_text

    @property
    def is_arrival(self) -> bool:
        return self.age_in_turns == 0

    def replace_text(self, text: str) -> None:
        self.egress.replace_text(self.block, text)
        self.modified = True


# -- LLM ingress and tool input ----------------------------------------------------------


class LlmIngressContext(PluginContext):
    """The model's complete response, before it goes to the harness. ``message`` is a copy the
    handler may edit freely; the original response stays recorded."""

    def __init__(
        self,
        run: RunHandle,
        plugin: "Plugin",
        message: dict,
        call_label: "str | None",
    ) -> None:
        super().__init__(run, plugin)
        self.message = message
        self.call_label = call_label

    @property
    def blocks(self) -> "list[dict]":
        return self.message.setdefault("blocks", [])

    def replace_block(self, index: int, block: dict) -> None:
        self.blocks[index] = block
        self.modified = True

    def remove_block(self, index: int) -> None:
        del self.blocks[index]
        self.modified = True

    def insert_block(self, index: int, block: dict) -> None:
        self.blocks.insert(index, block)
        self.modified = True

    def append_block(self, block: dict) -> None:
        self.blocks.append(block)
        self.modified = True


class ToolInputRewriteContext(PluginContext):
    """A tool call in the model's response. ``arguments`` is the parsed argument object; change
    it in place or with the operations, and the runtime writes it back into the call."""

    def __init__(self, run: RunHandle, plugin: "Plugin", block: dict, arguments: dict) -> None:
        super().__init__(run, plugin)
        self.block = block
        self.arguments = arguments

    @property
    def tool_name(self) -> str:
        return str(self.block.get("name") or "")

    @property
    def tool_call_id(self) -> str:
        return str(self.block.get("id") or "")

    def rewrite_arguments(self, arguments: dict) -> None:
        self.arguments = dict(arguments)
        self.modified = True

    def set_argument(self, name: str, value: Any) -> None:
        self.arguments[name] = value
        self.modified = True

    def remove_argument(self, name: str) -> None:
        self.arguments.pop(name, None)
        self.modified = True


class ToolInputAdmissionContext(PluginContext):
    """A tool call that the permission policy allowed. A handler may deny it."""

    def __init__(
        self,
        run: RunHandle,
        plugin: "Plugin",
        tool_name: str,
        tool_input: dict,
        annotation: "dict | None",
        model_tool_call_id: "str | None",
    ) -> None:
        super().__init__(run, plugin)
        self.tool_name = tool_name
        self.tool_input = tool_input
        self.annotation = annotation
        self.model_tool_call_id = model_tool_call_id
        self.denied = False
        self.reason: "str | None" = None

    def deny(self, reason: str) -> None:
        self.denied = True
        self.reason = reason
        self.modified = True


class SyscallAdmissionContext(PluginContext):
    """A syscall that the permission policy allowed and the handler named. A handler may deny it."""

    def __init__(self, run: RunHandle, plugin: "Plugin", syscall: Any) -> None:
        super().__init__(run, plugin)
        self.syscall = syscall
        self.denied = False
        self.reason: "str | None" = None

    def deny(self, reason: str) -> None:
        self.denied = True
        self.reason = reason
        self.modified = True


# -- Sandbox environment --------------------------------------------------------------


class SandboxEngineStartContext(PluginContext):
    """The start of a skill run in the engine, before the harness daemon launches. The sandbox
    exists and is idle; ``agconfig`` is the engine's own copy of the configuration."""

    def __init__(
        self,
        run: RunHandle,
        plugin: "Plugin",
        sandbox: Any,
        agconfig: Any,
        skill: Any,
        pending_sandbox_environment: dict,
    ) -> None:
        super().__init__(run, plugin)
        self.sandbox = sandbox
        self.agconfig = agconfig
        self.skill = skill
        self._pending_sandbox_environment = pending_sandbox_environment

    def set_environment_variable(self, name: str, value: str) -> None:
        """Set a variable for the harness launch: it goes in the engine's configuration, which
        the harness daemon and the native harness read."""
        env_vars = self.agconfig.sandbox.env_vars
        had, previous = name in env_vars, env_vars.get(name)
        env_vars[name] = value
        try:
            self.agconfig.sandbox.validate_env_vars()
        except Exception:
            if had:
                env_vars[name] = previous
            else:
                env_vars.pop(name, None)
            raise
        self.modified = True

    def set_sandbox_environment_variable(self, name: str, value: str) -> None:
        """Set a variable for every command the sandbox runs from now on. Applied to the
        sandbox's own configuration once all engine-start handlers have run."""
        if self.sandbox is None:
            raise RuntimeError("this run has no sandbox")
        probe = self.sandbox.get_config_copy()
        probe.sandbox.env_vars[name] = value
        probe.sandbox.validate_env_vars()
        self._pending_sandbox_environment[name] = value
        self.modified = True

    def run_command(self, command: str, workdir: str = "/workspace", timeout: int = 600):
        """Run a command in the sandbox and return what ``sandbox.exec`` returns."""
        if self.sandbox is None:
            raise RuntimeError("this run has no sandbox")
        self.modified = True
        return self.sandbox.exec(command, workdir=workdir, timeout=timeout)

    def write_file_bytes(self, path: str, data: bytes) -> None:
        if self.sandbox is None:
            raise RuntimeError("this run has no sandbox")
        self.sandbox.write_file_bytes(path, data)
        self.modified = True

    def write_file(self, path: str, content: str) -> None:
        if self.sandbox is None:
            raise RuntimeError("this run has no sandbox")
        self.sandbox.write_file(path, content)
        self.modified = True


class SandboxExecContext(PluginContext):
    """A process in the sandbox that is about to exec. ``syscall`` describes it;
    ``environment_overrides`` holds what earlier handlers added."""

    def __init__(
        self, run: RunHandle, plugin: "Plugin", syscall: Any, environment_overrides: dict
    ) -> None:
        super().__init__(run, plugin)
        self.syscall = syscall
        self.environment_overrides = environment_overrides

    def set_environment_variable(self, name: str, value: str) -> None:
        if not isinstance(name, str) or not name or "=" in name or not isinstance(value, str):
            raise ValueError(
                "an exec environment variable is a non-empty name without '=' and a string value"
            )
        self.environment_overrides[name] = value
        self.modified = True


class EventObserverContext(PluginContext):
    """An event that was published. Observing changes nothing in the run."""

    def __init__(self, run: RunHandle, plugin: "Plugin", event: "RunEvent") -> None:
        super().__init__(run, plugin)
        self.event = event


__all__ = [
    "BlockView",
    "EventObserverContext",
    "LlmEgressContext",
    "LlmIngressContext",
    "LlmRequestView",
    "PluginContext",
    "RunHandle",
    "SandboxEngineStartContext",
    "SandboxExecContext",
    "SyscallAdmissionContext",
    "ToolInputAdmissionContext",
    "ToolInputRewriteContext",
    "ToolOutputContext",
]

"""The plugin base class, its hook declarations and the by-name specification.

A plugin is an ordinary Python object. The engine puts no limit on what a handler does:
it receives a context object that carries the run's live objects (the message store, the
sandbox, the servers) next to convenience operations, and may use either.

A handler is declared with a decorator on a method, or bound at run time with ``bind``.
Every handler takes one argument, the context of its hook point (contexts.py).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, ClassVar

from .points import HookPoint
from .triggers import Trigger

if TYPE_CHECKING:
    from .contexts import RunHandle
    from .tools import PluginTool


class ErrorPolicy(Enum):
    """What the runtime does when a handler raises."""

    CONTINUE = "continue"
    """Record a ``plugin_error`` event and go on as if the handler had not run."""

    RAISE = "raise"
    """Record the event and re-raise into the code that dispatched the hook."""


@dataclass(frozen=True)
class HookDeclaration:
    point: HookPoint
    when: "Trigger | None"
    priority: int
    after: "tuple[str, ...]"
    include_internal: bool
    event_name: "str | None"
    arrival_only: bool = True
    syscalls: "tuple[str, ...]" = ()


@dataclass(frozen=True)
class Hook:
    """A handler bound to a plugin instance, with its point, trigger and ordering."""

    plugin: "Plugin"
    point: HookPoint
    handler: Callable[[Any], Any]
    when: "Trigger | None" = None
    priority: int = 0
    after: "tuple[str, ...]" = ()
    include_internal: bool = False
    event_name: "str | None" = None
    declaration_order: int = 0
    arrival_only: bool = True
    syscalls: "tuple[str, ...]" = ()

    @property
    def label(self) -> str:
        return f"{self.plugin.instance_name}.{getattr(self.handler, '__name__', 'handler')}"


def _declare(
    point: HookPoint,
    when: "Trigger | None",
    priority: int,
    after: "tuple[str, ...]",
    include_internal: bool,
    event_name: "str | None" = None,
    arrival_only: bool = True,
    syscalls: "tuple[str, ...]" = (),
):
    declaration = HookDeclaration(
        point, when, priority, tuple(after), include_internal, event_name, arrival_only, syscalls
    )

    def decorator(function):
        declarations = getattr(function, "_plugin_hook_declarations", None)
        if declarations is None:
            declarations = []
            function._plugin_hook_declarations = declarations
        declarations.append(declaration)
        return function

    return decorator


def llm_egress(
    when: "Trigger | None" = None,
    *,
    priority: int = 0,
    after: "tuple[str, ...]" = (),
    include_internal: bool = False,
):
    return _declare(HookPoint.LLM_EGRESS, when, priority, after, include_internal)


def llm_ingress(
    when: "Trigger | None" = None,
    *,
    priority: int = 0,
    after: "tuple[str, ...]" = (),
    include_internal: bool = False,
):
    return _declare(HookPoint.LLM_INGRESS, when, priority, after, include_internal)


def tool_input_rewrite(
    when: "Trigger | None" = None, *, priority: int = 0, after: "tuple[str, ...]" = ()
):
    return _declare(HookPoint.TOOL_INPUT_REWRITE, when, priority, after, False)


def tool_input_admission(
    when: "Trigger | None" = None, *, priority: int = 0, after: "tuple[str, ...]" = ()
):
    return _declare(HookPoint.TOOL_INPUT_ADMISSION, when, priority, after, False)


def _syscall_names(syscalls) -> "tuple[str, ...]":
    names = (syscalls,) if isinstance(syscalls, str) else tuple(syscalls)
    if not names or not all(isinstance(name, str) and name for name in names):
        raise ValueError(
            "a syscall admission hook names at least one syscall, as non-empty strings"
        )
    return names


def syscall_admission(
    syscalls: "str | tuple[str, ...]",
    when: "Trigger | None" = None,
    *,
    priority: int = 0,
    after: "tuple[str, ...]" = (),
):
    """The handler runs for each admitted syscall named in *syscalls* and may deny it."""
    return _declare(
        HookPoint.SYSCALL_ADMISSION, when, priority, after, False, syscalls=_syscall_names(syscalls)
    )


def tool_output(
    when: "Trigger | None" = None,
    *,
    priority: int = 0,
    after: "tuple[str, ...]" = (),
    arrival_only: bool = True,
):
    """With *arrival_only* (the default) the hook is offered each tool result once, on the
    first request that carries it; its patch then applies to every later request. Without it
    the hook is offered every result on every request, subject to *when*."""
    return _declare(HookPoint.TOOL_OUTPUT, when, priority, after, False, None, arrival_only)


def sandbox_engine_start(
    when: "Trigger | None" = None, *, priority: int = 0, after: "tuple[str, ...]" = ()
):
    return _declare(HookPoint.SANDBOX_ENGINE_START, when, priority, after, False)


def sandbox_exec(
    when: "Trigger | None" = None, *, priority: int = 0, after: "tuple[str, ...]" = ()
):
    return _declare(HookPoint.SANDBOX_EXEC, when, priority, after, False)


def observe_event(
    event_name: str,
    when: "Trigger | None" = None,
    *,
    priority: int = 0,
    after: "tuple[str, ...]" = (),
):
    return _declare(HookPoint.EVENT, when, priority, after, False, event_name)


@dataclass
class PluginSpec:
    """A plugin named by its registered type, with its options as plain data. This is the
    form that fits in a configuration."""

    name: str
    options: dict = field(default_factory=dict)
    instance_name: "str | None" = None


class Plugin:
    """Base class of every plugin.

    Subclasses set ``name`` (the registered type name) and ``display_name`` (the public name a
    user interface shows for the plugin), and may set ``options_type`` (a dataclass the spec's
    options are loaded into). ``instance_name`` tells two instances of one type apart; it names
    the plugin's patches, events and private state.
    """

    name: ClassVar[str] = ""
    display_name: ClassVar[str] = ""
    options_type: ClassVar["type | None"] = None
    error_policy: ClassVar[ErrorPolicy] = ErrorPolicy.CONTINUE
    replay_on_retry: ClassVar[bool] = True
    """Whether the LLM egress hooks of this plugin are skipped for a request whose harness
    messages the plugin already handled (the harness retrying the same request). The patches
    it made are still in the store, so a replay changes nothing and costs nothing."""

    def __init__(self, options: Any = None, *, instance_name: "str | None" = None) -> None:
        self.instance_name = instance_name or type(self).name
        if not self.instance_name:
            raise ValueError(
                f"{type(self).__name__} needs a class attribute `name` or an instance_name"
            )
        self.options = self._coerce_options(options)
        self._bound: "list[Hook]" = []

    @property
    def origin(self) -> str:
        """The tag this plugin's message patches carry in the message store."""
        return f"plugin:{self.instance_name}"

    # Set by the runtime for as long as the plugin is attached to a run.
    _run_handle: "RunHandle | None" = None

    @property
    def data_logger(self) -> Any:
        """The data logger of the agent whose run this plugin is attached to, or ``None`` when
        the plugin is not attached or the run has none."""
        handle = self._run_handle
        return handle.data_logger if handle is not None else None

    def record_event(self, type: str, payload: dict, call_label: "str | None" = None) -> None:
        """Write an event of this plugin to the agent's data log. It does nothing when the plugin
        is not attached or the run has no data logger. The payload carries the plugin's instance
        name under ``plugin`` unless it names one."""
        handle = self._run_handle
        if handle is not None:
            handle.record_event(type, {"plugin": self.instance_name, **payload}, call_label)

    def _coerce_options(self, options: Any) -> Any:
        options_type = type(self).options_type
        if options_type is None:
            return dict(options or {})
        if isinstance(options, options_type):
            return options
        if options is None:
            return options_type()
        if isinstance(options, dict):
            return options_type(**options)
        raise TypeError(
            f"{type(self).__name__} options must be a {options_type.__name__} or a dict, "
            f"not {type(options).__name__}"
        )

    def attach(self, run: "RunHandle") -> None:
        """The run starts using this plugin. Called once, in plugin order."""

    def detach(self, run: "RunHandle") -> None:
        """The run is done with this plugin. Called once, in reverse plugin order."""

    def bind(
        self,
        point: HookPoint,
        handler: Callable[[Any], Any],
        *,
        when: "Trigger | None" = None,
        priority: int = 0,
        after: "tuple[str, ...]" = (),
        include_internal: bool = False,
        event_name: "str | None" = None,
        arrival_only: bool = True,
        syscalls: "str | tuple[str, ...]" = (),
    ) -> None:
        """Bind a handler at run time, typically from ``attach``."""
        if point is HookPoint.EVENT and not event_name:
            raise ValueError("an EVENT hook needs an event_name")
        if point is HookPoint.SYSCALL_ADMISSION:
            syscalls = _syscall_names(syscalls)
        self._bound.append(
            Hook(
                self,
                point,
                handler,
                when,
                priority,
                tuple(after),
                include_internal,
                event_name,
                declaration_order=1_000_000 + len(self._bound),
                arrival_only=arrival_only,
                syscalls=tuple(syscalls),
            )
        )

    def hooks(self) -> "list[Hook]":
        """Every hook of this plugin: the decorated methods in definition order, then the
        ones bound at run time."""
        decorated: "dict[str, Any]" = {}
        for klass in reversed(type(self).__mro__):
            for member_name, member in vars(klass).items():
                if callable(member) and getattr(member, "_plugin_hook_declarations", None):
                    decorated[member_name] = member
                else:
                    decorated.pop(member_name, None)
        hooks: "list[Hook]" = []
        for order, member_name in enumerate(decorated):
            handler = getattr(self, member_name)
            for declaration in reversed(decorated[member_name]._plugin_hook_declarations):
                hooks.append(
                    Hook(
                        self,
                        **{
                            field_.name: getattr(declaration, field_.name)
                            for field_ in dataclasses.fields(declaration)
                        },
                        handler=handler,
                        declaration_order=order,
                    )
                )
        return hooks + list(self._bound)

    def host_tools(self) -> "list[PluginTool]":
        """The host tools this plugin contributes to the run: its methods declared with
        ``host_tool`` (see tools.py)."""
        from .tools import collect_host_tools

        return collect_host_tools(self)

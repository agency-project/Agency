"""Plugin infrastructure: the points of a run where a plugin can act, the events and counters
that trigger it, and the runtime that calls it.

See docs/architecture/plugin_infra.md.
"""

from .contexts import (
    BlockView,
    EventObserverContext,
    LlmEgressContext,
    LlmIngressContext,
    PluginContext,
    RunHandle,
    SandboxEngineStartContext,
    SandboxExecContext,
    SyscallAdmissionContext,
    ToolInputAdmissionContext,
    ToolInputRewriteContext,
    ToolOutputContext,
)
from .counters import CounterScope, CounterSpec, MetricSpec
from .errors import (
    PluginHostToolsLockedError,
    PluginNameConflictError,
    PluginReferenceError,
    UnknownPluginError,
)
from .events import EventKind, RunEvent
from .plugin import (
    ErrorPolicy,
    Hook,
    Plugin,
    PluginSpec,
    llm_egress,
    llm_ingress,
    observe_event,
    sandbox_engine_start,
    sandbox_exec,
    syscall_admission,
    tool_input_admission,
    tool_input_rewrite,
    tool_output,
)
from .points import HookPoint
from .references import (
    load_plugin_type,
    normalize_reference,
    plugin_instance_name,
    with_instance_name,
)
from .registry import PluginRegistry, default_registry
from .runtime import PluginRuntime
from .state import AgentLifetimeState, RunState
from .tools import HostToolContext, PluginTool, host_tool
from .triggers import (
    Trigger,
    after,
    always,
    at,
    cooldown,
    every,
    metric_at_least,
    on_event,
    once,
    when,
)

__all__ = [
    "AgentLifetimeState",
    "BlockView",
    "CounterScope",
    "CounterSpec",
    "ErrorPolicy",
    "EventKind",
    "EventObserverContext",
    "Hook",
    "HookPoint",
    "HostToolContext",
    "LlmEgressContext",
    "LlmIngressContext",
    "MetricSpec",
    "Plugin",
    "PluginContext",
    "PluginHostToolsLockedError",
    "PluginNameConflictError",
    "PluginReferenceError",
    "PluginRegistry",
    "PluginRuntime",
    "PluginSpec",
    "PluginTool",
    "RunEvent",
    "RunHandle",
    "RunState",
    "SandboxEngineStartContext",
    "SandboxExecContext",
    "SyscallAdmissionContext",
    "ToolInputAdmissionContext",
    "ToolInputRewriteContext",
    "ToolOutputContext",
    "Trigger",
    "UnknownPluginError",
    "after",
    "always",
    "at",
    "cooldown",
    "default_registry",
    "every",
    "host_tool",
    "llm_egress",
    "llm_ingress",
    "load_plugin_type",
    "metric_at_least",
    "normalize_reference",
    "observe_event",
    "on_event",
    "once",
    "plugin_instance_name",
    "sandbox_engine_start",
    "sandbox_exec",
    "syscall_admission",
    "tool_input_admission",
    "tool_input_rewrite",
    "tool_output",
    "when",
    "with_instance_name",
]

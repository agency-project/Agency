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
    ToolInputAdmissionContext,
    ToolInputRewriteContext,
    ToolOutputContext,
)
from .counters import CounterScope, CounterSpec, MetricSpec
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
    tool_input_admission,
    tool_input_rewrite,
    tool_output,
)
from .points import HookPoint
from .registry import PluginRegistry, default_registry
from .runtime import PluginRuntime
from .state import AgentLifetimeState, RunState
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
    "LlmEgressContext",
    "LlmIngressContext",
    "MetricSpec",
    "Plugin",
    "PluginContext",
    "PluginRegistry",
    "PluginRuntime",
    "PluginSpec",
    "RunEvent",
    "RunHandle",
    "RunState",
    "SandboxEngineStartContext",
    "SandboxExecContext",
    "ToolInputAdmissionContext",
    "ToolInputRewriteContext",
    "ToolOutputContext",
    "Trigger",
    "after",
    "always",
    "at",
    "cooldown",
    "default_registry",
    "every",
    "llm_egress",
    "llm_ingress",
    "metric_at_least",
    "observe_event",
    "on_event",
    "once",
    "sandbox_engine_start",
    "sandbox_exec",
    "tool_input_admission",
    "tool_input_rewrite",
    "tool_output",
    "when",
]

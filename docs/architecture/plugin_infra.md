# Plugin infrastructure (`agency/plugin_infra/`)

Plugin infrastructure is the one place where a skill run can be modified from outside the harness: the model's prompt, the model's response, a tool call's input, a tool call's output and the sandbox's environment. A plugin is an ordinary Python object attached to a run. The engine places no limit on what a plugin does; a handler receives the live objects of the run (engine, sandbox, servers, message store) next to convenience operations, and may use either.

The permission policy ([`agpolicy`](../api/index.md)) is a separate mechanism and is not a plugin. It decides first. A plugin can only narrow what the policy allowed.

## Vocabulary

See [Units of a run](index.md#units-of-a-run). A **turn** is one LLM invocation, a **step** is one harness invocation made by the engine, and the **run** is one skill execution by the engine. Only requests a harness made are turns; requests Agency makes on its own behalf (marked with an internal kind) are not.

## Hook points

Each hook point has its own context type, defined in [contexts.py](../../agency/plugin_infra/contexts.py). A handler is declared with a decorator on a plugin method or bound at run time from `attach`.

| Hook point | Runs | A handler may |
| --- | --- | --- |
| LLM egress | In the LLM handler server, after a request's messages are hashed and before they are rebuilt through the message store's patches. | Replace, remove or insert blocks of the request as patches, or ask the model again as an internal call. |
| Tool output | Immediately before the LLM egress hooks of the same request. | Replace the text of a tool result. |
| LLM ingress | In the LLM handler server, on a complete usable response before it is recorded and delivered. | Edit a copy of the response's blocks. |
| Tool input rewrite | Right after the LLM ingress hooks, on each tool call of the response. | Rewrite the arguments of the call. |
| Tool input admission | In the host interaction server, after the permission policy allowed a tool call. | Deny the call with a reason. |
| Sandbox engine start | In the engine, at the start of a run, before the harness daemon launches. | Set environment variables for the harness launch or for the whole sandbox, run commands and write files in the sandbox. |
| Sandbox exec | In the host interaction server, when a process in the sandbox is admitted to exec. | Add environment variables to the new process. |
| Event | When an event is published. | Observe it. |

Tool input is changed in the model's response because every harness receives its tool calls from there. External CLI harnesses expose only allow and deny at their own tool hooks, so admission cannot change input.

## Events

Event kinds are registered by name with a description; publishing or referring to an unregistered name is an error that lists the known names. The runtime publishes these kinds:

| Event | Published when |
| --- | --- |
| `agent_start`, `agent_end` | A run starts and ends in the engine. The end carries the outcome: ok, error or cancelled. |
| `step_start`, `step_end` | A harness invocation starts and ends. |
| `turn_start`, `turn_end` | A turn starts (the harness's request arrived) and ends (ok, error or cancelled). |
| `tool_call_admitted`, `tool_call_completed` | A tool call passed admission, and an admitted call finished. |
| `metrics_sample` | The metrics were updated from a finished turn. |
| `plugin_applied` | A handler ran and changed something. Written to the agent's data log. |
| `plugin_error` | A handler raised. Written to the agent's data log. |

A plugin can register more kinds and publish them.

## Counters and metrics

A counter is an integer moved by events: it increments on one named event and may reset on another. Counters count started things, so a turn counter of 5 means five turns have started. A counter's scope is the run or the agent's whole life.

| Counter | Scope | Counts |
| --- | --- | --- |
| `turns` | run | Turns started. |
| `turns_in_step` | run | Turns started in the current step; resets at each step start. |
| `steps` | run | Steps started. |
| `tool_calls` | run | Tool calls admitted. |
| `agent_runs_total`, `agent_steps_total`, `agent_turns_total` | agent | Runs, steps and turns started by the agent. |

A metric is a number the run sets from measurements: `context_tokens_estimate` (prompt size of the latest finished turn), `input_tokens_total`, `output_tokens_total`, `cache_read_tokens_total`, `cache_write_tokens_total`, `llm_seconds_total`, `tool_seconds_total` and `wall_seconds`. Token metrics come from the usage on the response's metadata block.

Counters and metrics are registered by name like events, and a plugin can register its own.

## Triggers

A handler can carry a trigger: a condition on the run's state, evaluated right before the handler would run. Built-in triggers are `always`, `on_event`, `every` (every n-th value of a counter, optionally from a start value), `at` and `after` (a counter against a number), `metric_at_least` (an edge, or a level when asked), `when` (a predicate on the state and event), and the wrappers `once` and `cooldown`. Triggers compose with `&`, `|` and `~`.

A trigger holds no state of its own. Edge detection, `once` and `cooldown` keep their memory in the run's state, keyed by the trigger, so one trigger object can serve several handlers and several runs. Every part of a combined trigger is evaluated at each checkpoint so that edge memory does not go stale. A trigger that names an unregistered counter, metric or event is rejected when the runtime is built.

## Patches, layering and ordering

LLM egress and tool output handlers do not edit the request. They add patches to the run's message store, which maps the hash of an original block to the blocks shown in its place (see [Message patches](../Message_Patches.md)). The originals stay recorded, a patch applies to every later request of the run so the prompt prefix changes only where a patch was added, and a patch can be withdrawn. Each patch is tagged with the origin `plugin:<instance name>`.

Handlers are ordered by priority, then plugin order, then declaration order, and a handler can name plugins it must run after; a cycle is an error. Each handler sees what earlier handlers patched. Tool output handlers run before the egress handlers of the same request. By default a tool output handler is offered each result once, on the first request that carries it, and its patch then applies to later requests; a handler can ask to be offered every result on every request, subject to its trigger.

A harness that retries the same request does not repeat a plugin's egress work: the runtime remembers which requests each handler handled. A plugin can opt out of that.

## Internal requests

An LLM egress handler can ask the model once more on the request's messages and tools plus extra messages, through the LLM handler server. The request carries an internal kind, so it is not a turn, runs no egress hooks unless a hook asked for internal requests, receives the message store's patches, and has its tool choice relaxed (or kept) as the handler says.

## Errors

When a handler raises, the runtime records a `plugin_error` event. The plugin's error policy decides what follows: by default the run goes on as if the handler had not run; a plugin can instead have the exception raised into the code that dispatched the hook. A broken trigger is recorded the same way and the handler does not run.

## Attaching plugins

Plugins come from two places, in this order: the agent's configuration (`agconfig.plugin.specs`) and the skill (`agskill(plugins=...)`). An entry is a plugin instance, a `PluginSpec` or a dictionary of its fields; a spec names a plugin type registered in the plugin registry and builds a fresh plugin for every run.

The engine builds one runtime for each run that has plugins. It attaches the plugins after the host services exist, publishes `agent_start`, runs the sandbox engine-start handlers, and publishes a step's events around each harness invocation. After the host services are closed it detaches the plugins in reverse order, withdraws their patches from the message store and publishes `agent_end`. Handlers bound during `attach` are dropped at detach, so a plugin object reused by a later run does not bind them twice.

A run with no plugins builds no runtime: it publishes no plugin events and every hook site returns at once.

State plugins keep lives in dictionaries the run provides, private to each plugin, for the run or for the agent's whole life. Agent-scope counters and plugin dictionaries survive across the runs of one agent.

## Sandbox environment

Engine-start handlers set environment variables in two ways. A variable set for the harness launch goes into the engine's own copy of the configuration, which the harness daemon and the native harness read; the copy persists in the engine, so a handler that sets it again at the next run changes nothing. A variable set for the whole sandbox is applied to the sandbox's configuration after all engine-start handlers have run, and reaches every command the sandbox runs afterwards. Both are validated against the sandbox's environment rules, which reserve the system's own variables.

Exec handlers return variables for one process. The host interaction server hands them back in the syscall admission, and the ptrace supervisor in the sandbox applies them to the exec.

## Source

[plugin.py](../../agency/plugin_infra/plugin.py) defines the plugin base class and hook declarations, [runtime.py](../../agency/plugin_infra/runtime.py) orders and invokes hooks, [state.py](../../agency/plugin_infra/state.py) holds run and agent state, and [events.py](../../agency/plugin_infra/events.py), [counters.py](../../agency/plugin_infra/counters.py) and [triggers.py](../../agency/plugin_infra/triggers.py) define the registered names and trigger semantics. The call sites are in [the LLM handler server](../../agency/engine/host_servers/llm_handler_server.py), [the host interaction server](../../agency/engine/host_servers/host_interaction_server.py) and [the engine](../../agency/engine/engine.py).

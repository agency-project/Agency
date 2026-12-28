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
| Syscall admission | In the host interaction server, after the permission policy allowed a syscall that the handler names. | Deny the syscall with a reason. |
| Sandbox engine start | In the engine, at the start of a run, before the harness daemon launches. | Set environment variables for the harness launch or for the whole sandbox, run commands and write files in the sandbox. |
| Sandbox exec | In the host interaction server, when a process in the sandbox is admitted to exec. | Add environment variables to the new process. |
| Event | When an event is published. | Observe it. |

Tool input is changed in the model's response because every harness receives its tool calls from there. External CLI harnesses expose only allow and deny at their own tool hooks, so admission cannot change input.

A syscall admission handler is declared with `syscall_admission(syscalls)` and runs only for the syscalls it names, which must be syscalls the ptrace supervisor traces. The harness daemon lets most syscalls run before the host answers and reports them to the host in the background, so a denial can stop only a syscall the daemon holds until the host answers. The daemon holds the exec family, the syscalls the permission policy hooks and the syscalls that the syscall admission handlers of the plugins present at the harness launch name. The engine passes the last group to the daemon at launch. The host asks the handlers only for held syscalls, so a plugin that joins a run after the harness launched is asked only about syscalls that were already held. The syscall events cover every admitted syscall, held or not.

## Events

Event kinds are registered by name with a description; publishing or referring to an unregistered name is an error that lists the known names. The runtime publishes these kinds:

| Event | Published when |
| --- | --- |
| `agent_start`, `agent_end` | A run starts and ends in the engine. The end carries the outcome: ok, error or cancelled. |
| `step_start`, `step_end` | A harness invocation starts and ends. |
| `turn_start`, `turn_end` | A turn starts (the harness's request arrived) and ends (ok, error or cancelled). |
| `tool_call_admitted`, `tool_call_completed` | A tool call passed admission, and an admitted call finished. |
| `syscall_call_admitted`, `syscall_call_completed` | A syscall of a process in the sandbox passed admission, and an admitted syscall finished. The completion carries the outcome (success, failure or unknown), the return value and the error name. Both carry the syscall name, the call id, the pid and the path, argv, program, address and port the supervisor resolved. |
| `metrics_sample` | The metrics were updated from a finished turn. |
| `plugin_applied` | A handler ran and changed something: it reported or marked a change, or left a patch in the message store. Written to the agent's data log, with the patches it made (see [Records in the data log](#records-in-the-data-log)). |
| `plugin_error` | A handler raised. Written to the agent's data log. |
| `plugin_added`, `plugin_removed`, `plugin_replaced` | The plugins of a run in progress changed. Written to the agent's data log. |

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

A trigger holds no state of its own. Edge detection, `once` and `cooldown` keep their memory in the run's state, keyed by the trigger, so one trigger object can serve several handlers and several runs. For the LLM egress and tool output handlers of a turn, the event `on_event` looks at is that turn's own `turn_start`, whatever happened since. Every part of a combined trigger is evaluated at each checkpoint so that edge memory does not go stale. A trigger that names an unregistered counter, metric or event is rejected when the runtime is built.

## Patches, layering and ordering

LLM egress and tool output handlers do not edit the request. They add patches to the run's message store, which maps the hash of an original block to the blocks shown in its place (see [Message patches](../Message_Patches.md)). The originals stay recorded, a patch applies to every later request of the run so the prompt prefix changes only where a patch was added, and a patch can be withdrawn. Each patch is tagged with the origin `plugin:<instance name>`.

Handlers are ordered by priority, then plugin order, then declaration order, and a handler can name plugins it must run after; a cycle is an error. Each handler sees what earlier handlers patched. Tool output handlers run before the egress handlers of the same request. By default a tool output handler is offered each result once, on the first request that carries it, and its patch then applies to later requests; a handler can ask to be offered every result on every request, subject to its trigger.

A harness that retries the same request does not repeat a plugin's egress work: the runtime remembers which requests each handler handled. A plugin can opt out of that.

## Records in the data log

A plugin reaches the agent's data logger through `self.data_logger` (the logger, or `None` when the plugin is not attached or the run has none). `self.record_event(type, payload, call_label=None)` and, in a handler, `context.record_event(...)` write an event to the agent's data log; both do nothing when there is no logger, and both put the plugin's instance name in the payload under `plugin` unless the payload names one. A plugin can call it from `attach` and `detach` too.

Every `plugin_applied` event carries, next to `plugin`, `handler`, `point`, `trigger`, `duration_s` and `details` (the handler's report, with `call_label` and, for a tool result, `tool_call_id`):

| Field | Holds |
| --- | --- |
| `patches` | The patches this plugin's origin added or changed in the message store while the handler ran, at most 50, each `{"original_block_hash": ..., "replacement_block_hashes": [...]}`. An empty replacement list removes the block. The hashes are rows of the `message_block_lookup` table. |
| `patch_count` | How many such patches there were, listed or not. |
| `identity_patch_count` | How many more patches replaced a block with itself (a plugin marking a block as final). They are counted and not listed. |

The runtime finds the patches by comparing the plugin's patches in the message store before and after the handler, so every plugin gets the record whether or not its handler reports anything. A handler that leaves no patch and reports nothing writes no event.

## Internal requests

An LLM egress handler can ask the model once more on the request's messages and tools plus extra messages, through the LLM handler server. The request carries an internal kind, so it is not a turn, runs no egress hooks unless a hook asked for internal requests, receives the message store's patches, and has its tool choice relaxed (or kept) as the handler says.

## Host tools

A plugin can give the model tools of its own. A method declared with `host_tool` (a name, a description and a JSON schema of its arguments) is a tool the model calls through the host MCP server, next to the skill's own host tools, so every harness that reaches that server, the native one and the external CLIs, is offered it. The handler receives a context (the run, the plugin, the plugin's run state) and the call's arguments, runs on the host and returns a dict, which is the tool's result. A handler that raises gives an error result and a `plugin_error` event; one that returns an error result keeps it as it is.

The harness learns its tools when it launches, so the tools are collected from the plugins present when the host MCP server is built, which is after the plugins attached and ran their engine-start handlers, and before the harness launches. Two tools of one name, among the plugins or against a tool of the skill, are an error. From then on a plugin that joins the run and would add a tool is refused with `PluginHostToolsLockedError` (a replacement may provide the tools of the plugin it replaces); a plugin without tools may still join. The tool of a plugin that is removed during the run stays listed and answers with an error, and the tool of a replaced plugin is answered by its replacement, or with an error when the replacement no longer provides it.

A tool call is a tool call like the model's others: the permission policy and the admission hooks decide first, and `tool_call_admitted` and `tool_call_completed` are published for it. A tool runs on the thread of the host server that received the call. It must not use the sandbox through the facade the engine holds locked for the whole run; it goes to the sandbox's backend, as the filesystem metadata index plugin does.

## Errors

When a handler raises, the runtime records a `plugin_error` event. By default execution continues. A plugin can choose to propagate the exception. The runtime rolls back message patches made through the failing egress or tool-output context and discards failed ingress edits. It cannot undo arbitrary Python side effects, direct store mutations, tool execution or changes to plugin state. A broken trigger is recorded the same way and the handler does not run.

## Plugin references

A plugin is named by a reference wherever one is accepted. A reference is a plugin instance, used as it is; a `PluginSpec` or a dictionary of its fields (`name`, `options`, `instance_name`); or a string, which is a spec with that name and no options. A spec's `name` is one of:

- a plugin type registered in the plugin registry;
- a type an installed package registered in the `agency.plugins` entry-point group;
- an import reference, `package.module:ClassName`, resolved on the host's Python path;
- a file reference, `/path/to/file.py:ClassName`. The file is read again on every load, so loading it again picks up its current content. The file can import the files next to it with relative imports, and those are read again too. Each load makes a package and modules of its own, and the old ones stay in the interpreter.

Everything a reference names must already be on the host, and it runs with the host's full privileges. A reference that does not resolve is a `PluginReferenceError` that says why.

## Attaching plugins

Plugins come from two places, in this order: the agent's configuration (`agconfig.plugin.specs`) and the skill (`agskill(plugins=...)`). Specs, dictionaries and strings build a fresh plugin for every run. A plugin instance in the configuration stays the same object when the configuration is cloned, because it is the program's own and may hold locks or files; the same instance then serves every run, and it is the program's job to keep it fit for that. An instance may serve several runs at the same time: its events, its data logger and the handlers it binds in `attach` belong to the run it is being called for, while what it keeps on `self` is shared. Code it runs on a thread of its own should use the run handle or context it was given.

The engine builds one runtime for each run that has plugins, or that takes plugin changes because `agconfig.plugin.dynamic_updates` or `agconfig.plugin.server_enabled` is set. It attaches the plugins after the host services exist, publishes `agent_start`, runs the sandbox engine-start handlers, and publishes a step's events around each harness invocation. After the host services are closed it detaches the plugins in reverse order, withdraws their patches from the message store, including patches left by plugins removed during the run, and publishes `agent_end`. Handlers bound during `attach` are dropped at detach, so a plugin object reused by a later run does not bind them twice.

A run with neither plugins nor a setting for changes builds no runtime: it publishes no plugin events and every hook site returns at once.

State plugins keep lives in dictionaries the run provides, private to each plugin, for the run or for the agent's whole life. Every run has an engine of its own, so the agent-scope counters and plugin dictionaries live on the agent and survive across its runs.

## Changing plugins during a run

The runtime adds, removes and replaces plugins while the run is in progress, and lists their instance names.

- **Add.** The plugin is created from a reference, attached at once if the run is attached, and its hooks are ordered in. It goes last in plugin order, right behind the plugin an `after` names, or at a `position`. A name that is taken, a hook that names an unregistered counter, metric or event, a cycle in the ordering, or an attach that raises leaves the run exactly as it was.
- **Remove.** The plugin is detached and its hooks dropped, and its run-scope state dictionary is discarded. Removal is refused if another plugin's hook is ordered after it. Its message patches stay for the rest of the run, so the prompt prefix does not change, and are withdrawn when the run detaches; a flag withdraws them at once.
- **Replace.** The new plugin takes the old one's instance name and place in plugin order. During a live replacement, the new plugin attaches with a deep copy of the old plugin's run state. If copying, attachment or hook validation fails, the old plugin keeps its original dictionary. Keep noncopyable resources such as locks out of run state if a plugin needs live replacement. Agent state and external effects of plugin code are outside this rollback.

A change takes effect on the next dispatch. Hooks and host tools already selected can finish with their original run state. Removal and replacement publish the new list immediately and defer the old plugin's `detach` until its last dispatch finishes. A handler can therefore remove itself. Writes by old handlers after the replacement snapshot stay with the old instance.

LLM egress and patch withdrawal share a lock through the point where the server rebuilds the outgoing messages. A change can affect the next request while the current one waits for the backend. The runtime forgets which requests and results the old plugin handled, so a plugin that takes a name handles requests and results afresh.

A plugin added during a run is offered the tool results that arrive after it joins. Results of earlier turns are not offered to a handler that is offered each result once, because the runtime notes when each result first appeared whether or not a handler existed then. A handler that asks to be offered every result on every request sees the older ones too.

A plugin changes the plugins of its own run through the run handle it receives, with the same four operations.

## Controlling an agent's plugins from outside

`agent.plugins` is the one object that changes an agent's plugins from the program that owns it, and the HTTP server below is a thin layer over it. It lists the plugins of the run in progress (`active`), the agent's configured plugins (`configured`) whether a run that takes changes is in progress (`running`) and each plugin's option values that JSON can carry (`options`). Every change has a scope:

| Scope | Effect |
| --- | --- |
| `agent` (default) | Changes the run in progress, if there is one that takes changes, and the agent's configured plugin list, so later runs take it. With no run, it takes effect at the next one. |
| `run` | Changes the run in progress only. It is an error when no run that takes changes is in progress. |

Each change reports where it took effect (`applied_to_run`, `persisted`) and the resulting lists. A plugin a skill brought is not in the configured list: removing it with `agent` scope removes it from the run in progress and leaves the skill alone. The configured list is replaced whole by `agent.change_config`, so a configuration passed there replaces the agent's plugin list with its own.

The controller finds the run in progress through the agent's latest engine; each run has its own engine.

## The plugin control server

With `agconfig.plugin.server_enabled`, the agent serves the controller over HTTP on a Unix socket for as long as the agent lives. It starts when the agent is built or its configuration changes to enable it, restarts if the configured socket path or token changes, and stops when the configuration disables it or the agent is destroyed.

Anyone who can use the socket runs Python on the host as the agent's user: a reference can name any importable class or readable file. The server is therefore separate from the host servers a run's harness talks to, which accept the attempt token the sandboxed harness holds. Its protections are:

- the socket is in an owner-only directory that is not among the directories mounted into sandboxes (the gateway directory next to it is), and the socket and the token file are owner-only;
- there is no TCP listener;
- every request needs the token in a header. With no configured token, one is generated at each start and written to `<socket>.token`; the token is never logged and is left out of configuration snapshots;
- a reference over HTTP can only name what is already on the host: it is a string or a dictionary, never a live object, and no code is accepted in a request.

| Route | Body | Does |
| --- | --- | --- |
| `GET /plugins` | none | Lists the plugins, as the controller does. |
| `POST /plugins/add` | `reference`, optional `instance_name`, `after`, `scope` | Adds a plugin. |
| `POST /plugins/remove` | `instance_name`, optional `scope`, `withdraw_patches` | Removes a plugin. |
| `POST /plugins/replace` | `instance_name`, `reference`, optional `scope`, `withdraw_patches` | Replaces a plugin. |

A reference in a body is a string, or an object with `name`, `options` and `instance_name`. A body with a field the route does not know is rejected. The statuses are 401 for a missing or wrong token, 404 for an unknown plugin, 409 for a taken name or a `run` scope change with no run that takes changes, and 422 for a body that does not validate, a reference that does not resolve, and a plugin that raises while it attaches; the body of an error response carries the message. The agent's `plugin_server` property gives the running server, whose `uds_path` and `token` a client needs.

The settings are in the plugin namespace of the [configuration](../api/configuration.md): `dynamic_updates`, `server_enabled`, `server_uds_path`, `server_token` and the two timeouts. An explicit socket path serves one agent: starting a server on a path that something already listens on is an error, and a forked agent gets a socket and token of its own.

## Finding an agent's control server from another process

The webui is a separate process. When an agent starts its control server it records a `plugin_server_started` event (the socket path and the token file path, never the token) in its own data log, and the webui reads the newest one. It uses the socket only if the token file is the one named after the socket and both belong to the webui's user and are owner-only; the token is read from its file for each request and never appears in a response. A socket that is gone means the server stopped; an agent that never recorded the event has no control server.

[discovery.py](../../agency/plugin_infra/discovery.py) finds the plugins in a directory by reading the source with `ast`, without importing it. Only files whose names start with `plugin_` are read, so helper modules and test files that define plugin classes are not listed. In such a file, a plugin is a top-level class that subclasses `Plugin` and sets its own `name`. The class also sets `display_name`, the public name that user interfaces show, which is the `name` when the class sets none. Discovery returns the `display_name` together with the file reference that loads it, its import reference when every directory is a package, the first paragraph of its description and the fields of its options dataclass. The webui lists these and adds a plugin only by one of these references, so a request to it never makes an agent load other code. An option annotated `Literal[...]` is listed with those values as its `choices`, and user interfaces offer them as a drop-down menu, so an option with known values is declared that way.

The webui has no login and can listen on every interface, so it changes plugins only for a browser on the same machine that opened it by a local name (`localhost`, or a loopback address): a change from another address, through a proxy or from a page of another site is refused with 403. From another machine, reach it through an SSH tunnel. Reading the plugins and their logs is not restricted.

## Sandbox environment

Engine-start handlers set environment variables in two ways. A variable set for the harness launch goes into the engine's own copy of the configuration, which the harness daemon and the native harness read; the copy persists in the engine, so a handler that sets it again at the next run changes nothing. A variable set for the whole sandbox is applied to the sandbox's configuration after all engine-start handlers have run, and reaches every command the sandbox runs afterwards. Both are validated against the sandbox's environment rules, which reserve the system's own variables.

Exec handlers return variables for one process. The host interaction server hands them back in the syscall admission, and the ptrace supervisor in the sandbox applies them to the exec.

## Source

[plugin.py](../../agency/plugin_infra/plugin.py) defines the plugin base class and hook declarations, [references.py](../../agency/plugin_infra/references.py) resolves plugin references, [runtime.py](../../agency/plugin_infra/runtime.py) orders and invokes hooks and changes the plugin set, [state.py](../../agency/plugin_infra/state.py) holds run and agent state, [tools.py](../../agency/plugin_infra/tools.py) declares host tools, and [events.py](../../agency/plugin_infra/events.py), [counters.py](../../agency/plugin_infra/counters.py) and [triggers.py](../../agency/plugin_infra/triggers.py) define the registered names and trigger semantics. [discovery.py](../../agency/plugin_infra/discovery.py) finds the plugins in a directory, [The controller](../../agency/engine/plugin_server/controller.py) and [the server](../../agency/engine/plugin_server/host_plugin_server.py) are in `agency/engine/plugin_server/`. The call sites are in [the LLM handler server](../../agency/engine/host_servers/llm_handler_server.py), [the host interaction server](../../agency/engine/host_servers/host_interaction_server.py) and [the engine](../../agency/engine/engine.py).

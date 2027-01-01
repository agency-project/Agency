# harness — sandbox integration and supervision

`agency/harness/` adapts coding-agent implementations to Agency's execution protocol. It owns the sandbox daemon, harness-facing gateway, CLI-specific adapters and process supervision. The [engine](engine.md) sends it an attempt; the selected adapter determines how the coding agent runs.

## Internal responsibilities

| Source area | Responsibility |
| --- | --- |
| [protocol.py](../../agency/harness/protocol.py) | Shared prompt, attempt request and attempt result data structures. |
| [daemon.py](../../agency/harness/daemon.py) | Long-lived sandbox manager, loopback gateway, attempt routing and controls. |
| [adapters/](../../agency/harness/adapters/base.py) | Harness-specific launching, model protocol translation and session handling. |
| [adapters/pty/](../../agency/harness/adapters/pty/execution.py) | Interactive terminal execution and driver lifecycle for external CLIs. |
| [ptrace/](../../agency/harness/ptrace/supervisor.py) | Linux x86-64 and arm64 tracing, syscall policy, and process controls. |
| [posix_process.py](../../agency/harness/posix_process.py) | Native process groups and verified controls for observed macOS descendants. |
| [clients/](../../agency/harness/clients/host_services_client.py) and [servers/](../../agency/harness/servers/harness_interaction_server.py) | Callback clients to the host and the daemon's execution/control server. |
| [sandbox_mcp.py](../../agency/harness/sandbox_mcp.py) and [mcp_proxy.py](../../agency/harness/mcp_proxy.py) | Sandbox tool serving and MCP transport forwarding. |

## Two directions across the boundary

The host controls the daemon over a private RPC endpoint. Harness model, tool and policy traffic reaches host services through the daemon's gateway. Both directions use Unix sockets on the same kernel. Docker Desktop uses separate authenticated connections across the VM boundary, including during daemon bootstrap. An attempt carries its prompt, request identity, fresh token and optional session state; host Python tool closures and provider credentials stay with host services. Explicit sandbox tools are serialized and reconstructed in the sandbox.

The daemon control endpoint also serves `POST /exec`, which runs a host-side sandbox command (see [sandbox](sandbox.md#host-commands-through-the-harness-daemon)). [daemon_exec.py](../../agency/harness/daemon_exec.py) holds the runner, a pool of worker threads of its own so a long command holds up neither attempts nor controls, and the report of each command to the host's `/interaction/record_sandbox_exec` route, which accepts the daemon's exec token instead of an attempt token because commands also run between attempts. A report that fails is tried three times and dropped, and never changes the command's result. The daemon's syscall policy refuses a traced process's `connect` to the sandbox socket whatever the host's policy says.

The adapters currently include native, Claude Code, Codex, opencode, Grok, Kimi and Antigravity CLI. Each adapter configures its harness to use the gateway and translates its model-facing protocol. Shared configuration-home helpers isolate per-launch settings; CLI command dialects and session formats stay in the concrete adapters. This is what allows harness choice and model-backend choice to vary independently. How each harness is told the model's context limit, and given token usage it can compact on, is in [Context_Window.md](../Context_Window.md).

The ptrace supervisor observes and controls the launched process tree. External adapters use PTY drivers, including Antigravity CLI (`agy`'s interactive UI, submission events from its lifecycle hooks). The native adapter launches the [standalone native loop](native_harness.md) with pipe output and additional semantic activity hooks. The daemon selects supervision where the harness process actually runs. On native macOS, process identities and stop observations provide best-effort coverage, and syscall policies require a Linux daemon.

## Completion and session continuity

Adapters return a common `HarnessAttemptResult`, but completion evidence remains harness-specific. PTY drivers inspect terminal and session events; native execution reports its loop result and progress files. Session bundles preserve selected files for later invocations, separately from sandbox filesystem checkpoints or retained process memory.

Inactivity paths currently allow PTY and native adapters to return partial or empty text with `ok=True`. The engine's output-schema checks are a later gate; raw-text output can pass without proving the task is solved. Harness substitution therefore shares transport and contracts while retaining differences in completion and control behavior.

Freezing the tree also freezes its clocks when `ptrace.time_control` is on ([time_ctrl.py](../../agency/harness/ptrace/time_ctrl.py)). While every task is parked, monotonic clock reads return real time minus the total frozen time, timed waits that carry an absolute deadline are translated from virtual to real time, and timers already armed in the kernel (`timerfd`, `setitimer`, POSIX timers) are disarmed and re-armed around the freeze. Interrupted relative waits return `EINTR`, so programs that retry on `EINTR` (nearly all) keep their virtual deadline. Clock reads trap, which costs roughly 16-25 microseconds each in the traced tree. Real-time clocks (`time()`, `Date.now()`) stay real unless `ptrace.time_realtime` is set; a connection to an outside peer can still be dropped by the peer's own timers.

An `execve` made after the agent reserved GPUs is admitted by the host. If a GPU is free the process becomes a lease holder and the host names the per-GPU device nodes it must not see (those of every GPU it does not hold). If none is free the host answers `pending`: the daemon parks that exec, freezes the whole tree and its clocks, waits on the host without a timeout, then resumes. At the exec event, before the new image runs, the tracer gives the task a mount namespace of its own, overmounts each hidden node with `/dev/null`, and drops `CAP_SYS_ADMIN` from it; a failure kills the task rather than letting it run unscoped. The environment overrides an admission can carry are a separate mechanism; the GPU lease does not use them. Descendants of a holder are holders, and the lease returns to the pool when the last holder exits (or at sandbox teardown). A task parked in a `vfork` wait counts as frozen.

Filesystem checkpoint ownership remains in [sandbox](sandbox.md). See [adapter route tests](../../tests/harness/adapters/test_adapter_routes.py) and [PTY tests](../../tests/harness/test_external_pty.py) for integration behavior.

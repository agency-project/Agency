# observability — records, profiling and views

`agency/observability/` records execution and turns those records into timelines, resource summaries and interactive views. Its data describes what happened; authoritative request state stays in the [orchestrator](orchestrator.md), and filesystem state stays in [sandbox](sandbox.md).

## Internal responsibilities

| Source area | Responsibility |
| --- | --- |
| [agdatalogger.py](../../agency/observability/agdatalogger.py) | SQLite persistence for events, spans, snapshots, model exchanges and stream deltas. |
| [profiler/](../../agency/observability/profiler/agprof.py) | Profiling sessions, spans, automatic Python intervals, CPU/wait accounting and resource sampling. |
| [profiler/agprof_trace.py](../../agency/observability/profiler/agprof_trace.py) | Trace export and summary generation. |
| [agwebui/](../../agency/observability/agwebui/__init__.py) | Web UI lifecycle, workload wrapping and live control relay. |
| [agwebui/server.py](../../agency/observability/agwebui/server.py) and [trajectory.py](../../agency/observability/agwebui/trajectory.py) | Read saved records and assemble dashboard/trajectory views. |
| [agwebui/plugins_api.py](../../agency/observability/agwebui/plugins_api.py) | The plugins view: available plugins, an agent's plugins through its control server, per-plugin logs. |

## Collection to presentation

Each agent has a SQLite logger for frequent execution records; the process-wide logger records scheduler and shared-resource events. Model exchanges preserve messages and streamed deltas, while runtime events and spans carry request, agent and sandbox identities.

Writes are batched. The UI parent periodically flushes loggers, and the server subprocess reads committed records. Live dashboards and trajectory views use this database path. Completed raw traces have a separate profiling-session finalization boundary.

```mermaid
flowchart LR
    sources[Scheduler, engine and harness records] --> sqlite[SQLite logs]
    profile[Profiling spans and samples] --> sqlite
    sqlite --> live[Live dashboard and trajectory]
    sqlite --> finalize[Profile finalization]
    finalize --> artifacts[Summary and trace files]
```

## Commands run in the sandbox

Each command the host runs in a sandbox is one `sandbox_exec` event of the agent's logger, written once, whichever transport ran it. The harness daemon reports the commands it ran; the host records the commands that went through the container runtime or a new jail (before the daemon starts, or while it is unreachable). Fields: `exec_id` (unique per command), `command`, `workdir`, `shell`, `returncode`, `started_at`, `duration_s`, `transport` (`harness_daemon`, `docker_exec`, `podman_exec` or `chroot_jail`), `stdin_bytes` (input is counted, not kept), `timeout_s`, `output`, and the sizes `command_total_bytes`, `output_total_bytes` and `output_truncated_bytes`. `command` and `output` are cut at `sandboxconfig.exec_report_output_max_bytes`; a cut output ends with a line naming the bytes not recorded and the full size. The event is not printed to the terminal, and the environment variables a command was given are not recorded. A daemon that cannot reach the host drops its report after three tries, so the log can lack the commands run while the host was unreachable.

The trajectory view reads only the event types it knows and ignores this one; the events API returns it with the other events.

## Session ownership

`agprof` maintains one active profiling session. Explicit session boundaries or workload/process wrappers own start and stop. Stopping sampling and closing open intervals allows summary and trace generation. Background work must be joined inside a workload boundary if its execution should be included. Host spans, sandbox reports and process/cgroup counters provide different views of the same run.

The Web UI relays controls to live Python agents in the parent process; reading a saved database alone does not restore those agents. Logs are observation storage rather than a request recovery journal, and a crash can lose unflushed rows.

## Measurement limits

Wall time includes provider latency, startup and idle waits. Nested spans overlap, so adding parent and child durations double-counts time. Counters are sampled, and missing usage or resource data should remain unavailable. Reconstructed activity labels and harness completion do not establish task correctness.

Use the [profiling guide](../guides/profiling.md) for viewing runs and [runtime reference](../api/runtime.md) for session APIs.

## Critical Path

The dedicated historical profiler is available at `/critical-path`. It uses a
compact analysis API, independently of the live trajectory and its replay
projection. Select **Critical Path** in the viewer navigation. The legacy
`/profiler?view=critical_path` projection remains available for older links.

The implementation reuses model exchange fingerprints, scoped model/tool call
IDs, request span identities, persisted Future prerequisites, and process
sampling. The analysis graph contains operation boundaries and dependency edges;
it excludes individual syscalls and automatic Python stacks. Request envelopes
and child processes do not add their durations to contained tool work.

Only recorded or reliably reconstructed blocking relationships participate.
Agent parentage, process ancestry, message provenance, and span containment stay
nonblocking unless separate recorded execution evidence establishes a dependency.
Missing links produce a partial or candidate path. Measured resource activity
never establishes contention or the cause of a latency gap by itself.

See the [Critical Path Profiler guide](../guides/profiling/critical-path.md) for
the API, correlation rules, analysis algorithm, validation, and limitations.

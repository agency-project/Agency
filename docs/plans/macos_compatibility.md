# macOS compatibility and Linux arm64 support

**One PR into `main`, reviewed in commit groups.** A Mac user should be able
to install Agency, start a CLI, run a Python workload on the host or in
Docker, and inspect the result without choosing a process supervisor.
Ordinary runs should be quiet. Explain a limitation when it affects what the
user asked Agency to do.

The five decisions below define the scope. The commit groups describe
outcomes and ways to verify them. Split, combine or reorder commits as the
implementation warrants. Names, file layouts, mechanisms and test commands
are suggestions. Keep tests near the behavior they protect and separate
mechanical moves from behavior changes where that helps review.

## Decisions

1. **Support managed Python workflows without Docker.** An explicit
   `sandbox.backend="host"` runs on the user's machine. For managed runs,
   `auto` must never downgrade an isolated sandbox to host execution. The
   interactive CLI keeps its existing host behavior.
2. **Select implementations automatically.** Choose for the environment
   where each operation happens. A Mac can run a Linux harness daemon. No
   new flag is required for a normal invocation.
3. **Preserve enforcement.** Refuse an operation if Agency cannot deliver
   its policy, isolation or correctness guarantees. A broken Linux tracer
   must surface an error. Optional observations can be partial.
4. **Offer native macOS process control.** Track descendants on a best-effort
   basis, verify stops for the processes Agency can observe and report that
   scope honestly. An operation that requires complete coverage must reject
   weaker coverage.
5. **Include Docker Desktop and Linux arm64 in this PR.** A real managed
   workload from a Mac into a Linux container, including syscall enforcement,
   is part of completion.

## Starting point

The code references below use `main` at `1f4efac5`. Start from
[PR #138](https://github.com/agency-project/agency/pull/138) (`53cf43a7`),
reconcile with current `main` and incorporate the relevant installer work
from [PR #139](https://github.com/agency-project/agency/pull/139)
(`90ca9e19`). Check what has landed before replaying changes. Rework the
drafts freely. The retired macOS stash is out of scope.

- **#138** has useful terminal ownership, process-group cleanup, lazy imports,
  socket handling and tests. Its opt-in interactive mode rejects managed
  workflows. Replace that restriction and its host-side choice of supervisor.
  Keep main's root-exit handling, shutdown notices, auth and plugin behavior.
- **#139** identifies platform-specific downloads. A Mac needs both Darwin
  and Linux installations of the same pinned CLI. Host detection alone cannot
  choose the executable for a container.
- **Evidence to reproduce.** Earlier local probes saw fork notifications on
  macOS and syscall interception inside a Linux arm64 container. A bind-mounted
  Unix socket failed across Docker Desktop in both directions, while TCP
  worked. Those probes exercised individual mechanisms. Repeat them using
  Agency's actual launch settings, then exercise the full request path.

## Expected behavior

| Invocation | Execution environment | What the user can rely on |
| --- | --- | --- |
| `agency claude`, `agency codex` and the other supported interactive CLIs | Host, inherited terminal | Existing login, approvals, tool hooks, job control, exit status and cleanup |
| Python with `sandbox.backend="host"` | Host, managed pipes or PTY | Native harness and supported external adapters, real files, no filesystem isolation or rollback |
| Python with `sandbox.backend="auto"` | Supported isolated runtime | Preserve Linux selection order. On a Mac choose a working supported runtime or explain how to set one up or explicitly choose host |
| Python with `sandbox.backend="docker"` on a Mac | Linux container, supervised there | Linux policy, controls, container limits and checkpoint behavior where supported by the runtime |
| Dashboard, log inspection and offline playback of saved traces | Host | Opens without a working tracer, Docker daemon or installed harness |

Target native macOS arm64 and x86-64, and Linux x86-64 and arm64. Exercise
Apple Silicon with native Linux arm64 containers. Track Intel Mac verification
separately and report any untested combinations. Preserve Docker, Podman and
chroot on Linux. A new macOS isolation backend, Windows, remote Docker and
cross-architecture emulation are outside this PR.

### What happens when something is missing

| Situation | Required behavior |
| --- | --- |
| Supported equivalent exists | Select it automatically. Keep the same caller-facing API. |
| Optional metric absent by default | Continue quietly. Record availability, scope and reason in the profile. |
| User requests an unavailable observation, such as file-access telemetry | Warn once per run and feature, record missing coverage and continue. Never report a measured zero. |
| Policy or plugin requires unavailable interception | Reject before launching the harness or installing the change. Name the policy or plugin and missing capability. |
| Explicit clock freezing, CPU affinity, hard limit, isolation or snapshot cannot be provided | Reject the affected request before changing state. Never substitute sampling or a successful no-op. |
| Runtime control unavailable, denied or unconfirmed | Distinguish unsupported, permission failure, timeout and unknown outcome. Do not log success. Keep cancellation and cleanup available. |
| A required backend fails to initialize or dies | Surface the cause, stop affected work and clean up. Never retry with weaker enforcement. |

An explicit tool hook can work on macOS when the harness reports that tool.
It cannot police arbitrary subprocesses. Preserve `agpolicy.default_to_deny`'s
existing meaning across tools and watched syscalls. Reject it where syscall
policy is unavailable, even with an empty `syscall_hooks` mapping. A user who
only supplies tool hooks should be able to run without a syscall warning.

For example, a useful failure would read “Plugin `audit` requires interception
of `connect`. This harness runs directly on macOS. Run the workload in a
supported Linux container or remove that hook.” Surface it before terminal
handoff for the CLI and through the existing error channel for Python.

## Architecture and review order

Keep the [sandbox facade](../architecture/sandbox.md), [harness daemon](../architecture/harness.md)
and existing attempt protocol. Extend the places where Agency already makes
these decisions. Paths below are relative to `agency/` unless specified.

| Owner | Responsibility |
| --- | --- |
| `agsandbox_backend.for_config()` and concrete backends | Isolation, workspace, mounts, filesystem lifecycle, resource enforcement and the intended execution target |
| Engine and plugin runtime | User intent, policy decisions, active hooks, scheduling, retries and cancellation |
| `HarnessManager` and `AdapterRuntime` | Resolve and verify the local supervisor, validate attempts and supply the launcher to adapters |
| Supervisor and process handle | Launch, I/O, lifecycle evidence, signals and supported syscall mediation |
| `agprof` and collectors | Sampling scope, availability and counters. Share scheduling, storage, summaries and presentation. |

The host needs the intended target **before** preparing mounts. The daemon
knows the actual execution environment **after** startup. Validate both.
For example, on Apple Silicon the host resolves a Linux arm64 binary, starts
the container and connects to the daemon. The daemon verifies Linux arm64
supervision, checks the attempt's requirements and launches the CLI. When a
syscall needs a host decision, the supervisor holds it until the host replies.
Resource samples for that container come from Linux or the runtime. The
dashboard runs on macOS throughout.

| Commit group | Review question |
| --- | --- |
| [1. Installation and imports](#1-installation-and-imports) | Can a clean Mac installation load Agency and select the right binaries? |
| [2. Launch and control contracts](#2-launch-and-control-contracts) | Can all three launch paths use the same supervisor without changing Linux behavior? |
| [3. Requirements and errors](#3-requirements-and-errors) | Does Agency reject unsupported guarantees before doing work? |
| [4. Native supervision](#4-native-macos-supervision) | Can the Mac own, stop, resume and clean up a real CLI session? |
| [5. Managed host execution](#5-managed-python-on-the-explicit-host-backend) | Can Python run the native harness and an external CLI without Docker? |
| [6. Resources and profiling](#6-resources-and-profiling) | Are limits enforced and measurements correctly attributed? |
| [7. Linux arm64](#7-linux-arm64) | Does the real Linux backend work on arm64? |
| [8. Docker Desktop](#8-docker-desktop-on-macos) | Can a Mac run an isolated Linux workload across the VM boundary? |
| [9. Integration and documentation](#9-integration-ci-and-documentation) | Can users reproduce the supported workflows and see the actual limitations? |

Groups 1–3 establish shared behavior. Native supervision and Linux arm64
can proceed independently after that. Investigate Docker connectivity early
so the installer and daemon startup design account for it. Run the combined
Docker tests after both Linux supervision and the host changes land.

## 1. Installation and imports

**Make package import independent of the execution backend.** Audit
`harness/daemon.py`, `harness/ptrace/`, `interactive/entry.py`,
`utils/agutil.py`, `pyproject.toml` and `uv.lock`. Load architecture-specific
bindings and resource controls only on the paths that use them. Keep Linux
dependencies available to the Linux daemon even when the host installed
Agency on macOS. Check the separate bootstrap package list and wheel contents.
Handle local Unix socket path limits in bytes, including long temporary paths.

**Resolve installations by target.** Extend `harness/install.py`, `pins.py`
and `executable.py`. Use harness name, pinned version, OS and architecture
for lookup and storage. Preserve valid existing installations and explicit
`binary_path` overrides. Resolve the target before `agSandbox._initialize()`
builds installation mounts. Verify the binary and version where they can
actually execute. A missing asset should identify the harness and target
without breaking unrelated harnesses.

**Verify** a clean source and wheel install, `import agency`, CLI help,
dashboard startup and opening a saved run without ptrace. Test two targets
at the same version in one cache, upgrades from the old layout, missing or
wrong binaries and a platform-specific pin that cannot be installed. Start
with `tests/harness/test_harness_pins.py` and `test_executable.py`.

## 2. Launch and control contracts

**Generalize the existing launch path.** Use `agProxyPtrace.launch()` and
`agProxyPtraceHandle` in `harness/ptrace/supervisor.py` as the reference.
Pass the selected launcher through `harness/adapters/base.py::AdapterRuntime`.
Switch `native.py`, `pty/execution.py` and `pty/cli_mode.py` to use it. Keep
`register_control_handle`, the initial-exec authorization and the existing
host policy callbacks. Preserve Linux imports used by tests and callers.

A small internal protocol or callable is sufficient. A selector under
`harness/supervision/` is one option. Keep ptrace details in `harness/ptrace/`.
Avoid a universal platform object, backend registry or parallel engine.
Only share behavior used by multiple implementations.

| Contract | Expected behavior |
| --- | --- |
| Launch | Validate the I/O mode before spawning. Preserve startup failures and immediate exits. Clean up children, descriptors and terminal ownership on failure. |
| Terminal and pipes | Distinguish inherited terminal, captured pipes and daemon-owned PTY. Only the PTY driver needs screen inspection, writes and resize. |
| Completion | `wait_for_root_exit()` ends the CLI session. `wait()` drains managed output and waits for tracked work. Preserve root status and signal handling. Unknown descendant status stays unknown. |
| Control | Preserve `pause()`, `wait_paused()`, `is_paused()`, `resume()` and the existing observation mechanism. Associate evidence with the exact attempt and handle. |
| Teardown | Graceful termination lets stopped children handle the signal. Force cancellation remains available. Repeated cleanup is safe and bounded. Root exit alone cannot establish tree cleanup. |

**Verify** with the current Linux tracer first. Run shared tests against a
fake handle and each real backend as it becomes available. Extend
`tests/harness/test_agproxy_ptrace.py`, `test_initial_exec_authorization.py`,
`test_control_observation.py` and the adapter tests. Include a root that
exits while a child holds an output pipe open.

## 3. Requirements and errors

**Resolve defaults separately from explicit requests.** Preserve effective
Linux defaults, including clock freezing for managed runs and the interactive
default of no freezing. For example, an unset `ptrace.time_control` could mean
automatic while explicit true requires support and false disables it. Apply
CLI defaults before overrides. Audit the default syscall list, idle CPU
settings and GPU options for the same distinction. Preserve config cloning,
serialized snapshots, CLI parsing and daemon forwarding. Keep existing
public APIs and Linux settings usable without new flags or migration steps.

**Validate where the facts are known.** Keep capability data small and local
to its owner. Reuse one interpretation of the requirements for CLI preflight,
daemon attempts and later runtime changes. Include the reason a capability
is missing. Backend names and OS checks belong at selection boundaries.

1. Check conflicts and known host-only failures before opening the terminal.
   Probe required mechanisms in the daemon. A platform name alone cannot
   establish that tracing is permitted. Refresh capabilities on daemon
   replacement and revalidate config changes.
2. Extend `engine/engine.py::_run_attempt`, `HarnessAttemptRequest` and
   `harness/servers/harness_interaction_server.py` together. The request
   already carries `syscall_default_to_deny` and `syscall_hooked_names`.
   Include requirements for exec-environment hooks and other enforcement.
   Check that requested syscall names are actually intercepted and held for
   the host decision. Validate before starting attempt tools or the harness.
3. Check live plugin additions and replacements in `plugin_infra/runtime.py`.
   An active attempt can have a narrower set of held syscalls than the
   backend supports. Reject changes that cannot take effect as promised
   without disturbing existing hooks. Keep observer-only subscriptions
   distinct from hooks that can deny or rewrite an operation.
4. Return actionable errors through the existing attempt, control and CLI
   paths. Keep `/health`'s exact readiness payload compatible. Use existing
   metadata channels or a separate capability query as needed. Disable
   unavailable dashboard controls and show the reason. An old daemon that
   cannot confirm required enforcement must never silently ignore it.

**Verify** default runs produce no irrelevant warnings. Test explicit
overrides, broken ptrace, tool-only policies, default denial, syscall and
exec plugins, replacement during a live CLI session, stale daemons and
duplicate warnings across retries. Use a marker to prove a rejected
attempt never launched user work. Check CLI output as well as log records.

## 4. Native macOS supervision

**Get the interactive lifecycle working first.** Adapt #138's process-group
launcher and reuse `harness/terminal.py::InheritedTerminal`. Preserve the
caller's project, settings, login, model gateway and native approval prompts.
Handle foreground ownership, resize, Ctrl-C, Ctrl-Z, `fg`, `bg`, detach and
restoration on every exit path. Keep the root CLI's exit status even when
there are leftovers to clean up. Verify the pinned CLI versions and the
existing tool permission hook with both allow and deny decisions.

**Track what the daemon owns.** A starting design is a process group for
signal delivery, `kqueue` for changes and `libproc` for reconciliation and
process identity. Apple's [event definitions](https://github.com/apple-oss-distributions/xnu/blob/main/bsd/sys/event.h)
explain why a fork notification alone cannot identify every child.
Reconcile at launch and control boundaries, including children that change
groups. Check process identity before acting on a remembered PID. Avoid
adopting unrelated host processes. Report gaps when a process disappears,
detaches or becomes unreadable. Share observations with profiling where useful.

**Make synchronous pause meaningful.** Follow the [existing pause contract](../Message_Patches.md#pause-makes-it-synchronous)
in `agent.py`, the engine's pre-attempt state sync, `HarnessManager.control()`,
`_register_control_handle()` and `ControlObservations`.

On the reviewed main revision, `agent.pause()` initializes `parked=True`
and catches RPC errors. The engine also continues if sending a pending pause
to a new daemon fails. Test both paths with a rejected request and with a
lost connection. Fix the caller as well as the daemon.

- Keep pause intent distinct from confirmation. If idle, remember the pause
  and hold the next launch before user work starts. Waiting to signal an
  already running child can let its first command escape. Deferring launch
  until resume is an option. Cancellation must still work while waiting.
- For an active attempt, confirm that all observed members are stopped and
  reconcile newly discovered children before acknowledging. Expose the
  coverage in the receipt and UI. Keep asynchronous pause request-only.
  A timeout leaves the pause requested. A rejected operation must not leave
  a false paused flag. A lost acknowledgement leaves the outcome unknown.
- Never convert a daemon error, missing observation or unsupported control
  into a successful stop of an active harness. Keep waits outside locks
  needed by resume and cancel. A late reply must not update a newer attempt.
- Keep shell job control separate from Agency suspension. Pause Agency-owned
  deadlines consistently. A stopped child can still experience elapsed
  wall time on resume. Reject explicit clock virtualization on Darwin.

**Verify** `tests/interactive/test_cli_mode_session.py`, the CLI death and
inherited-stdio suites, `tests/harness/test_pause_ack.py` and control
observations. Stress short-lived children, double forks, new sessions,
concurrent forks during pause, signal failures, reused PIDs, terminate while
paused, daemon loss and repeated cleanup. Use an independent process marker
to detect leaked children and a sentinel to catch signals to unrelated work.
Report observed coverage without extrapolating a guarantee from a stress test.

## 5. Managed Python on the explicit host backend

**Make the workspace real.** Reuse `sandbox/host.py` and
`sandbox/agsandbox.py`. Resolve one working directory for the run, normally
the caller's project, and pass it explicitly so concurrent agents do not
change the parent process's working directory. Keep generated state and
temporary inputs in owned locations. Real user edits persist on success,
failure and cancellation. Explain this at host selection and in examples.

Trace a file from schema preparation to the tool and back. Check
`agschema.py`, `agtype.py`, `harness/daemon.py::_LocalSandbox`, plugin command
defaults, `native_harness/tools.py` and adapter prompts and trust settings.
Replace assumptions about `/workspace`, mounted package directories, shell
utilities and executable search paths where they reach the host. Keep
container paths unchanged. Preserve paths with spaces, Unicode and symlinks.
Reject requests for mounts, rollback or filesystem snapshots that the
host backend cannot honor. Keep session persistence separate from filesystem
checkpointing and the engine's routine commit/stop bookkeeping.

**Enable both managed launch modes.**

- For `harness/adapters/native.py`, resolve a local interpreter and package
  path for the standalone native harness. Preserve pipe capture, progress
  files, tool output, MCP, session blobs, retries and teardown.
- For `harness/adapters/pty/driver.py` and `execution.py`, provide a real
  daemon-owned PTY with screen state, resize, input, redirect and interrupt.
  Look for reusable terminal handling in `ptrace/_tracer_loop.py` before
  duplicating its screen parser or output buffering.
  Preserve per-attempt config homes and cleanup. Review each adapter's
  generated home, hooks and trust settings. Some managed paths, including
  Codex, currently bypass approvals under isolation. Do not silently carry
  those bypasses onto the host. Use supported approval and tool-policy paths
  and fail early if an unattended combination cannot honor them.
- Preserve the host/daemon boundary for credentials, model calls, plugin
  callbacks and tool policy. Tell users that host execution has their account's
  access. A tool hook cannot provide filesystem isolation.

**Verify** with Docker stopped. Run a Python skill with the native harness
and a managed external CLI using a deterministic model fixture. Exercise
file-backed text and binary inputs, tool denial, structured output recovery,
redirect, session continuation, cancellation and concurrent workspaces.
Check `tests/interactive/test_host_backend.py`, `tests/test_agschema.py`,
`tests/test_agtype.py` and `tests/harness/test_external_pty.py`. Prove that
managed `auto` with no usable isolated runtime fails before host work starts.

## 6. Resources and profiling

**Separate resource bookkeeping from enforcement.** Follow requests through
`orchestrator/agresources.py::agResourcePool`, `agSandbox.update_limits()`
and the concrete backend. The host backend currently accepts limit updates
without applying them. Preserve valid scheduling reservations while making
the meaning of each operation explicit. Validate requested hard limits before
changing pool totals or leases. On failure leave the previous allocation
intact. Test release, cancellation and concurrent updates. Keep GPU visibility
and lease enforcement conditional on real runtime support.

**Keep portable profiling alive.** In `observability/profiler/agprof.py`,
separate session startup, spans, Python instrumentation and output from Linux
cgroup setup, including process-scope autostart. Let `_Sampler` retain one
cadence and export path. Extract OS-specific discovery and counter reads
into collectors as needed. Preserve the native harness's standalone loading
of profiling code. Avoid globally disabling profiling on Mac.

**Define measurement scope.** Connect the daemon's observed process identities
to the host profiler or collect near the workload. Retain the run, attempt,
process generation and time basis needed to attribute a sample. Handle child
exit and PID reuse without double-counting cumulative CPU. Keep the existing
Linux process lifecycle records and label their source accurately on Darwin.

| Data | Native Mac expectation |
| --- | --- |
| Spans, events and Python timings | Preserve independently of resource collection |
| CPU, memory and disk | Validate per-process counters. Mark sums over observed processes as estimates, especially shared memory. |
| Run-queue wait | Report at the granularity verified by the source. Keep process totals out of thread-level fields. |
| GPU, pressure and network | Publish only measurements with defensible scope. Never attribute device-wide use to one agent. |
| File access and process events | Distinguish unavailable, partial and observed coverage from an empty trace. |

Keep existing event and trace formats readable. Extend metadata where
necessary and update summaries, `observability/agwebui/static/resource-lanes.js`,
control confirmations and replay views. Avoid Linux-specific labels on Mac
measurements. A failed optional collector should leave other data available.

**Verify** Linux fixture parity using `tests/fixtures/profiler_contract.json`,
`tests/test_agprof.py` and the profiler accuracy, GPU and presentation tests.
Exercise known CPU, allocation and I/O workloads on macOS, plus denied reads,
exited workers and unavailable counters. Open old Linux traces and new Mac
traces in the dashboard. Compare idle overhead and sampling cost with the
baseline on the same machine.

## 7. Linux arm64

**Port the existing Linux supervisor.** First separate architecture-specific
code from the shared behavior on x86-64. Then add arm64 and exercise it on
a native Linux arm64 system. Keep lifecycle, policy decisions, logging and
host callbacks shared. Avoid a second tracer loop.

- Audit `harness/ptrace/_ctypes_defs.py`, `_tracer_loop.py`,
  `_seccomp_filter.py` and `supervisor.py` for architecture checks, register
  access, syscall names and numbers, argument decoding, return values and
  signals. Check the actual set of supported calls when constructing filters.
- Include `_exec_environment.py`, `_syscall_injection.py`, `time_ctrl.py`,
  `file_access.py`, CPU affinity, memory limits and GPU scope. Exercise each
  feature behind the same public configuration as x86-64. Handle unavailable
  hardware and permissions explicitly.
- Extend availability checks to verify the required launch path on the
  actual kernel. Keep probe failure reasons. Verify the image, interpreter,
  runtime dependencies and pinned binaries agree with the target. Review
  Linux sandbox setup and test fixtures for hardcoded x86-64 assumptions.

**Verify** the same behavior on both Linux architectures. Cover allow and
deny decisions with observable side effects, exec-environment changes,
successful and failed execs, syscall results, file reads, forks and threads,
pause under load, timer behavior, limits and tracer death. Run the existing
`tests/harness/` Linux suites, including time control and exec environment,
and the applicable sandbox contracts. Distinguish a missing device from
an unimplemented architecture path in the results.

## 8. Docker Desktop on macOS

### Connect the host and daemon in both directions

Keep local Unix sockets on working paths. For the VM boundary, authenticated
TCP is the leading option. A private relay is also viable if it preserves the
same behavior. Decide with an early two-way test using Agency's real host
services, daemon and image. Reuse HTTP routes and clients. Keep address
selection and connection setup together so adapters stay unaware of transport.

| Path | Code to trace | Behavior to preserve |
| --- | --- | --- |
| Host to daemon | `engine/harness_daemon_launcher.py`, `DaemonHandle`, `HarnessInteractionClient`, `HarnessInteractionServer` | Readiness, attempts, redirect, observations, pause, resume, cancel and shutdown |
| Daemon to host | Bootstrap script, lifecycle pings, `HostServicesClient`, `HostServerManager` | Progress before the first attempt, model streaming, MCP, policy, profiling and attempt lifetime |
| Host commands and reports | `sandbox/daemon_exec.py`, `harness/daemon_exec.py`, `_HostSyscallPolicy` | Per-daemon authorization, protected control endpoints, output reporting and no duplicate execution |

Account for routes that currently trust a private socket. Keep each listener
reachable only where needed and authenticate both directions, including
bootstrap and control traffic outside an attempt. Keep control authority
separate from harness-visible attempt credentials. Preserve per-attempt
checks until streaming responses finish. Replace socket-path protection
where a network endpoint is used. Keep secrets out of arguments, logs,
traces and snapshots. Invalidate stale credentials and release endpoints
on failure, daemon replacement and shutdown.

Verify missing, wrong and stale credentials, cross-agent access, direct
requests from a harness to privileged routes, concurrent sessions, dropped
connections and interrupted startup. Exercise the existing fallback rules
for sandbox commands. A lost response after acceptance must never run a
command twice. Retain the local Unix socket tests.

### Run the Linux workload across the VM boundary

- Connect target-aware installation to Docker image selection. Keep
  `harness_installation_mounts()` and `resolve_harness_binary()` in agreement.
  Verify read-only CLI and package mounts, workspace writes, permissions,
  daemon bootstrap and logs on Docker Desktop.
- Audit `sandbox/container.py` and `docker.py` for assumptions about local
  Linux PIDs, user mappings, quota probes, storage layers, cgroups and GPU
  devices. Never signal or sample a Mac process using a VM PID. Exercise
  start, reuse, limits, stop, commit, restore and cleanup. Preserve the
  existing isolation settings and avoid requiring a privileged container.
- Replace the host `/proc/<pid>/cgroup` dependency in
  `_register_prof_container()` for Docker Desktop. Read guest counters via
  the daemon or runtime, label their scope and align timestamps with the
  host trace. Keep Mac host usage and guest workload usage distinct.

**Verify end to end on a Mac.** Start with a native host CLI, then use the
same pinned harness in a Linux container without reinstalling over it. Run
both the native harness and a managed external CLI through Docker. Show one
allowed action and one policy denial that prevents a real side effect.
Exercise a plugin, model stream, tool call, pause/resume, cancellation,
checkpoint restore and resource samples. Stop Docker and verify native
workflows still function and isolated requests fail clearly.

## 9. Integration, CI and documentation

### Review evidence for the single PR

Use the commit groups as a guide to the diff. In the PR description, link
each group to the commits that implement it, the focused checks and the
remaining limitations. Record the host, guest, architecture, Python version,
container runtime and harness pins for integration results. Label skipped,
simulated and untested cases explicitly.

| Environment | Evidence to include |
| --- | --- |
| Portable tests | Fake capabilities, config round trips, refusal before launch, live policy changes, stale responses, telemetry gaps and old trace compatibility |
| Linux x86-64 | Existing CI, including Docker, Podman, chroot, interactive sessions, plugins, replay and profiler suites |
| Linux arm64 | Real tracing and policy tests, managed and interactive runs, container execution and the supported Linux controls |
| macOS arm64 without Docker | Clean installation, host CLI terminal tests, managed Python with pipes and PTY, controls, profiling and dashboard |
| macOS arm64 with Docker Desktop | Both transport directions, Linux arm64 enforcement, isolation, limits, lifecycle and telemetry in a real Agency run |
| macOS x86-64 | Installation and native workflow checks on Intel hardware where available. State any gaps before claiming parity. |

Extend `.github/workflows/tests.yml` and `tests/ci_shards.py` with portable
coverage and native macOS and Linux arm64 jobs where runners permit. Use
reproducible machine runs for hardware or Docker Desktop cases outside CI.
Keep Linux-only imports out of shared test collection. Review the matrices
in `tests/product_space.py` and the required runtime fixtures in
`tests/conftest.py`. Adapt the interactive fixtures so the same behavioral
assertions run on both systems. Follow
`tests/sandbox/conftest.py`'s capability tests by checking what happens
when support is missing. Avoid blanket platform skips.

Useful focused checks from the repository root, once the relevant groups
are in place, include the following. Run platform-specific suites on their
target systems and include the new tests in the appropriate jobs.

```sh
uv sync --locked --extra dev --python 3.12
uv run python -c "import agency"
uv run pytest -rs tests/test_agconfig.py tests/test_agpolicy.py tests/harness/test_harness_pins.py
uv run pytest -rs tests/interactive tests/harness/test_pause_ack.py tests/harness/test_control_observation.py
uv run pytest -rs tests/harness/test_external_pty.py tests/harness/test_daemon.py tests/plugin_infra
uv run pytest -rs tests/engine/test_harness_daemon_launcher.py tests/sandbox/test_daemon_exec_transport.py
uv run pytest -rs tests/test_agprof.py tests/test_agprof_harness.py tests/test_profiler_presentation.py
node --test tests/agwebui/*.test.mjs tests/agwebui/test_live_follow.cjs tests/harness/*.test.mjs
```

Run the repository's full Linux and pre-commit checks as well. Keep routine
CI deterministic with stand-in CLIs and model fixtures. Exercise real pinned
executables separately. Report live provider tests separately from offline
coverage.

### User documentation and completion

Update the root README and contributing prerequisites, [getting started](../getting-started.md),
[interactive quickstart](../guides/interactive-quickstart.md), [interactive runtime](../guides/interactive-runtime.md),
[configuration](../guides/configuration.md), [profiling](../guides/profiling.md),
[checkpoints](../guides/checkpoints.md) and the affected architecture and
[API references](../api/index.md). Include runnable examples for a host CLI,
explicit host Python and Docker on a Mac. Document effective defaults, host
filesystem access, supported harnesses by target, pause coverage, metrics
and how to resolve the most common capability errors.

The PR is complete when all three workflows pass from a fresh installation,
Linux behavior is covered on both architectures, unsupported guarantees
fail visibly, optional observations degrade honestly and existing users can
still open their recordings. Highlight any intentional compatibility change
in the PR, particularly where an earlier successful return hid a failure.

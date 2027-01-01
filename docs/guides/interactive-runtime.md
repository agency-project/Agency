# Interactive CLI runtime

`agency [options] claude|codex|grok|kimi|opencode [CLI arguments]` boots one agent
through the same path as a managed run, in CLI mode on the host sandbox.

```text
agency (launching process)
  agent  ->  orchestrator  ->  engine
                                 |  host services (model handler, interaction
                                 |  server, MCP) on a Unix socket
                                 v
                        harness daemon  (child of the launching process,
                                 |       same terminal and job)
                                 v
                    real CLI under the local supervisor
                    stdin/stdout/stderr = your terminal
```

## What differs from a managed run

| Area | Managed run | CLI mode |
| --- | --- | --- |
| Sandbox | Docker, Podman, chroot, or explicit host execution | Host backend with your live filesystem and processes |
| Daemon start | Detached inside the sandbox; installs missing packages | Child of the launching process, using its interpreter; no installs |
| Terminal | Daemon-owned PTY; Agency submits prompts | Your terminal, handed to the CLI; no prompt, no completion detection |
| Attempt | One prompt to one result | Lasts until the CLI exits; its exit status is the result |
| Config home | Isolated, generated per attempt | Yours: settings, instruction files, MCP servers and history apply |
| Approvals | Depend on the harness and sandbox | Native approvals apply. Agency allows are silent. |
| Agency's MCP tools | Installed | Not installed |
| Output | Terminal | Log file |

The model calls are the same as in a managed run: the CLI is pointed at the
harness daemon's gateway, which forwards to the model handler, so the backend,
translation and request settings are Agency's. The CLI's own login is not used.

## CLI mode

CLI mode is one setting, `agconfig.agent.cli_mode`; `agent.cli_arguments` holds the
arguments for the CLI. With it on, the sandbox is the host: leaving the sandbox unset
selects it, and choosing Docker, Podman or chroot is rejected. The engine runs
one attempt that lasts until the CLI exits. The daemon asks the adapter for
the launch (`prepare_cli_mode`), starts the CLI with the terminal it inherited,
and registers its process handle for pause and cancel. Linux uses ptrace and
macOS uses native process-group supervision.
Every harness shares that method; each adapter only supplies a
`cli_mode_overlay`, the arguments and environment that point its model traffic
and tool hook at Agency. A harness without one cannot run in CLI mode.

- **Claude Code** gets `--model`, a `--settings` JSON with the tool hooks, the
  context-window flags, and `ANTHROPIC_BASE_URL`/`ANTHROPIC_AUTH_TOKEN` for the
  gateway. `ANTHROPIC_API_KEY` is removed from its environment. A `--settings` in
  the CLI arguments, as JSON or a file, is merged with Agency's hook settings.
- **Codex** keeps its own home. Provider, model, hooks and context window are
  passed as `-c` overrides, with `--no-daemon` when the build has a shared
  daemon. Interactive sessions rely on Codex's own hook trust review;
  non-interactive `codex exec` invocations pass `--dangerously-bypass-hook-trust`
  so Agency's hooks still run without an interactive prompt.
- **Grok** reads its settings, and skips its own sign-in, only from
  `config.toml`. It runs from Agency's own home,
  `~/.local/share/agency/cli_homes/grok`, which links every entry of yours
  except the leader socket and holds your `config.toml` merged with Agency's
  model and hooks, plus a private `--leader-socket`.
- **Kimi** takes the model from `KIMI_MODEL_*` variables. Its hooks exist only
  in `config.toml`, so it runs from `~/.local/share/agency/cli_homes/kimi`,
  which links your entries and holds your `config.toml` with the hooks added.
  Anything either CLI creates in its Agency home outlives the session. Grok's
  `config.toml` there holds the session's gateway token; when the session ends,
  Agency removes the token from it and leaves the rest. Agency writes the
  `config.toml` in either home readable only by you. A lock lets one session use
  a home at a time; a second concurrent session gets a throwaway home.
- **OpenCode** gets the provider as inline config merged over yours
  (`OPENCODE_CONFIG_CONTENT`) and its tool plugin in a private
  `OPENCODE_CONFIG_DIR`.

## Job control

Ctrl-Z stops the CLI's process group. The supervisor reports it to the daemon,
whose main thread hands the terminal back and stops the whole job, so the
shell sees its child stop. `fg` continues the job and the CLI is foreground
again.

Agency pause on macOS confirms the stop for the processes it can observe.
It cannot guarantee discovery of every detached descendant. Native CLI tool
hooks work on macOS. A policy requiring syscall interception or virtual
clocks is refused before terminal handoff.

## When the CLI ends

The session ends when the CLI process itself ends, whether it exits, is killed
by a signal or crashes. Agency then stops remaining processes it tracks,
restores the terminal, stops the harness daemon and the dashboard, removes the
session's private files and exits with the CLI's exit status, or 128 plus the
signal number when a signal ended it. A process the CLI left running does not
keep the session open.

As each part stops, Agency prints one line for it to your terminal and to the
session log, under an "Agency shutdown" heading: the CLI (how it ended), the
processes it left running, the session files made for the launch, the host
services, the harness daemon, the profiler and the dashboard. The profiler
reports each of its steps (loading the samples, writing the trace, writing the
summaries) with the time each step took. A part that could not be stopped says so
and why.

A CLI session serves the plugin control API, so the dashboard's Plugins page can
turn plugins on and off. Passing `--plugin.server_enabled=false` before the
command turns the server off.

A CLI session samples resources once per second. Setting
`AGENCY_PROFILE_SAMPLE_HZ` before launching `agency` chooses another rate.

## Where things are written

Before the CLI starts, Agency prints the model, backend, dashboard link, session
log and working directory to your terminal, then waits 5
seconds before launching the CLI so the notice can be read.

Run state goes to `~/.local/share/agency/runs`, not the project. The launching
process's output is `interactive-<command>-<time>.log` in the run's `logs/`;
the daemon's is `daemon-<agent>.log` beside it.

## Policy

`--policy FILE` exports an `agpolicy`. Tool hooks run through the CLI's hook
protocol and can deny; syscall hooks run through the tracer. A denial reaches
the CLI as a hook denial; an allow leaves the CLI's own prompt in charge.

## Not covered yet

- No CPU or memory profiling of the CLI's processes (the host sandbox has no
  resource scope), and no pause/resume from the dashboard beyond the tracer's.
- The orchestrator runs in the launching process; sessions do not share one.

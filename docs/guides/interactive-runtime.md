# Interactive CLI runtime

`agency [options] claude|codex [CLI arguments]` boots one agent through the
same path as a managed run, on the host instead of in a sandbox:

```text
agency (launching process)
  agent  ->  orchestrator  ->  engine
                                 |  host services (model handler, interaction
                                 |  server, MCP) on a Unix socket
                                 v
                        harness daemon  (child of the launching process,
                                 |       same terminal and job)
                                 v
                    real CLI under the ptrace supervisor
                    stdin/stdout/stderr = your terminal
```

## What differs from a managed run

| Area | Managed run | Interactive session |
| --- | --- | --- |
| Sandbox | Docker, Podman or chroot | `host` backend: your filesystem and processes, nothing mounted or rolled back |
| Daemon start | Detached inside the sandbox; installs missing packages | Child of the launching process, using its interpreter; no installs |
| Terminal | Daemon-owned PTY; Agency submits prompts | Your terminal, handed to the CLI; no prompt, no completion detection |
| Attempt | One prompt to one result | Lasts until the CLI exits; its exit status is the result |
| Config home | Isolated, generated per attempt | Yours: settings, instruction files, MCP servers and history apply |
| Approvals | Native approvals bypassed | Native approvals kept; an Agency allow is silent |
| Agency's MCP tools | Installed | Not installed |
| Output | Terminal | Log file |

The model calls are the same as in a managed run: the CLI is pointed at the
harness daemon's gateway, which forwards to the model handler, so the backend,
translation and request settings are Agency's. The CLI's own login is not used.

## Attended launch

The engine sends one attempt marked attended. The daemon asks the adapter for
the launch (`prepare_attached`), starts the CLI under the tracer with the
terminal it inherited, and registers the tracer handle for pause and cancel.

- **Claude Code** gets `--model`, a `--settings` JSON with the tool hooks, the
  context-window flags, and `ANTHROPIC_BASE_URL`/`ANTHROPIC_AUTH_TOKEN` for the
  gateway. `ANTHROPIC_API_KEY` is removed from its environment.
- **Codex** keeps its own home. Provider, model, hooks and context window are
  passed as `-c` overrides, with `--no-daemon` when the build has a shared
  daemon and `--dangerously-bypass-hook-trust` for Agency's hooks only.

## Job control

Ctrl-Z stops the CLI's process group. The tracer reports it to the daemon,
whose main thread hands the terminal back and stops the whole job, so the
shell sees its child stop. `fg` continues the job and the CLI is foreground
again.

## Where things are written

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
- Your own `--settings` in the CLI arguments replaces Agency's hook settings.

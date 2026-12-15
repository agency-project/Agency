# Interactive CLI runtime

`agency [options] claude|codex|grok|kimi|opencode [CLI arguments]` boots one agent through the
same path as a managed run, in CLI mode on the host sandbox:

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

| Area | Managed run | CLI mode |
| --- | --- | --- |
| Sandbox | Docker, Podman or chroot | `host` backend: your filesystem and processes, nothing mounted or rolled back |
| Daemon start | Detached inside the sandbox; installs missing packages | Child of the launching process, using its interpreter; no installs |
| Terminal | Daemon-owned PTY; Agency submits prompts | Your terminal, handed to the CLI; no prompt, no completion detection |
| Attempt | One prompt to one result | Lasts until the CLI exits; its exit status is the result |
| Config home | Isolated, generated per attempt | Yours: settings, instruction files, MCP servers and history apply |
| Approvals | Native approvals bypassed | Native approvals kept; an Agency allow is silent |
| Agency's MCP tools | Installed | Not installed |
| Output | Terminal | Log file |

The daemon forwards model calls to Agency's model handler. With a managed
backend, Agency supplies the model and provider credentials. With
`harness_default`, the CLI selects the model and sends its own bearer token
alongside a separate local gateway token. The host uses the credentials for
that request only. Agency does not read the CLI's credential store.

## CLI mode

CLI mode is one setting, `agconfig.agent.cli_mode`; `agent.cli_arguments` holds the
arguments for the CLI. With it on, the sandbox is the host: leaving the sandbox unset
selects it, and choosing Docker, Podman or chroot is rejected. The engine runs
one attempt that lasts until the CLI exits. The daemon asks the adapter for
the launch (`prepare_cli_mode`), starts the CLI under the tracer with the
terminal it inherited, and registers the tracer handle for pause and cancel.
Every harness shares that method; each adapter only supplies a
`cli_mode_overlay`, the arguments and environment that point its model traffic
and tool hook at Agency. A harness without one cannot run in CLI mode.

- **Claude Code** receives `ANTHROPIC_BASE_URL` and tool hooks merged with
  any CLI `--settings`. With native login the local token travels in
  `ANTHROPIC_CUSTOM_HEADERS`. Agency removes `ANTHROPIC_API_KEY` and
  `ANTHROPIC_AUTH_TOKEN` so Claude can use its login. Managed sessions instead
  receive a local `ANTHROPIC_AUTH_TOKEN`, `--model` and context-window flags.
- **Codex** keeps its own home. Agency adds provider and hook overrides with
  `-c`. Native login uses ChatGPT authentication over HTTP/SSE and leaves model
  discovery to Codex. Managed sessions receive the configured model and
  context window. Agency passes `--no-daemon` when the build has a shared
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

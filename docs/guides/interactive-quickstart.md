# Tutorial: Claude Code and Codex in your terminal

`agency claude` and `agency codex` start the CLI you already use, in the
terminal you are already in, and record what it does. You type to the CLI as
usual; Agency adds a dashboard, tool and model records, resource profiling, and
optionally the full model traffic. The CLI keeps its own login, settings,
permissions and conversation history.

This is separate from managed runs (`Agent(..., harness="codex")`), where
Agency drives the CLI inside a sandbox. Nothing here needs Docker, an API key,
or `agency install-harnesses`.

## Before you start

- Linux x86-64 and this checkout installed with `uv sync --locked --python 3.12`.
- `claude` and/or `codex` installed and signed in. Check by running the CLI
  once on its own; Agency does not log in for you.
- A real terminal. Piped or redirected input is rejected in this mode.

Codex 0.172.0 (the version Agency pins), 0.162.1 and 0.147.0 are the validated
builds.
Claude Code was validated with 2.1.299 and 2.1.332.

## 1. Start a session

Run from the checkout, pointing at the project you want to work in:

```sh
uv run agency claude --cwd /path/to/project
uv run agency codex  --cwd /path/to/project
```

Agency prints the dashboard address, then the CLI's own screen appears:

```text
[agwebui] Web UI: http://localhost:7860
[agency] Dashboard: http://127.0.0.1:7860/profiler?run=live
```

Work as you normally would. Escape, Ctrl-C, Ctrl-Z/`fg`, `/compact`, `/exit`
and the CLI's permission prompts all behave as they do without Agency. When
the CLI exits, Agency exits with the same status.

The first time Codex runs under Agency it shows **Hooks need review**: these
are the hooks Agency uses to see tool calls. Trust them once; the definitions
are identical in every session, so Codex does not ask again.

## 2. Pass the CLI's own options

Agency's options come first; everything after `--` goes to the CLI unchanged:

```sh
uv run agency claude --cwd /path/to/project -- --resume
uv run agency codex  --cwd /path/to/project -- --model gpt-6-luna
uv run agency codex  --codex /opt/codex-0.162.1/bin/codex -- --sandbox workspace-write
```

`--claude` / `--codex` choose a specific executable instead of the one on
`PATH`.

## 3. Open the dashboard

The dashboard listens on 127.0.0.1 only. On a remote machine, forward the port
from your laptop and open the printed address there:

```sh
ssh -L 7860:127.0.0.1:7860 you@host
```

It shows the live trajectory (prompts, tool calls, model requests), the
profiler, and pause/stop controls for the CLI's processes. It is not a second
keyboard: you still type in the terminal.

A second session started while one is running takes the next free port and
prints it. Use `--port` to choose one yourself.

## 4. Capture the model traffic (optional)

By default Agency records that a model request happened, with its timing and
token counts, but not its content. To archive the exact requests and responses
while still using your own login and model:

```sh
uv run agency claude --capture-native --cwd /path/to/project
uv run agency codex  --capture-native --cwd /path/to/project
```

Requests and responses are saved under the run's `logs/capture/` directory and
appear in the dashboard's context view. Credentials are forwarded to the
provider and never written to the archive. Details and limits:
[Claude Code](claude-native-capture.md), [Codex](codex-native-capture.md).

## 5. Find the records afterwards

Each session writes a run directory, by default `./agency_runs/<run-id>/` in
the directory you launched from:

| Path | Content |
| --- | --- |
| `logs/<cli>_data.sqlite3` | Events, tool calls and model exchanges |
| `logs/capture/` | Raw request/response archives (capture only) |
| `profiler/` | Resource profile, `summary.md`, Perfetto trace |

A short session is roughly 20-50 MB, most of it the profiler trace. Set
`AGENCY_RUNS_ROOT=/some/dir` to keep runs out of your project.

## Options worth knowing

| Option | Effect |
| --- | --- |
| `--no-trace` | Skip syscall tracing; hooks, profiling and capture still work |
| `--policy FILE` | Add Agency tool/syscall rules on top of the CLI's own permissions |
| `--no-scope` | Do not use systemd user scopes (pause/stop fall back to signals) |
| `--terminal browser` | Run the CLI in a browser terminal instead of yours |

See the [interactive runtime guide](interactive-runtime.md) for tracing,
policy files and how this mode compares with managed runs.

## If something goes wrong

| Symptom | Cause and fix |
| --- | --- |
| `native mode requires your terminal on stdin/stdout` | Input or output is piped. Run from an interactive terminal; headless `-p` use is not supported in this mode. |
| The CLI shows its sign-in screen, or "token could not be refreshed" | The CLI's own login has expired. Sign in with the CLI directly, then start the session again. |
| Codex: `The '<model>' model is not supported` | Your Codex default model is not available to your account. Pass `-- --model <name>` or change it in `~/.codex/config.toml`. |
| `Port N is already in use` | You passed `--port` for a port that is taken. Drop the option or choose another. |
| `systemd user scopes unavailable` warning | The session still runs; resource figures cover more than this session and pause/stop use signals. |
| Codex tool calls fail with "failed to spawn code-mode host" | The Codex install is incomplete. Install the full Codex package, not the single binary. |

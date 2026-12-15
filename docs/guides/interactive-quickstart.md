# Tutorial: a coding CLI in your terminal

`agency claude`, `agency codex`, `agency grok`, `agency kimi` and
`agency opencode` run the real CLI in the terminal you are
already in, in your own project, through the same agent, orchestrator, engine
and harness daemon as a managed run. The model calls go through Agency's model
handler, so you choose the backend with `agconfig` settings on the command
line. Agency prints nothing to your terminal; its output goes to a log file.

## Before you start

- Linux x86-64 and this checkout installed with `uv sync --locked --python 3.12`.
- The pinned CLI installed: `uv run agency install-harnesses claude_code codex grok kimi opencode`
  (or just the ones you use).
  Agency runs the pinned version, not the one on your `PATH`; point at another
  build with `--harnessadapterconfig.binary_path=/absolute/path`.
- For Claude Code or Codex, sign in with the CLI first, or configure a managed
  backend. Grok, Kimi and OpenCode require a managed backend.
- A real terminal. Piped or redirected input is rejected.

## 1. Start a session

Agency's options go before the command; everything after the command is the
CLI's.

### Use your CLI login

With no managed backend settings, Claude Code and Codex use their own login
and model selection. Start either session in your project.

```sh
unset AGENCY_API_KEY_INPUT
uv run agency claude
# Or
uv run agency codex
```

This mode (`--llmconfig.provider=harness_default`) is available only in
interactive CLI mode. It requires first-party routing. Unset custom base URLs
and cloud-provider flags, and omit Codex provider overrides such as
`-c model_provider=openai`. Agency supplies the gateway provider. If the CLI
needs a new login, sign in through the CLI and retry.

### Use a managed backend

```sh
export AGENCY_API_KEY_INPUT="your-api-key"
uv run agency \
  --llmconfig.provider=openai \
  --llmconfig.model=gpt-6-luna \
  --llmconfig.base_url=https://router.example/v1 \
  claude --resume
```

`--<namespace>.<field>=<value>` sets any agconfig field. The namespace is the
agconfig field (`llm`) or its class name (`llmconfig`). Values are read as the
field's type: numbers, `true`/`false`, `none`, and JSON for lists and objects.

| Option | Meaning |
| --- | --- |
| `--cwd DIR` | Directory the CLI works in (default: the current one) |
| `--port PORT` | Dashboard port on 127.0.0.1 (default: 7860, or the next free port) |
| `--policy FILE` | Python file exporting `policy = agpolicy(...)` |
| `--NAMESPACE.FIELD=VALUE` | Any agconfig field |

Managed sessions require `--llmconfig.model`. Supplying a model, API key
(including `AGENCY_API_KEY_INPUT`), or backend URL selects managed mode.
Combining those settings with explicit `harness_default` is an error.

Give the model API key in the `AGENCY_API_KEY_INPUT` environment variable, which
keeps it out of your shell history and the process list. It is used when
`--llmconfig.api_key` is not given, which takes precedence. Agency removes the
variable from its environment at launch, so the CLI, its tools and the dashboard
never see it.

## 2. What you get

The CLI behaves as usual: your settings, instruction files, MCP servers and
conversation history apply, and its own approval prompts decide whether a tool
runs. Agency adds the model gateway, a tool hook that reports each call, and
a context window for managed models. Ctrl-C, Ctrl-Z and `fg` act on the
CLI as they always do; the CLI's exit status is the command's.

The dashboard is at `http://127.0.0.1:7860` (or the port you chose). The log
file, and the records the dashboard shows, are under
`~/.local/share/agency/runs/<run>/logs/`. Nothing is written to your project.

See the [runtime guide](interactive-runtime.md) for how it works.

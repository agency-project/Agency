# Running Agency inside Pumpkin

[Pumpkin](https://github.com/FrontierCS/Pumpkin) runs workflows of agents, each role in its own sandbox. An
Agency agent can be one of those roles. Pumpkin keeps the sandbox, the model keys, the budgets and the record;
Agency runs the harness, its policies and its profiler inside the role's container.

The role's command is a Python program that uses the `host` backend, so Agency starts no container of its own, and
that sends model calls to Pumpkin's `MODEL_URL`:

```python
import sys

from agency import Agent, agdata, agskill
from agency.configs.agconfig import (
    agconfig, harnessadapterconfig, llmconfig, resourcesconfig, sandboxconfig,
)

model_url, model = sys.argv[1:]
config = agconfig(
    llmconfig(
        provider="openai_responses",
        base_url=model_url,
        model=model,
        api_key="unused",  # Pumpkin's route adds the real key
        context_limit=200_000,  # the model's own; the route serves no model list to read it from
    ),
    sandboxconfig(backend="host", gpu_passthrough=False),
    resourcesconfig(idle_cpus=None),
    harnessadapterconfig(codex_web_search="disabled"),
)
skill = agskill(
    name="task",
    prompt=sys.stdin.read(),
    input_schema=agdata(note=str),
    output_schema=agdata(summary=str),
)
result = Agent("agent", agconfig=config, harness="codex").run(skill, agdata(note="Begin."))
result.wait()
sys.exit("error" in result.to_dict())
```

## The role

- **Image:** glibc, `bash` and `libseccomp2`, Python 3.12 or later with Agency's dependencies, and the harness CLI
  that Agency pins, under `$AGENCY_HARNESS_HOME`. A writable `/workspace`, the harness's working directory.
- **`/tmp` is read-only** in Pumpkin's containerd sandboxes. Set `AGENCY_TMP_ROOT` and `TMPDIR` to writable
  directories, and keep the first short, since it holds Unix sockets.
- **`AGENCY_RUNS_ROOT`:** a directory below `/pumpkin/out` puts Agency's logs in the run's record.
- **`sandboxctl`:** Agency gives a harness a `PATH` of `/usr/local/bin:/usr/bin:/bin`. Link
  `/usr/local/bin/sandboxctl` to `/.pumpkin/bin/sandboxctl`, or the agent cannot submit its output.

## The model route

| Agency `provider` | Pumpkin `api` | `base_url` |
| --- | --- | --- |
| `openai_responses` | `responses` | `MODEL_URL` |
| `anthropic` | `messages`, with `anthropic-beta` in `request_headers` | `MODEL_URL` |

The route refuses tools that the provider runs. For Codex, set `codex_web_search="disabled"`.

## Limits

Agency's policies and logs are in the same sandbox as the agent and run as the same user, so they are not a
security boundary. Use Pumpkin's record for budgets and scoring.

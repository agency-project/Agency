<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/agency_dark_v2.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/agency_light_v2.png">
  <img alt="Agency logo" src="docs/assets/agency_light_v2.png" width="500">
</picture>

Transparent monitoring and execution controls for agents

[Documentation](docs/api/index.md) · [Paper](https://arxiv.org/abs/2611.12122) · [Examples](examples/README.md)

</div>

## Agency Overview

Agency provides an interposition layer between the LLM backend, agent harness, and the execution environment. With a common abstracted representation of agent data and actions, Agency enables full visibility and control of agent system states and actions across a wide variety of popular agent harnesses and models.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/Agency_Interposition_Platform_arc_white_background.svg">
  <img alt="Agency Interposition Platform" src="docs/assets/Agency_Interposition_Platform_arch.svg">
</picture>

Agency is fully transparent, and can execute in the background of an interactive agent session (e.g., Claude Code or Codex), or embedded in an agentic workflow using a Python API.

Once Agency is running in the background, you can use its Web UI to access the profiler, system metrics, and execution modifier plugin features of Agency. Follow the [Get started](#getting-started) section for more details.

## Agency can save you half of your token bill!

Using the monitoring and control capabilities of Agency, we implemented 5 agent cost-optimization techniques. Our monitoring finds that many agent executions hold onto unneeded context, accumulate redundant tool outputs, and spend model calls on work that could be more efficiently handled by the system.

Agency can reduce end-to-end LLM costs by **up to half** on your existing coding agent setup, without changing the harness or the model you use. Simply launch your favorite harness wrapped in Agency and enable the cost optimization plugins in the Agency Web UI.

<!-- **Currently the techniques are staged in PR #114. Please switch to the PR branch to use them, and feel free to leave feedback!**-->

We have implemented the following cost optimizations in Agency. These techniques are implemented within Agency's interposition layer as shown in the figure above. More to come!

| Pass | What it does |
| --- | --- |
| Cross-tool Pointers | Replace any duplicate lines in tool outputs with references to older outputs in context. Also run basic tool content cleanup. |
| Context garbage collection | Predict future usage of existing context and prune useless content line-by-line. |
| Subtask stack machine | Automatically detect subtasks during agent execution and compact when finished. |
| Metadata-assisted search | Automatically create filesystem metadata databases to reduce exploratory model calls. |
| Tool call batching | Group independent tool calls into fewer turns. |


## Getting started

### Requirements

- Python 3.12+ on macOS or Linux. Use a local Docker Desktop installation for isolated runs on macOS.
- Git and [uv](https://docs.astral.sh/uv/getting-started/installation/)
- API key for your configured model provider

### Installation

```bash
git clone https://github.com/agency-project/Agency.git
cd agency
uv sync --locked --python 3.12
uv run agency install-harnesses
```
### Interactive Mode (Unmodified Harness TUI)

```bash
export AGENCY_API_KEY_INPUT="<YOUR_API_KEY>"

uv run agency --llmconfig.model=<YOUR_MODEL_NAME> --llmconfig.base_url=<YOUR_MODEL_URL> <harness>

# e.g., Claude Code
uv run agency --llmconfig.model=<YOUR_MODEL_NAME> --llmconfig.base_url=<YOUR_MODEL_URL> claude

# e.g., Codex
uv run agency --llmconfig.model=<YOUR_MODEL_NAME> --llmconfig.base_url=<YOUR_MODEL_URL> codex
```

### Agent Workflow Mode (Python API)

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_MODEL="your-model-name"

uv run python examples/quickstart.py
```

To run a managed Python workflow directly in a project on either platform,
select `sandboxconfig(backend="host", host_workspace=...)`. Host runs work on
your real files. See [running on macOS](docs/getting-started.md#running-on-macos)
for host and Docker Desktop examples.

### Using the Web UI

The default Agency Web UI is on port 7860. Open [localhost:7860](http://localhost:7860/) after launching. Agent overview, traces, system metrics, and plugin menu are provided to monitor and control your agent execution.

![Agency Live Execution](docs/assets/agency-demo.webp)

## Support List

| Component | Supported |
| --- | --- |
| Harnesses | Claude Code, Codex, OpenCode, Grok, Kimi, Antigravity CLI, Native (Lightweight, For workflows) |
| LLM Backends | OpenAI-compatible Chat Completions (including OpenAI, vLLM, LiteLLM, and OpenRouter), OpenAI Responses, Anthropic, AWS Bedrock, Google Gemini, Z.ai |
| Sandboxes | Docker and explicit host execution on macOS and Linux, plus Podman and chroot on Linux |

The chroot sandbox requires passwordless root access.

## Citation

If you use Agency in your research, please cite [System Optimizations for Cost-Efficient Agent Harnesses](https://arxiv.org/abs/2611.12122):

```bibtex
@misc{agency2026costefficientharnesssystems,
      title={System Optimizations for Cost-Efficient Agent Harnesses},
      author={Jongseok Park and Jiaxiang Yu and Eric Zhou and Tony Hong and Sunga Kim and Yusuf Afifi and Ian Wong and Ion Stoica and Alvin Cheung},
      year={2026},
      eprint={2611.12122},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2611.12122},
}
```

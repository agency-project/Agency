<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/agency_dark_v2.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/agency_light_v2.png">
  <img alt="Agency logo" src="docs/assets/agency_light_v2.png" width="500">
</picture>

<h3>The Agentic Computational System</h3>

<p><strong>Everything agents need beyond the model</strong></p>

[Getting Started](#getting-started) · [Documentation](docs/api/index.md) · [Paper](https://arxiv.org/abs/2611.12122) · [Examples](examples/README.md)

</div>

Agency introduces the **Agentic Computational System (ACS)** — a unified systems layer for running, optimizing, profiling, and controlling AI agents. **Make the agents you already use cheaper, faster, more transparent, and more secure — without changing a single line of agent code.** 

Agency achieves this by interposing on agent execution, and by decoupling system-level optimizations, instrumentation, and policies from the underlying harness and model.

Developed at [UC Berkeley Sky Computing Lab](https://sky.cs.berkeley.edu/). [Architecture →](docs/architecture/index.md) | [Paper →](https://arxiv.org/abs/2611.12122)


## 3 minutes could save you 35% or more on your token bill

Long-running agents repeatedly process growing contexts, accumulate redundant tool outputs, and spend model calls on work that could be handled by the system. Agency can reduce end-to-end LLM costs by **up to 35%**, while retaining **97% of baseline task accuracy on average** — **all without changing the model or rewriting the harness**.

<!-- TODO: insert optimization overview diagram here -->
<!-- Suggested figure: representative context before vs after Agency optimization.
Left: growing context, repeated tool outputs, redundant execution history, more model calls.
Right: compacted context, deduplicated outputs, fewer model calls.
Include callouts: "Up to 35% lower token cost" and "97% relative task accuracy". -->
DIAGRAM GOES HERE

How did we do this? Think **LLVM optimization passes, but for AI agents**. Agency compiles agent data into a common intermediate representation, and comes with a policy API for implementing passes at runtime. This allows us to optimize agentic workflows **independently of the underlying harness and model**.

To illustrate, we have used our API to implement a few workflow optimization passes:

| Pass | What it does |
| --- | --- |
| Tool output compaction | Removes redundant content from tool responses. |
| Context garbage collection | Prunes context predicted to be no longer useful, while accounting for cache costs. |
| Subtask stack machine | Compacts the execution history of completed subtasks. |
| Metadata-assisted search | Uses filesystem metadata to reduce exploratory model calls. |
| Tool call batching | Groups independent tool calls into fewer turns. |

You can just turn on one of these passes and Agency will optimize your workflow as it executes. **No model fine-tuning. No harness rewrites.**

> [!TIP]
> **Build your own optimization passes.**
> Agency exposes extensible hooks over context, tool calls, and execution events through a shared abstraction, so you can implement an optimization once and reuse it across supported agents. We will discuss this in a future blog post. Stay tuned!

### Using Agency: Bring your own agent

Already using Claude Code or Codex? Just add `agency` to your existing command. Optimizations are provided automatically

```bash
# Claude Code
agency claude

# Codex
agency codex
```

[Get started →](#getting-started)

**Write an optimization once; reuse it across all compatible agents.**


## See what your agent is doing, from tokens to syscalls.

**Don't trust benchmarks? Benchmark your own workload.**

Agency's common representation for data and its interposition API can do more than workflow optimization. We have used it to build a profiler.
Think **top + gdb for AI agents**. Agency brings model calls, tool activity, and operating-system telemetry together in a unified execution trace, connecting what your agent is doing at the model level with what it is doing on the machine.

- **Live execution:** Inspect model requests, tool calls, outputs, failures, and waits as they happen. Pause, resume, or stop supported executions.
- **Critical path profiling:** Identify which operations and dependencies determine completion time across parallel agents.
- **System profiling:** Inspect token usage, model latency, tool durations, CPU, memory, I/O, and optional GPU metrics.
- **Run comparisons:** Compare execution paths, costs, resource usage, and outcomes with and without optimizations.

![Agency Live Execution](docs/assets/agency-demo.webp)

![Agency Critical Path Profiler](docs/assets/agency-critical.png)

Stop guessing where your tokens, time, and compute are going. Find the bottlenecks, optimize them, and measure the difference.

<!--
## Your agents. Your infrastructure. Your rules.

Agents should not need to implement their own infrastructure or enforce every organizational policy themselves. Agency provides a common execution boundary for isolation, monitoring, and control.

- **Sandboxing:** Run agents in isolated Linux containers with configurable resources and filesystem mounts.
- **Execution control:** Pause, resume, or terminate supported executions and manage their lifecycle independently of the harness.
- **Auditing:** Inspect recorded model requests, tool calls, and system events to understand what happened during a run.
- **Policy and governance:** Agency's interception and routing interfaces provide a foundation for policies such as model-provider allowlists, tool restrictions, and resource limits.
-->

## Agency's architecture

Agency separates how you interact with an agent, which harness runs it, and which model powers it. Its execution layer exposes shared interfaces for observing and modifying supported interactions.

![Agency architecture](docs/assets/agency-architecture.svg)

| Layer | Supported options |
| --- | --- |
| Agent interfaces | Python API; experimental existing Claude Code and Codex CLI sessions on Linux |
| Workflow Orchestrated harnesses | Native, Claude Code, Codex, Antigravity, OpenCode, Grok, Kimi, DeepSeek |
| CLI harnesses | Claude Code, Codex |
| Model backends | OpenAI Chat Completions / Responses, Anthropic, Amazon Bedrock, OpenAI-compatible endpoints (including vLLM) |
| Execution environment | Linux sandboxes using Docker or Podman, with configurable resources and mounts |

Compatibility depends on model capabilities, configuration, and external CLI versions. Install pinned external harnesses with `agency install-harnesses` (see [Configuration](docs/guides/configuration.md#agent-harnesses)).

## Our vision

Today, optimization, profiling, sandboxing, and execution policies are often implemented independently for each agent stack. An improvement to one harness does not automatically benefit the others.

We envision a world where every agent runs on an Agentic Computational System, just as applications run on an operating system. Agent developers can focus on building capable agents, while systems developers build reusable optimizations, instrumentation, and execution policies independently of any particular harness or model.

We want Agency to become an open, shared hub for these contributions — where an improvement developed for one agent can benefit an entire ecosystem.

## Getting started

### Requirements

- Linux x86-64 and Python 3.12+
- Git and [uv](https://docs.astral.sh/uv/getting-started/installation/)
- Docker or Podman
- API key for your configured model provider

### Install and run

```bash
git clone https://github.com/agency-project/agency.git
cd agency
uv sync --locked --python 3.12
uv run agency install-harnesses codex

export OPENAI_API_KEY="your-api-key"
export OPENAI_MODEL="gpt-6-luna"

uv run python examples/quickstart.py
```

This runs a native agent in an isolated sandbox. The configured model must support `reasoning_effort="none"`. Model API usage may incur charges. First startup requires network access for the sandbox image and dependencies.

### Launch the dashboard

```bash
AGENCY_PROFILE=1 AGENCY_PROFILE_SCOPE=workload \
  uv run python examples/quickstart.py --webui
```

Open [localhost:7860](http://localhost:7860/) for live execution and [localhost:7860/profiler](http://localhost:7860/profiler) for profiling.

The dashboard binds to `0.0.0.0` by default; do not expose it to untrusted networks without appropriate access controls.

For Python integration, see [`examples/quickstart.py`](examples/quickstart.py). Configure the harness and model independently, define tasks with typed inputs and outputs, and collect execution records for analysis.

## Documentation

- [Getting Started](docs/getting-started.md) — Installation and first run
- [Interactive CLI](docs/guides/interactive-quickstart.md) — Claude Code, Codex, Grok, Kimi and OpenCode in your own terminal
- [Configuration](docs/guides/configuration.md) — Harnesses, models, and environments
- [Profiling](docs/guides/profiling.md) — Recording and interpreting execution
- [Examples](examples/README.md) — Agent workflows and integrations
- [API Reference](docs/api/index.md) — Python interfaces
- [Architecture](docs/architecture/index.md) — Runtime and system design

## Contributing

Agency is open source. We welcome new optimization techniques, integrations, profiling tools, execution policies, bug reports, and feedback.

See [CONTRIBUTING.md](CONTRIBUTING.md) to get started.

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

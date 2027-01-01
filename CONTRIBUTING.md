# Contributing to Agency

Start with the [quickstart](docs/getting-started.md) to understand an agent,
a skill, and a pending result. Documentation corrections, small runnable
examples, and focused bug reproductions are useful starting points.

## Set up

Use Python 3.12+ and uv. Native agent runs work on macOS and Linux. Isolated
runs use Docker Desktop on macOS, or Docker, Podman or chroot on Linux.
Ordinary unit tests use stand-ins and can run without API keys.
From your checkout:

```bash
uv sync --locked --extra dev --python 3.12
uv run pre-commit install
```

## Check your change

Run the tests closest to what you changed. For example:

```bash
uv run pytest tests/test_agdata.py tests/test_agconfig.py
uv run pytest tests/test_examples.py
uv run ruff check examples/quickstart.py
uv run ruff format --check examples/quickstart.py
```

Before submitting, run the full checks used by [CI](.github/workflows/tests.yml):

```bash
uv run pytest
uv run pre-commit run --all-files
```

Pre-commit can modify files; review the resulting diff. Some tests require
Linux, container images, or installed harness binaries. Live tests have
explicit environment opt-ins in their test files; report skips and setup
limitations. Model smoke tests make paid API calls. CI runs Linux arm64
checks alongside the Linux x86-64 suite, and native Apple Silicon and Intel
Mac checks in [their own workflow](.github/workflows/macos.yml). GitHub
cancels a Mac job when it has no machine free; rerun that job. For the
Docker Desktop workflow, provision a local Mac and follow
[the macOS quickstart](docs/getting-started.md#running-on-macos).

Run the offline Docker Desktop integration suite with its Linux Codex pin
installed. On Apple Silicon, use the following commands.

```bash
uv run agency install-harnesses --target linux-arm64 codex
AGENCY_TEST_DOCKER_DESKTOP=1 uv run pytest -rs tests/integration/test_docker_desktop.py
```

Use `--target linux-x64` on an Intel Mac.

## Submit a contribution

1. Describe the problem and check for related work in the repository's issues
   and pull requests. Discuss broad API or architecture changes before building them.
2. Work on a branch or fork. Keep the change focused and add a pytest regression
   test for runtime fixes; update examples and docs when behavior changes.
3. Open a pull request explaining the resulting behavior, relevant tests, and
   any checks you could not run. Include a small reproduction for bug fixes.

Use the current implementation when older notes disagree. Keep code readable,
avoid unrelated formatting changes, and never include credentials in examples
or test fixtures. Use Git history for superseded documentation and keep current
reference pages aligned with source.

## Where to look

- `agency/agent.py`, `agskill.py`, and `agdata.py`: task submission and results.
- `agency/native_harness/`, `harness/`, and `llm/`: execution and model backends.
- `agency/sandbox/` and `orchestrator/`: containers and coordination.
- `agency/observability/`: logs, profiler, and browser UI.
- `tests/`: corresponding unit and integration coverage.
- [Examples](examples/README.md) and [documentation](docs/index.md): user workflows.

Benchmarks are maintained outside this repository (locally in `~/Documents/benchmarks/`);
their READMEs describe their own setup and measurement requirements.
See [development notes](docs/guides/development.md) for validation commands.

## Documentation

Documentation is plain Markdown, readable directly on GitHub. When changing the
API reference, check the linked Python source and update the reference tables.
See the [documentation guidelines](docs/guides/development.md#documentation).

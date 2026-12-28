"""``agency [options] COMMAND [CLI arguments]`` for each CLI in `commands.HARNESSES`.

Boots one agent through the orchestrator and engine like any managed run,
on the host sandbox: the engine starts the harness daemon, which launches the
real CLI with the caller's terminal and project. Everything Agency prints
goes to a log file, so the terminal belongs to the CLI alone.
"""

from __future__ import annotations

import os
import runpy
import socket
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from .commands import HARNESSES
from .config_args import ConfigOverrideError, apply_override, is_override

DEFAULT_DASHBOARD_PORT = 7860
API_KEY_ENVIRONMENT_VARIABLE = "AGENCY_API_KEY_INPUT"

USAGE = """\
usage: agency [--cwd DIR] [--port PORT] [--policy FILE] [--NAMESPACE.FIELD=VALUE ...]
              {claude,codex,grok,kimi,opencode} [CLI arguments ...]

Options before the command are Agency's; everything after it goes to the CLI.
By default, `agency claude` and `agency codex` use each CLI's own native login.
Pass `--llmconfig.model=NAME` to route through a managed Agency LLM backend.
  --cwd DIR                 directory the CLI works in (default: current)
  --port PORT               dashboard port on 127.0.0.1 (default: 7860, or next free)
  --policy FILE             Python file exporting policy = agpolicy(...)
  --NAMESPACE.FIELD=VALUE   agconfig override, e.g. --llmconfig.model=gpt-6-luna
                            --llmconfig.base_url=https://router.example/v1
  --ptrace.enabled=MODE     true (default, Linux x86-64 ptrace), false (native tool
                            hooks without ptrace/cgroups), or auto (ptrace if usable)

Environment:
  AGENCY_API_KEY_INPUT      model API key, used when --llmconfig.api_key is not given;
                            removed from the environment so the CLI never sees it
"""


STARTUP_NOTICE_SECONDS = 5
# Resource samples per second for the profiler in a CLI session, unless the
# profiler's own environment variable already holds a rate.
CLI_MODE_PROFILE_SAMPLE_HZ = 1


class UsageError(ValueError):
    pass


@dataclass
class Arguments:
    command: str
    cli_args: "list[str]"
    cwd: str = "."
    port: "int | None" = None
    policy: "str | None" = None
    overrides: "list[str]" = field(default_factory=list)


def parse_arguments(argv: "list[str]") -> Arguments:
    arguments = Arguments(command="", cli_args=[])
    index = 0

    def value_of(name: str, token: str) -> str:
        nonlocal index
        if "=" in token:
            return token.split("=", 1)[1]
        index += 1
        if index >= len(argv):
            raise UsageError(f"{name} needs a value")
        return argv[index]

    while index < len(argv):
        token = argv[index]
        if token in HARNESSES:
            arguments.command = token
            rest = argv[index + 1 :]
            arguments.cli_args = rest[1:] if rest[:1] == ["--"] else rest
            return arguments
        name = token.split("=", 1)[0]
        if name == "--cwd":
            arguments.cwd = value_of(name, token)
        elif name == "--port":
            try:
                arguments.port = int(value_of(name, token))
            except ValueError:
                raise UsageError("--port needs an integer") from None
        elif name == "--policy":
            arguments.policy = value_of(name, token)
        elif is_override(token):
            arguments.overrides.append(token)
        else:
            raise UsageError(f"unexpected argument {token!r} before the command")
        index += 1
    raise UsageError(f"expected a command: {', '.join(HARNESSES)}")


def build_config(arguments: Arguments):
    """The agconfig for this session: the caller's overrides with CLI mode on,
    which brings the host sandbox with it."""
    from ..configs.agconfig import agconfig
    from ..harness._native_hooks import supervision_request
    from ..harness.native_auth import (
        NATIVE_AUTH_HARNESSES,
        NATIVE_PROVIDER,
        managed_backend_fields,
        validate_llm_auth_config,
    )

    config = agconfig()
    # Set before the overrides, so an explicit --plugin.server_enabled=false wins.
    config.plugin.server_enabled = True
    config.ptrace.time_control = False
    for override in arguments.overrides:
        apply_override(config, override)
    try:
        supervision_request(config.ptrace.enabled)
    except ValueError as exc:
        raise UsageError(str(exc)) from None
    # Consumed here, so no child process (daemon, dashboard, the CLI and its
    # tools) inherits the key. An explicit --llmconfig.api_key takes precedence.
    key_from_environment = os.environ.pop(API_KEY_ENVIRONMENT_VARIABLE, None)
    if config.llm.api_key is None and key_from_environment:
        config.llm.api_key = key_from_environment
    harness = HARNESSES[arguments.command][0]
    config.agent.harness = harness
    config.agent.cli_mode = True
    config.agent.cli_arguments = list(arguments.cli_args)

    # A person is there to interrupt a tool that takes too long.
    config.tool.timeout_s = None

    if (
        config.llm.provider is None
        and harness in NATIVE_AUTH_HARNESSES
        and not managed_backend_fields(config)
    ):
        config.llm.provider = NATIVE_PROVIDER

    try:
        validate_llm_auth_config(config)
    except ValueError as exc:
        raise UsageError(str(exc)) from None

    if config.llm.provider != NATIVE_PROVIDER and not config.llm.model:
        raise UsageError(
            "no model: pass --llmconfig.model=NAME (and --llmconfig.base_url, "
            "--llmconfig.provider as the backend needs; the API key goes in "
            f"{API_KEY_ENVIRONMENT_VARIABLE} or --llmconfig.api_key)"
        )
    return config


def _load_policy(path: "str | None"):
    from ..agpolicy import agpolicy

    if path is None:
        return agpolicy()
    try:
        policy = runpy.run_path(str(Path(path).resolve()))["policy"]
    except (OSError, KeyError) as exc:
        raise UsageError(f"cannot load policy: {exc}") from None
    if not isinstance(policy, agpolicy):
        raise UsageError("policy file must export an agpolicy instance named policy")
    return policy


def _free_dashboard_port(first: int = DEFAULT_DASHBOARD_PORT, attempts: int = 50) -> int:
    for port in range(first, first + attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            if probe.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return first


def _move_output_to_log(command: str) -> Path:
    """Python-level prints of this process leave the terminal; the file
    descriptors stay as they are for the CLI."""
    from ..utils.agutil import _DEFAULT_LOG_DIR

    _DEFAULT_LOG_DIR.mkdir(parents=True, exist_ok=True)
    path = _DEFAULT_LOG_DIR / f"interactive-{command}-{time.strftime('%Y%m%d-%H%M%S')}.log"
    log = open(path, "a", buffering=1, encoding="utf-8")  # noqa: SIM115
    sys.stdout = log
    sys.stderr = log
    return path


def startup_notice(arguments: Arguments, config, port: int, log_path: Path) -> str:
    """What the terminal shows before the CLI takes it over."""
    label = HARNESSES[arguments.command][1]
    backend = config.llm.provider or "default OpenAI-compatible"
    if config.llm.base_url:
        backend = f"{backend} at {config.llm.base_url}"
    lines = [
        f"Agency session for {label}",
        f"  Model:        {config.llm.model}",
        f"  Backend:      {backend}",
        f"  Web UI:       http://localhost:{port}",
        f"  Session log:  {log_path}",
        f"  Working dir:  {Path.cwd()}",
        "",
        f"Starting {label} in {STARTUP_NOTICE_SECONDS} seconds...",
    ]
    return "\n".join(lines)


def default_profile_sample_rate() -> None:
    """Sample resources once per second in a CLI session unless the caller chose a rate."""
    from ..observability.profiler.agprof import PROFILE_SAMPLE_HZ_ENV

    os.environ.setdefault(PROFILE_SAMPLE_HZ_ENV, str(CLI_MODE_PROFILE_SAMPLE_HZ))


def shutdown_notice_printer():
    """The sink for shutdown status lines: the terminal, under one heading, and the log."""
    started = False

    def show(component: str, status: str) -> None:
        nonlocal started
        if not started:
            started = True
            print("\nAgency shutdown", file=sys.__stdout__, flush=True)
        print(f"  {component + ':':<22}{status}", file=sys.__stdout__, flush=True)
        print(f"[shutdown] {component}: {status}", flush=True)

    return show


def dashboard_shutdown_status(port: int) -> str:
    """Whether the dashboard has stopped serving, checked rather than assumed."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        released = probe.connect_ex(("127.0.0.1", port)) != 0
    return f"stopped, port {port} released" if released else f"still serving on port {port}"


def _exit_status(exit_code: int) -> int:
    # A CLI killed by a signal reports a negative status; shells use 128+signal.
    return 128 - exit_code if exit_code < 0 else exit_code


def main(argv: "list[str] | None" = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] in (["-h"], ["--help"]):
        print(USAGE)
        return 0
    try:
        if not (sys.platform.startswith("linux") or sys.platform == "darwin"):
            raise UsageError("Linux or macOS only")
        arguments = parse_arguments(argv)
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            raise UsageError("this needs your terminal on stdin and stdout")
        cwd = Path(arguments.cwd).resolve()
        if not cwd.is_dir():
            raise UsageError(f"{cwd} is not a directory")
        config = build_config(arguments)
        from ..harness.native_auth import NATIVE_PROVIDER, resolve_native_upstream

        if config.llm.provider == NATIVE_PROVIDER:
            try:
                resolve_native_upstream(config)
            except ValueError as exc:
                raise UsageError(str(exc)) from None
        policy = _load_policy(arguments.policy)
        from ..harness._native_hooks import resolve_supervision_mode
        from ..harness.executable import external_binary
        from ..harness.pins import HarnessNotInstalled

        try:
            supervision_mode = resolve_supervision_mode(config, policy, check_ptrace_available=True)
        except (ValueError, RuntimeError) as exc:
            raise UsageError(str(exc)) from None
        try:
            external_binary(config.agent.harness, config)
        except HarnessNotInstalled as exc:
            raise UsageError(str(exc)) from None
    except (UsageError, ConfigOverrideError) as exc:
        print(f"agency: {exc}\n\n{USAGE}", file=sys.stderr)
        return 2

    os.chdir(cwd)
    log_path = _move_output_to_log(arguments.command)
    if supervision_mode == "native_hooks":
        os.environ.setdefault("AGENCY_PROFILE", "0")
        print(
            "[agency] unsupervised CLI mode active (ptrace/cgroup supervision disabled): "
            "native tool hooks remain active; syscall policy, process-tree pause/resume, "
            "time control, CPU pinning, and cgroup metrics are unavailable."
        )
    # Children (the harness daemon, the dashboard) import Agency too, and
    # must keep their run state out of the project as well.
    from ..utils.agutil import agency_runs_dir

    os.environ["AGENCY_RUNS_ROOT"] = str(agency_runs_dir())

    from ..agdata import agdata
    from ..agent import agent
    from ..observability.agwebui import agwebui
    from ..agskill import agskill
    from .shutdown_notices import announce_shutdown, set_shutdown_notice_sink

    outcome: "dict[str, object]" = {}

    port = arguments.port if arguments.port is not None else _free_dashboard_port()

    def session() -> None:
        # The dashboard is already serving; the real stdout is still the terminal.
        print(startup_notice(arguments, config, port, log_path), file=sys.__stdout__, flush=True)
        time.sleep(STARTUP_NOTICE_SECONDS)
        ag = agent(arguments.command, agconfig=config)
        skill = agskill(name="cli_mode", prompt="", policy=policy)
        result = skill.run(ag, agdata())
        try:
            result.wait()
        except (SystemExit, KeyboardInterrupt):
            # The CLI may still be blocked on terminal input when the launcher exits.
            ag.cancel(result)
            raise
        outcome.update(object.__getattribute__(result, "_data"))

    set_shutdown_notice_sink(shutdown_notice_printer())
    default_profile_sample_rate()
    agwebui.run(session, port=port, host="127.0.0.1", linger=False)
    announce_shutdown("Dashboard", dashboard_shutdown_status(port))
    if "error" in outcome:
        print(f"agency: {outcome['error']}", file=sys.__stderr__)
        return 1
    return _exit_status(int(outcome.get("exit_code", 0)))


if __name__ == "__main__":
    sys.exit(main())

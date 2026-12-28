"""agconfig — one config class for the whole framework"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any, Callable, ClassVar

# ---------------------------------------------------------------------------
# Process-wide constants:
#   - DOCKER_SEMAPHORE_LIMIT: a literal module-level threading.Semaphore in
#     sandbox/container.py, throttling every docker/podman subprocess call
#     process-wide regardless of agent.
#   - GPU/SYSCTL/MEMORY detection + MARKER_MB: host hardware detection runs
#     once per process, shared by agResourcePool and the sandbox backends.
#   - MIN_CPUS/MIN_MEMORY_MB: safety floors applied to any cpu/memory limit
#     before it's ever applied to a running sandbox -- intentionally never
#     per-agent overridable.
#   - IDLE_CHECK_INTERVAL_S: read by a free function (_iter_batched) with no
#     agconfig threaded through it at all.
# ---------------------------------------------------------------------------
DOCKER_SEMAPHORE_LIMIT: int = 16
GPU_DETECT_TIMEOUT_S: float = 10
SYSCTL_DETECT_TIMEOUT_S: float = 5
MEMORY_DETECT_FALLBACK_MB: int = 4096
MARKER_MB: int = 128
MIN_CPUS: float = 1.0
MIN_MEMORY_MB: int = 1024
IDLE_CHECK_INTERVAL_S: float = 1.0


def _is_dataclass_instance(value: Any) -> bool:
    return is_dataclass(value) and not isinstance(value, type)


def _is_json_safe(value: Any) -> bool:
    if value is None or isinstance(value, (str, int, float, bool)):
        return True
    if isinstance(value, (list, tuple)):
        return all(_is_json_safe(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _is_json_safe(v) for k, v in value.items())
    return False


class confignamespace:
    """Base class for every one-level namespace config dataclass"""

    __slots__: "ClassVar[tuple]" = ()
    _SENSITIVE_FIELDS: ClassVar[frozenset] = frozenset()

    def clone(self):
        """Independent copy -- mutating the clone never affects the original."""
        return copy.deepcopy(self)

    def update(self, **values: Any):
        """Set several fields at once, e.g. from a partial webui-editor
        payload. Raises on an unknown field name."""
        known = {f.name for f in fields(self) if not f.name.startswith("_")}
        unknown = set(values) - known
        if unknown:
            raise TypeError(f"{type(self).__name__} has no field(s) {sorted(unknown)}")
        for name, value in values.items():
            setattr(self, name, value)
        return self

    def safe_snapshot(self) -> "dict[str, Any]":
        """JSON-safe, secret-redacted snapshot of every field on this namespace."""
        sensitive = self._SENSITIVE_FIELDS
        result: "dict[str, Any]" = {}
        for f in fields(self):
            if f.name.startswith("_") or f.name in sensitive:
                continue
            value = getattr(self, f.name)
            if not _is_json_safe(value):
                continue
            result[f.name] = value
        return result


@dataclass(slots=True)
class llmconfig(confignamespace):
    """LLM backend config"""

    provider: "str | None" = None
    model: str = ""
    api_key: "str | None" = None
    base_url: "str | None" = None
    region: "str | None" = None
    context_limit: "int | None" = None
    temperature: "float | None" = None
    reasoning_effort: "str | None" = None
    max_completion_tokens: "int | None" = None
    max_tokens: "int | None" = None  # deprecated alias for max_completion_tokens
    top_p: "float | None" = None
    frequency_penalty: "float | None" = None
    presence_penalty: "float | None" = None
    n: "int | None" = None
    stop: "str | list | None" = None
    logprobs: "bool | int | None" = None
    seed: "int | None" = None
    extra_body: "dict | None" = None
    top_k: "int | None" = None
    repetition_penalty: "float | None" = None
    min_p: "float | None" = None
    min_tokens: "int | None" = None
    guided_json: "dict | None" = None
    guided_regex: "str | None" = None
    workspace_id: "str | None" = None
    aws_access_key: "str | None" = None
    aws_secret_key: "str | None" = None
    aws_session_token: "str | None" = None
    aws_profile: "str | None" = None
    aws_region: "str | None" = None
    model_listing_timeout_seconds: float = 10.0
    default_max_tokens: int = 32000
    sdk_max_retries: int = 2
    codex_request_max_retries: "int | None" = None
    codex_stream_max_retries: "int | None" = None
    max_retries: int = 12
    idle_timeout: float = 900.0  # seconds to wait for first chunk
    stream_timeout: float = 1200.0  # seconds to wait between chunks mid-stream
    retry_sleep_s: float = 2
    http_connect_timeout: float = 10.0
    http_write_timeout: float = 10.0
    http_pool_timeout: float = 10.0
    live_redraw_char_threshold: int = 100
    rate_limit_base_backoff_s: float = 5.0
    rate_limit_max_backoff_s: float = 80.0
    rate_limit_retry_after_jitter_s: float = 5.0
    default_context_limit: int = 200_000

    # What the host does with a provider response it cannot hand to a harness
    # as a finished turn (see agency/llm/response_check.py).
    # An HTTP 200 with no text and no tool call, a stream that broke off, or a
    # tool call whose arguments are not JSON is asked for again this many
    # times before the failure is reported to the harness.
    unusable_response_retries: int = 2
    unusable_response_backoff_s: float = 1.0
    # False restores the old behavior of passing an empty assistant turn
    # through as a completed one.
    fail_on_empty_response: bool = True
    # A stream that ends without its terminating event is an error, not a
    # (short) response.
    strict_stream_termination: bool = True
    # A response cut off at the output-token limit is asked for again with
    # the limit multiplied, at most this many times and never above the
    # ceiling. 0 leaves the cut-off response to the harness.
    truncation_retries: int = 0
    truncation_output_multiplier: float = 2.0
    truncation_max_output_tokens: "int | None" = None
    # OpenAI Responses API only: "auto" | "concise" | "detailed" asks for
    # reasoning summaries (extra output tokens); None requests none.
    reasoning_summary: "str | None" = None

    # Prompt-cache marker placement (llm/prompt_cache.py): "auto" (default)
    # places breakpoints the way opencode does -- last tool definition, the
    # system prompt, the conversation tail, within each provider's budget;
    # "none" disables agency's own placement (harness markers still ride);
    # a dict pins each part explicitly: {"tools": bool, "system": bool,
    # "messages_tail": int, "ttl": "5m" | "1h" | "24h"}.
    cache_policy: "str | dict | None" = None

    # Session/cache affinity key agency attaches when the harness itself
    # emits none (llm/prompt_cache.py): the skill-run conversation key, sent
    # as provider-native cache-key fields and affinity headers. A harness's
    # own key (native's prompt_cache_key, opencode's headers, Claude Code's
    # metadata.user_id) always wins and is never overridden.
    session_affinity: "str | None" = None

    # Mock/replay LLM backend (agency/llm/mock.py)
    replay_db_path: "str | None" = None
    timing_mode: str = "exact"
    constant_ttft_s: float = 0.3
    constant_tpot_s: float = 0.02
    poisson_rate_hz: float = 10.0
    poisson_ttft_mean_s: float = 0.3
    poisson_seed: "int | None" = None
    timing_fn: "Callable | None" = None  # a plain callable -- not JSON-safe,
    # so safe_snapshot() silently omits it, same as any other non-JSON-safe value.
    # Test synchronization/inspection before either replay dispatch path emits
    # a response. Use a function closure so config clones share its gate.
    replay_dispatch_hook: "Callable[[dict], None] | None" = None

    _SENSITIVE_FIELDS: ClassVar[frozenset] = frozenset(
        {"api_key", "aws_access_key", "aws_secret_key", "aws_session_token"}
    )


# A shell/environment variable name as passed through the sandbox env config.
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Ports the system itself owns; the sandbox config may never claim them.
DEFAULT_HARNESS_API_PORT: int = 8766
DEFAULT_WEBUI_PORT: int = 7860
RESERVED_PORTS: "frozenset[int]" = frozenset({DEFAULT_HARNESS_API_PORT, DEFAULT_WEBUI_PORT})

# Environment variables the system sets for the sandbox and the harnesses;
# sandbox.env_vars may never define them.
RESERVED_ENV_VAR_NAMES: "frozenset[str]" = frozenset(
    {
        "PATH",
        "PYTHONPATH",
        "HOME",
        "TERM",
        "COLORTERM",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_CACHE_HOME",
        "XDG_STATE_HOME",
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "HF_TOKEN",
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_AUTH_TOKEN",
        "CLAUDE_CONFIG_DIR",
        "IS_SANDBOX",
        "DISABLE_AUTOUPDATER",
        "CODEX_HOME",
        "GROK_HOME",
        "KIMI_CODE_HOME",
        "KIMI_CODE_NO_AUTO_UPDATE",
        "OPENCODE_CONFIG",
        "OPENCODE_DISABLE_AUTOUPDATE",
        "OPENCODE_DISABLE_DEFAULT_PLUGINS",
    }
)
RESERVED_ENV_VAR_PREFIXES: "tuple[str, ...]" = ("AGENCY_", "AGPOLICY_", "CLAUDE_CODE_")


def is_reserved_env_var(name: str) -> bool:
    return name in RESERVED_ENV_VAR_NAMES or name.startswith(RESERVED_ENV_VAR_PREFIXES)


@dataclass(slots=True)
class sandboxconfig(confignamespace):
    """Sandbox facade (agency/sandbox/agsandbox.py) and backend mechanics
    (agency/sandbox/base.py) -- docker/podman daemon-call timeouts and retry
    policy, plus `flags` for arbitrary extra `run` arguments."""

    base_image: str = "docker.io/library/python:3.12-slim"
    persistent: bool = False
    hibernation_diagnostics: bool = False
    # Host-side metadata only; never collect file contents. Docker/Podman only.
    checkpoint_diagnostics: bool = False
    checkpoint_diagnostics_extended: bool = False
    mounts: "dict[str, tuple[str, str, str]]" = field(default_factory=dict)
    flags: "list[str]" = field(default_factory=list)
    # CPU-only sandboxes can omit device flags even on a host with GPUs.
    gpu_passthrough: bool = True
    # Optional immutable interpreter supplied by a sandbox-specific read-only mount.
    harness_python_path: "str | None" = None
    # Environment variables passed through to every sandbox command and to the
    # harness process tree; fixed at config time, host environment not consulted.
    env_vars: "dict[str, str]" = field(default_factory=dict)
    # Candidate host ports, tried in order, for the harness-facing API when the
    # sandbox shares the host network stack (the chroot backend); system-owned
    # ports (RESERVED_PORTS) are rejected, and a port the caller passes
    # explicitly takes precedence over this list.
    harness_api_ports: "list[int]" = field(default_factory=list)
    # Run the host's commands in the sandbox through the harness daemon once it is up, and
    # through the container runtime (or the chroot jail) only while the daemon cannot be
    # reached. Off runs every command through the container runtime.
    daemon_exec_enabled: bool = True
    # How many bytes of a command, and of its output, the data log keeps for each command
    # run in the sandbox; the rest is cut and the record says how much.
    exec_report_output_max_bytes: int = 8192

    backend: str = "auto"  # podman | docker | chroot | host | auto
    # Explicit host runs use this directory, or capture the caller's directory.
    host_workspace: str | None = None
    # Chroot only: give each jail a full copy of the filesystem template instead
    # of an overlay over the shared one (copies are always used where overlays fail).
    chroot_copy_filesystem_template: bool = False
    # Chroot only: where no cgroup CPU controller is usable, cap a sandbox's CPU limit by
    # pinning its traced processes to that many CPUs (a count cap, not a time quota).
    chroot_pin_cpus_without_cgroup: bool = True
    # Chroot only: where no cgroup memory controller is usable, apply a sandbox's memory
    # limit as a per-task RLIMIT_AS cap injected at every exec in its traced trees
    # (per-task, not a jail-wide total: it stops a single runaway, not a fork bomb).
    chroot_cap_memory_without_cgroup: bool = True
    # Chroot only: run this agent's harness daemon (and therefore the whole jail
    # process tree beneath it) under this host uid instead of the engine user's.
    # The launcher assigns one distinct subuid per live agent (see
    # agency/utils/subuid.py); unset (None) keeps the engine user's uid.
    daemon_uid: "int | None" = None
    # Chroot only: host files and directories EXEMPT from the jail-wide 0777
    # application. Each entry is a host path: a directory entry exempts its
    # whole subtree (itself included), a file entry exempts exactly that
    # file (e.g. a Unix domain socket whose owner-only mode IS its access
    # policy). Default mounts the policy must never touch are exempt
    # automatically (see chroot.JAIL_777_DEFAULT_EXEMPTS: the read-only
    # agency-package source tree, whose git-tracked modes the sweep would
    # otherwise flip 0644->0755 on every exec). Append entries here for
    # project-specific cases: trees that must keep their own modes (git
    # checkouts mounted into the jail), must stay closed (write-once
    # exports other readers depend on, e.g. model weights under /dev/shm),
    # or individual files such as sockets that must keep their own mode.
    # Sockets need no entry either way: the sweep never widens any socket's
    # mode by default (connect permission on a Unix domain socket IS the
    # socket's own mode). The jail root, the workspace, and every
    # non-exempt mount still open 0777 as before.
    chroot_777_exempt_paths: "list[str]" = field(default_factory=list)
    # Container creation constraints, retained across hibernation and rollback.
    # Changing these on an existing container requires recreating that container.
    cpuset_cpus: "str | None" = None
    cpuset_mems: "str | None" = None
    inspect_timeout_s: float = 120
    run_retry_attempts: int = 5
    run_retry_base_backoff_s: float = 0.1
    exec_quick_timeout_s: float = 120
    docker_run_timeout_s: float = 120
    docker_rm_timeout_s: float = 120
    file_io_timeout_s: float = 120
    image_timeout_s: float = 120
    commit_timeout_s: float = 600
    # One-time build of the shared prepared sandbox image (system packages
    # plus the harness daemon's Python packages installed on the base image).
    prepared_image_build_timeout_s: float = 900
    keyring_wait_timeout_s: float = 120
    unkillable_child_grace_s: float = 10
    container_limit_floor: int = 4
    container_limit_buffer: int = 5
    container_limit_fallback: int = 200
    conflict_retry_max_attempts: int = 8
    keyring_poll_interval_s: float = 5
    container_removal_wait_s: float = 10
    container_removal_poll_interval_s: float = 0.5
    conflict_retry_backoff_base_s: float = 0.5
    docker_stop_timeout_s: float = 120
    docker_stop_grace_s: float = 0
    docker_start_timeout_s: float = 120
    stop_inspect_timeout_s: float = 30
    commit_retry_attempts: int = 3
    commit_retry_backoff_s: float = 1
    stop_ps_check_timeout_s: float = 10
    rm_retry_attempts: int = 3
    rm_retry_backoff_s: float = 1
    checkpoint_squash_max_depth: int = 100
    squash_timeout_s: float = 600

    def add_mount(
        self, name: str, host_path, container_path: str, mode: str = "rw"
    ) -> "sandboxconfig":
        self.mounts[name] = (str(host_path), container_path, mode)
        return self

    def remove_mount(self, name: str) -> "sandboxconfig":
        self.mounts.pop(name, None)
        return self

    def validate_env_vars(self) -> None:
        """Every env_vars key must be a valid shell variable name that the
        system does not own, and every value a string; raise on the first bad
        entry at construction."""
        for key, value in self.env_vars.items():
            if not isinstance(key, str) or not _ENV_KEY_RE.fullmatch(key):
                raise ValueError(f"sandbox.env_vars key {key!r} is not a valid variable name")
            if is_reserved_env_var(key):
                raise ValueError(f"sandbox.env_vars key {key!r} is reserved for the system")
            if not isinstance(value, str):
                raise TypeError(f"sandbox.env_vars[{key!r}] must be a string")

    def validate_harness_api_ports(self) -> None:
        """Every harness_api_ports entry must be a TCP port number the system
        does not own; raise on the first bad entry."""
        for port in self.harness_api_ports:
            if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65535:
                raise ValueError(f"sandbox.harness_api_ports entry {port!r} is not a valid port")
            if port in RESERVED_PORTS:
                raise ValueError(
                    f"sandbox.harness_api_ports entry {port} is reserved for the system"
                )


@dataclass(slots=True)
class orchestratorconfig(confignamespace):
    """The global orchestrator (agency/orchestrator/orchestrator.py)"""

    max_concurrent_engines: "int | None" = None
    db_path: "str | None" = None
    flush_batch_size: int = 500
    flush_interval_s: float = 1.0


@dataclass(slots=True)
class resourcesconfig(confignamespace):
    """Resource pool (agency/orchestrator/agresources.py)"""

    idle_cpus: float | str | None = "auto"
    idle_memory: str | None = None

    def effective_idle_cpus(self, *, host: bool = False) -> float | None:
        if self.idle_cpus == "auto":
            return None if host else 8.0
        return float(self.idle_cpus) if self.idle_cpus is not None else None


@dataclass(slots=True)
class agentconfig(confignamespace):
    """agency/agent.py"""

    log_dir: "str | None" = None
    output_dir: "str | None" = None
    checkpoint_save_timeout_s: int = 600
    checkpoint_load_timeout_s: int = 600
    harness: str = "native"
    # Run the harness's real CLI on the caller's terminal and project, on the
    # host sandbox, until it exits. `cli_arguments` go to the CLI unchanged.
    cli_mode: bool = False
    cli_arguments: "list[str]" = field(default_factory=list)
    annotation_arm: str = "baseline"
    native_trace_file: "str | None" = None
    experiment_run_id: "str | None" = None
    experiment_agent_id: "str | None" = None


@dataclass(slots=True)
class schemaconfig(confignamespace):
    """agency/agschema.py."""

    input_offload_chars: int = 40_000
    offload_context_fraction: float = 0.1
    chars_per_token: int = 4


@dataclass(slots=True)
class skillconfig(confignamespace):
    """agency/agskill.py."""

    # Most model calls (turns) one harness invocation (step) may make.
    react_max_turns: int = 4096
    agbinary_validate_exec_timeout: float = 5
    error_log_truncate: int = 300
    last_output_log_truncate: int = 2000


@dataclass(slots=True)
class toolconfig(confignamespace):
    """agency/agtool.py."""

    # Limit on one call to an agtool by a harness; None or 0 for none.
    timeout_s: "float | None" = 1800
    output_offload_chars: int = 40_000
    offload_id_prefix_len: int = 12


@dataclass(slots=True)
class harnessadapterconfig(confignamespace):
    """agency/harness/adapters/base.py."""

    session_resume_id: "str | None" = None
    binary_path: "str | None" = None
    allow_subagents: bool = False
    # Seconds of upstream silence before a streaming route sends its wire's
    # keepalive frame; 0 = never.
    stream_keepalive_s: float = 15.0


@dataclass(slots=True)
class ptraceconfig(confignamespace):
    """ptrace harness supervisor (agency/harness/ptrace/supervisor.py)."""

    # Automatically choose the supervisor in the daemon. True requires ptrace.
    # False explicitly chooses local process supervision.
    enabled: bool | str = "auto"
    syscalls: "tuple[str, ...]" = ("execve", "execveat", "connect", "bind", "sendto")
    # Independent opt-in: metadata-only successful opens/reads in traced trees.
    file_access: bool = False
    profiler: "str | None" = None  # reserved for a future heavyweight profiler (e.g. perf)
    disable_harness_native_sandbox: bool = True
    # Freeze the harness clock and timers whenever the tree is paused (user pause or GPU wait).
    # Clock reads trap, costing roughly 16-25 us each in the traced tree.
    time_control: bool | None = None
    # Also freeze real-time clocks (Date.now(), time()); the sandbox's wall clock then lags the host's.
    time_realtime: bool = False
    # Keep traced tasks on the CPUs the daemon is told to allow (the chroot backend's CPU
    # cap where no cgroup CPU controller exists). Set by the launcher, not by callers.
    cpu_pinning: bool = False


@dataclass(slots=True)
class dataloggerconfig(confignamespace):
    """Per-agent data logger (agency/observability/agdatalogger.py). db_path
    is computed once per agent (log_dir/<agname>_data.sqlite3) if not
    already set."""

    db_path: "str | None" = None
    flush_batch_size: int = 20
    flush_interval_s: float = 0.2


@dataclass(slots=True)
class hostserverconfig(confignamespace):
    """Host server manager (agency/engine/host_servers/host_server_manager.py).
    An explicit uds_path for an isolated sandbox must be inside its private gateway."""

    uds_path: "str | None" = None
    startup_timeout_s: float = 10.0
    shutdown_timeout_s: float = 10.0


@dataclass(slots=True)
class pluginconfig(confignamespace):
    """Plugins every skill run of the agent uses (agency/plugin_infra/)."""

    # Each entry is a plugin reference (agency/plugin_infra/references.py): a Plugin instance,
    # a PluginSpec, a dict of PluginSpec's fields, or a string. Specs, dicts and strings build
    # a fresh plugin for every run; the plugins of the skill being run (agskill's ``plugins``)
    # follow these.
    specs: "list" = field(default_factory=list)
    # Build a plugin runtime for every run, even one with no plugins, so plugins can be added
    # while the run is in progress. Implied by server_enabled.
    dynamic_updates: bool = False
    # Serve the plugin control API (agency/engine/plugin_server/) on a Unix socket for this
    # agent. Anyone who can use the socket runs Python as this process's user, so the socket
    # and the token file are owner-only and every request needs the token.
    server_enabled: bool = False
    # None picks a fresh socket path, outside the directories mounted into sandboxes.
    server_uds_path: "str | None" = None
    # None generates a token each time the server starts and writes it to `<socket>.token`.
    server_token: "str | None" = None
    server_startup_timeout_s: float = 10.0
    server_shutdown_timeout_s: float = 10.0

    _SENSITIVE_FIELDS: ClassVar[frozenset] = frozenset({"server_token"})

    def __deepcopy__(self, memo):
        """A copy keeps the plugin instances in ``specs`` as the same objects: they are the
        program's own, may hold locks or files, and an engine cloning the configuration for a
        run must run the plugin the program added. Strings, dicts and specs are copied."""
        clone = pluginconfig.__new__(pluginconfig)
        for configured in fields(self):
            value = getattr(self, configured.name)
            if configured.name == "specs":
                value = [
                    copy.deepcopy(entry, memo)
                    if isinstance(entry, (str, dict)) or _is_dataclass_instance(entry)
                    else entry
                    for entry in value
                ]
            else:
                value = copy.deepcopy(value, memo)
            setattr(clone, configured.name, value)
        return clone


@dataclass(slots=True, init=False)
class agconfig:
    llm: llmconfig
    sandbox: sandboxconfig
    orchestrator: orchestratorconfig
    resources: resourcesconfig
    agent: agentconfig
    schema: schemaconfig
    skill: skillconfig
    tool: toolconfig
    harness_adapter: harnessadapterconfig
    ptrace: ptraceconfig
    data_logger: dataloggerconfig
    host_server: hostserverconfig
    plugin: pluginconfig

    # Maps each namespace dataclass to the agconfig field it lives on --
    # __init__ dispatches by the *type* of each positional argument, so
    # callers never spell out a keyword: agconfig(llmconfig(...), sandboxconfig(...)).
    _FIELD_BY_NAMESPACE_TYPE: ClassVar[dict] = {
        llmconfig: "llm",
        sandboxconfig: "sandbox",
        orchestratorconfig: "orchestrator",
        resourcesconfig: "resources",
        agentconfig: "agent",
        schemaconfig: "schema",
        skillconfig: "skill",
        toolconfig: "tool",
        harnessadapterconfig: "harness_adapter",
        ptraceconfig: "ptrace",
        dataloggerconfig: "data_logger",
        hostserverconfig: "host_server",
        pluginconfig: "plugin",
    }

    def __init__(self, *namespaces: Any) -> None:
        self.llm = llmconfig()
        self.sandbox = sandboxconfig()
        self.orchestrator = orchestratorconfig()
        self.resources = resourcesconfig()
        self.agent = agentconfig()
        self.schema = schemaconfig()
        self.skill = skillconfig()
        self.tool = toolconfig()
        self.harness_adapter = harnessadapterconfig()
        self.ptrace = ptraceconfig()
        self.data_logger = dataloggerconfig()
        self.host_server = hostserverconfig()
        self.plugin = pluginconfig()

        seen: "set[str]" = set()
        for namespace in namespaces:
            field_name = self._FIELD_BY_NAMESPACE_TYPE.get(type(namespace))
            if field_name is None:
                raise TypeError(
                    f"agconfig() received an unrecognized namespace object: "
                    f"{type(namespace).__name__!r}"
                )
            if field_name in seen:
                raise TypeError(f"agconfig() received more than one {field_name!r} namespace")
            seen.add(field_name)
            setattr(self, field_name, namespace)

    def clone(self) -> "agconfig":
        """Independent copy"""
        return copy.deepcopy(self)

    def update(self, **namespace_updates: "dict[str, Any]") -> "agconfig":
        """Merge partial field updates into one or more namespaces at once."""
        known = {f.name for f in fields(self)}
        unknown = set(namespace_updates) - known
        if unknown:
            raise TypeError(f"agconfig has no namespace(s) {sorted(unknown)}")
        for namespace_name, values in namespace_updates.items():
            getattr(self, namespace_name).update(**values)
        return self

    def safe_snapshot(self) -> "dict[str, dict[str, Any]]":
        """JSON-safe, secret-redacted snapshot of every namespace, for the
        webui config editor and checkpoints/event logs."""
        return {f.name: getattr(self, f.name).safe_snapshot() for f in fields(self)}

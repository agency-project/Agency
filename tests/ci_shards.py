"""CI shard definitions for the sandbox/harness pytest job.

The CI workflow (.github/workflows/tests.yml) runs tests/sandbox and
tests/harness as 11 parallel matrix shards, each serial on its own runner,
because those tests are sensitive to CPU contention (cgroup throughput
assertions, wall-clock budgets, ptrace timing). The split follows observed
CI wall time: the x3-backend parametrized contract file ran ~22 minutes
alone, so it was split by domain into five files (exec/file I/O,
mounts/isolation/lifecycle, agent save/load and process tracking,
ptrace ingest/daemons/unix sockets, resources/network/ptrace) with one
runner each. The remaining sandbox files
split in two (mock-heavy container unit tests vs real-runtime backend
files), and the harness side splits into the slow live-CLI PTY tier, the
container-backed executable tests, ptrace/daemon/MCP/time control, and PTY
fakes and adapters.

Everything outside tests/sandbox and tests/harness runs with pytest-xdist in
five separate checks named by directory or file in the workflow, so it needs
no shard list: "integration" (tests/integration) and "general_golden"
(tests/test_golden_execution.py), which both drive real sandboxes and need
the installed harness CLIs, "plugins_end_to_end" (tests/plugins/end_to_end)
and "cost_optimization_end_to_end" (plugins/cost_optimization/tests/end_to_end),
which drive real sandboxes with the native harness and need the chroot
backend but no harness CLI, and "general_fast" (the remaining unit tests,
the cost-optimization plugins' among them, which need no chroot backend setup).
"""

from __future__ import annotations

_SANDBOX_SHARD_FILES: "dict[str, list[str]]" = {
    # The tier-3 contract file, split by domain so each part gets a runner:
    # exec/file I/O/workspace/output_dir, mounts/isolation/lifecycle,
    # agent save/load and process tracking, ptrace ingest/daemons/sockets,
    # and resources/GPU/network/ptrace/pause.
    "all_backends_contract": [
        "tests/sandbox/test_all_backends.py",
        "tests/sandbox/test_all_backends_common.py",
    ],
    "all_backends_lifecycle": ["tests/sandbox/test_all_backends_lifecycle.py"],
    "all_backends_checkpoints": ["tests/sandbox/test_all_backends_checkpoints.py"],
    "all_backends_ptrace_ingest_daemons_sockets": [
        "tests/sandbox/test_all_backends_ptrace_ingest_daemons_sockets.py"
    ],
    "all_backends_resources": [
        "tests/sandbox/test_all_backends_resources.py",
        "tests/sandbox/test_all_backends_gpu_mount_scoping.py",
    ],
    # The remaining sandbox files, in two halves. The first is the
    # mock-heavy container-family unit file plus the small host/liveness
    # files; the second is the real-runtime backend files (docker, podman,
    # chroot, cgroup) and base-class tests.
    "sandbox_backends": [
        "tests/sandbox/test_container_backends.py",
        "tests/sandbox/test_cpu_controller_probe.py",
        "tests/sandbox/test_daemon_exec_transport.py",
        "tests/sandbox/test_gpu_scope.py",
        "tests/sandbox/test_gpu_scope_exec_helper.py",
        "tests/sandbox/test_layer_squash.py",
        "tests/sandbox/test_hibernation_liveness.py",
        "tests/sandbox/test_pid_diagnostics.py",
        "tests/sandbox/test_sandbox_tools.py",
    ],
    "sandbox_runtimes": [
        "tests/sandbox/test_chroot_agent_permissions.py",
        "tests/sandbox/test_chroot_backend.py",
        "tests/sandbox/test_chroot_cgroup.py",
        "tests/sandbox/test_chroot_mode_matrix.py",
        "tests/sandbox/test_workspace_root_env_var.py",
        "tests/sandbox/test_docker_backend.py",
        "tests/sandbox/test_podman_backend.py",
        "tests/sandbox/test_base.py",
        "tests/sandbox/test_base_gpu_lease.py",
    ],
    # The remaining harness files split in two by runtime profile. The
    # *_live tier drives real harness TUIs through full container
    # lifecycles (boot, attempt, interrupt, hibernate, resume) -- by far
    # the slowest files, and the ones most sensitive to a busy runner.
    "harness_live_pty": [
        "tests/harness/test_external_pty_live.py",
        "tests/harness/test_claude_pty_live.py",
        "tests/harness/test_kimi_pty_live.py",
        "tests/harness/test_context_window_live.py",
        "tests/harness/test_native_gateway_capture.py",
    ],
    # Everything else, in three parts by runtime profile. The executable tests
    # that start real containers take most of the time on their own; the next
    # part drives ptrace, the harness daemon, MCP servers and time control; the
    # last is PTY driver tests against fakes plus the adapter contracts.
    "harness_executable_container": ["tests/harness/test_executable_container.py"],
    "harness_ptrace_daemon_mcp_time_control": [
        "tests/harness/test_agproxy_ptrace.py",
        "tests/harness/test_daemon.py",
        "tests/harness/test_daemon_exec.py",
        "tests/harness/test_connection_outcome_linux.py",
        "tests/harness/test_mcp_tool_listing.py",
        "tests/harness/test_executable.py",
        "tests/harness/test_harness_permission_hook.py",
        "tests/harness/test_host_client_routes.py",
        "tests/harness/test_native_hooks.py",
        "tests/harness/test_native_auth.py",
        "tests/harness/test_harness_pins.py",
        "tests/harness/test_sandbox_mcp.py",
        "tests/harness/test_time_ctrl_linux.py",
        "tests/harness/test_time_ctrl_scratch_memory_linux.py",
        "tests/harness/test_time_ctrl_degraded_reporting_linux.py",
        "tests/harness/test_pause_with_vfork_parent_linux.py",
        "tests/harness/test_exec_environment.py",
        "tests/harness/test_exec_environment_linux.py",
        "tests/harness/test_protocol.py",
        "tests/harness/test_gpu_exec_gate_linux.py",
        "tests/harness/test_gpu_scope_injection_linux.py",
        "tests/harness/test_attempt_token_mapping.py",
        "tests/harness/test_native_lifecycle_boundary.py",
        "tests/harness/test_initial_exec_authorization.py",
        "tests/harness/test_attribution_smoke.py",
        "tests/harness/test_host_services_client_mount.py",
        "tests/harness/test_dual_uds_rpc.py",
        "tests/harness/test_agharness.py",
        "tests/harness/test_ptrace_read_edge_linux.py",
        "tests/harness/test_ptrace_cpu_pinning_linux.py",
        "tests/harness/test_memory_cap.py",
        "tests/harness/test_native_env_passthrough.py",
    ],
    "harness_pty_adapters": [
        "tests/harness/test_external_pty.py",
        "tests/harness/test_harness_contract.py",
        "tests/harness/test_kimi_pty.py",
        "tests/harness/test_pause_ack.py",
        "tests/harness/test_posix_process.py",
        "tests/harness/test_control_observation.py",
        "tests/harness/test_traced_pty.py",
        "tests/harness/test_claude_prompt_ack.py",
        "tests/harness/test_context_window.py",
        "tests/harness/test_claude_pty.py",
        "tests/harness/adapters/test_codex_llm.py",
        "tests/harness/adapters/test_claude_code_llm.py",
        "tests/harness/adapters/test_chat_completions_protocol.py",
        "tests/harness/adapters/test_translation_contract.py",
        "tests/harness/adapters/test_native_llm.py",
        "tests/harness/adapters/test_daemon_seam.py",
        "tests/harness/adapters/test_base.py",
        "tests/harness/adapters/test_claude_code.py",
        "tests/harness/adapters/test_claude_code_native.py",
        "tests/harness/adapters/test_adapter_routes.py",
        "tests/harness/adapters/test_grok.py",
        "tests/harness/adapters/test_opencode.py",
        "tests/harness/adapters/test_codex.py",
        "tests/harness/adapters/test_codex_native.py",
        "tests/harness/adapters/test_antigravity.py",
        "tests/harness/adapters/test_gemini_api.py",
    ],
}

_SANDBOX_SHARD_COUNT = len(_SANDBOX_SHARD_FILES)


def sandbox_shard_files(shard_name: str) -> "list[str]":
    """The test files for *shard_name*. Raises on an unknown name so a
    matrix/shard-list mismatch fails loudly instead of silently skipping
    coverage."""
    try:
        return _SANDBOX_SHARD_FILES[shard_name]
    except KeyError:
        raise ValueError(
            f"unknown sandbox shard {shard_name!r} (expected one of {sorted(_SANDBOX_SHARD_FILES)})"
        ) from None


def sandbox_shard_count() -> int:
    return _SANDBOX_SHARD_COUNT


# Native platform jobs exercise the same public entry points with offline
# fixtures. Docker Desktop integration is opt-in on a real Mac.
MACOS_TEST_FILES = [
    "tests/interactive/test_cli_mode_adapters.py",
    "tests/interactive/test_cli_mode_cleanup_after_cli_death.py",
    "tests/interactive/test_cli_mode_session.py",
    "tests/interactive/test_entry.py",
    "tests/interactive/test_host_backend.py",
    "tests/interactive/test_managed_host.py",
    "tests/interactive/test_unsupervised_cli_mode.py",
    "tests/harness/test_posix_process.py",
    "tests/harness/test_control_observation.py",
    "tests/harness/test_daemon.py",
    "tests/harness/test_dual_uds_rpc.py",
    "tests/harness/test_executable.py",
    "tests/harness/test_harness_pins.py",
    "tests/harness/test_native_hooks.py",
    "tests/harness/test_pause_ack.py",
    "tests/harness/adapters/test_daemon_seam.py",
    "tests/test_agconfig.py",
    "tests/test_agpolicy.py",
    "tests/test_agprof_harness.py",
    "tests/test_agutil.py",
    "tests/test_darwin_metrics.py",
    "tests/test_profiler_presentation.py",
]

LINUX_ARM64_TEST_FILES = [
    "tests/harness/test_agproxy_ptrace.py",
    "tests/harness/test_exec_environment_linux.py",
    "tests/harness/test_connection_outcome_linux.py",
    "tests/harness/test_memory_cap.py",
    "tests/harness/test_ptrace_cpu_pinning_linux.py",
    "tests/harness/test_time_ctrl_linux.py",
    "tests/harness/test_time_ctrl_scratch_memory_linux.py",
    "tests/harness/test_time_ctrl_degraded_reporting_linux.py",
    "tests/harness/test_native_hooks.py",
    "tests/harness/test_dual_uds_rpc.py",
]

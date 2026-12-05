# Plan: Drop ZFS and CRIU support

Issue: #101 ("Drop ZFS and CIRU, we don't need container image checkpointing that
often"). This branch removes the optional `cow_zfs` checkpoint backend, the CRIU
fast-resume layer, and the host-provisioning subsystem they require. The default
`image_commit` checkpoint path, the stop/start container hibernation flow, and
the chroot backend's own commit/restore are unchanged.

## Decisions

- Config fields are removed outright (no rejected stubs).
- The `CheckpointHandle` / `sandbox.checkpoint()` facade stays with
  `ImageCommitCheckpoint` only; it is a documented public API.
- CRIU-only ptrace plumbing (seize mode, checkpoint handoff, PTY keep-alive,
  daemon lifecycle routes, stateless MCP transport mode) is fully removed, not
  left dormant.

## Phase 1 — Delete whole files

Delete:

- `agency/sandbox/_criu_restore_mounts.py` — CRIU action script.
- `agency/host/` (entire package: `__init__.py`, `setup.py`, `profile.py`) —
  `setup-host` provisioning and the `AGENCY_HOST_CONFIG` profile loader.
- `tests/host/` (entire directory) — setup-host tests.
- `tests/sandbox/_rootful_zfs_detect.py` — rootful ZFS/CRIU detection helpers.
- `tests/sandbox/test_cow_zfs.py`
- `tests/sandbox/test_cow_zfs_linux.py`
- `tests/sandbox/test_cow_zfs_criu_linux.py`
- `tests/sandbox/test_cow_zfs_fast_resume.py`
- `tests/sandbox/test_harness_checkpoint_matrix_linux.py`
- `tests/sandbox/fixtures/checkpoint_pty_daemon.py`
- `tests/harness/test_checkpoint_handoff_linux.py`
- `docs/guides/host-setup.md`
- `docs/architecture/host.md`

Fix dangling references in the same commit:

- `tests/ci_shards.py` — remove deleted files from shard lists.
- `tests/sandbox/README.md` — drop the deleted files' table rows.
- `docs/guides/configuration.md`, `docs/getting-started.md` — remove links to
  `host-setup.md`.

## Phase 2 — `agency/sandbox/checkpoint.py`

Keep: `CheckpointHandle`, `CheckpointBackend` protocol,
`CheckpointCapabilityError`, `ImageCommitCheckpoint`, `_annotate`.

Delete: `ZfsRuntimeStorage`, `_criu_stats`, `_verify_dumpable_tree`,
`CowZfsCheckpoint`, the `checkpoint_backend()` factory.

## Phase 3 — `agency/sandbox/container.py`

- `__init__` (927–940): construct `ImageCommitCheckpoint()` directly; delete
  the `checkpoint_zfs_parent` guard block and `ZfsRuntimeStorage` wiring;
  remove the `_checkpoint_storage` attribute.
- `change_config` (945–953): the checkpoint-backend/storage diff condition
  becomes empty — remove it.
- `_ensure_started` (1059–1073): remove the `CowZfsCheckpoint` import, the
  `hibernated` restore branch, and the `restoring` phase; always
  `runtime.container_create`.
- GPU flags (1119–1126): remove the `criu_ready` `--init-path`/`--annotation`
  block.
- `exec_detached` (1629–1643): remove the fast-resume nohup double-fork
  variant; keep the plain `exec -d` path.
- `_mark_runtime_checkpoint_stopped` (2037–2056): delete the method.
- `stop` (1964–1971): collapse to `self._stop_image()`.
- `rm_container` (2084–2100): remove the `CowZfsCheckpoint` roll-back branch.
- `restore` (2465–2476): remove `CheckpointHandle` backend-mismatch and
  cow_zfs branches; image tags only.

## Phase 4 — Config and validation

- `agency/configs/agconfig.py`: delete `checkpoint_backend`,
  `checkpoint_fast_resume`, `checkpoint_zfs_parent`,
  `checkpoint_setup_timeout_s`, `checkpoint_irmap_paths` and their comments.
  Keep `checkpoint_diagnostics` / `checkpoint_diagnostics_extended` (a separate
  image-commit diagnostics feature). Remove the `apply_selected_profile` import
  and call from `agconfig.__init__`.
- `agency/sandbox/base.py` `_validate_config` (194–206): remove the
  checkpoint-backend validation block; keep the chroot guard reduced to what
  still applies.
- `agency/sandbox/agsandbox.py`: `_checkpoint_image` property (271–279) and
  `fork` (427–430) lose their cow_zfs raises; the `checkpoint()` /
  `delete_checkpoint()` facade methods stay.

## Phase 5 — Engine and daemon launcher

- `agency/engine/engine.py` (166–176): remove the `cow_zfs` lookup; always
  evaluate `sandbox._has_pending_background_work()`.
- `agency/engine/harness_daemon_launcher.py`:
  - `_daemon_config` (115): drop the `checkpoint_fast_resume` key.
  - `ensure_harness_daemon` (339–343): remove the fast-resume
    `_ensure_started` restore branch.
  - Line 357: `daemon_config = _daemon_config(config)` unconditionally.
  - Lines 368–374: always `_preclaim_host_daemon_log`; remove the
    `checkpoint_zfs_parent` log-path branch.
- `agency/engine/host_servers/host_server_manager.py` (132): remove
  `live_session=...checkpoint_fast_resume`; cascade the parameter removal into
  `agency/engine/host_servers/host_mcp_server.py`.

## Phase 6 — Harness / ptrace plumbing

- Delete `agency/harness/ptrace/_checkpoint_handoff.py`.
- `agency/harness/ptrace/supervisor.py`: remove
  `checkpoint_detach`/`checkpoint_seize_frozen`/`checkpoint_reattach` (574–580)
  and the `checkpointable` loop arg (758–759).
- `agency/harness/ptrace/_tracer_loop.py`: remove the `checkpointable` param
  (255), `_seize_mode` (298; uses at 628, 680, 856, 1226–1234 revert to the
  `PTRACE_TRACEME`/`PTRACE_SETOPTIONS` paths), `_checkpoint_detached` (299;
  uses at 952, 1190, 1646, 1658) and `checkpoint_handoff` (1236+).
- `agency/harness/adapters/pty/execution.py`: remove `keep_alive` from `run()`
  (390, 495–497) and the three lifecycle methods (373–388).
- `agency/harness/adapters/base.py` (109): remove the retaining-runner
  reference.
- `agency/harness/daemon.py`: remove `_persistent` (627, 362, 448, 644, 695,
  770–773, 984–991), `_run_pty_execution` retention (693–713 collapses to a
  plain `factory().run(prompt)`), the `lifecycle()` action method (715–751),
  `prepare_fast_checkpoint`/`complete_fast_restore` (479–484), and the
  `live_session` param threading.
- `agency/harness/clients/host_services_client.py`: delete
  `quiesce_connections` (127–130) and the CRIU comment (74).
- `agency/harness/servers/harness_interaction_server.py` (178–181): remove the
  four `/lifecycle/*` routes;
  `agency/engine/clients/harness_interaction_client.py` (95–117): remove the
  four client methods.
- `agency/harness/mcp_transport.py`: remove the `live_session` mode and
  `_RequestOnlyMcp` middleware (7–30).
- `agency/harness/sandbox_mcp.py` (23, 52): drop the `live_session` param.

## Phase 7 — CLI and remaining tests

- `agency/cli.py`: remove the `setup-host` subcommand and `--fast-resume` flag
  (14–23, 35–39) and the `run` command's ZFS/root profile machinery (45–68);
  `install-harnesses` remains. Sweep docs for `agency run` / `agency
  setup-host` references.
- `tests/sandbox/conftest.py`: remove `make_cow_backend` (232–270) and its
  docstring mention (35).
- `tests/sandbox/test_container_backends.py`: remove `TestCowZfsCheckpoint`
  (4269–4370) and the fast-resume double-fork test (2227–2228).
- `tests/sandbox/test_docker_backend.py`: remove `TestDockerNativeZfsStorage`
  (917–1048), the CRIU sections (1100–1320) and fast-resume flag tests
  (887–915).
- `tests/sandbox/test_podman_backend.py`: remove `TestPodmanPrivateZfsStorage`
  (444–544), the `_criu_stats` test (156–161) and the CRIU flow tests (416–433,
  563–688).
- `tests/harness/test_fast_resume.py`: delete if it only covers removed
  behavior, otherwise trim.
- `tests/harness/test_external_pty.py`: remove keep_alive/lifecycle assertions
  (990, 1079–1083, 1128–1129, 1182–1183).
- `tests/harness/test_sandbox_mcp.py` (49, 86), `tests/engine/test_engine.py`
  (591), `tests/harness/test_mcp_transport.py`,
  `tests/harness/test_control_observation.py` (48): remove the corresponding
  branches/params.
- `tests/live/live_continuity.py` (8–9): comment update.

## Phase 8 — Documentation

- `docs/guides/checkpoints.md`: rewrite to image-commit only.
- `docs/architecture/sandbox.md` (18–29): drop ZFS/CRIU rows and the
  fast-resume paragraph; remove `_criu_restore_mounts.py` and
  `test_cow_zfs_fast_resume.py` links.
- `docs/api/sandboxes.md` (46–54, 80): simplify the backend table; keep
  `CheckpointHandle` docs with image semantics.
- `docs/api/configuration.md` (31, 155–159): remove the five field rows and
  the `checkpoint_backend` row.
- `docs/api/agents.md` (61): drop the cow_zfs portability sentence.
- `docs/api/contracts.md` (30), `docs/api/index.md` (76): drop ZFS/CRIU
  mentions.
- `docs/architecture/native_harness.md` (21): drop the CRIU-image contrast
  phrase.
- `CONTRIBUTING.md` (39–40): drop the checkpoint-host-provisioning note.

## Verification

1. `grep -riE 'zfs|criu|cow_zfs|fast_resume|setup.host|AGENCY_HOST_CONFIG|seize_mode|checkpoint_detached|keep_alive|live_session' agency/ tests/ docs/`
   returns zero matches (excluding caches and run artifacts).
2. Focused suites (never the full pytest):
   `tests/sandbox/test_container_backends.py`, `test_docker_backend.py`,
   `test_podman_backend.py`, `test_base.py`, `tests/harness/test_daemon.py`,
   `test_external_pty.py`, `test_agproxy_ptrace.py`,
   `test_control_observation.py`, `tests/engine/test_engine.py`, plus
   `ruff check` and `ruff format --check` on touched files.
3. The default flow still works: engine teardown → `commit()` → image commit →
   `stop()` → container stop; `_ensure_started()` → `start`.
4. `CheckpointHandle` remains importable from `agency.sandbox.checkpoint`.

## Risks / care points

- `_tracer_loop.py` seize-mode removal touches process-launch synchronization
  (`PTRACE_TRACEME` vs `PTRACE_SEIZE` paths) — the most delicate part of the
  change; `tests/harness/test_agproxy_ptrace.py` and
  `tests/harness/test_control_observation.py` must pass.
- `/lifecycle/*` route removal: verify no other client (agwebui, engine
  clients) posts those routes.
- `agency run` removal changes the CLI surface; sweep docs for references.
- `CheckpointCapabilityError` stays as the public error type in
  `checkpoint.py`.

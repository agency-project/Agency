# Per-agent sandbox uid for the chroot backend

Branch: `js_park/chroot_per_agent_sandbox_uid`

## Problem

Every chroot jail maps its inside root to the *same* host uid (the engine user's, e.g.
1001). User+mount namespaces isolate filesystems, but the kernel grants signal
permission between processes of the same uid — so any agent can
`pkill -f <pattern>` any other agent's processes, the harness daemons, or the whole
fleet's in-flight work (observed in the field: 74 harness attempts died of SIGTERM
within one 6-second window; agents have disclosed the accident class repeatedly).

A per-agent PID namespace would also fix this but is **blocked on the current host**:
mounting a fresh procfs inside a user+mount namespace fails with EPERM (host kernel
policy), and without a jail-owned procfs a PID namespace is unusable.

## Design: the harness daemon carries the per-agent uid

The insight that makes this simple: on this backend the **harness daemon itself runs
inside the jail** (`harness_daemon_launcher.py` starts it via
`sandbox.exec_detached`), and the ptrace supervisor traces its children from inside
(`supervisor.py: "The Harness Manager daemon already runs inside the sandbox"`). The
daemon is already the supervisor — the docker/podman case needs a host-side daemon
only because dockerd owns the container boundary; here there is no boundary to
cross. So:

- The **engine launcher** starts each agent's jail exec (the detached daemon start
  included) under a **distinct host uid** (subuid):
  `sudo -n setpriv --reuid <subuid> --regid <subuid> --clear-groups unshare …`.
  The wrap lives in `chroot.py::_run_unshared`, so every engine-side exec of that
  sandbox carries it.
- The jail's `unshare --user --map-root-user` then maps inside-root to the exec
  process's own uid — an unprivileged operation, unchanged code. (`sudo -u '#uid'`
  was rejected: this host's sudoers plugin refuses numeric ids; `newuidmap` was
  rejected because it breaks `os.killpg()` teardown.)
- The daemon, the harness process, and every agent-spawned process share the one
  per-agent uid. `killpg`, teardown, tool-timeout kills all keep working because
  signal permission is within one uid.
- ptrace is unchanged: the daemon is the harness's direct ancestor (Yama's
  ancestor rule is uid-independent), and the existing
  `PTRACE_O_TRACEFORK|TRACECLONE` options auto-attach to every descendant, so GPU
  scoping, the syscall filter, and time control are untouched.
- Cross-agent signaling becomes impossible: uid A cannot signal uid B, and no agent
  can signal anything owned by the engine user (servers, watchdogs, the launcher).

### uid allocation

One subuid block per engine user is read from `/etc/subuid` (`js_park:165536:65536`
on this host). The launcher assigns `subuid = base + (slot_index mod range)` and
records the chosen uid on the sandbox handle for teardown. The `newuidmap` route —
mapping inside the jail while the daemon stays at the engine uid — was rejected: it
breaks `os.killpg()` teardown and needs a per-jail supervisor process to recover
signal control, which the daemon already is.

**Verified on this host** (all commands run for real during design):

- `sudo -u '#<uid>'` is refused (`sudoers_audit` rejects numeric ids without a
  passwd entry). The working primitive is
  `sudo -n setpriv --reuid <uid> --regid <uid> --clear-groups -- <cmd>` → uid
  assumed; proven end-to-end with a real jail exec (the process shows as the
  subuid on the host, maps to root inside the userns, and `kill -0` across uids
  fails with EPERM while same-uid signaling works).
- The wrap must live **outside the jail** (`chroot.py::_run_unshared`): sudo is
  not in the filesystem template, and a subuid is unreachable from inside a
  single-pair userns map (`setpriv` inside would fail EPERM).
- The per-agent uid is applied to **every** engine-side jail exec of the sandbox
  (daemon start included), so the daemon, harness, and all agent processes share
  one uid per agent.
- `/tmp/agency-<engine-uid>` is mode 0700 (`agency_tmp_dir()`): the jail tree
  lives there, engine-owned. The **daemon does not need it** (it runs inside the
  jail and binds sockets under the gateway mount); the engine-side paths are the
  only consumers, and they stay at the engine uid.
- The per-agent LLM gateway dir is `tempfile.mkdtemp` (mode 0700, engine uid) and
  the daemon log file is preclaimed engine-side: both are chowned to the subuid
  at launch (`_chown_for_daemon_uid`), as is the jail workspace directory at
  materialization.
- The audit/log tree (`agent_logs/<fleet>/`) is engine-user-owned 0775: the
  daemon (subuid) writes its log into the fleet `logs/` dir — the log file is
  chowned at launch, and the dir itself only needs traversal (already 0755).

### What changes

1. `sandbox/chroot.py`
   - `_run_unshared`: when `agconfig.sandbox.daemon_uid` is set, prefix the args
     with `sudo -n setpriv --reuid <uid> --regid <uid> --clear-groups --` — every
     engine-side jail exec (daemon start included) then runs as that uid, and the
     jail's `unshare --user --map-root-user` maps inside-root to it with no
     in-jail privilege step.
   - `_materialize_workspace`: chown the workspace directory to the daemon uid
     (the daemon and its tree write it; the engine-owned parent allows rmtree at
     teardown).
   - `_kill_all_sandbox_processes`: with a daemon uid set, first send the
     graceful `/shutdown` RPC to the daemon's interaction socket, then
     `sudo -n pkill -KILL -u <uid>` as the root fallback, then the usual
     `os.killpg` (which works whenever the daemon runs at the engine uid).
2. `engine/harness_daemon_launcher.py`
   - `_chown_for_daemon_uid`: hand the daemon its log file and the LLM gateway
     directory (both engine-created, mode 0600/0700) before the daemon starts.
     A failed chown fails the launch loudly rather than letting the daemon die
     on EPERM mid-boot.
3. `harness/servers/harness_interaction_server.py`
   - New `/shutdown` route: the daemon SIGTERMs itself, so its existing graceful
     stop path runs. This is the engine's stop button when it holds no signal
     permission over the daemon's uid.
4. `engine/clients/harness_interaction_client.py`
   - `shutdown_daemon()` client method for that route.
5. `configs/agconfig.py`
   - `sandboxconfig.daemon_uid: int | None` — the per-agent uid; unset keeps the
     engine user's uid (the default everywhere).
6. Launcher-side allocation (fleet code, e.g. autosearch's `launch.py`)
   - `agency.utils.subuid.allocate()` / `release()`: parse `/etc/subuid` for the
     engine user, hand out distinct uids per live agent from an flock-guarded
     registry, reclaim on holder death, release at jail teardown.
7. sudoers
   - Production hardening: narrow the engine user's sudo entry to the exact
     `setpriv`/`pkill` shapes used, so the agents — which run as mapped root
     inside their jails but have no sudo — cannot abuse it. The grant is
     host-side only.

### Ownership consequences (all verified against the live fleet)

| Path | Writer | Effect | Action needed |
|---|---|---|---|
| `/tmp/agency-<engine-uid>/…` (jail tree, `celllog_live`, submitter sockets) | mixed | mode 0700, engine uid — the subuid daemon cannot read/traverse | per-agent `AGENCY_TMP_ROOT=/tmp/agency-<subuid>`, pre-created and chowned |
| LLM gateway dir (`mkdtemp`, mode 0700) | daemon (subuid) binds its socket there | unreadable/unbindable as subuid | chown to the subuid right after `mkdtemp` |
| `agent_logs/<fleet>/` (audit DBs, daemon logs) | daemon (subuid), submitter (engine uid) | fleet dir 0775 engine:group — subuid not in group | chown the fleet log root to the subuid at agent start (the submitter keeps engine uid and writes audit DBs itself — confirm the writer of each file at implementation time) |
| `agent_workspaces/<fleet>/<engine>-workspace/` | daemon + harness (subuid) | created at agent start by the engine; children owned by subuid; rmtree by engine user allowed (no sticky) | none |
| `/dev/shm/autosearch_acts/<token>/` staged capture files | plugin as server uid; agent-staged as subuid | reaper unlinks as the **directory** owner (engine user), allowed for non-sticky dirs; staged files world-readable so the submitter reads them | none |
| Fleet stop | engine | `killpg` targets subuid processes from uid engine → EPERM | stop goes through the daemons' control sockets (add a `/shutdown` RPC) with `sudo setpriv`-based `pkill -u` as the fallback |

### Explicitly out of scope

- PID namespaces (blocked by the host's procfs policy; revisit if the host policy
  changes).
- The docker/podman backends (they already have per-container isolation and a
  root-owned runtime doing teardown).
- cgroups (no working cgroup driver on this host; CPU pinning is unaffected by
  uid).

## Companion change (autosearch repo): capture mount at `/workspace/capture`

Implemented alongside (same session, autosearch working tree):

- `run.py` / `launch.py`: the capture mount target is `/workspace/capture` (the
  owner directory itself, no nested `<token>` level), and the launcher exports
  `VLLM_ACT_OWNER=<token>` into the sandbox env next to the submit key.
- `tools/vendor/vllm_client.py`: `_capture_dir()` resolves the owner from
  `VLLM_ACT_OWNER` (32-hex validated, existence checked); the legacy single-entry
  scan remains only as a deprecated fallback. Verified: env-based resolution,
  bad-token rejection, missing-dir rejection, fallback warning, two-entry refusal.
- `tools/lps/analysis.py`: `an.use()` defaults to `VLLM_ACT_OWNER`; the large-put
  staging path writes directly into the mount (`/workspace/capture/<file>`, no ns
  level).
- `analysis_server/server.py::_host_path_of_sandbox_view`: maps the flat
  `/workspace/capture/` prefix to the caller's own `ACTS/<ns>` (the ns is a
  request parameter, so the containment guarantee is unchanged), keeping the
  legacy nested prefix accepted; verified flat mapping, outputs mapping, and
  nested-path rejection.
- `CHARTER.md` / `rs_config.sh`: paths and comments updated (stage in
  `/workspace/capture`, token in `VLLM_ACT_OWNER`).

The plugin is deliberately untouched: it keeps validating `capture_owner` against
the 32-hex pattern and writes only into `/dev/shm/autosearch_acts/<token>/`.

## Test plan

1. Unit: subuid allocation from `/etc/subuid` (parse, distinct, wrap-around);
   uid-map fallback when no subuid entry exists (skip the feature, log why).
2. Integration, one agent: launch with `sandbox.daemon_uid` set; assert
   `ps -o uid` of daemon/harness/waves equals the subuid; assert cross-uid kill is
   refused (from a second agent's jail, `pkill -f native_harness` kills nothing);
   assert teardown (fleet stop) still removes all processes and the workspace.
3. Fleet smoke: 8 slots on this host; the pre-launch checklist extended with a
   subuid-range check; watchdog relaunch path re-verified (it kills servers, not
   agents — unchanged).
4. Capture-mount redesign: one agent cycle with `VLLM_ACT_OWNER` set; assert
   capture files land in `/dev/shm/autosearch_acts/<token>/`, `an.*` namespace
   matches, and a stray `mkdir /workspace/capture/x` no longer breaks captures.

## Implementation status (this branch)

Implemented and verified (with tests):

- `tests/test_subuid.py` (11) — allocation, distinctness, preferred reuse after
  release, out-of-range rejection, exhaustion, dead-holder reclamation, live-holder
  exclusion, missing-range error, registry persistence.
- `tests/sandbox/test_chroot_backend.py::TestDaemonUidExecWrapper` (4) — argv
  wrap present/absent, workspace chown, chown-failure fail-loud, no-chown default.
- `tests/sandbox/test_chroot_backend.py::TestDaemonUidTeardown` (2) — graceful
  `/shutdown` RPC + `sudo pkill` fallback with a uid set; no pkill without one.
- `tests/harness/test_daemon.py` (3) — `/shutdown` route SIGTERMs the daemon
  process; the bound UDS is mode 0666 after start (engine connect) and unlinked
  at stop; `shutdown_daemon()` returns False for a dead daemon.
- `tests/engine/test_harness_daemon_launcher.py` (2) — the launch chowns the
  pre-created log file (host path derived through the `_agency_logs` mount) and
  the gateway dir to the daemon uid before starting; the daemon command itself
  stays unwrapped when the uid is unset.

155 tests green across these files (plus the pre-existing suites for the touched
modules: ptrace cpu pinning 21, sandbox base/facade 94).

Fleet wiring (autosearch repo): `launch.py` allocates/releases the uid around
each cycle and passes it through `run.make_agent(daemon_uid=…)`, which sets
`sandbox.daemon_uid`.

Known pre-existing issue (not from this branch): the chroot backend integration
test (`test_chroot_backend.py::TestDetachedExecution::…`) fails identically on
unmodified `main` — the current package-list digest does not match either cached
template, so the test attempts a full debootstrap rebuild and times out. The
template needs one rebuild on this host before those tests can run.

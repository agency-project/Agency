# sandbox — runtimes and persistent state

`agency/sandbox/` owns the execution environment and its filesystem lifecycle. Harnesses use this environment; the [engine](engine.md) determines when working state is accepted or discarded.

## Facade and backends

[agsandbox.py](../../agency/sandbox/agsandbox.py) exposes `agSandbox`: execution, file access, limits, process tracking and lifecycle operations. It wraps one backend selected through [base.py](../../agency/sandbox/base.py). [container.py](../../agency/sandbox/container.py) shares Docker/Podman mechanics, with runtime-specific implementations in [docker.py](../../agency/sandbox/docker.py) and [podman.py](../../agency/sandbox/podman.py). [chroot.py](../../agency/sandbox/chroot.py) implements the chroot path and its own snapshot format.

This facade keeps skills and engines from embedding container command details. Backend selection does not imply identical checkpoint capabilities or isolation guarantees. The facade also supplies a lock so engines sharing it cannot interleave attempts and teardown.

A sandbox establishes mounts and runtime identity during construction and starts processes as needed. Shared mounts expose the host-service socket, logs and Agency source to the container. Resource-pool hooks connect runtime limits and GPU ownership to [orchestrator](orchestrator.md).

## Platform selection

Managed `auto` chooses a supported isolated runtime. On macOS that means
Docker Desktop. Its daemon and CLI installation use the Linux VM's native
architecture. An explicit `host` uses one real working directory, with private
Agency scratch files alongside the managed run state. Host workspaces
have live files and reject filesystem checkpoint operations.

## Host commands through the harness daemon

Every command the host runs in a sandbox (`exec`, file reads and writes, cleanup, a plugin's `run_command`) passes through one method of the backend. [daemon_exec.py](../../agency/sandbox/daemon_exec.py) sends it to the [harness daemon](harness.md) over its private RPC endpoint once the daemon is up, so it does not wait on the container runtime's own daemon (for Docker and Podman, that includes the per-command container inspection) or start a new jail (chroot). The container runtime, or a new jail, runs the command only when the daemon was never reached: no daemon has started yet, its socket is missing or refuses the connection, or it answers that it does not serve exec or does not accept the token. After a failed try the host leaves that daemon alone for a few seconds before trying it again.

A command the daemon accepted is never run a second time. A response lost afterwards, or a timeout, comes back to the caller as an error (a timeout with the message every transport gives and status -1).

Not sent to the daemon: starting the daemon itself, reading its log after a failed start, the process-liveness and process-id snapshot calls, and the teardown calls that remove or kill the container. These keep working while the daemon does not. `sandbox.exec_transport.counts` holds how many commands each transport ran, by name (`harness_daemon`, `docker_exec`, `podman_exec`, `chroot_jail`). `sandboxconfig.daemon_exec_enabled` set to `False` sends every command through the container runtime.

The daemon runs a command with the environment a fresh exec would give it: the daemon's own `PATH` and `PYTHONPATH` are put back to what they were before its launch changed them. Output is the command's standard output followed by its standard error, as the container runtime returns it.

Access: the route needs a per-daemon secret token. The host writes it to a file of mode 0600 in the directory that holds the sandbox socket, starts the daemon with the file's in-sandbox path, and removes the file once the daemon is ready or has failed to start; the daemon keeps the token in memory only. A process that can read that directory while the file exists, or the daemon's memory, can use the route; a sandbox whose daemon runs as a user that cannot read the file serves no exec and every command falls back. Processes the daemon traces are also stopped by the daemon's syscall policy from connecting to the socket, by path, by link or by relative path; an untraced process or a race between the check and the connect is outside that protection.

Every command is reported to the data log as a [`sandbox_exec` event](observability.md#commands-run-in-the-sandbox).

## Kinds of persistent state

| State | Owner and mechanism |
| --- | --- |
| Conversation and harness session | Agent/context modules; accepted session updates are staged by the engine. |
| Sandbox filesystem | Runtime image commit. |

[checkpoint.py](../../agency/sandbox/checkpoint.py) implements the container checkpoint strategy. `image_commit` materializes an OCI image through the runtime.

## Boundary with the application

Agent save/load and fork coordinate settled conversation with supported filesystem snapshots. A checkpoint does not capture host Python closures, provider credentials or arbitrary external effects. Bind mounts remain external live state, and filesystem snapshots do not by themselves retain process memory.

The [checkpoint guide](../guides/checkpoints.md) covers configuration; [sandbox APIs](../api/sandboxes.md) describe capabilities.

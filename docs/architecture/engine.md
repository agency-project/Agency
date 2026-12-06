# engine — one request's execution lifecycle

`agency/engine/` connects a scheduled skill request to the sandbox harness. By default each admitted skill request runs in a fresh host engine process. The engine owns attempts, the host gateway, model dispatch and output handling. The [orchestrator](orchestrator.md) owns scheduling, sandbox state, checkpoint publication and result settlement.

## Internal responsibilities

| Source | Responsibility |
| --- | --- |
| [engine.py](../../agency/engine/engine.py) | Harness attempts, output validation and retry, host-service lifetime. |
| [process_controller.py](../../agency/engine/process_controller.py) | Parent-side controls, host callbacks, sandbox operations, telemetry collection and the checkpoint transaction. |
| [process_worker.py](../../agency/engine/process_worker.py) | Worker entry point, host services and request-local conversation state. |
| [process_protocol.py](../../agency/engine/process_protocol.py) | Bounded request/reply and event framing over private socket pairs. |
| [harness_daemon_launcher.py](../../agency/engine/harness_daemon_launcher.py) | Prepare and start a sandbox daemon, check readiness and obtain a control handle. |
| [clients/](../../agency/engine/clients/harness_interaction_client.py) | Host-to-daemon RPC for execution and request controls. |
| [host_servers/](../../agency/engine/host_servers/host_server_manager.py) | Host-side model, MCP tool, policy and profiling services. |

## The host service boundary

`HostServerManager` assembles three services behind a Unix-domain socket: `LlmHandlerServer` dispatches models through [llm](llm.md), `HostMcpServer` exposes the skill's host tools and output submission, and `HostInteractionServer` evaluates policy callbacks and records harness activity. The [sandbox harness gateway](harness.md) forwards to these services.

Each attempt binds a fresh token. Admission checks reject stale callback traffic, and a lease tracks callbacks already admitted, including streaming responses. Retiring the token closes admission and waits for those callbacks to drain. This prevents callbacks from one attempt being attributed to its successor.

Parent–engine IPC uses two inherited Unix socket pairs outside the sandbox mount. Control traffic is separated from bulk payloads and telemetry. A protocol handshake checks compatibility, and operation replies are correlated independently of arrival order. The parent runs caller-defined tools and policy hooks against its real sandbox and resource pool; the engine evaluates admission, runs the model backend, and hosts the built-in context and output tools. Per-agent records and profiling data are relayed to the parent for persistence.

## Execute, then publish

The parent reserves the sandbox across execution and filesystem teardown. This serializes requests from different agents that share the same sandbox and coordinates with saves and forks. The reservation is separate from the lock used by individual sandbox operations, so a worker can call back to its parent without waiting on the reservation it holds.

A request can contain several harness attempts. Missing structured output can trigger repair prompts in the same working sandbox; successful attempts can supply session state for the next attempt. The engine validates and recovers final output before considering the request successful.

The child closes host services and proposes its result, message-store changes and session update. The parent resolves cancellation against the completion claim, commits the sandbox, then publishes the conversation and result. A missing proposal or unsuccessful checkpoint discards working state. Outstanding parent callbacks must drain before that sandbox can be reused.

Host-tool, provider and external mount effects are outside the filesystem transaction. [Process engine tests](../../tests/engine/test_process_engine.py) cover the worker boundary; [host service tests](../../tests/engine/host_servers_tests/test_host_server_manager.py) cover token lifetimes and callback drain.

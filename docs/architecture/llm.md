# llm — provider backends

`agency/llm/` translates between Agency's model-message representation and provider APIs. It lets the host select a provider independently of the harness's native model protocol.

## Backend selection and translation

[agllm.py](../../agency/llm/agllm.py) defines the backend interface and `agllm.for_config()` selection. Backends consume Agency requests, format provider payloads, dispatch them and convert responses or streaming events back to Agency message blocks. The interface also supplies model lookup, context-limit discovery and generation-parameter handling.

| Source | Provider path |
| --- | --- |
| [openai.py](../../agency/llm/openai.py) | OpenAI-compatible chat completions, including compatible self-hosted endpoints. |
| [openai_responses.py](../../agency/llm/openai_responses.py) | OpenAI Responses API. |
| [anthropic.py](../../agency/llm/anthropic.py) | Anthropic API. |
| [bedrock.py](../../agency/llm/bedrock.py) | AWS model routes selected according to provider and model. |
| [mock.py](../../agency/llm/mock.py) | Replay recorded successful model exchanges with configurable timing, optionally handing off to another backend after the first turns. |

The common representation carries text, tool calls/results, reasoning and metadata blocks. Provider-specific conversion remains in the backend because APIs differ in supported parameters and message semantics. A common interface does not make every model accept every option. A tool result is sent once: plain text as text, and anything else (`raw_content`) with each part converted to the provider's own format. If a provider cannot carry a part in a tool result, such as an image over Chat Completions (which only `provider="litellm"` accepts), the call fails with `UnsupportedContentError` instead of leaving the part out. Which information families may be lost in each direction — the per-dialect preservation policy, shared with the harness adapters — is stated executably in [tests/preservation_policy.py](../../tests/preservation_policy.py) and enforced by the shared contract tests (`tests/llm/test_all_backends_contract.py`, `tests/harness/adapters/test_translation_contract.py`).

## Replay handoff

With `replay_handoff` set, the mock backend replays the first `replay_turns` recorded turns (the whole recording when it is `None`) and then sends every later call to the backend built from `replay_handoff`, an `llmconfig` of its own:

```python
llmconfig(
    provider="mock",
    replay_db_path="logs/agent_alex_0000_data.sqlite3",
    replay_turns=12,
    replay_handoff=llmconfig(provider="anthropic", model="claude-sonnet-5"),
)
```

The run starts from the recorded run's first turns without calling a model for them, so two configurations can be compared from the same prefix, or a run continued with a different model. The handoff can itself be `mock`, which splices two recordings. Each recorded response's metadata block carries one `data` fragment naming its source: `{"replay": {"source": "recording", "turn": i}}` or `{"replay": {"source": "handoff", "model": ...}}`.

Replay stays positional: the Nth call gets the Nth recorded turn whatever was asked, and a re-asked call takes the next one. A replayed turn whose tool results differ from the recorded run's still answers the recorded conversation. With concurrent calls (subagents), exactly `replay_turns` turns are replayed between them, and each call gets the recorded turn its tag names; which call that is depends on arrival order. The replay position belongs to one skill run: each skill run builds its own backend, so a second skill run on the same agent replays the first turns again, as plain replay starts over. The response policy (retries, truncation) is the replay config's. Without `context_limit` on it, the harness is told the handoff backend's window. The harness adapter takes the provider once, when the harness starts, and it is `mock`: calls after the handoff go through the generic translation path, also when the handoff backend is Anthropic or OpenAI Responses, whose native passthrough Claude Code and Codex would otherwise use. `safe_snapshot()` omits `replay_handoff`, so it and its credentials are not in snapshots or checkpoints.

## Connection to execution

The [engine's LLM handler](../../agency/engine/host_servers/llm_handler_server.py) owns host request handling, streaming lifecycle, retries and exchange recording. It calls this package for provider dispatch. The sandbox [harness gateway](harness.md) translates CLI-facing protocols to that host interface; provider credentials remain on the host.

Context-limit discovery first respects an explicit override, then tries provider model information and known limits, finally falling back to configured defaults. The native harness uses this information for its own compaction rather than delegating the agent loop to this package.

[usage_tracker.py](../../agency/llm/usage_tracker.py) tracks newly introduced prompt tokens across matching conversation branches. This separates incremental input from the full prompt size reported on every exchange. Usage accounting and mock replay describe observed model traffic; they do not evaluate task correctness. Provider settings are documented in the [configuration guide](../guides/configuration.md).

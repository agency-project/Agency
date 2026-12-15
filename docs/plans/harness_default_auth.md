# PR #105 · Interactive subscription login and shared translation

**One PR for both CLIs and shared translation.** Include all five translator
commits in [draft PR #105](https://github.com/agency-project/Agency/pull/105)
on `eric/default-auth` → `main`. Keep the five existing commits. The remaining
work is 14 planned commits and one conditional WebSocket commit.

**Instructions for implementing agents — prioritize human reviewability.**
A reviewer should be able to follow a single turn from CLI to provider and
back, see exactly where credentials are handled, and verify each change
without reading the entire PR. Favor the smallest clear change to existing
code. Keep correctness fixes, mechanical moves, and refactors separate.

## User-facing behavior

Run `agency claude` with Claude Pro/Max or `agency codex` with ChatGPT Plus/Pro,
without an Agency API key or a forced model. The original CLI owns sign-in,
refresh, model selection, approvals, and history. Keep all inference turns on
the existing Agency path, including MessageStore patches, usage, and policy
hooks. A direct CLI run is the comparison for each test. No TLS interception,
separate login UI, persistent changes to CLI settings, or silent billing switch.

**Trace one turn.** The adapter checks the local token and separates provider
headers. The translator produces patchable messages. The host applies edits
through MessageStore. Only the originating backend call receives the provider
credentials. The response travels back through the translator, host, and
adapter. The same protocol should produce the same visible blocks on either
auth path.

## Review guide

Use this table in the PR description. As work lands, replace the roadmap
numbers with commit links and add the focused test command and result for
each group. Keep the PR in draft through the final verification.

| Read in order | Question for the reviewer | Start here |
| --- | --- | --- |
| 01–05 · Foundation | How does an unconfigured interactive session choose its provider? | `interactive/entry.py`, `harness/native_auth.py`, `llm/agllm.py` |
| 06–09 · Shared auth | Where does the bearer go, and where is it excluded? | `HostServicesClient` → `LlmHandlerServer` → `native_backend.py` |
| 10 · Claude Code | Does the original CLI keep its login and receive the edited result? | `harness/adapters/claude_code.py` and its tests |
| 11–12 · Codex | Which transports are needed, and do history edits survive? | `harness/adapters/codex.py`, `llm/responses_translator.py` |
| 13–16 · Translator consolidation | Can the same fixtures pass before and after removing duplicate logic? | Read the comparison tests first, then one protocol at a time |
| 17–19 · Verification and docs | Which scenarios were exercised, and what remains unverified? | Session tests, protocol contract, interactive guides, release checklist |

### Rules for every commit

- **One review question per commit.** Use the subjects below. In the body,
  explain the reason, the behavior that changes or stays fixed, and how to
  verify it. Put regression tests beside the change they protect. Each
  commit should build and pass its focused tests on its own.
- **Show the actual difference.** For a behavior change, include a small
  sanitized before/after example or a failing case fixed by the commit.
  For a refactor, run the same fixtures on both sides and remove the
  superseded path in that commit. If a refactor exposes a new bug, isolate
  the fix with a regression test before resuming the refactor.
- **Keep diffs focused.** Avoid unrelated formatting, dependency churn,
  file renames, generated captures, and speculative cleanup. If a move hides
  a behavior change, split the move from the edit within #105. Preserve
  reviewable commit boundaries while the PR is under review.
- **Reduce reviewer work.** Keep one short PR summary with the request flow,
  transport decision, test matrix, and known gaps. Point to the exact commits
  that changed after review. Mark skipped and untested cases explicitly.

### Reuse existing code first

Trace the current caller and its tests before adding an abstraction. Extend
the narrowest existing function that already owns the behavior.

| Need | Reuse |
| --- | --- |
| Provider selection | `llmconfig.provider`, `NATIVE_PROVIDER`, `llm_provider`, and `agllm.for_config()` |
| CLI launch and permission hooks | Each adapter’s `cli_mode_overlay()` and the current settings merge and policy environment |
| Provider credentials | `extract_native_auth_headers()`, `forwardable_headers()`, `native_auth_context`, and the existing attempt checks |
| Host dispatch and cancellation | `stream_response(**dispatch_kwargs)`, `HostServicesClient`, and `LlmHandlerServer` |
| History edits and recording | `MessageStore`, existing staging, materialization, and finalization |
| Protocol conversion | Plain functions in `anthropic_translator.py` and `responses_translator.py` shared by managed and subscription backends |

Keep protocol differences explicit. Avoid a new auth switch, base translator,
registry, plugin framework, universal stream parser, or parallel dispatch
pipeline. Extract a helper only for concrete repeated behavior or a clear
correctness boundary. In its commit, name the callers, explain why existing
helpers fall short, and show which duplication or risk it removes. Keep
provider-specific branches local when a shared helper would need mode flags.

## Scope and sequencing

- Complete shared auth first. Review Claude Code and Codex independently.
  Fix the known behavior gaps in 10 and 12. Lock down that behavior in 13
  before consolidating the translators in 14–16. Run the full integration
  checks on the final code in 17, then finish both documentation commits.
- Keep #105 in draft until both CLIs and the translator work are verified. If a
  CLI is blocked, document the failing scenario. Never silently bypass Agency.
- [PR #114](https://github.com/agency-project/Agency/pull/114) supplies the
  plugin runtime. Exercise the combined code in a disposable worktree. Keep
  #105 buildable on main without importing symbols that only exist in #114.
- Refresh the comparison with main before review. Check the entire diff
  for unrelated changes as well as each commit for a clear purpose.

## PR #105 · Existing commits

| Order | Commit | Already on the draft branch |
| --- | --- | --- |
| 01 | `1897f1b` | Initial validation, routing, CLI selection, and tests |
| 02 | `8f36965` | Reused the provider field and daemon plumbing, removed the separate auth mode |
| 03 | `bf56fb2` | Added header filtering, HTTP backends, factory selection, and mock tests |
| 04 | `7be7584` | Renamed the Anthropic and Responses modules to `*_translator.py` |
| 05 | `c0f8ca5` | Renamed the provider to `harness_default` |

At review, both EC2 and GitHub showed `c0f8ca5` for #105. Its merge base with
`origin/main` was `de44f54`. Main at `2774f71` had five additional commits.
The draft already selects the provider. The daemon-to-host credential path
and the two interactive adapters still need wiring.

## PR #105 · Remaining commits

### 06 · `test(auth): capture pinned CLI gateway behavior`

- [ ] On `agency-x86`, install the missing Codex 0.172.0 with
  `.venv/bin/agency install-harnesses codex`. Claude Code 2.1.311 is installed.
  Turn the Claude loopback experiment below into an opt-in test for both pins.
  Use isolated homes, synthetic credentials, a local mock, and no real accounts in CI.
- [ ] Run the real TUIs. Check signed-out behavior, separate provider and
  Agency headers, model discovery, streaming, multi-turn tools, compaction,
  interruption, and resume. Record only sanitized assertions. Compare Codex
  with WebSockets disabled to direct Codex. Use the result to decide 11b.
- **Pass when** the team knows the required routes, headers, and transports
  for the pinned versions. Resolve any unsupported sign-in behavior before
  relying on it in the adapters.

### 07 · `fix(auth): restrict subscription routing to the intended provider`

- [ ] In `agency/harness/native_auth.py` and `agency/interactive/entry.py`,
  retain `harness_default` only for unconfigured Claude Code and Codex CLI
  launches. Keep the Python default `provider=None`, existing `llm_provider`
  plumbing, and managed validation including `AGENCY_API_KEY_INPUT`.
- [ ] Pin subscription upstreams to Anthropic and first-party ChatGPT Codex.
  Reject conflicting endpoints and redirects. Inject loopback mocks only in
  tests. Fix `CodexNativeRouting` so a missing optional account header never
  selects the API billing endpoint. Leave API-key use on the explicit managed path.
- **Pass when** selection, conflict, profile, endpoint, and missing-account
  tests prove the launch cannot silently change billing or send OAuth elsewhere.

### 08 · `feat(auth): carry request credentials through host dispatch`

- [ ] In `HostServicesClient` and `LlmHandlerServer`, keep the CLI's local
  token, the host attempt token, and provider credentials separate. Validate
  the first two at their own boundaries. Carry only required provider headers
  over the existing Unix socket outside the JSON request. Reuse
  `stream_response(**dispatch_kwargs)`, `extract_native_auth_headers()`, and
  `forwardable_headers()`. Cover sync, streaming, and async streaming calls.
- [ ] Bind `native_auth_context` only around the originating backend call,
  including the explicit stream producer thread. `agprof.spawn_traced()` does
  not copy ordinary context variables. Clear the binding on every exit.
  Preparing a request or running a plugin must not confer subscription access
  on Agency-generated calls. Never read credential files.
- **Pass when** two simultaneous accounts, cancellation, exceptions, and a
  subsequent unauthenticated call show no cross-request credential reuse.
  Scan request bodies, MessageStore, transcripts, errors, logs, and profiler
  output for synthetic secrets. Verify no Agency token reaches the provider.

### 09 · `fix(llm): preserve native model, errors, and response headers`

- [ ] Use the actual per-request model for usage and logging. Accept an
  unknown context limit without inventing a model or overriding CLI defaults.
  Preserve upstream status, safe headers, and error bodies through
  `NativeUpstreamError`, including before the first stream frame. Preserve
  provider usage-limit headers on success. Let the CLI own refresh and retries.
- [ ] Expose one authenticated host helper for the auxiliary method/path
  pairs demonstrated in 06. Narrow the current backend path checks. Keep
  inference on normal dispatch and exclude account/login traffic from recording.
- **Pass when** mock 401, 429, 5xx, partial streams, disconnects, model changes,
  and unsupported routes behave correctly without duplicate inference calls.

### 10 · `feat(claude): route interactive subscription turns through Agency`

- [ ] In `agency/harness/adapters/claude_code.py`, preserve the caller's home,
  merged settings, permission hooks, and CLI arguments. Set the loopback
  `ANTHROPIC_BASE_URL` and add `x-agency-token` through `ANTHROPIC_CUSTOM_HEADERS`.
  Preserve unrelated custom headers and reject conflicting local-token values.
  Do not inject an API key, bearer token, or forced model.
- [ ] Validate the local token and translate Messages with
  `anthropic_translator.request_to_agency()`. Exercise JSON and SSE, provider
  beta/version headers, attribution, token counting, and a real MessageStore
  patch through the daemon and host. Preserve provider metadata on the return
  path. Resolve the observed dropped block fields and inconsistent usage
  accounting in focused tests before claiming parity.
- **Pass when** the Claude mock session goes through Agency end to end,
  changes only the patched content, and preserves tool use and approvals.
  Apply the provider restrictions in the evidence section before release.

### 11 · `feat(codex): route ChatGPT subscription turns through Responses`

- [ ] In `agency/harness/adapters/codex.py`, use per-launch `agency_native`
  overrides, Responses, `requires_openai_auth=true`, and `env_http_headers`
  mapping `x-agency-token` to `AGENCY_PROXY_TOKEN`. Omit `env_key`, the forced
  model, and the synthetic model catalog. Keep native profile and hook trust.
  Follow the [OpenAI gateway guide](https://learn.chatgpt.com/docs/enterprise/connect-to-a-gateway).
- [ ] Use `responses_translator.request_to_agency()` for inference. Start
  with HTTP/SSE and the auxiliary routes proven in 06. Verify the bearer
  and optional account header arrive unchanged at the intended mock upstream.
- **Pass when** model selection, streaming, tool calls, compaction, resume,
  refresh handling, and cancellation match the direct CLI. Record any
  transport-related differences before deciding whether HTTP/SSE is sufficient.

### 11b · Conditional · `feat(codex): support persistent Responses WebSockets`

Skip this commit if 06 and 11 demonstrate full required behavior over HTTP/SSE.
If a required feature depends on WebSockets, include it in #105.

- [ ] Extend `_AttemptFenceMiddleware` to authenticate WebSockets and release
  leases on close. Bridge `/v1/responses` to `/llm/ws/responses`. Reuse staging,
  patching, usage, and finalization once per turn. Never replay stale provider
  state when an earlier message has changed.
- **Pass when** multi-turn continuation, a history edit, cancellation, reconnect,
  expired attempts, and shutdown work without bypassing the host pipeline.

### 12 · `fix(responses): honor tool history patches and edited replies`

- [ ] In `responses_translator.py`, pair calls and outputs by ID as patchable
  `tool_use` and `tool_result` blocks. Preserve custom tools, string and structured
  results, IDs, unknown fields, and ordering. Require an unchanged round trip
  when no pass runs.
- [ ] In `codex.py`, replay cached `native_responses.response` or `.events` only
  when the visible blocks are unchanged. Rebuild mutated output from the final
  blocks while preserving protocol IDs, usage, and status.
- **Pass when** edits, deletions, and replacements reach the outgoing request
  and CLI on every enabled transport. Add regression cases for managed Responses.

### 13 · `test(llm): compare SDK and raw protocol fixtures`

- [ ] Extend existing Anthropic and Responses tests with small, equivalent
  SDK and raw inputs. Reuse the 10 and 12 regression cases. Include extra
  provider fields, zero usage updates, structured tools, and edited messages.
- [ ] Compare visible blocks, usage, control fields, errors, and reconstructed
  requests. Document intentional transport differences in the assertions.
  Keep this commit test-only and avoid a new fixture framework.
- **Pass when** the comparison tests pass before the refactor and can be
  rerun unchanged after 14–16.

### 14 · `refactor(anthropic): share response and stream translation`

- [ ] Normalize SDK objects at the boundary in `agency/llm/anthropic.py`.
  Reuse the existing translator functions for dictionaries and share the
  field-preserving block conversion, usage accounting, streaming state, and
  metadata handling in `anthropic_translator.py`. Remove redundant conversion
  logic from the backend. Keep SDK client settings and retries in the backend.
- **Pass when** 13 stays green for both paths, including signed thinking,
  citations, partial tool calls, unknown events, and usage. Show the functions
  removed and the remaining call sites in the commit body.

### 15 · `refactor(responses): share result and stream translation`

- [ ] Reuse `responses_translator.native_result_to_agency()`. Consolidate the
  duplicated terminal-event handling from `openai_responses.py` and
  `native_backend.py` in the existing Responses translator. Preserve the
  patch and replay decisions from 12. Keep the change local to Responses.
- **Pass when** both paths preserve response IDs, usage, failure state,
  edited output, and unchanged event replay on the fixtures from 13.

### 16 · `refactor(llm): separate transport from translation`

- [ ] Keep HTTP client ownership, connection cleanup, and SSE framing with
  the backends. Move `AnthropicRawSseStream` beside the existing raw stream
  handling in `native_backend.py`. Keep protocol event interpretation in the
  translators and SDK argument packing at the SDK boundary. Share only
  framing code with identical behavior on both protocols.
- **Pass when** the comparison suite still passes, including multiline events,
  final frames without a trailing blank line, errors, cancellation, and
  repeated close. Review this diff separately from the semantic fixes above.

### 17 · `test(interactive): verify both subscription paths and managed regressions`

- [ ] Exercise both adapters through the real daemon, host, and mock providers.
  Check original and patched hashes, upstream payload, authoritative CLI output,
  usage, and one recorded exchange per turn. Cover tool allow/deny, Ctrl-C,
  Ctrl-Z and resume, SIGTERM, session cleanup, and concurrent sessions.
- [ ] Extend the interactive, host server, host client, and LLM tests. Register
  new harness tests in `tests/ci_shards.py`. Run the focused suites, field
  preservation checks, and normal CI. Keep real account tests opt-in.
- **Pass when** both default paths and existing managed configurations pass
  with no credentials in artifacts. Run the separate #114 comparison below.

### 18 · `docs(harness): describe the protocol contract`

- [ ] Add a short section to the existing runtime guide tracing one request
  through translation, patching, reconstruction, dispatch, and response or
  stream conversion. Link to the real functions and tests. Identify which
  values stay outside the recorded request.
- **Pass when** a contributor can see how a future adapter reuses an existing
  protocol translator without introducing another auth mode or pipeline.

### 19 · `docs(interactive): document subscription defaults and verified limits`

- [ ] Update `docs/guides/interactive-quickstart.md` and
  `docs/guides/interactive-runtime.md` with the two commands, sign-in and refresh,
  managed overrides, billing selection, unsupported combinations, and troubleshooting.
- **Pass when** the PR description includes the actual transport decision,
  test evidence by plan, remaining limitations, and the release checklist below.

## Before marking #105 ready

- [ ] All five translator and protocol documentation commits (13–16 and 18)
  are included in #105. Record the evidence for including or skipping 11b.
- [ ] The PR description links the review groups above to commits and tests.
  Review the cumulative diff for redundant implementations, explain any new
  abstraction, and remove unrelated changes before requesting review.

| Check | Evidence required |
| --- | --- |
| Real CLI behavior | For Claude Pro/Max and ChatGPT Plus/Pro, compare the direct and wrapped CLI in a real EC2 TTY. Record each tier as passed, failed, or untested. Verify sign-in, restart, account and billing source, refresh, model change, streaming, MCP, tool approvals, compaction, resume, and interruption. |
| Agency behavior | Verify a real patch reaches each mock provider and final output reaches the CLI. Run mixed managed/subscription sessions. Check cancellation, cleanup, and secret isolation. |
| Optimization compatibility | Combine #105 with #114 in a disposable worktree. Run Cross-tool Pointers, Context GC, Subtask Compaction, and Tool Call Batching alone and together on both protocols. Check metadata-assisted search separately. Record both SHAs and any failures. Do not claim full plugin parity from standalone main tests. |
| Provider boundaries | Keep sign-in in the original CLI. No service-operated relay of user credentials or extra Agency calls billed to a subscription. Resolve any uncertainty about distribution and prompt rewriting before offering the integration to others. |

## Evidence from agency-x86

### Claude Code routing and policy finding

**Routing works locally.** On `agency-x86`, Claude Code 2.1.311 ran in a PTY
with isolated temporary homes and synthetic saved Pro and Max logins. With
`ANTHROPIC_BASE_URL` set to loopback and `ANTHROPIC_CUSTOM_HEADERS` adding
`x-agency-token`, both sent streaming Messages requests with the original
bearer, the OAuth beta capability, the version header, and the local token.
Both rendered the mock reply. The signed-out print-mode control sent no
Messages request and requested login.

A temporary test harness passed those TUI requests through the branch's
`anthropic_translator`, `MessageStore`, and `native_backend` into an HTTPX mock.
A text patch reached the mock. Neither token appeared in the translated
request. The provider bearer was restored, the local token was absent, and
the beta, version, system content, and query were preserved in these samples.
The mock streamed a reply that the backend decoded. This isolated test
bypassed the daemon and host server. Real login, refresh, upstream acceptance,
billing, and complete optimization parity remain unverified.

**Permission depends on who operates the gateway and what it does.**
Anthropic's [subscription gateway documentation](https://code.claude.com/docs/en/llm-gateway#subscriptions-and-gateways)
and [gateway protocol](https://code.claude.com/docs/en/llm-gateway-protocol#request-headers)
explicitly cover forwarding a saved Claude Code login to Anthropic.
Its [credential rules](https://code.claude.com/docs/en/legal-and-compliance#authentication-and-credential-use)
also prohibit third-party developers from handling users' Claude.ai tokens
or routing subscription requests on their behalf. A gateway run locally by
the user for their own CLI is the closest match to the documented flow.
The docs do not expressly approve Agency's third-party prompt rewriting.
Obtain clarification before offering this as a subscription relay for others.
Keep the developer or hosted service out of the credential path. Memory-only
handling alone does not settle permission.

Do not use the bearer for Agency-originated model calls. The
[Consumer Terms, section 3](https://www.anthropic.com/legal/consumer-terms)
restrict automated access outside expressly permitted uses. At `2ace230`
the cost plugins have no production calls to `call_model()` or
`dispatch_internal()`. Subtask compaction builds its own summary and batching
patches the first user message. Verify these passes without credential inheritance.

### Baseline and known gaps

On EC2 the focused baseline was **752 passed, 1 skipped**. The optional local
Anthropic smoke capture was absent. Reproduce from the feature checkout with

```sh
.venv/bin/python -m pytest -q -rs \
  tests/interactive/test_entry.py tests/harness/test_native_auth.py \
  tests/llm/test_native_backend.py tests/llm/test_responses_native.py \
  tests/llm/test_anthropic_native_request.py tests/llm/test_anthropic_response_native.py \
  tests/llm/test_all_backends_contract.py
```

A separate Anthropic review ran 378 tests successfully with the same optional
capture skipped. Synthetic comparisons found two gaps. A text block's extra
provider field survived SDK reconstruction and disappeared from native output.
A stream reporting 12 input tokens followed by a zero update produced 12 on
the SDK path and 0 on the native path. Cover both in 10 and retain the
fixtures in 13. These overlapping suites do not establish live subscription
support. No live subscription was exercised during the review.

Historical references include `61fa8f7` (Claude TLS experiment), `0cd095c` (Codex HTTP),
`5294be8` (WebSockets), `8f1bed3` (session cleanup), and `12f8559` (CI).
Reuse relevant assertions. Leave the historical TLS proxy out of #105.

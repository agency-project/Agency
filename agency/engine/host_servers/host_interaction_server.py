"""Host interaction server routes used during a sandbox harness attempt."""

from __future__ import annotations

import hmac
import re
import threading
import time
import uuid
from collections import OrderedDict
from typing import TYPE_CHECKING, Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from ...harness._syscall_event import agsyscallevent
from ...harness.daemon_exec import EXEC_TOKEN_HEADER, SANDBOX_EXEC_EVENT_TYPE
from ...observability.profiler import agprof
from ...orchestrator.agresources import GpuWaitCancelled
from ...sandbox.gpu_scope import hidden_gpu_device_paths

# Slack absorbed by translating a reporter's wall-clock timestamp into this
# host's own perf_counter_ns domain (see _wall_clock_to_perf_ns) -- generous
# enough for typical wall-clock sync and the jitter between two independent
# host-local conversions, not a negotiated per-caller value.
_CLOCK_SLACK_NS = 5_000_000

if TYPE_CHECKING:
    from ...observability.agdatalogger import agDataLogger
    from ...agskill import agskill
    from ...plugin_infra.runtime import PluginRuntime
    from ...sandbox.agsandbox import agSandbox

# execve/execveat are the only syscalls a pending GPU reservation needs to
# gate on (see _HostSyscallPolicy._ALWAYS_SYNCHRONOUS in harness/daemon.py,
# which forces exactly these two past the short-circuit so this class's
# check_syscall() is actually consulted synchronously for them).
_GPU_GATED_SYSCALLS = frozenset({"execve", "execveat"})

# Recent syscall admissions kept by idempotency key, so a daemon that retries
# an admission whose response was lost gets the original decision back.
_ADMISSION_CACHE_LIMIT = 4096

# A call id the daemon chose for a syscall it admits in the background; anything else is ignored.
_CALLER_CHOSEN_CALL_ID = re.compile(r"[0-9a-f]{32}")

# Recent exec ids kept, so a report the daemon sent twice is recorded once.
_EXEC_REPORT_CACHE_LIMIT = 4096
# The fields of an exec report that reach the data log, with the type each must have.
_EXEC_REPORT_FIELDS = {
    "exec_id": str,
    "command": str,
    "command_total_bytes": int,
    "workdir": str,
    "shell": str,
    "returncode": int,
    "started_at": (int, float),
    "duration_s": (int, float),
    "transport": str,
    "stdin_bytes": int,
    "timeout_s": (int, float, type(None)),
    "output": str,
    "output_total_bytes": int,
    "output_truncated_bytes": int,
}
_EXEC_REPORT_TEXT_LIMIT = 4 * 1024 * 1024


def _exec_report_problem(report: dict) -> "str | None":
    for key, expected in _EXEC_REPORT_FIELDS.items():
        value = report.get(key)
        if isinstance(value, bool) or not isinstance(value, expected):
            return f"{key} is missing or has the wrong type"
        if isinstance(value, str) and len(value) > _EXEC_REPORT_TEXT_LIMIT:
            return f"{key} is too long"
    return None


class _SyscallAdmission:
    __slots__ = ("done", "result")

    def __init__(self) -> None:
        self.done = threading.Event()
        self.result: "dict | None" = None


class HostInteractionServer:
    def __init__(
        self,
        skill: "agskill",
        data_logger: "agDataLogger",
        agname: str,
        *,
        sandbox: "agSandbox | None" = None,
        is_cancelled: "Callable[[], bool] | None" = None,
        parent_context=None,
        profile_attributes: dict | None = None,
        plugin_runtime: "PluginRuntime | None" = None,
    ) -> None:
        # Plugin hooks run where a tool call is admitted and completed and where an exec is
        # admitted; None runs none.
        self._plugin_runtime = plugin_runtime
        self._profile_context = parent_context
        self._profile_attributes = dict(profile_attributes or {})
        self._profile_attributes["agency.agent_id"] = str(agname)
        self._policy = skill.policy
        self._data_logger = data_logger
        self._agname = agname  # for _record_admission's term_message tag
        self._sandbox = sandbox
        # Bound by HostServerManager to the exact orchestrator request.  The
        # sandbox never supplies an invocation id and therefore cannot target
        # another request's cancellation state.
        self._is_cancelled = is_cancelled if is_cancelled is not None else (lambda: False)
        # Correlates an admission decision with its later completion report,
        # across the tool/syscall admission <-> completion round trip (which
        # may cross the daemon<->host UDS bridge, or an external harness's
        # own PreToolUse/PostToolUse hook subprocess). Value: (kind, name,
        # attributes, start_ts). Only admitted (allowed) calls are stashed --
        # a denied call never really runs, so it has nothing to complete.
        self._pending_calls: "dict[str, tuple]" = {}
        self._pending_calls_lock = threading.Lock()
        self._active_session_id: str | None = None
        self._session_lock = threading.Lock()
        self._syscall_admissions: "OrderedDict[str, _SyscallAdmission]" = OrderedDict()
        self._syscall_admissions_lock = threading.Lock()
        # Set by record_event() whenever a "harness_bootstrap_progress" event
        # arrives -- ensure_harness_daemon()'s readiness wait reads this to
        # reset its own deadline on every fresh ping, rather than needing the
        # daemon's own /health to come up before the host can tell bootstrap
        # is still making progress (vs. genuinely hung).
        self.last_bootstrap_ping_ts: "float | None" = None
        # The stage text of a bootstrap ping reporting ok=False; the launcher's wait raises on it at once.
        self.bootstrap_failure: "str | None" = None
        # The tokens the harness daemon authenticates its exec reports with, and the exec ids
        # already recorded.
        self._exec_tokens: "set[str]" = set()
        self._recorded_exec_ids: "OrderedDict[str, None]" = OrderedDict()
        self._exec_reports_lock = threading.Lock()
        # Spans a caller opened via record_span(span_id=..., end_ts=None) and
        # has not yet closed. Generic -- any reporter (this class's own
        # admission/completion boundaries, or a harness reporting its own
        # internal spans) can open/close/nest through the same dict.
        self._open_spans: "dict[str, object]" = {}
        self._profile_pid = -2 - agprof.next_index("remote-profile")

    def check_tool(self, tool_name: str, tool_input: dict) -> "tuple[bool, str | None]":
        """Pure policy check -- does not acquire a reserved GPU."""
        if self._is_cancelled():
            return False, "agent invocation stopped"
        hook = (self._policy.tool_hooks or {}).get(tool_name)
        if hook is None:
            return not self._policy.default_to_deny, None
        try:
            result = hook(tool_input)
        except Exception as exc:
            return False, f"hook raised: {exc}"
        return result if isinstance(result, tuple) else (result, None)

    def check_syscall(
        self, syscall: "agsyscallevent", *, hold: bool = False
    ) -> "tuple[bool, str | None, dict[str, str] | None, str | None, list[str] | None]":
        """Returns (allowed, reason, env_overrides, gpu_state, hidden_devices).

        *hold* says the daemon holds the syscall until this answer arrives, so a plugin's
        admission hook may deny it. For any other syscall the daemon lets the call run before
        asking, and the plugin admission hooks are not asked.

        *gpu_state* is "granted" or "pending". *hidden_devices* lists the GPU device nodes
        the exec must not see (the nodes of every GPU not leased to it); None when the exec
        is not GPU-scoped."""
        if self._is_cancelled():
            return False, "agent invocation stopped", None, None, None
        hook = (self._policy.syscall_hooks or {}).get(syscall.syscall)
        if hook is None:
            allowed, reason = not self._policy.default_to_deny, None
        else:
            try:
                result = hook(syscall)
            except Exception as exc:
                result = (False, f"hook raised: {exc}")
            allowed, reason = result if isinstance(result, tuple) else (result, None)
        env_overrides = None
        gpu_state = None
        hidden_devices = None
        sandbox = self._sandbox
        if allowed and hold and self._plugin_runtime is not None:
            allowed, reason = self._plugin_runtime.check_syscall_admission(syscall)
        if allowed and self._plugin_runtime is not None:
            env_overrides = self._plugin_runtime.apply_sandbox_exec(syscall)
        if allowed and syscall.syscall in _GPU_GATED_SYSCALLS and sandbox is not None:
            reserved = sandbox._virtual_gpu_count_requested > 0
            gpu_ids = (
                sandbox.acquire_real_gpus_for(str(syscall.pid), block=False)
                if reserved
                else sandbox.current_real_gpu_ids()
            )
            if reserved and gpu_ids is None:
                gpu_state = "pending"
            elif gpu_ids is not None:
                gpu_state = "granted" if reserved else None
                hidden_devices = hidden_gpu_device_paths(gpu_ids)
        return allowed, reason, env_overrides, gpu_state, hidden_devices

    def wait_for_gpus(self, pid: int) -> "list[str] | None":
        """Block until the sandbox holds a GPU lease for *pid*, then return the device nodes
        the exec must not see; None if the agent was cancelled."""
        try:
            gpu_ids = self._sandbox.acquire_real_gpus_for(
                str(pid), block=True, is_cancelled=self._is_cancelled
            )
        except GpuWaitCancelled:
            return None
        return hidden_gpu_device_paths(gpu_ids)

    def gpu_holder_exit(self, pid: int) -> None:
        if self._sandbox is not None:
            self._sandbox.release_real_gpu_holder(str(pid))

    _ADMISSION_LABEL = {"tool": "TOOL   ", "syscall": "SYSCALL"}

    def _record_admission(
        self,
        kind: str,
        name: str,
        attributes: dict,
        allowed: bool,
        reason: "str | None" = None,
        call_id: "str | None" = None,
    ) -> str:
        call_id = call_id or uuid.uuid4().hex
        self.record_event(
            f"{kind}_call",
            {
                **attributes,
                "call_id": call_id,
                "allowed": allowed,
                **({"reason": reason} if reason is not None else {}),
            },
        )
        label = self._ADMISSION_LABEL[kind]
        if kind == "tool":
            args_text = repr(attributes["arguments"])
            if attributes.get("gpu_ids"):
                args_text = f"{args_text}  gpu={attributes['gpu_ids']}"
        elif attributes.get("address") is not None:
            args_text = f"{attributes['address']}:{attributes.get('port')}"
        else:
            args_text = repr(attributes["argv"] or attributes["path"])
        if attributes.get("program"):
            args_text = f"{args_text}  program={attributes['program']}"
        if attributes.get("env_overrides"):
            args_text = f"{args_text}  env_overrides={attributes['env_overrides']}"
        args_suffix = f"  args={args_text}"
        if allowed:
            term_message = f"[{self._agname}] {label} ▶  {name}{args_suffix}"
        else:
            term_message = (
                f"[{self._agname}] {label} ✗  {name}{args_suffix}  "
                f"DENIED: {reason or 'no reason given'}"
            )
        self.record_event(
            "agent_state",
            {"state": f"running_{kind}" if allowed else f"{kind}_denied", kind: name},
            update_latest_snapshot=True,
            term_message=term_message,
            print_to_terminal=False,
            flush=True,
        )
        if allowed:
            with self._pending_calls_lock:
                started = time.time_ns()
                profile_span = agprof.start_external_span(
                    f"{kind}:{name}",
                    start_perf_ns=time.perf_counter_ns(),
                    start_wall_ns=started,
                    metadata={
                        **self._profile_attributes,
                        "call_id": call_id,
                        "model_tool_call_id": attributes.get("model_tool_call_id"),
                        **{
                            key: attributes[key]
                            for key in (
                                "tool_batch_id",
                                "preceding_tool_call_id",
                                "preceding_model_tool_call_id",
                            )
                            if attributes.get(key) is not None
                        },
                        "timing": "hook_boundary",
                        "provenance": "host_observed",
                        **(
                            agprof.detail_metadata("tool.arguments", attributes.get("arguments"))
                            if kind == "tool"
                            else {}
                        ),
                    },
                    parent_context=self.current_open_context(),
                )
                self._pending_calls[call_id] = (kind, name, attributes, started / 1e9, profile_span)
        return call_id

    def _record_completion(self, kind: str, call_id: str, extra: dict) -> None:
        with self._pending_calls_lock:
            pending = self._pending_calls.get(call_id)
            if pending is not None and pending[0] == kind:
                self._pending_calls.pop(call_id)
            else:
                pending = None
        if pending is None:
            # Unknown, already-completed, or never-admitted (denied) call --
            # a no-op, not an error: callers report completion best-effort
            # and shouldn't have to track admission outcomes themselves.
            return
        _kind, name, attributes, start_ts, profile_span = pending
        end_perf_ns, end_wall_ns = time.perf_counter_ns(), time.time_ns()
        end_ts = end_wall_ns / 1e9
        outcome = "failure" if extra.get("error") is not None else "success"
        if kind == "syscall" and extra.get("return_value") is None and extra.get("error") is None:
            outcome = "unknown"
        timing = "hook_boundary"
        duration_ns = extra.get("duration_ns")
        overrides = {}
        if duration_ns is not None:
            started_wall_ns = extra.get("started_wall_ns")
            measured_start = (
                self._wall_clock_to_perf_ns(started_wall_ns / 1e9)[0]
                if isinstance(started_wall_ns, int)
                else None
            )
            if (
                isinstance(duration_ns, int)
                and not isinstance(duration_ns, bool)
                and duration_ns >= 0
                and measured_start is not None
                and profile_span is not None
                and measured_start >= profile_span._t0 - _CLOCK_SLACK_NS
                and measured_start + duration_ns <= end_perf_ns + _CLOCK_SLACK_NS
            ):
                timing = "exact"
                measured_end = measured_start + duration_ns
                measured_wall = end_wall_ns + measured_end - end_perf_ns
                end_perf_ns, end_wall_ns = measured_end, measured_wall
                overrides = {
                    "start_perf_ns": measured_start,
                    "start_wall_ns": measured_wall - duration_ns,
                }
                start_ts, end_ts = (measured_wall - duration_ns) / 1e9, measured_wall / 1e9
            else:
                agprof.telemetry_error("invalid_tool_durations")
        if profile_span is not None:
            profile_span.end(
                end_perf_ns=end_perf_ns,
                end_wall_ns=end_wall_ns,
                metadata={
                    "outcome": outcome,
                    "timing": timing,
                    "provenance": "container_asserted" if timing == "exact" else "host_observed",
                    "clock_uncertainty_ns": _CLOCK_SLACK_NS if timing == "exact" else 0,
                    **(
                        {
                            **agprof.detail_metadata("tool.result", extra.get("result")),
                            **agprof.detail_metadata("tool.error", extra.get("error")),
                        }
                        if kind == "tool"
                        else {}
                    ),
                },
                **overrides,
            )
        term_message = None
        if kind == "tool":
            mark = {"success": "✓", "failure": "✗", "unknown": "?"}[outcome]
            result_text = repr(extra["error"] if outcome == "failure" else extra.get("result"))
            term_message = (
                f"[{self._agname}] {self._ADMISSION_LABEL[kind]} {mark}  {name}  ={result_text}"
            )
        self.record_event(
            f"{kind}_result",
            {**attributes, **extra, "call_id": call_id},
            term_message=term_message,
            print_to_terminal=False,
            flush=kind == "tool",
        )
        self.record_span(
            f"{kind}:{name}",
            start_ts,
            end_ts,
            {**attributes, "call_id": call_id, "outcome": outcome, "timing": timing},
        )
        if kind == "tool" and self._plugin_runtime is not None:
            self._plugin_runtime.tool_call_completed(name, call_id, outcome, end_ts - start_ts)
        if kind == "syscall" and self._plugin_runtime is not None:
            self._plugin_runtime.syscall_call_completed(
                name,
                call_id,
                outcome,
                attributes,
                return_value=extra.get("return_value"),
                error=extra.get("error"),
            )

    def finalize_profile(self) -> None:
        """Retired attempts cannot finish later; retain unmatched starts explicitly."""
        with self._pending_calls_lock:
            pending = list(self._pending_calls.values())
            self._pending_calls.clear()
        for span in self._open_spans.values():
            agprof.interrupt_external_span(span)
        self._open_spans.clear()
        for _kind, _name, _attrs, _start, span in pending:
            agprof.interrupt_external_span(span)
        if pending:
            agprof.telemetry_error("unmatched_completions", len(pending))

    @staticmethod
    def _wall_clock_to_perf_ns(wall_ts: float) -> "tuple[int, int]":
        """Approximate this host's own perf_counter_ns for a wall-clock
        timestamp reported by anyone (this process included), using this
        host's own simultaneous clock readings."""
        now_perf_ns = time.perf_counter_ns()
        now_wall_ns = time.time_ns()
        target_wall_ns = int(wall_ts * 1e9)
        return now_perf_ns + (target_wall_ns - now_wall_ns), target_wall_ns

    def current_open_context(self):
        """Context of the most recently opened, still-open reported span, if
        any -- otherwise the request-level fallback."""
        if self._open_spans:
            return next(reversed(self._open_spans.values())).context()
        return self._profile_context

    def profile_settings(self) -> dict:
        """Whether profiling is on, and automatic-function-sampling settings."""
        settings = agprof._auto_settings
        harness = self._profile_attributes.get("harness")
        if harness in agprof._engine_coverage:
            agprof._engine_coverage[harness]["automatic_functions"] = (
                "host_and_remote_python" if settings else "disabled"
            )
            agprof._engine_coverage[harness]["retries"] = "container_reported"
        return {
            "enabled": agprof.enabled(),
            "automatic": None
            if settings is None
            else {
                key: settings[key]
                for key in ("min_duration_ms", "max_depth", "max_events", "include_dependencies")
            },
        }

    def record_samples(self, samples: "list[dict]") -> dict:
        """Ingest a batch of already-measured function-call samples."""
        if not isinstance(samples, list) or len(samples) > 128:
            return {"ok": False, "error": "sample batch exceeds 128 events"}
        harness = self._profile_attributes.get("harness") or "remote"
        rejected = agprof.ingest_auto_samples(
            self._profile_pid,
            samples,
            thread_label=f"{harness} thread",
            metadata={
                **self._profile_attributes,
                "agency.execution_side": "sandbox",
                "agency.reporter_id": self._profile_pid,
            },
        )
        return {"ok": rejected == 0, "rejected": rejected}

    def record_harness_session(
        self, session_id: "str | None", *, source: "str | None" = None
    ) -> None:
        """Record transitions in order, including a return to an earlier session."""
        if not isinstance(session_id, str) or not session_id.strip():
            return
        with self._session_lock:
            if session_id == self._active_session_id:
                return
            self._data_logger.record_event(
                "harness_session_bound",
                {"session_id": session_id, **({"source": source} if source else {})},
                update_latest_snapshot=True,
            )
            self._active_session_id = session_id

    def admit_tool_call(
        self,
        tool_name: str,
        tool_input: dict,
        annotation: dict | None = None,
        model_tool_call_id: str | None = None,
        session_id: str | None = None,
    ) -> dict:
        """Admission + telemetry entry point for a tool call."""
        self.record_harness_session(session_id, source="PreToolUse")
        allowed, reason = self.check_tool(tool_name, tool_input)
        runtime = self._plugin_runtime
        if allowed and runtime is not None:
            # The permission policy decides first; plugins can only narrow its answer.
            allowed, reason = runtime.check_tool_admission(
                tool_name,
                tool_input,
                annotation if isinstance(annotation, dict) else None,
                model_tool_call_id,
            )
        sandbox = self._sandbox
        call_id = uuid.uuid4().hex
        gpu_ids = sandbox.current_real_gpu_ids() if sandbox is not None else None
        identity = model_tool_call_id or (
            annotation.get("model_tool_call_id") if isinstance(annotation, dict) else None
        )
        identity = identity if isinstance(identity, str) and identity else None
        serial_evidence = {
            key: annotation[key]
            for key in ("tool_batch_id", "preceding_tool_call_id", "preceding_model_tool_call_id")
            if isinstance(annotation, dict)
            and isinstance(annotation.get(key), str)
            and 0 < len(annotation[key]) <= 256
        }
        call_id = self._record_admission(
            "tool",
            tool_name,
            {
                "tool": tool_name,
                "arguments": tool_input,
                "gpu_ids": gpu_ids,
                **({"model_tool_call_id": identity} if identity else {}),
                **serial_evidence,
                **({"annotation": annotation} if isinstance(annotation, dict) else {}),
            },
            allowed,
            reason,
            call_id=call_id,
        )
        if allowed and runtime is not None:
            runtime.tool_call_admitted(tool_name, call_id, identity)
        return {"allowed": allowed, "reason": reason, "call_id": call_id}

    def complete_tool_call(
        self,
        call_id: str,
        result: object = None,
        error: "str | None" = None,
        duration_ns: int | None = None,
        started_wall_ns: int | None = None,
    ) -> None:
        self._record_completion(
            "tool",
            call_id,
            {
                "result": result,
                "error": error,
                **({"duration_ns": duration_ns} if duration_ns is not None else {}),
                **({"started_wall_ns": started_wall_ns} if started_wall_ns is not None else {}),
            },
        )

    def admit_syscall(
        self,
        syscall: "agsyscallevent",
        idempotency_key: "str | None" = None,
        call_id: "str | None" = None,
    ) -> dict:
        """Admission + telemetry entry point for a syscall.

        Calls sharing an *idempotency_key* are one admission: a repeat returns
        the first call's decision instead of admitting (and, for an exec,
        leasing GPUs) a second time. A well-formed *call_id* from the caller is
        kept, so the caller can report the syscall's completion under it."""
        if not (isinstance(call_id, str) and _CALLER_CHOSEN_CALL_ID.fullmatch(call_id)):
            call_id = None
        if idempotency_key is None:
            return self._admit_syscall(syscall, call_id)
        with self._syscall_admissions_lock:
            admission = self._syscall_admissions.get(idempotency_key)
            first = admission is None
            if first:
                admission = _SyscallAdmission()
                self._syscall_admissions[idempotency_key] = admission
                while len(self._syscall_admissions) > _ADMISSION_CACHE_LIMIT:
                    oldest = next(iter(self._syscall_admissions))
                    if not self._syscall_admissions[oldest].done.is_set():
                        break
                    del self._syscall_admissions[oldest]
        if first:
            try:
                admission.result = self._admit_syscall(syscall, call_id, hold=True)
            except BaseException:
                with self._syscall_admissions_lock:
                    self._syscall_admissions.pop(idempotency_key, None)
                raise
            finally:
                admission.done.set()
        else:
            admission.done.wait()
            if admission.result is None:
                raise RuntimeError("the first attempt at this syscall admission failed")
        return dict(admission.result)

    def _admit_syscall(
        self, syscall: "agsyscallevent", call_id: "str | None" = None, *, hold: bool = False
    ) -> dict:
        allowed, reason, env_overrides, gpu_state, hidden_devices = self.check_syscall(
            syscall, hold=hold
        )
        attributes = {
            "syscall": syscall.syscall,
            "pid": syscall.pid,
            "path": syscall.path,
            "argv": syscall.argv,
            "program": syscall.program,
            "address": syscall.address,
            "port": syscall.port,
            "env_overrides": env_overrides,
            "hidden_gpu_devices": hidden_devices,
        }
        call_id = self._record_admission(
            "syscall", syscall.syscall, attributes, allowed, reason, call_id=call_id
        )
        if allowed and self._plugin_runtime is not None:
            self._plugin_runtime.syscall_call_admitted(syscall.syscall, call_id, attributes)
        return {
            "allowed": allowed,
            "reason": reason,
            "call_id": call_id,
            "env_overrides": env_overrides,
            "gpu_state": gpu_state,
            "hidden_devices": hidden_devices,
        }

    def complete_syscall(
        self, call_id: str, return_value: "int | None" = None, error: "str | None" = None
    ) -> None:
        self._record_completion("syscall", call_id, {"return_value": return_value, "error": error})

    def register_exec_token(self, token: str) -> None:
        """Accept exec reports carrying *token* (the harness daemon's)."""
        with self._exec_reports_lock:
            self._exec_tokens.add(token)

    def exec_token_matches(self, candidate: "str | None") -> bool:
        if not isinstance(candidate, str) or not candidate:
            return False
        try:
            encoded = candidate.encode()
        except UnicodeEncodeError:
            return False
        with self._exec_reports_lock:
            return any(hmac.compare_digest(token.encode(), encoded) for token in self._exec_tokens)

    def record_sandbox_exec(self, report: dict) -> bool:
        """Write the harness daemon's report of one command to the data log; False when that
        command was recorded already."""
        with self._exec_reports_lock:
            if report["exec_id"] in self._recorded_exec_ids:
                return False
            self._recorded_exec_ids[report["exec_id"]] = None
            while len(self._recorded_exec_ids) > _EXEC_REPORT_CACHE_LIMIT:
                self._recorded_exec_ids.popitem(last=False)
        self.record_event(
            SANDBOX_EXEC_EVENT_TYPE,
            {key: report[key] for key in _EXEC_REPORT_FIELDS},
            print_to_terminal=False,
        )
        return True

    def record_event(
        self,
        type: str,
        payload: dict,
        call_label: "str | None" = None,
        update_latest_snapshot: bool = False,
        term_message: "str | None" = None,
        print_to_terminal: bool = True,
        flush: bool = False,
    ) -> None:
        if type == "harness_bootstrap_progress":
            self.last_bootstrap_ping_ts = time.monotonic()
            if payload.get("ok") is False:
                self.bootstrap_failure = str(payload.get("stage"))
        self._data_logger.record_event(
            type,
            {
                **payload,
                **(
                    {"request_id": self._profile_attributes["request_id"]}
                    if self._profile_attributes.get("request_id")
                    else {}
                ),
            },
            call_label=call_label,
            update_latest_snapshot=update_latest_snapshot,
            term_message=term_message,
            print_to_terminal=print_to_terminal,
            flush=flush,
        )

    def record_span(
        self,
        name: str,
        start_ts: "float | None",
        end_ts: "float | None",
        attributes: dict,
        cpu_ms: "float | None" = None,
        runqueue_ms: "float | None" = None,
        blocked_ms: "float | None" = None,
        parent: "str | None" = None,
        call_label: "str | None" = None,
        span_id: "str | None" = None,
    ) -> None:
        """Log one flat historical span row -- and, when *span_id* is given,
        also fold it into the live profiler trace with correct nesting."""
        if span_id is not None:
            opened = self._open_spans.pop(span_id, None)
            if opened is None and start_ts is not None and len(self._open_spans) < 1024:
                parent_span = self._open_spans.get(parent)
                start_perf_ns, start_wall_ns = self._wall_clock_to_perf_ns(start_ts)
                opened = agprof.start_external_span(
                    name,
                    start_perf_ns=start_perf_ns,
                    start_wall_ns=start_wall_ns,
                    parent_context=(
                        parent_span.context() if parent_span is not None else self._profile_context
                    ),
                    metadata={
                        **attributes,
                        **self._profile_attributes,
                        "agency.execution_side": "sandbox",
                        "agency.reporter_id": self._profile_pid,
                    },
                )
            if end_ts is None:
                if opened is not None:
                    self._open_spans[span_id] = opened
                return
            if start_ts is None and opened is not None:
                start_ts = opened._wall0 / 1e9
            if opened is not None:
                end_perf_ns, end_wall_ns = self._wall_clock_to_perf_ns(end_ts)
                opened.end(
                    end_perf_ns=end_perf_ns, end_wall_ns=end_wall_ns, metadata=dict(attributes)
                )
        self._data_logger.record_span(
            name,
            start_ts,
            end_ts,
            attributes,
            cpu_ms=cpu_ms,
            runqueue_ms=runqueue_ms,
            blocked_ms=blocked_ms,
            parent=parent,
            call_label=call_label,
        )

    def build_app(self) -> FastAPI:
        app = FastAPI()
        # Endpoint caches may outlive this app; only the app owns invocation state.
        app.state.interaction_server = self

        @app.post("/profile_settings")
        def _profile_settings(http_request: Request) -> JSONResponse:
            return JSONResponse(http_request.app.state.interaction_server.profile_settings())

        @app.post("/record_samples")
        def _record_samples(request: dict, http_request: Request) -> JSONResponse:
            return JSONResponse(
                http_request.app.state.interaction_server.record_samples(request.get("samples", []))
            )

        @app.post("/check_tool")
        def _check_tool(request: dict, http_request: Request) -> JSONResponse:
            return JSONResponse(
                http_request.app.state.interaction_server.admit_tool_call(
                    request["tool_name"],
                    request["tool_input"],
                    request.get("annotation"),
                    request.get("model_tool_call_id"),
                    request.get("session_id"),
                )
            )

        @app.post("/bind_session")
        def _bind_session(request: dict, http_request: Request) -> JSONResponse:
            http_request.app.state.interaction_server.record_harness_session(
                request.get("session_id"),
                source=request.get("source"),
            )
            return JSONResponse({"ok": True})

        @app.post("/complete_tool")
        def _complete_tool(request: dict, http_request: Request) -> JSONResponse:
            http_request.app.state.interaction_server.complete_tool_call(
                request["call_id"],
                request.get("result"),
                request.get("error"),
                request.get("duration_ns"),
                request.get("started_wall_ns"),
            )
            return JSONResponse({"ok": True})

        @app.post("/check_syscall")
        def _check_syscall(request: dict, http_request: Request) -> JSONResponse:
            request = dict(request)
            idempotency_key = request.pop("idempotency_key", None)
            call_id = request.pop("call_id", None)
            return JSONResponse(
                http_request.app.state.interaction_server.admit_syscall(
                    agsyscallevent(**request), idempotency_key, call_id
                )
            )

        @app.post("/gpu_wait")
        def _gpu_wait(request: dict, http_request: Request) -> JSONResponse:
            hidden_devices = http_request.app.state.interaction_server.wait_for_gpus(request["pid"])
            return JSONResponse({"hidden_devices": hidden_devices})

        @app.post("/gpu_holder_exit")
        def _gpu_holder_exit(request: dict, http_request: Request) -> JSONResponse:
            http_request.app.state.interaction_server.gpu_holder_exit(request["pid"])
            return JSONResponse({"ok": True})

        @app.post("/complete_syscall")
        def _complete_syscall(request: dict, http_request: Request) -> JSONResponse:
            http_request.app.state.interaction_server.complete_syscall(
                request["call_id"], request.get("return_value"), request.get("error")
            )
            return JSONResponse({"ok": True})

        @app.post("/record_event")
        def _record_event(request: dict, http_request: Request) -> JSONResponse:
            http_request.app.state.interaction_server.record_event(
                request["type"],
                request["payload"],
                call_label=request.get("call_label"),
                update_latest_snapshot=request.get("update_latest_snapshot", False),
                term_message=request.get("term_message"),
                flush=request.get("flush", False),
            )
            return JSONResponse({"ok": True})

        @app.post("/record_sandbox_exec")
        def _record_sandbox_exec(request: dict, http_request: Request) -> JSONResponse:
            # Tokenless like /daemon_ping (commands run between attempts); the exec token the
            # host gave the daemon authenticates it instead.
            server = http_request.app.state.interaction_server
            if not server.exec_token_matches(http_request.headers.get(EXEC_TOKEN_HEADER)):
                return JSONResponse({"error": "invalid exec token"}, status_code=401)
            problem = _exec_report_problem(request)
            if problem is not None:
                return JSONResponse({"error": problem}, status_code=400)
            return JSONResponse({"ok": True, "recorded": server.record_sandbox_exec(request)})

        @app.post("/daemon_ping")
        def _daemon_ping(request: dict, http_request: Request) -> JSONResponse:
            # Tokenless (see _AttemptFenceMiddleware): the daemon pings before any attempt token exists.
            if not str(request.get("type", "")).startswith(
                ("harness_bootstrap_progress", "harness_daemon_")
            ):
                return JSONResponse({"error": "not a daemon ping type"}, status_code=400)
            http_request.app.state.interaction_server.record_event(
                request["type"],
                request["payload"],
                term_message=request.get("term_message"),
            )
            return JSONResponse({"ok": True})

        @app.post("/record_span")
        def _record_span(request: dict, http_request: Request) -> JSONResponse:
            http_request.app.state.interaction_server.record_span(
                request["name"],
                request.get("start_ts"),
                request.get("end_ts"),
                request["attributes"],
                cpu_ms=request.get("cpu_ms"),
                runqueue_ms=request.get("runqueue_ms"),
                blocked_ms=request.get("blocked_ms"),
                parent=request.get("parent"),
                call_label=request.get("call_label"),
                span_id=request.get("span_id"),
            )
            return JSONResponse({"ok": True})

        return app

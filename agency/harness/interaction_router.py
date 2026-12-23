"""Harness-facing policy, profiler, and context-limit bridge routes.

None of these decide anything themselves -- each forwards to
`agmanager_host` over the bridged UDS, which is the only place `ag`/real
policy/real profiler run-context exist. They exist as LOCAL endpoints
because the callers (a subprocess-based permission hook, a future
harness-independent pause-check loop) can only reach a local
`http://127.0.0.1:<port>`, never a host-side address or a bind-mounted UDS
path directly. See `agmanager_harness.py`'s module docstring for the
full design."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from .common import extract_bearer_token

if TYPE_CHECKING:
    from .clients.host_services_client import HostServicesClient

_LOGGER = logging.getLogger(__name__)


async def _record_admission_failure(bridge: "HostServicesClient", payload: dict) -> None:
    """Best effort: if the host cannot be reached either, only this process's log has it."""
    try:
        await asyncio.to_thread(bridge.record_hook_admission_failure, payload)
    except Exception as exc:  # noqa: BLE001 - recording a failure must never become another one
        _LOGGER.warning(
            "could not record a hook admission failure (%s): %r", payload.get("stage"), exc
        )


def build_router(bridge: "HostServicesClient") -> APIRouter:
    router = APIRouter()

    @router.post("/agpolicy/check_tool")
    async def agpolicy_check_tool(request: Request):
        started = time.monotonic()
        token = extract_bearer_token(request)
        if not token or not bridge.validate_token(token):
            reason = "unknown or missing bearer token"
            await _record_admission_failure(
                bridge, {"stage": "token_rejected", "reason": reason, "tool_name": None}
            )
            return JSONResponse({"decision": "deny", "reason": reason}, status_code=401)
        tool_name = None
        try:
            body = await request.json()
            tool_name = body.get("tool_name", "")
            decision = await asyncio.to_thread(
                bridge.check_tool_policy,
                token,
                tool_name,
                body.get("tool_input") or {},
                **({"annotation": body["annotation"]} if "annotation" in body else {}),
                **(
                    {"model_tool_call_id": body["model_tool_call_id"]}
                    if body.get("model_tool_call_id")
                    else {}
                ),
                **({"session_id": body["session_id"]} if body.get("session_id") else {}),
            )
        except Exception as exc:  # noqa: BLE001 - every failure becomes a recorded, explained deny
            reason = f"admission failed in the harness manager: {type(exc).__name__}: {exc}"
            _LOGGER.warning("denying tool %r: %s", tool_name, reason, exc_info=True)
            await _record_admission_failure(
                bridge,
                {
                    "stage": "host_call_failed",
                    "reason": reason,
                    "tool_name": tool_name,
                    "seconds_waited": round(time.monotonic() - started, 3),
                },
            )
            return JSONResponse({"decision": "deny", "reason": reason})
        if await request.is_disconnected():
            await _record_admission_failure(
                bridge,
                {
                    "stage": "hook_gone_before_answer",
                    "reason": "the hook closed its connection before the answer was sent",
                    "tool_name": tool_name,
                    "seconds_waited": round(time.monotonic() - started, 3),
                    "host_decision": decision.get("decision"),
                    "call_id": decision.get("call_id"),
                },
            )
        return JSONResponse(decision)

    @router.post("/agpolicy/bind_session")
    async def agpolicy_bind_session(request: Request):
        token = extract_bearer_token(request)
        if not token or not bridge.validate_token(token):
            return JSONResponse({"error": "unknown or missing bearer token"}, status_code=401)
        body = await request.json()
        session_id = body.get("session_id")
        if not isinstance(session_id, str) or not session_id.strip():
            return JSONResponse({"error": "invalid session_id"}, status_code=400)
        await asyncio.to_thread(bridge.bind_harness_session, token, session_id, body.get("source"))
        return JSONResponse({"ok": True})

    @router.post("/agpolicy/complete_tool")
    async def agpolicy_complete_tool(request: Request):
        token = extract_bearer_token(request)
        if not token or not bridge.validate_token(token):
            return JSONResponse({"error": "unknown or missing bearer token"}, status_code=401)
        body = await request.json()
        call_id = body.get("call_id")
        if not isinstance(call_id, str) or not call_id:
            return JSONResponse({"error": "invalid call_id"}, status_code=400)
        await asyncio.to_thread(
            bridge.complete_tool_policy,
            token,
            call_id,
            body.get("result"),
            body.get("error"),
            **({"duration_ns": body["duration_ns"]} if "duration_ns" in body else {}),
            **({"started_wall_ns": body["started_wall_ns"]} if "started_wall_ns" in body else {}),
        )
        return JSONResponse({"ok": True})

    @router.get("/agprof/status")
    async def agprof_status(request: Request):
        token = extract_bearer_token(request)
        if not token or not bridge.validate_token(token):
            return JSONResponse({"error": "unknown or missing token"}, status_code=401)
        return JSONResponse(await asyncio.to_thread(bridge.profiler_settings, token))

    @router.post("/agprof/span")
    async def agprof_span(request: Request):
        token = extract_bearer_token(request)
        if not token or not bridge.validate_token(token):
            return JSONResponse({"ok": False, "error": "unknown or missing token"}, status_code=401)
        body = await request.json()
        return JSONResponse(await asyncio.to_thread(bridge.record_profiler_span, token, body))

    @router.post("/agprof/samples")
    async def agprof_samples(request: Request):
        token = extract_bearer_token(request)
        if not token or not bridge.validate_token(token):
            return JSONResponse({"ok": False, "error": "unknown or missing token"}, status_code=401)
        if len(await request.body()) > 1_048_576:
            return JSONResponse({"error": "sample batch too large"}, status_code=413)
        body = await request.json()
        return JSONResponse(
            await asyncio.to_thread(bridge.record_profiler_samples, token, body.get("samples", []))
        )

    # This agent's model's context window, for a caller (native_harness's
    # own compaction, see that package's `compaction.py`) that runs its own
    # ReAct loop and needs to know when to compact -- reached over this
    # bridge rather than a direct UDS connection to the terminus.
    @router.post("/internal/context_limit")
    async def context_limit(request: Request):
        body = await request.json()
        token = body.get("token")
        if not token or not bridge.validate_token(token):
            return JSONResponse({"error": "unknown or missing token"}, status_code=401)
        limit = await asyncio.to_thread(bridge.context_limit, token)
        return JSONResponse({"context_limit": limit})

    return router


__all__ = ["build_router"]

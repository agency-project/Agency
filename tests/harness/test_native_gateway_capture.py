"""Opt-in gateway capture tests for pinned Claude Code and Codex CLIs.

Exercises the real pinned binaries (from ``agency install-harnesses``) against
local loopback mocks using isolated homes and synthetic credentials—no real
accounts, no network egress, and skipped by default in normal CI unless
``AGENCY_RUN_NATIVE_GATEWAY_CAPTURE=1`` is set.

Captures sanitized route, header, and transport assertions for:
- Claude Code (pinned 2.1.311): signed-out control, separated OAuth bearer and
  ``x-agency-token``, streaming, multi-turn tool calls, ``/compact``, Esc
  interruption, and ``--resume``.
- Codex (pinned 0.172.0): signed-out TUI and ``exec`` controls, separated
  ChatGPT bearer/account header and ``x-agency-token``, model discovery,
  streaming, multi-turn tool calls, ``/compact``, Esc interruption, ``resume``,
  and ``supports_websockets=false`` vs ``true`` transport comparison.
"""

from __future__ import annotations

import asyncio
import base64
import fcntl
import json
import os
import pty
import re
import select
import signal
import struct
import subprocess
import termios
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse, StreamingResponse

from agency.harness.native_auth import AGENCY_NATIVE_TOKEN_HEADER, CODEX_NATIVE_PROVIDER_NAME
from agency.harness.pins import harness_pins
from tests.harness_installs import require_harness

OPT_IN_ENV = "AGENCY_RUN_NATIVE_GATEWAY_CAPTURE"
pytestmark = pytest.mark.skipif(
    os.environ.get(OPT_IN_ENV) != "1",
    reason=f"opt-in pinned CLI gateway capture (set {OPT_IN_ENV}=1)",
)

_ANSI_RE = re.compile(r"\x1b(?:\[[0-9;?]*[a-zA-Z]|\][^\x07]*\x07)")
_SYNTH_AGENCY_TOKEN = "agency-synth-local-token-001"
_SYNTH_CLAUDE_BEARER = "sk-ant-oat01-synth-pro-token"
_SYNTH_CODEX_ACCOUNT_ID = "acct_synth_plus_001"


def _strip_ansi(raw: bytes) -> str:
    return _ANSI_RE.sub("", raw.decode("utf-8", errors="replace"))


def _make_synth_jwt(payload: dict) -> str:
    hdr = (
        base64.urlsafe_b64encode(json.dumps({"alg": "RS256", "typ": "JWT"}).encode())
        .rstrip(b"=")
        .decode()
    )
    body = base64.urlsafe_b64encode(json.dumps(payload).encode()).rstrip(b"=").decode()
    return f"{hdr}.{body}.synthsig"


def _make_codex_auth_json(
    account_id: str = _SYNTH_CODEX_ACCOUNT_ID,
    plan: str = "plus",
) -> tuple[dict, str]:
    now = int(time.time())
    id_token = _make_synth_jwt(
        {
            "sub": "user_synth_001",
            "email": "synth@example.test",
            "iat": now,
            "exp": now + 86400,
            "https://api.openai.com/auth": {
                "chatgpt_account_id": account_id,
                "chatgpt_plan_type": plan,
                "chatgpt_user_id": "user_synth_001",
            },
        }
    )
    access_token = _make_synth_jwt(
        {
            "sub": "user_synth_001",
            "iat": now,
            "exp": now + 86400,
            "https://api.openai.com/auth": {
                "chatgpt_account_id": account_id,
                "chatgpt_plan_type": plan,
            },
        }
    )
    auth = {
        "auth_mode": "chatgpt",
        "OPENAI_API_KEY": None,
        "tokens": {
            "id_token": id_token,
            "access_token": access_token,
            "refresh_token": "rt_synth_001",
            "account_id": account_id,
        },
        "last_refresh": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    return auth, access_token


class _PtySession:
    """Minimal PTY driver for real TUI smoke captures."""

    def __init__(self, cmd: list[str], cwd: Path, env: dict[str, str]) -> None:
        master, slave = pty.openpty()
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 120, 0, 0))
        self._master = master
        self._proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdin=slave,
            stdout=slave,
            stderr=slave,
            close_fds=True,
            start_new_session=True,
        )
        os.close(slave)
        self._buf = bytearray()
        self._stop = False
        self._reader_thread = threading.Thread(target=self._read_loop, daemon=True)
        self._reader_thread.start()

    def _read_loop(self) -> None:
        while not self._stop:
            ready, _, _ = select.select([self._master], [], [], 0.05)
            if not ready:
                continue
            try:
                chunk = os.read(self._master, 4096)
            except OSError:
                break
            if not chunk:
                break
            self._buf.extend(chunk)
            if b"\x1b[6n" in chunk:
                try:
                    os.write(self._master, b"\x1b[1;1R")
                except OSError:
                    pass

    def text(self) -> str:
        return _strip_ansi(bytes(self._buf))

    def wait_for(self, needle: str, timeout: float = 15.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if needle in self.text():
                return True
            time.sleep(0.1)
        return False

    def send_line(self, line: str, delay: float = 0.25) -> None:
        os.write(self._master, line.encode("utf-8"))
        time.sleep(delay)
        os.write(self._master, b"\r")

    def send_raw(self, data: bytes) -> None:
        os.write(self._master, data)

    def close(self) -> None:
        self._stop = True
        try:
            os.killpg(self._proc.pid, signal.SIGTERM)
        except OSError:
            pass
        try:
            self._proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self._proc.pid, signal.SIGKILL)
            except OSError:
                pass
        try:
            os.close(self._master)
        except OSError:
            pass
        self._reader_thread.join(timeout=2)


class _LoopbackMockServer:
    """Threaded FastAPI/uvicorn server capturing sanitized HTTP and WS records."""

    def __init__(self, app: FastAPI) -> None:
        self._server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
        )
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not self._server.started:
            time.sleep(0.02)
        assert self._server.started
        self.port: int = self._server.servers[0].sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{self.port}"

    def close(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=5)


def _setup_claude_home(home: Path, work: Path, *, signed_in: bool, plan: str = "pro") -> None:
    (home / ".claude").mkdir(parents=True, exist_ok=True)
    if signed_in:
        (home / ".claude" / ".credentials.json").write_text(
            json.dumps(
                {
                    "claudeAiOauth": {
                        "accessToken": _SYNTH_CLAUDE_BEARER,
                        "refreshToken": "sk-ant-ort01-synth-refresh",
                        "expiresAt": int((time.time() + 86400) * 1000),
                        "scopes": ["user:inference", "user:profile"],
                        "subscriptionType": plan,
                        "rateLimitTier": f"default_claude_{plan}",
                    }
                }
            ),
            encoding="utf-8",
        )
    (home / ".claude.json").write_text(
        json.dumps(
            {
                "hasCompletedOnboarding": True,
                "projects": {
                    str(work): {
                        "allowedTools": [],
                        "hasTrustDialogAccepted": True,
                        "hasCompletedProjectOnboarding": True,
                    }
                },
            }
        ),
        encoding="utf-8",
    )


def _claude_mock_app() -> tuple[FastAPI, list[dict], dict]:
    records: list[dict] = []
    state = {"mode": "text", "turn": 0, "done_event": threading.Event()}
    app = FastAPI()

    @app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    async def handle(full_path: str, request: Request):
        raw = await request.body()
        hdrs = {k.lower(): v for k, v in request.headers.items()}
        parsed = json.loads(raw) if raw else None
        records.append(
            {
                "method": request.method,
                "path": "/" + full_path,
                "query": str(request.url.query),
                "auth_matches_synth": hdrs.get("authorization") == f"Bearer {_SYNTH_CLAUDE_BEARER}",
                "agency_token_matches": hdrs.get(AGENCY_NATIVE_TOKEN_HEADER) == _SYNTH_AGENCY_TOKEN,
                "anthropic_version": hdrs.get("anthropic-version"),
                "anthropic_beta": hdrs.get("anthropic-beta", ""),
                "model": parsed.get("model") if isinstance(parsed, dict) else None,
                "stream": parsed.get("stream") if isinstance(parsed, dict) else None,
                "num_messages": len(parsed.get("messages", []))
                if isinstance(parsed, dict) and "messages" in parsed
                else None,
            }
        )
        if full_path.endswith("messages/count_tokens"):
            return JSONResponse({"input_tokens": 42})
        if not full_path.endswith("messages"):
            return JSONResponse({"ok": True})

        state["turn"] += 1
        turn = state["turn"]
        model = (parsed or {}).get("model") or "claude-sonnet-4-6"
        has_tool_result = False
        if isinstance(parsed, dict):
            for msg in parsed.get("messages", []):
                if msg.get("role") == "user" and isinstance(msg.get("content"), list):
                    if any(
                        isinstance(b, dict) and b.get("type") == "tool_result"
                        for b in msg["content"]
                    ):
                        has_tool_result = True

        req_mode = state["mode"]
        if req_mode == "tool" and not has_tool_result:
            state["mode"] = "text"
            tool_input = {"command": "echo CLAUDE_GATEWAY_TOOL_OK"}

            async def sse_tool():
                frames = [
                    (
                        "message_start",
                        {
                            "type": "message_start",
                            "message": {
                                "id": f"msg_tool_{turn}",
                                "type": "message",
                                "role": "assistant",
                                "content": [],
                                "model": model,
                                "stop_reason": None,
                                "stop_sequence": None,
                                "usage": {"input_tokens": 20, "output_tokens": 1},
                            },
                        },
                    ),
                    (
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": 0,
                            "content_block": {
                                "type": "tool_use",
                                "id": "toolu_synth_1",
                                "name": "Bash",
                                "input": {},
                            },
                        },
                    ),
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": 0,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": json.dumps(tool_input),
                            },
                        },
                    ),
                    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                    (
                        "message_delta",
                        {
                            "type": "message_delta",
                            "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                            "usage": {"output_tokens": 15},
                        },
                    ),
                    ("message_stop", {"type": "message_stop"}),
                ]
                for ev, data in frames:
                    yield f"event: {ev}\ndata: {json.dumps(data)}\n\n".encode()

            return StreamingResponse(sse_tool(), media_type="text/event-stream")

        if (
            req_mode == "slow"
            and isinstance(parsed, dict)
            and parsed.get("stream") is True
            and "slow stream" in json.dumps(parsed.get("messages", []))
        ):

            async def sse_slow():
                start_payload = {
                    "type": "message_start",
                    "message": {
                        "id": f"msg_slow_{turn}",
                        "type": "message",
                        "role": "assistant",
                        "content": [],
                        "model": model,
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 10, "output_tokens": 1},
                    },
                }
                yield f"event: message_start\ndata: {json.dumps(start_payload)}\n\n".encode()
                blk_payload = {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                }
                yield f"event: content_block_start\ndata: {json.dumps(blk_payload)}\n\n".encode()
                for i in range(40):
                    delta = {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": f"CTICK_{i} "},
                    }
                    yield f"event: content_block_delta\ndata: {json.dumps(delta)}\n\n".encode()
                    await asyncio.sleep(0.25)

            return StreamingResponse(sse_slow(), media_type="text/event-stream")

        reply = "CLAUDE_AFTER_TOOL_OK" if has_tool_result else f"CLAUDE_GATEWAY_REPLY_{turn}"

        async def sse_text():
            frames = [
                (
                    "message_start",
                    {
                        "type": "message_start",
                        "message": {
                            "id": f"msg_text_{turn}",
                            "type": "message",
                            "role": "assistant",
                            "content": [],
                            "model": model,
                            "stop_reason": None,
                            "stop_sequence": None,
                            "usage": {"input_tokens": 12, "output_tokens": 1},
                        },
                    },
                ),
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "text", "text": ""},
                    },
                ),
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": reply},
                    },
                ),
                ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                (
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                        "usage": {"output_tokens": 5},
                    },
                ),
                ("message_stop", {"type": "message_stop"}),
            ]
            for ev, data in frames:
                yield f"event: {ev}\ndata: {json.dumps(data)}\n\n".encode()
            state["done_event"].set()

        return StreamingResponse(sse_text(), media_type="text/event-stream")

    return app, records, state


def _codex_mock_app(expected_access_token: str) -> tuple[FastAPI, list[dict], dict]:
    records: list[dict] = []
    state = {
        "mode": "text",
        "turn": 0,
        "reply_tag": "CODEX_GATEWAY_REPLY",
        "done_event": threading.Event(),
    }
    app = FastAPI()

    @app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    async def handle(full_path: str, request: Request):
        raw = await request.body()
        hdrs = {k.lower(): v for k, v in request.headers.items()}
        parsed = json.loads(raw) if raw else None
        records.append(
            {
                "transport": "http",
                "method": request.method,
                "path": "/" + full_path,
                "query": str(request.url.query),
                "has_auth": "authorization" in hdrs,
                "auth_matches_synth": hdrs.get("authorization")
                == f"Bearer {expected_access_token}",
                "account_id": hdrs.get("chatgpt-account-id"),
                "agency_token_matches": hdrs.get(AGENCY_NATIVE_TOKEN_HEADER) == _SYNTH_AGENCY_TOKEN,
                "has_agency_token": AGENCY_NATIVE_TOKEN_HEADER in hdrs,
                "model": parsed.get("model") if isinstance(parsed, dict) else None,
                "stream": parsed.get("stream") if isinstance(parsed, dict) else None,
                "input_len": len(parsed.get("input", []))
                if isinstance(parsed, dict) and isinstance(parsed.get("input"), list)
                else None,
            }
        )

        if full_path.endswith("wham/accounts/check"):
            return JSONResponse(
                {
                    "accounts": [
                        {
                            "id": _SYNTH_CODEX_ACCOUNT_ID,
                            "plan_type": "plus",
                            "structure": "personal",
                            "is_deactivated": False,
                            "workspace_backend_origin": "https://chatgpt.com",
                            "account_routing_override": "us",
                        }
                    ]
                }
            )
        if not full_path.endswith("responses"):
            return JSONResponse({"ok": True})

        state["turn"] += 1
        turn = state["turn"]
        req_mode = state["mode"]
        has_tool_output = False
        if isinstance(parsed, dict) and isinstance(parsed.get("input"), list):
            has_tool_output = any(
                isinstance(item, dict)
                and item.get("type") in {"function_call_output", "custom_tool_call_output"}
                for item in parsed["input"]
            )

        if req_mode == "tool" and not has_tool_output:
            state["mode"] = "text"
            call_item = {
                "id": f"fc_{turn}",
                "type": "function_call",
                "call_id": "call_synth_1",
                "name": "exec_command",
                "arguments": json.dumps({"cmd": "echo CODEX_GATEWAY_TOOL_OK"}),
                "status": "completed",
            }

            async def sse_tool():
                resp_id = f"resp_tool_{turn}"
                for ev, data in [
                    (
                        "response.created",
                        {
                            "type": "response.created",
                            "response": {"id": resp_id, "status": "in_progress", "output": []},
                        },
                    ),
                    (
                        "response.output_item.added",
                        {
                            "type": "response.output_item.added",
                            "output_index": 0,
                            "item": call_item,
                        },
                    ),
                    (
                        "response.output_item.done",
                        {"type": "response.output_item.done", "output_index": 0, "item": call_item},
                    ),
                    (
                        "response.completed",
                        {
                            "type": "response.completed",
                            "response": {
                                "id": resp_id,
                                "status": "completed",
                                "output": [call_item],
                                "usage": {
                                    "input_tokens": 10,
                                    "output_tokens": 5,
                                    "total_tokens": 15,
                                },
                            },
                        },
                    ),
                ]:
                    yield f"event: {ev}\ndata: {json.dumps(data)}\n\n".encode()

            return StreamingResponse(sse_tool(), media_type="text/event-stream")

        if req_mode == "slow":
            state["mode"] = "text"

            async def sse_slow():
                resp_id = f"resp_slow_{turn}"
                msg_id = f"msg_slow_{turn}"
                for ev, data in [
                    (
                        "response.created",
                        {
                            "type": "response.created",
                            "response": {"id": resp_id, "status": "in_progress", "output": []},
                        },
                    ),
                    (
                        "response.output_item.added",
                        {
                            "type": "response.output_item.added",
                            "output_index": 0,
                            "item": {
                                "id": msg_id,
                                "type": "message",
                                "role": "assistant",
                                "status": "in_progress",
                                "content": [],
                            },
                        },
                    ),
                    (
                        "response.content_part.added",
                        {
                            "type": "response.content_part.added",
                            "item_id": msg_id,
                            "output_index": 0,
                            "content_index": 0,
                            "part": {"type": "output_text", "text": "", "annotations": []},
                        },
                    ),
                ]:
                    yield f"event: {ev}\ndata: {json.dumps(data)}\n\n".encode()
                for i in range(40):
                    delta = {
                        "type": "response.output_text.delta",
                        "item_id": msg_id,
                        "output_index": 0,
                        "content_index": 0,
                        "delta": f"XTICK_{i} ",
                    }
                    yield f"event: response.output_text.delta\ndata: {json.dumps(delta)}\n\n".encode()
                    await asyncio.sleep(0.25)

            return StreamingResponse(sse_slow(), media_type="text/event-stream")

        reply = "CODEX_AFTER_TOOL_OK" if has_tool_output else f"{state['reply_tag']}_{turn}"

        async def sse_text():
            resp_id = f"resp_{turn}"
            msg_id = f"msg_{turn}"
            msg_item = {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": reply, "annotations": []}],
            }
            for ev, data in [
                (
                    "response.created",
                    {
                        "type": "response.created",
                        "response": {"id": resp_id, "status": "in_progress", "output": []},
                    },
                ),
                (
                    "response.output_item.added",
                    {
                        "type": "response.output_item.added",
                        "output_index": 0,
                        "item": {**msg_item, "status": "in_progress", "content": []},
                    },
                ),
                (
                    "response.content_part.added",
                    {
                        "type": "response.content_part.added",
                        "item_id": msg_id,
                        "output_index": 0,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": "", "annotations": []},
                    },
                ),
                (
                    "response.output_text.delta",
                    {
                        "type": "response.output_text.delta",
                        "item_id": msg_id,
                        "output_index": 0,
                        "content_index": 0,
                        "delta": reply,
                    },
                ),
                (
                    "response.output_text.done",
                    {
                        "type": "response.output_text.done",
                        "item_id": msg_id,
                        "output_index": 0,
                        "content_index": 0,
                        "text": reply,
                    },
                ),
                (
                    "response.content_part.done",
                    {
                        "type": "response.content_part.done",
                        "item_id": msg_id,
                        "output_index": 0,
                        "content_index": 0,
                        "part": {"type": "output_text", "text": reply, "annotations": []},
                    },
                ),
                (
                    "response.output_item.done",
                    {"type": "response.output_item.done", "output_index": 0, "item": msg_item},
                ),
                (
                    "response.completed",
                    {
                        "type": "response.completed",
                        "response": {
                            "id": resp_id,
                            "status": "completed",
                            "output": [msg_item],
                            "usage": {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14},
                        },
                    },
                ),
            ]:
                yield f"event: {ev}\ndata: {json.dumps(data)}\n\n".encode()
            state["done_event"].set()

        return StreamingResponse(sse_text(), media_type="text/event-stream")

    @app.websocket("/{full_path:path}")
    async def ws_handle(ws: WebSocket, full_path: str):
        hdrs = {k.lower(): v for k, v in ws.headers.items()}
        records.append(
            {
                "transport": "websocket",
                "method": "WS",
                "path": "/" + full_path,
                "query": str(ws.url.query),
                "openai_beta": hdrs.get("openai-beta", ""),
                "auth_matches_synth": hdrs.get("authorization")
                == f"Bearer {expected_access_token}",
                "account_id": hdrs.get("chatgpt-account-id"),
                "agency_token_matches": hdrs.get(AGENCY_NATIVE_TOKEN_HEADER) == _SYNTH_AGENCY_TOKEN,
            }
        )
        await ws.close(code=1008)

    return app, records, state


def test_claude_code_pinned_gateway_behavior(tmp_path: Path):
    """Capture pinned Claude Code 2.1.311 routes, headers, tool loop, compact, interrupt, resume."""
    binary = str(require_harness("claude_code"))
    app, records, state = _claude_mock_app()
    server = _LoopbackMockServer(app)
    try:
        work = tmp_path / "work"
        work.mkdir()

        base_env = os.environ.copy()
        base_env["TERM"] = "xterm-256color"
        base_env["ANTHROPIC_BASE_URL"] = server.base_url
        base_env["ANTHROPIC_CUSTOM_HEADERS"] = (
            f"{AGENCY_NATIVE_TOKEN_HEADER}: {_SYNTH_AGENCY_TOKEN}"
        )
        base_env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
        for key in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
            base_env.pop(key, None)

        # 1. Signed-out control: requests login, sends zero gateway requests.
        signed_out_home = tmp_path / "claude_signed_out"
        _setup_claude_home(signed_out_home, work, signed_in=False)
        env_out = {**base_env, "HOME": str(signed_out_home)}
        records.clear()
        proc_out = subprocess.run(
            [binary, "-p", "hello"],
            cwd=work,
            env=env_out,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert proc_out.returncode != 0
        assert "login" in (proc_out.stdout + proc_out.stderr).lower()
        assert records == []

        # 2. Signed-in multi-turn tool call + resume.
        signed_in_home = tmp_path / "claude_signed_in"
        _setup_claude_home(signed_in_home, work, signed_in=True, plan="pro")
        env_in = {**base_env, "HOME": str(signed_in_home)}

        records.clear()
        state["mode"] = "tool"
        proc_tool = subprocess.run(
            [binary, "-p", "--dangerously-skip-permissions", "--output-format", "json", "run echo"],
            cwd=work,
            env=env_in,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=25,
        )
        assert proc_tool.returncode == 0, proc_tool.stderr
        msg_reqs = [r for r in records if r["path"] == "/v1/messages"]
        assert len(msg_reqs) >= 2
        for req in msg_reqs:
            assert req["query"] == "beta=true"
            assert req["stream"] is True
            assert req["auth_matches_synth"] is True
            assert req["agency_token_matches"] is True
            assert req["anthropic_version"] == "2023-06-01"
            assert "oauth-2025-04-20" in req["anthropic_beta"]
        assert msg_reqs[-1]["num_messages"] > msg_reqs[0]["num_messages"]
        session_id = json.loads(proc_tool.stdout)["session_id"]

        # Resume preserves session history over the same gateway route.
        records.clear()
        state["mode"] = "text"
        proc_resume = subprocess.run(
            [binary, "-p", "--resume", session_id, "follow up"],
            cwd=work,
            env=env_in,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=25,
        )
        assert proc_resume.returncode == 0, proc_resume.stderr
        resume_reqs = [r for r in records if r["path"] == "/v1/messages"]
        assert len(resume_reqs) >= 1
        assert resume_reqs[0]["num_messages"] > msg_reqs[-1]["num_messages"]

        # 3. Interactive TUI in PTY: streaming, /compact, and Esc interruption.
        records.clear()
        state["mode"] = "text"
        tui = _PtySession([binary], work, env_in)
        try:
            time.sleep(3.0)
            tui.send_line("hello claude tui")
            assert tui.wait_for("CLAUDE_GATEWAY_REPLY_", timeout=15.0)
            tui_msg_reqs = [r for r in records if r["path"] == "/v1/messages"]
            assert tui_msg_reqs
            assert all(r["auth_matches_synth"] and r["agency_token_matches"] for r in tui_msg_reqs)

            state["mode"] = "slow"
            tui.send_line("slow stream")
            assert tui.wait_for("CTICK_0", timeout=12.0), tui.text()[-500:]
            tui.send_raw(b"\x1b")
            state["mode"] = "text"
            time.sleep(1.0)
            assert "CTICK_25" not in tui.text()

            before_compact = len(records)
            state["done_event"].clear()
            tui.send_line("/compact", delay=0.0)
            assert state["done_event"].wait(timeout=12.0)
            compact_reqs = records[before_compact:]
            assert any(r["path"] == "/v1/messages" for r in compact_reqs)
        finally:
            tui.close()
    finally:
        server.close()


def test_codex_pinned_gateway_behavior_http_sse_and_ws_comparison(tmp_path: Path):
    """Capture pinned Codex 0.172.0 routes, headers, TUI lifecycle, and WS vs HTTP/SSE."""
    binary = str(require_harness("codex"))
    codex_pin = harness_pins()["codex"]
    auth_doc, access_token = _make_codex_auth_json()
    app, records, state = _codex_mock_app(access_token)
    server = _LoopbackMockServer(app)
    try:
        work = tmp_path / "work"
        work.mkdir()

        def codex_provider_args(*, supports_websockets: bool | None) -> list[str]:
            provider = f"model_providers.{CODEX_NATIVE_PROVIDER_NAME}"
            args = [
                "-c",
                f"model_provider={json.dumps(CODEX_NATIVE_PROVIDER_NAME)}",
                "-c",
                f'{provider}.name="Agency Native"',
                "-c",
                f"{provider}.base_url={json.dumps(server.base_url + '/v1')}",
                "-c",
                f'{provider}.wire_api="responses"',
                "-c",
                f"{provider}.requires_openai_auth=true",
                "-c",
                f'{provider}.env_http_headers={{{json.dumps(AGENCY_NATIVE_TOKEN_HEADER)}="AGENCY_PROXY_TOKEN"}}',
                "-c",
                f"chatgpt_base_url={json.dumps(server.base_url + '/backend-api/')}",
            ]
            if supports_websockets is not None:
                args += [
                    "-c",
                    f"{provider}.supports_websockets={str(supports_websockets).lower()}",
                ]
            return args

        base_env = os.environ.copy()
        base_env["TERM"] = "xterm-256color"
        base_env["AGENCY_PROXY_TOKEN"] = _SYNTH_AGENCY_TOKEN
        base_env.pop("OPENAI_API_KEY", None)

        # 1. Signed-out interactive TUI shows login UI and sends zero gateway requests.
        out_codex_home = tmp_path / "codex_signed_out"
        out_codex_home.mkdir()
        out_user_home = tmp_path / "user_out"
        out_user_home.mkdir()
        env_out = {**base_env, "CODEX_HOME": str(out_codex_home), "HOME": str(out_user_home)}
        records.clear()
        tui_out = _PtySession(
            [
                binary,
                "--no-daemon",
                "--no-alt-screen",
                *codex_provider_args(supports_websockets=False),
            ],
            work,
            env_out,
        )
        try:
            assert tui_out.wait_for("Sign in with ChatGPT", timeout=10.0)
            assert records == []
        finally:
            tui_out.close()

        # Signed-out `codex exec` sends POST /v1/responses without Authorization;
        # the adapter/host must reject missing credentials rather than switching billing.
        records.clear()
        proc_exec_out = subprocess.run(
            [
                binary,
                "--no-daemon",
                "exec",
                "--skip-git-repo-check",
                *codex_provider_args(supports_websockets=False),
                "hello",
            ],
            cwd=work,
            env=env_out,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert proc_exec_out.returncode == 0
        exec_out_reqs = [r for r in records if r["path"] == "/v1/responses"]
        assert len(exec_out_reqs) == 1
        assert exec_out_reqs[0]["has_auth"] is False
        assert exec_out_reqs[0]["account_id"] is None
        assert exec_out_reqs[0]["agency_token_matches"] is True

        # 2. Signed-in HTTP/SSE (`supports_websockets=false`) vs `supports_websockets=true`.
        in_codex_home = tmp_path / "codex_signed_in"
        in_codex_home.mkdir()
        (in_codex_home / "auth.json").write_text(json.dumps(auth_doc), encoding="utf-8")
        (in_codex_home / "config.toml").write_text(
            f'[projects."{work}"]\ntrust_level = "trusted"\n', encoding="utf-8"
        )
        in_user_home = tmp_path / "user_in"
        in_user_home.mkdir()
        env_in = {**base_env, "CODEX_HOME": str(in_codex_home), "HOME": str(in_user_home)}

        # `supports_websockets=true` attempts WS /v1/responses then falls back to HTTP/SSE.
        records.clear()
        proc_ws = subprocess.run(
            [
                binary,
                "--no-daemon",
                "exec",
                "--skip-git-repo-check",
                *codex_provider_args(supports_websockets=True),
                "hello ws",
            ],
            cwd=work,
            env=env_in,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert proc_ws.returncode == 0
        ws_reqs = [r for r in records if r["transport"] == "websocket"]
        assert len(ws_reqs) >= 1
        assert ws_reqs[0]["path"] == "/v1/responses"
        assert "responses_websockets" in ws_reqs[0]["openai_beta"]

        # 3. Signed-in interactive TUI over pure HTTP/SSE (`supports_websockets=false`):
        # model discovery, streaming, multi-turn tool call, /compact, interruption, and resume.
        records.clear()
        state["mode"] = "text"
        state["reply_tag"] = "CODEX_TUI_TURN"
        tui_cmd = [
            binary,
            "--no-daemon",
            "--no-alt-screen",
            "--dangerously-bypass-approvals-and-sandbox",
            *codex_provider_args(supports_websockets=False),
        ]
        tui = _PtySession(tui_cmd, work, env_in)
        try:
            assert tui.wait_for("Ask Codex to do anything", timeout=12.0)
            time.sleep(1.0)
            tui.send_line("hello codex tui")
            assert tui.wait_for("CODEX_TUI_TURN_", timeout=15.0)

            # Verify model discovery & gateway vs direct chatgpt_base_url header separation.
            model_reqs = [r for r in records if r["path"] == "/v1/models"]
            assert model_reqs
            assert all(
                r["query"] == f"client_version={codex_pin}"
                and r["auth_matches_synth"]
                and r["account_id"] == _SYNTH_CODEX_ACCOUNT_ID
                and r["agency_token_matches"]
                for r in model_reqs
            )
            backend_reqs = [r for r in records if r["path"].startswith("/backend-api/")]
            assert backend_reqs
            assert all(r["has_agency_token"] is False for r in backend_reqs)

            # Multi-turn tool call over HTTP/SSE.
            before_tool = len([r for r in records if r["path"] == "/v1/responses"])
            state["mode"] = "tool"
            tui.send_line("run exec tool")
            deadline = time.monotonic() + 15.0
            while (
                time.monotonic() < deadline
                and len([r for r in records if r["path"] == "/v1/responses"]) < before_tool + 2
            ):
                time.sleep(0.2)
            resp_reqs = [r for r in records if r["path"] == "/v1/responses"]
            assert len(resp_reqs) >= before_tool + 2
            assert resp_reqs[-1]["input_len"] > resp_reqs[before_tool]["input_len"]

            # /compact over HTTP/SSE.
            before_compact = len([r for r in records if r["path"] == "/v1/responses"])
            state["done_event"].clear()
            tui.send_line("/compact")
            assert state["done_event"].wait(timeout=12.0)
            time.sleep(1.0)
            assert len([r for r in records if r["path"] == "/v1/responses"]) > before_compact

            # Interruption (Esc) on slow stream.
            state["mode"] = "slow"
            tui.send_line("slow stream")
            assert tui.wait_for("XTICK_0", timeout=12.0)
            tui.send_raw(b"\x1b")
            time.sleep(1.0)
            assert "XTICK_25" not in tui.text()

            # Zero WebSocket attempts across the entire HTTP/SSE TUI session.
            assert [r for r in records if r["transport"] == "websocket"] == []
            for req in [r for r in records if r["path"] == "/v1/responses"]:
                assert req["stream"] is True
                assert req["auth_matches_synth"] is True
                assert req["account_id"] == _SYNTH_CODEX_ACCOUNT_ID
                assert req["agency_token_matches"] is True
        finally:
            tui.close()

        # 4. Resume (`codex resume --last`) over HTTP/SSE.
        records.clear()
        state["mode"] = "text"
        state["reply_tag"] = "CODEX_RESUMED_OK"
        resume_cmd = [binary, "resume", "--last", *tui_cmd[1:]]
        tui_resume = _PtySession(resume_cmd, work, env_in)
        try:
            assert tui_resume.wait_for("Ask Codex to do anything", timeout=12.0)
            time.sleep(1.0)
            tui_resume.send_line("continue after resume")
            assert tui_resume.wait_for("CODEX_RESUMED_OK_", timeout=15.0)
            resume_resp_reqs = [r for r in records if r["path"] == "/v1/responses"]
            assert len(resume_resp_reqs) >= 1
            assert resume_resp_reqs[0]["auth_matches_synth"] is True
            assert resume_resp_reqs[0]["account_id"] == _SYNTH_CODEX_ACCOUNT_ID
            assert resume_resp_reqs[0]["agency_token_matches"] is True
            assert [r for r in records if r["transport"] == "websocket"] == []
        finally:
            tui_resume.close()
    finally:
        server.close()

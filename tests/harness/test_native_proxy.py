"""Tests for Claude Code native login TLS proxy and shared daemon/host pipeline."""

from __future__ import annotations

import base64
import gzip
import json
import os
import socket
import sqlite3
import ssl
import stat
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import uvicorn
from cryptography import x509
from fastapi import FastAPI

from agency.configs.agconfig import agconfig, agentconfig, dataloggerconfig, llmconfig
from agency.engine.host_servers.llm_handler_server import LlmHandlerServer
from agency.harness.adapters.claude_code import ClaudeCodeAdapter
from agency.harness.clients.host_services_client import HostServicesClient
from agency.harness.daemon import HarnessManager
from agency.harness.native_proxy import ClaudeNativeProxy
from agency.llm.usage_tracker import LlmUsageTracker
from agency.observability.agdatalogger import agDataLogger


class _FakeAnthropicServer:
    def __init__(self, handler_fn):
        self.received: list[dict] = []
        self._handler_fn = handler_fn
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                pass

            def _handle(self):
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length else b""
                record = {
                    "method": self.command,
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "body": raw,
                }
                parent.received.append(record)
                status, resp_headers, body = parent._handler_fn(record)
                self.send_response(status)
                for key, value in resp_headers.items():
                    self.send_header(key, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_POST = _handle
            do_GET = _handle

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def close(self):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def _start_host_llm_uds(server: LlmHandlerServer, uds_path: str):
    app = FastAPI()
    app.mount("/llm", server.build_app())
    uv_server = uvicorn.Server(uvicorn.Config(app, uds=uds_path, log_level="warning"))
    thread = threading.Thread(target=uv_server.run, daemon=True)
    thread.start()
    import time

    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline and not uv_server.started:
        time.sleep(0.01)
    assert uv_server.started
    return uv_server, thread


def _stop_uvicorn(uv_server, thread):
    uv_server.should_exit = True
    thread.join(timeout=10.0)


def _proxy_connect_raw(proxy_port: int, request_bytes: bytes) -> bytes:
    with socket.create_connection(("127.0.0.1", proxy_port), timeout=5) as sock:
        sock.sendall(request_bytes)
        return sock.recv(4096)


def test_claude_native_proxy_cert_hygiene_auth_and_opaque_tunnel(tmp_path):
    from datetime import datetime, timedelta, timezone

    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    user_ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    now = datetime.now(timezone.utc)
    user_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "User Extra Test CA")])
    user_ca = (
        x509.CertificateBuilder()
        .subject_name(user_name)
        .issuer_name(user_name)
        .public_key(user_ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .sign(user_ca_key, hashes.SHA256())
    )
    user_ca_pem = user_ca.public_bytes(serialization.Encoding.PEM)
    extra_ca = tmp_path / "extra.pem"
    extra_ca.write_bytes(user_ca_pem)

    # Local TCP server representing a non-Anthropic destination (e.g. OAuth host).
    echo_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    echo_sock.bind(("127.0.0.1", 0))
    echo_sock.listen(1)
    echo_port = echo_sock.getsockname()[1]

    def echo_once():
        conn, _ = echo_sock.accept()
        with conn:
            data = conn.recv(1024)
            conn.sendall(b"OPAQUE:" + data)

    echo_thread = threading.Thread(target=echo_once, daemon=True)
    echo_thread.start()

    proxy_token = "attempt-token-123"
    proxy = ClaudeNativeProxy(
        lambda t: t == proxy_token,
        FastAPI(),
        original_env={"NODE_EXTRA_CA_CERTS": str(extra_ca)},
    )
    proxy.start()
    cert_dir = proxy.directory
    assert cert_dir is not None
    try:
        # Directory is 0700; private keys are not persisted on disk.
        assert stat.S_IMODE(os.stat(cert_dir).st_mode) == 0o700
        files = {p.name for p in cert_dir.iterdir()}
        assert files == {"ca.pem", "trust.pem", "leaf.pem"}
        for p in cert_dir.iterdir():
            assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
            assert b"PRIVATE KEY" not in p.read_bytes()

        # User's NODE_EXTRA_CA_CERTS is preserved in trust.pem alongside ephemeral CA.
        trust_bytes = (cert_dir / "trust.pem").read_bytes()
        assert user_ca_pem in trust_bytes
        assert trust_bytes.count(b"BEGIN CERTIFICATE") == 2

        # Leaf certificate is strictly scoped to api.anthropic.com and is not a CA.
        leaf_pem = (cert_dir / "leaf.pem").read_bytes()
        leaf = x509.load_pem_x509_certificate(leaf_pem)
        bc = leaf.extensions.get_extension_for_class(x509.BasicConstraints).value
        assert bc.ca is False
        san = leaf.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        assert san.get_values_for_type(x509.DNSName) == ["api.anthropic.com"]

        # Unauthenticated CONNECT -> 407; non-CONNECT -> 405.
        r407 = _proxy_connect_raw(
            proxy.port,
            b"CONNECT api.anthropic.com:443 HTTP/1.1\r\nHost: api.anthropic.com:443\r\n\r\n",
        )
        assert b"407" in r407.splitlines()[0]

        auth = base64.b64encode(f"agency:{proxy_token}".encode()).decode()
        r405 = _proxy_connect_raw(
            proxy.port,
            f"GET http://api.anthropic.com/v1/messages HTTP/1.1\r\n"
            f"Host: api.anthropic.com\r\n"
            f"Proxy-Authorization: Basic {auth}\r\n\r\n".encode(),
        )
        assert b"405" in r405.splitlines()[0]

        # Non-api.anthropic.com destination is tunneled opaquely (no TLS interception).
        with socket.create_connection(("127.0.0.1", proxy.port), timeout=5) as sock:
            sock.sendall(
                f"CONNECT 127.0.0.1:{echo_port} HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{echo_port}\r\n"
                f"Proxy-Authorization: Basic {auth}\r\n\r\n".encode()
            )
            header_resp = sock.recv(4096)
            assert b"200" in header_resp.splitlines()[0]
            sock.sendall(b"raw-oauth-bytes")
            assert sock.recv(1024) == b"OPAQUE:raw-oauth-bytes"
        echo_thread.join(timeout=5)
    finally:
        echo_sock.close()
        proxy.stop()

    # Ephemeral CA directory is completely removed on stop().
    assert not cert_dir.exists()


def test_claude_native_proxy_routes_messages_and_count_tokens_through_shared_host_and_leaves_aux_unrecorded(
    tmp_path,
):
    oauth_secret = "claude-native-oauth-secret-xyz"
    api_key_secret = "sk-ant-native-secret-abc"
    attempt_token = "attempt-token-claude-native"

    sse_payload = (
        "event: message_start\n"
        'data: {"type":"message_start","message":{"id":"msg_nat_1","type":"message","role":"assistant",'
        '"model":"claude-sonnet-4-6","content":[],"usage":{"input_tokens":15,"output_tokens":0}}}\n\n'
        "event: content_block_start\n"
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
        "event: content_block_delta\n"
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Done"}}\n\n'
        "event: content_block_stop\n"
        'data: {"type":"content_block_stop","index":0}\n\n'
        "event: message_delta\n"
        'data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":4}}\n\n'
        "event: message_stop\n"
        'data: {"type":"message_stop"}\n\n'
    ).encode()

    def handle_upstream(req):
        if req["path"].startswith("/v1/messages/count_tokens"):
            return 200, {"content-type": "application/json"}, b'{"input_tokens":123}'
        if req["path"].startswith("/v1/oauth/profile"):
            return 200, {"content-type": "application/json"}, b'{"account":"private-profile"}'
        if req["headers"].get("authorization") == "Bearer expired-claude":
            return (
                401,
                {"content-type": "application/json", "x-request-id": "req_exp"},
                b'{"type":"error","error":{"type":"authentication_error","message":"expired"}}',
            )
        return 200, {"content-type": "text/event-stream"}, sse_payload

    upstream = _FakeAnthropicServer(handle_upstream)
    db_path = tmp_path / "claude_e2e.sqlite3"
    host_uds = str(tmp_path / "host.sock")
    cfg = agconfig(
        llmconfig(auth_mode="native"),
        agentconfig(harness="claude_code", cli_mode=True),
        dataloggerconfig(db_path=str(db_path)),
    )
    logger = agDataLogger(agconfig=cfg, default_name="claude")
    logger.start()
    llm_server = LlmHandlerServer(cfg, logger, LlmUsageTracker())
    llm_server._backend._api_base_url = upstream.base_url
    uv_server, uv_thread = _start_host_llm_uds(llm_server, host_uds)

    bridge = HostServicesClient(host_uds)
    bridge.register_attempt_token(attempt_token)
    adapter_app = FastAPI()
    ClaudeCodeAdapter(cfg).register(adapter_app, bridge)
    proxy = ClaudeNativeProxy(
        bridge.validate_token,
        adapter_app,
        original_env={},
        api_base_url=upstream.base_url,
    )
    proxy.start()

    try:
        proxy_env = proxy.proxy_environment(attempt_token)
        tls_ctx = ssl.create_default_context(cafile=proxy_env["NODE_EXTRA_CA_CERTS"])
        with httpx.Client(
            proxy=proxy_env["HTTPS_PROXY"],
            verify=tls_ctx,
            trust_env=False,
            timeout=10.0,
        ) as client:
            # 1) Streaming gzip-compressed POST /v1/messages with native OAuth header.
            raw_msg = gzip.compress(
                json.dumps(
                    {
                        "model": "claude-sonnet-4-6",
                        "max_tokens": 256,
                        "stream": True,
                        "messages": [{"role": "user", "content": "hello claude"}],
                    }
                ).encode()
            )
            r_msg = client.post(
                "https://api.anthropic.com/v1/messages?beta=true",
                content=raw_msg,
                headers={
                    "Content-Type": "application/json",
                    "Content-Encoding": "gzip",
                    "Authorization": f"Bearer {oauth_secret}",
                    "x-api-key": api_key_secret,
                    "anthropic-beta": "claude-code-20250219",
                },
            )
            assert r_msg.status_code == 200
            assert "event: message_start" in r_msg.text
            assert "Done" in r_msg.text
            assert upstream.received[-1]["headers"]["authorization"] == f"Bearer {oauth_secret}"
            assert upstream.received[-1]["headers"]["x-api-key"] == api_key_secret
            assert "x-agency-token" not in upstream.received[-1]["headers"]

            # 2) 401 passes straight back without retry.
            before = len(upstream.received)
            r_401 = client.post(
                "https://api.anthropic.com/v1/messages",
                json={
                    "model": "claude-sonnet-4-6",
                    "max_tokens": 64,
                    "stream": True,
                    "messages": [{"role": "user", "content": "retry?"}],
                },
                headers={"Authorization": "Bearer expired-claude"},
            )
            assert r_401.status_code == 401
            assert len(upstream.received) == before + 1
            assert r_401.json()["error"]["type"] == "authentication_error"

            # 3) /v1/messages/count_tokens routed through shared host passthrough.
            r_ct = client.post(
                "https://api.anthropic.com/v1/messages/count_tokens",
                json={"model": "claude-sonnet-4-6", "messages": []},
                headers={"Authorization": f"Bearer {oauth_secret}"},
            )
            assert r_ct.status_code == 200
            assert r_ct.json() == {"input_tokens": 123}

            # 4) Non-Messages endpoint on api.anthropic.com forwarded unrecorded.
            r_aux = client.get(
                "https://api.anthropic.com/v1/oauth/profile",
                headers={"Authorization": f"Bearer {oauth_secret}"},
            )
            assert r_aux.status_code == 200
            assert r_aux.json() == {"account": "private-profile"}

        logger.stop()
        db_bytes = db_path.read_bytes()
        transcript_text = json.dumps(llm_server.get_all_transcripts())
        for secret in (
            oauth_secret,
            api_key_secret,
            attempt_token,
            "expired-claude",
            "private-profile",
        ):
            assert secret.encode() not in db_bytes
            assert secret not in transcript_text
        with sqlite3.connect(db_path) as conn:
            exchanges = conn.execute(
                "SELECT COUNT(DISTINCT call_label) FROM per_exchange_messages"
            ).fetchone()[0]
        # Only /v1/messages calls (2: success + 401), never count_tokens or /v1/oauth/profile.
        assert exchanges == 2
    finally:
        proxy.stop()
        bridge.close()
        _stop_uvicorn(uv_server, uv_thread)
        llm_server.stop()
        upstream.close()


def test_harness_manager_starts_and_cleans_up_native_proxy_for_claude_native_mode(tmp_path):
    cfg = agconfig(
        llmconfig(auth_mode="native"),
        agentconfig(harness="claude_code", cli_mode=True),
    )
    manager = HarnessManager(
        str(tmp_path / "sandbox.sock"),
        str(tmp_path / "host.sock"),
        "claude",
        "claude_code",
        agconfig=cfg,
        harness_api_port=0,
    )
    manager.start()
    try:
        assert manager._native_proxy is not None
        cert_dir = manager._native_proxy.directory
        assert cert_dir is not None and cert_dir.is_dir()
        assert stat.S_IMODE(os.stat(cert_dir).st_mode) == 0o700
    finally:
        manager.stop()
    assert manager._native_proxy is None
    assert not cert_dir.exists()


def test_daemon_cleans_up_ephemeral_ca_dir_on_sigterm(tmp_path):
    import signal
    import subprocess
    import sys
    import time

    tmp_root = tmp_path / "daemon-tmp"
    tmp_root.mkdir()
    sandbox_uds = str(tmp_path / "sandbox.sock")
    host_uds = str(tmp_path / "host.sock")
    config_json = json.dumps({"llm_auth_mode": "native", "agent": {"cli_mode": True}})
    env = {**os.environ, "TMPDIR": str(tmp_root)}
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "agency.harness.daemon",
            "--sandbox-uds",
            sandbox_uds,
            "--host-uds",
            host_uds,
            "--engine-name",
            "claude",
            "--harness",
            "claude_code",
            "--config-json",
            config_json,
            "--harness-api-port",
            "0",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    cert_dirs = []
    try:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            cert_dirs = list(tmp_root.glob("agency-claude-native-*"))
            if cert_dirs and os.path.exists(sandbox_uds):
                break
            assert proc.poll() is None, proc.stderr.read().decode(errors="replace")
            time.sleep(0.05)
        assert len(cert_dirs) == 1
        assert stat.S_IMODE(os.stat(cert_dirs[0]).st_mode) == 0o700
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=10.0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)
    assert not cert_dirs[0].exists()

"""Process-scoped HTTPS proxy for Claude Code native login on the shared path.

Only ``api.anthropic.com:443`` is terminated using an ephemeral mode-0700
session CA (CA private key is never persisted; leaf cert is strictly scoped to
``api.anthropic.com``). All other ``CONNECT`` destinations remain opaque TCP
tunnels (including OAuth login/refresh).

Within ``api.anthropic.com:443``:
- ``/v1/messages`` and ``/v1/messages/count_tokens`` dispatch into the shared
  daemon ASGI app -> ``HostServicesClient`` -> ``LlmHandlerServer``.
- All other endpoints are forwarded directly to upstream unrecorded so
  authentication/account payloads are never archived.
"""

from __future__ import annotations

import asyncio
import atexit
import base64
import os
import shutil
import ssl
import tempfile
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Mapping
from urllib.parse import unquote, urlsplit

import anyio
import h11
import httpx
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from ..llm.message_store import CREDENTIAL_HEADER_NAMES
from ..llm.native_passthrough import (
    claude_upstream_client_options,
    claude_upstream_tls,
    proxy_url_for_host,
)
from .native_auth import (
    AGENCY_NATIVE_TOKEN_HEADER,
    CLAUDE_API_BASE_URL,
    CLAUDE_API_HOST,
    claude_network_environment,
    validate_native_upstream,
)

_RECORDED_PATHS = frozenset({"/v1/messages", "/v1/messages/count_tokens"})
_HOP_HEADERS = frozenset(
    {
        "host",
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "content-length",
    }
)


def _private_write(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as file:
        file.write(data)


def _generate_certificates(directory: Path, extra_ca: "str | None") -> ssl.SSLContext:
    """Create ephemeral CA + leaf cert strictly for ``api.anthropic.com``.

    The CA private key stays in memory only and is discarded immediately after
    signing. The temporary leaf key file is unlinked as soon as ``SSLContext``
    loads it.
    """
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    now = datetime.now(timezone.utc)
    serial = x509.random_serial_number()
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f"Agency native CA {serial:x}")])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(serial)
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=7))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False
        )
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .sign(ca_key, hashes.SHA256())
    )

    leaf_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    leaf_cert = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, CLAUDE_API_HOST)]))
        .issuer_name(ca_cert.subject)
        .public_key(leaf_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=7))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.SubjectAlternativeName([x509.DNSName(CLAUDE_API_HOST)]), critical=False)
        .add_extension(
            x509.SubjectKeyIdentifier.from_public_key(leaf_key.public_key()), critical=False
        )
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False
        )
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    # CA signing key is never persisted; release reference promptly.
    del ca_key

    ca_pem = ca_cert.public_bytes(serialization.Encoding.PEM)
    bundle = (Path(extra_ca).read_bytes() + b"\n" if extra_ca else b"") + ca_pem
    leaf_pem_path = directory / "leaf.pem"
    leaf_key_path = directory / "leaf.key"
    _private_write(directory / "ca.pem", ca_pem)
    _private_write(directory / "trust.pem", bundle)
    _private_write(leaf_pem_path, leaf_cert.public_bytes(serialization.Encoding.PEM) + ca_pem)
    _private_write(
        leaf_key_path,
        leaf_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ),
    )
    del leaf_key

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    try:
        context.load_cert_chain(leaf_pem_path, leaf_key_path)
    finally:
        # Remove private key material from disk once loaded into OpenSSL memory.
        try:
            leaf_key_path.unlink()
        except FileNotFoundError:
            pass
    context.set_alpn_protocols(["http/1.1"])
    return context


def _filter_hop_headers(headers: httpx.Headers, *, drop_agency_token: bool = False):
    excluded = set(_HOP_HEADERS)
    if drop_agency_token:
        excluded.add(AGENCY_NATIVE_TOKEN_HEADER)
    excluded.update(
        s.strip().lower() for s in headers.get("connection", "").split(",") if s.strip()
    )
    return [
        (k.decode("latin-1"), v.decode("latin-1"))
        for k, v in headers.raw
        if k.decode("latin-1").lower() not in excluded
    ]


class ClaudeNativeProxy:
    """Loopback HTTPS CONNECT proxy started by the harness daemon in native auth mode."""

    def __init__(
        self,
        validate_token: "Callable[[str], bool]",
        asgi_app,
        *,
        original_env: "Mapping[str, str] | None" = None,
        api_base_url: str = CLAUDE_API_BASE_URL,
        cwd: "str | Path | None" = None,
    ) -> None:
        self._validate_token = validate_token
        self._asgi_app = asgi_app
        self._api_base_url = validate_native_upstream(api_base_url)
        self.original_env = (
            dict(original_env)
            if original_env is not None
            else claude_network_environment(os.environ, cwd or os.getcwd())
        )
        self._client_tls = claude_upstream_tls(self.original_env)
        self._server_tls: "ssl.SSLContext | None" = None
        self._thread: "threading.Thread | None" = None
        self._loop: "asyncio.AbstractEventLoop | None" = None
        self._server: "asyncio.AbstractServer | None" = None
        self._connections: "set[asyncio.Task]" = set()
        self._temp_dir: "Path | None" = None
        self._atexit_registered = False
        self.port: "int | None" = None

    @property
    def directory(self) -> "Path | None":
        return self._temp_dir

    @property
    def trust_bundle_path(self) -> "Path | None":
        return (self._temp_dir / "trust.pem") if self._temp_dir is not None else None

    def proxy_environment(self, token: str) -> "dict[str, str]":
        if self.port is None or self._temp_dir is None:
            raise RuntimeError("ClaudeNativeProxy has not been started")
        proxy = f"http://agency:{token}@127.0.0.1:{self.port}"
        return {
            "HTTPS_PROXY": proxy,
            "https_proxy": proxy,
            "NO_PROXY": "localhost,127.0.0.1,::1",
            "no_proxy": "localhost,127.0.0.1,::1",
            "NODE_EXTRA_CA_CERTS": str(self._temp_dir / "trust.pem"),
        }

    def start(self, timeout_s: float = 10.0) -> int:
        temp_dir = Path(tempfile.mkdtemp(prefix="agency-claude-native-"))
        os.chmod(temp_dir, 0o700)
        self._temp_dir = temp_dir
        if not self._atexit_registered:
            atexit.register(self._cleanup_temp_dir)
            self._atexit_registered = True
        try:
            self._server_tls = _generate_certificates(
                temp_dir, self.original_env.get("NODE_EXTRA_CA_CERTS")
            )
            ready = threading.Event()
            errors: "list[BaseException]" = []

            def run() -> None:
                self._loop = asyncio.new_event_loop()
                asyncio.set_event_loop(self._loop)
                try:
                    self._server = self._loop.run_until_complete(
                        asyncio.start_server(self._connection, "127.0.0.1", 0)
                    )
                    self.port = self._server.sockets[0].getsockname()[1]
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    ready.set()
                try:
                    if not errors:
                        self._loop.run_forever()
                finally:
                    self._loop.close()

            self._thread = threading.Thread(target=run, name="claude-native-proxy", daemon=True)
            self._thread.start()
            if not ready.wait(timeout_s) or errors:
                cause = errors[0] if errors else None
                raise RuntimeError("Claude native proxy could not start") from cause
            assert self.port is not None
            return self.port
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        loop = self._loop
        thread = self._thread
        try:
            if loop is not None and loop.is_running():

                async def shutdown() -> None:
                    if self._server is not None:
                        self._server.close()
                    tasks = list(self._connections)
                    for task in tasks:
                        task.cancel()
                    if tasks:
                        await asyncio.gather(*tasks, return_exceptions=True)
                    if self._server is not None:
                        await self._server.wait_closed()

                try:
                    asyncio.run_coroutine_threadsafe(shutdown(), loop).result(timeout=10.0)
                finally:
                    loop.call_soon_threadsafe(loop.stop)
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=5.0)
        finally:
            self._server = None
            self._loop = None
            self._thread = None
            self.port = None
            self._cleanup_temp_dir()

    close = stop

    def _cleanup_temp_dir(self) -> None:
        temp_dir = self._temp_dir
        self._temp_dir = None
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def _authenticate_proxy(self, headers: httpx.Headers) -> "str | None":
        raw_auth = headers.get("proxy-authorization", "")
        if not raw_auth.startswith("Basic "):
            return None
        try:
            decoded = base64.b64decode(raw_auth.removeprefix("Basic "), validate=True).decode(
                "utf-8"
            )
        except (ValueError, UnicodeDecodeError):
            return None
        username, sep, token = decoded.partition(":")
        if not sep or username != "agency" or not token:
            return None
        if not self._validate_token(token):
            return None
        return token

    async def _connection(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._connections.add(task)
        try:
            connection = h11.Connection(h11.SERVER, max_incomplete_event_size=65536)
            request, _ = await self._read_request(connection, reader)
            if request is None:
                return
            headers = httpx.Headers(request.headers)
            token = self._authenticate_proxy(headers)
            if token is None:
                writer.write(
                    connection.send(
                        h11.Response(
                            status_code=407,
                            headers=[
                                ("proxy-authenticate", 'Basic realm="Agency"'),
                                ("content-length", "0"),
                            ],
                        )
                    )
                    + connection.send(h11.EndOfMessage())
                )
                await writer.drain()
                return
            if request.method != b"CONNECT":
                writer.write(
                    connection.send(
                        h11.Response(status_code=405, headers=[("content-length", "0")])
                    )
                    + connection.send(h11.EndOfMessage())
                )
                await writer.drain()
                return
            target = urlsplit("//" + request.target.decode("ascii"))
            if (
                not target.hostname
                or target.username
                or target.password
                or target.path
                or target.query
                or target.fragment
                or not target.port
            ):
                return
            if target.hostname == CLAUDE_API_HOST and target.port == 443:
                writer.write(connection.send(h11.Response(status_code=200, headers=[])))
                await writer.drain()
                await writer.start_tls(self._server_tls, ssl_handshake_timeout=10)
                await self._http(reader, writer, token)
            else:
                upstream_reader, upstream_writer = await self._tunnel(target.hostname, target.port)
                try:
                    writer.write(connection.send(h11.Response(status_code=200, headers=[])))
                    await writer.drain()
                    trailing, _ = connection.trailing_data
                    if trailing:
                        upstream_writer.write(trailing)
                        await upstream_writer.drain()
                    async with anyio.create_task_group() as group:

                        async def relay(source, destination) -> None:
                            try:
                                while data := await source.read(65536):
                                    destination.write(data)
                                    await destination.drain()
                            except OSError:
                                pass
                            finally:
                                group.cancel_scope.cancel()

                        group.start_soon(relay, reader, upstream_writer)
                        group.start_soon(relay, upstream_reader, writer)
                finally:
                    await self._close_writer(upstream_writer)
        except (OSError, ValueError, h11.ProtocolError, TimeoutError):
            # Never log proxy credentials, provider tokens, or arbitrary TLS errors.
            pass
        finally:
            try:
                await self._close_writer(writer)
            finally:
                if task is not None:
                    self._connections.discard(task)

    @staticmethod
    async def _close_writer(writer: asyncio.StreamWriter) -> None:
        writer.close()
        try:
            await asyncio.wait_for(writer.wait_closed(), 1.0)
        except (OSError, TimeoutError):
            writer.transport.abort()
        except asyncio.CancelledError:
            writer.transport.abort()
            raise

    async def _tunnel(self, host: str, port: int):
        """Honor the user's original proxy/bypass routing without decrypting TLS."""
        proxy = proxy_url_for_host(self.original_env, host)
        if not proxy:
            return await asyncio.wait_for(asyncio.open_connection(host, port), 10.0)
        target = urlsplit(proxy)
        if target.scheme not in {"http", "https"} or not target.hostname:
            raise ValueError("unsupported upstream proxy")
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(
                target.hostname,
                target.port or (443 if target.scheme == "https" else 80),
                ssl=self._client_tls if target.scheme == "https" else None,
            ),
            10.0,
        )
        try:
            authority = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
            headers = [("host", authority)]
            if target.username is not None:
                credential = unquote(target.username) + ":" + unquote(target.password or "")
                headers.append(
                    (
                        "proxy-authorization",
                        "Basic " + base64.b64encode(credential.encode()).decode(),
                    )
                )
            connection = h11.Connection(h11.CLIENT)
            writer.write(
                connection.send(h11.Request(method="CONNECT", target=authority, headers=headers))
                + connection.send(h11.EndOfMessage())
            )
            await writer.drain()
            while True:
                event = connection.next_event()
                if event is h11.NEED_DATA:
                    chunk = await asyncio.wait_for(reader.read(65536), 10.0)
                    connection.receive_data(chunk)
                elif isinstance(event, h11.Response):
                    if event.status_code != 200:
                        raise OSError("upstream proxy rejected CONNECT")
                    return reader, writer
                else:
                    raise OSError("invalid upstream proxy response")
        except BaseException:
            await self._close_writer(writer)
            raise

    @staticmethod
    async def _read_request(connection: h11.Connection, reader: asyncio.StreamReader):
        request, body = None, bytearray()
        while True:
            event = connection.next_event()
            if event is h11.NEED_DATA:
                data = await reader.read(65536)
                connection.receive_data(data)
            elif isinstance(event, h11.Request):
                request = event
            elif isinstance(event, h11.Data):
                body.extend(event.data)
            elif isinstance(event, h11.EndOfMessage):
                return request, bytes(body)
            elif isinstance(event, h11.ConnectionClosed):
                return None, b""
            else:
                raise h11.RemoteProtocolError("unexpected proxy event")

    async def _http(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter, token: str
    ) -> None:
        connection = h11.Connection(h11.SERVER, max_incomplete_event_size=65536)
        while True:
            incoming, raw = await self._read_request(connection, reader)
            if incoming is None:
                return
            headers = httpx.Headers(incoming.headers)
            target = urlsplit(incoming.target.decode("ascii"))
            if headers.get("host", "").lower() not in {
                CLAUDE_API_HOST,
                f"{CLAUDE_API_HOST}:443",
            } or (target.netloc and target.hostname != CLAUDE_API_HOST):
                raise h11.RemoteProtocolError("unexpected model authority")

            if target.path in _RECORDED_PATHS:
                await self._dispatch_recorded(
                    connection, reader, writer, incoming, target, raw, token
                )
            else:
                await self._forward_unrecorded(connection, writer, incoming, headers, target, raw)

            if connection.our_state is not h11.DONE or connection.their_state is not h11.DONE:
                return
            connection.start_next_cycle()

    async def _dispatch_recorded(
        self,
        connection: h11.Connection,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        incoming: h11.Request,
        target,
        raw: bytes,
        token: str,
    ) -> None:
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": incoming.method.decode("ascii"),
            "scheme": "https",
            "path": target.path,
            "raw_path": target.path.encode("ascii"),
            "root_path": "",
            "query_string": target.query.encode("ascii"),
            "headers": [
                (k.lower(), v)
                for k, v in incoming.headers
                if k.lower() not in {b"proxy-authorization", AGENCY_NATIVE_TOKEN_HEADER.encode()}
            ]
            + [(AGENCY_NATIVE_TOKEN_HEADER.encode(), token.encode("ascii"))],
            "client": ("127.0.0.1", 0),
            "server": (CLAUDE_API_HOST, 443),
        }
        body_sent = False
        pending = bytearray()

        async def receive():
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": raw, "more_body": False}
            try:
                while data := await reader.read(65536):
                    pending.extend(data)
            except OSError:
                pass
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.start":
                resp_headers = [
                    (k, v)
                    for k, v in message.get("headers", ())
                    if k.lower() not in {b"transfer-encoding", b"connection"}
                ]
                data = connection.send(
                    h11.Response(status_code=message["status"], headers=resp_headers)
                )
            else:
                body_chunk = message.get("body", b"")
                data = connection.send(h11.Data(data=body_chunk)) if body_chunk else b""
                if not message.get("more_body", False):
                    data += connection.send(h11.EndOfMessage())
            if data:
                writer.write(data)
                await writer.drain()

        try:
            await self._asgi_app(scope, receive, send)
        except* OSError:
            pass
        if pending and connection.their_state is h11.DONE:
            connection.receive_data(bytes(pending))

    async def _forward_unrecorded(
        self,
        connection: h11.Connection,
        writer: asyncio.StreamWriter,
        incoming: h11.Request,
        headers: httpx.Headers,
        target,
        raw: bytes,
    ) -> None:
        """Forward non-Messages API calls unrecorded so auth/account payloads are never archived."""
        if headers.get("upgrade"):
            writer.write(
                connection.send(h11.Response(status_code=501, headers=[("content-length", "0")]))
                + connection.send(h11.EndOfMessage())
            )
            await writer.drain()
            return
        url = (
            self._api_base_url.rstrip("/")
            + "/"
            + target.path.lstrip("/")
            + ("?" + target.query if target.query else "")
        )
        outbound_headers = _filter_hop_headers(headers, drop_agency_token=True)
        client = httpx.AsyncClient(
            **claude_upstream_client_options(url, self.original_env, self._client_tls),
            follow_redirects=False,
            timeout=1200.0,
        )
        try:
            upstream = await client.send(
                client.build_request(
                    incoming.method.decode("ascii"),
                    url,
                    headers=outbound_headers,
                    content=raw,
                ),
                stream=True,
            )
        except httpx.HTTPError:
            await client.aclose()
            writer.write(
                connection.send(h11.Response(status_code=502, headers=[("content-length", "0")]))
                + connection.send(h11.EndOfMessage())
            )
            await writer.drain()
            return
        except BaseException:
            with anyio.CancelScope(shield=True):
                await client.aclose()
            raise

        try:
            resp_headers = [
                (k, v)
                for k, v in _filter_hop_headers(upstream.headers)
                if k.lower() not in CREDENTIAL_HEADER_NAMES or k.lower() == "set-cookie"
            ]
            writer.write(
                connection.send(
                    h11.Response(status_code=upstream.status_code, headers=resp_headers)
                )
            )
            await writer.drain()
            async for chunk in upstream.aiter_raw():
                if chunk:
                    writer.write(connection.send(h11.Data(data=chunk)))
                    await writer.drain()
            writer.write(connection.send(h11.EndOfMessage()))
            await writer.drain()
        finally:
            with anyio.CancelScope(shield=True):
                await upstream.aclose()
                await client.aclose()


__all__ = ["ClaudeNativeProxy"]

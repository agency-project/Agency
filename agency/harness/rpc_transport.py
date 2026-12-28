"""HTTP over a private Unix socket or an authenticated Docker Desktop link."""

from __future__ import annotations

import hmac
from dataclasses import dataclass, field

import httpx
from starlette.datastructures import Headers

TRANSPORT_TOKEN_HEADER = "X-Agency-Transport-Token"
DESKTOP_CONTROL_PORT = 8767


@dataclass(frozen=True)
class NetworkPeer:
    url: str
    token: str = field(repr=False)


def rpc_client(
    endpoint: str | NetworkPeer,
    *,
    local_url: str,
    timeout: float | None = None,
    limits: httpx.Limits | None = None,
) -> httpx.Client:
    limits = limits if limits is not None else httpx.Limits()
    if isinstance(endpoint, NetworkPeer):
        return httpx.Client(
            base_url=endpoint.url,
            timeout=timeout,
            headers=_network_headers(endpoint),
            limits=limits,
            trust_env=False,
        )
    return httpx.Client(
        base_url=local_url,
        timeout=timeout,
        transport=httpx.HTTPTransport(uds=endpoint, verify=False, limits=limits),
        trust_env=False,
    )


def async_rpc_client(
    endpoint: str | NetworkPeer, *, local_url: str, timeout: float | None = None
) -> httpx.AsyncClient:
    if isinstance(endpoint, NetworkPeer):
        return httpx.AsyncClient(
            base_url=endpoint.url,
            timeout=timeout,
            headers=_network_headers(endpoint),
            trust_env=False,
        )
    return httpx.AsyncClient(
        transport=httpx.AsyncHTTPTransport(uds=endpoint),
        base_url=local_url,
        timeout=timeout,
        trust_env=False,
    )


def _network_headers(peer: NetworkPeer) -> dict[str, str]:
    if not peer.token:
        raise ValueError("A network RPC peer requires a transport token")
    return {TRANSPORT_TOKEN_HEADER: peer.token}


def authenticate_transport(scope, expected: str) -> bool:
    supplied = Headers(scope=scope).get(TRANSPORT_TOKEN_HEADER, "")
    if not expected or not hmac.compare_digest(supplied.encode(), expected.encode()):
        return False
    # Routes may forward native headers to a provider. Only the transport
    # boundary needs this credential.
    header_name = TRANSPORT_TOKEN_HEADER.lower().encode()
    scope["headers"] = [(key, value) for key, value in scope["headers"] if key != header_name]
    return True

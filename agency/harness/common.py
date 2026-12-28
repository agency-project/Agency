"""Small helpers shared by more than one route module in this package."""

from __future__ import annotations

import asyncio

import anyio
from fastapi import Request


def extract_bearer_token(request: Request) -> "str | None":
    auth = request.headers.get("authorization") or request.headers.get("x-api-key")
    if not auth:
        return None
    if auth.lower().startswith("bearer "):
        return auth[len("Bearer ") :].strip()
    return auth.strip()


async def wait_for_disconnect(request: Request) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass


async def run_until_disconnect(request: Request, operation):
    """Run after consuming the body. Return None on disconnect and await upstream cleanup."""
    worker = asyncio.create_task(operation)
    disconnect = asyncio.create_task(wait_for_disconnect(request))
    try:
        done, _ = await asyncio.wait({worker, disconnect}, return_when=asyncio.FIRST_COMPLETED)
        return None if disconnect in done else worker.result()
    finally:
        # Keep the attempt lease until cancellation has reached the provider.
        with anyio.CancelScope(shield=True):
            worker.cancel()
            disconnect.cancel()
            await asyncio.gather(worker, disconnect, return_exceptions=True)


__all__ = ["extract_bearer_token", "run_until_disconnect", "wait_for_disconnect"]

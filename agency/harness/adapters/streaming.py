"""Response streaming shared by every adapter that proxies the host LLM stream."""

from __future__ import annotations

import re

# How providers say a prompt exceeded the model's window (Anthropic, OpenAI,
# Bedrock, vLLM, LiteLLM's wrappers of them).
_CONTEXT_OVERFLOW = re.compile(
    r"prompt is too long|context[_ ]length[_ ]exceeded|maximum context length"
    r"|context length|context window|input is too long|too large for model"
    r"|exceeds? the maximum number of (?:input )?tokens",
    re.IGNORECASE,
)
_NOT_OVERFLOW = re.compile(r"rate limit|too many requests|per minute", re.IGNORECASE)


def is_context_overflow(message: str) -> bool:
    """Whether a backend error says the prompt exceeded the model's window."""
    return bool(_CONTEXT_OVERFLOW.search(message)) and not _NOT_OVERFLOW.search(message)


_STREAM_END = object()


async def with_keepalive(stream, interval_s: float):
    """Yield *stream*'s items, and None after every *interval_s* of silence (0 = never).

    One producer task reads the whole stream so it is never iterated from two tasks."""
    import asyncio

    if not interval_s:
        async for item in stream:
            yield item
        return
    queue: asyncio.Queue = asyncio.Queue()

    async def produce():
        try:
            async for item in stream:
                await queue.put((item, None))
        except Exception as exc:
            await queue.put((None, exc))
        else:
            await queue.put((_STREAM_END, None))

    producer = asyncio.create_task(produce())
    try:
        while True:
            try:
                item, exc = await asyncio.wait_for(queue.get(), interval_s)
            except asyncio.TimeoutError:
                yield None
                continue
            if exc is not None:
                raise exc
            if item is _STREAM_END:
                return
            yield item
    finally:
        producer.cancel()
        await asyncio.gather(producer, return_exceptions=True)


async def stream_response(
    router,
    token,
    context,
    model,
    formatter,
    *,
    keepalive_frame=None,
    keepalive_s: float = 0,
    error_frame=None,
    wait_for_upstream: bool = False,
    response_headers: "dict[str, str] | None" = None,
    **dispatch_kwargs,
):
    """A TUI interrupt must close the upstream request, not just its HTTP socket.

    With keepalive_s set, *keepalive_frame* is sent after that long without upstream output.
    An upstream error after a frame was sent becomes *error_frame(exc)* when one is given."""
    import anyio

    stream = router.dispatch_stream_async(token, context, **dispatch_kwargs)
    items = with_keepalive(stream, keepalive_s if keepalive_frame else 0)
    sent_frame = False
    upstream_started = False
    try:
        async for item in items:
            if item is None:
                if wait_for_upstream and not upstream_started:
                    continue
                sent_frame = True
                yield keepalive_frame
            else:
                upstream_started = True
                if item.get("type") == "done":
                    if response_headers is not None and isinstance(
                        item.get("provider_headers"), dict
                    ):
                        response_headers.update(item["provider_headers"])
                    for frame in formatter([item], model):
                        sent_frame = True
                        yield frame
    except Exception as exc:
        # Before any frame, start_streaming_response turns the error into an HTTP status.
        if not sent_frame or error_frame is None:
            raise
        yield error_frame(exc)
    finally:
        with anyio.CancelScope(shield=True):
            await items.aclose()
            await stream.aclose()


def context_overflow_message(message: str) -> "str | None":
    """For a context overflow, the provider's message worded so that every
    harness takes it for one; None for any other error. Claude Code compacts
    and retries on "prompt is too long"; Kimi and OpenCode match that or
    "maximum context"/"context length" (and, with Codex, the
    `context_length_exceeded` code `upstream_error_body` adds)."""
    if not is_context_overflow(message):
        return None
    if "prompt is too long" in message.lower():
        return message
    return f"prompt is too long (context length exceeded): {message}"


def upstream_error(exc: BaseException) -> "tuple[str, int, bool]":
    """(message, status_code, transient) for an upstream stream failure."""
    from ..clients.host_services_client import HostDispatchError

    if isinstance(exc, HostDispatchError):
        message = str(exc)
        return context_overflow_message(message) or message, exc.status_code, exc.transient
    return str(exc) or f"upstream stream failed: {type(exc).__name__}", 502, True


def upstream_error_body(exc: BaseException) -> "tuple[dict, int]":
    """The JSON error body and HTTP status for a failure before the first
    frame. An overflow carries OpenAI's `context_length_exceeded` code."""
    message, status, transient = upstream_error(exc)
    error = {"message": message, "type": "upstream_error", "transient": transient}
    if context_overflow_message(message) is not None:
        error["code"] = "context_length_exceeded"
    return {"error": error}, status


def provider_error_response(exc):
    """Preserve the provider's status, retry headers and body on both CLI protocols."""
    from fastapi.responses import JSONResponse, Response
    from ...llm.message_store import safe_response_headers

    body = getattr(exc, "provider_error", None)
    if not isinstance(body, (str, dict)):
        return None
    headers = safe_response_headers(getattr(exc, "provider_headers", None))
    response = JSONResponse if isinstance(body, dict) else Response
    return response(body, status_code=upstream_error(exc)[1], headers=headers)


async def run_until_disconnect(request, operation):
    """Cancel the host request when its CLI disconnects before the first byte."""
    import asyncio
    import anyio

    async def wait_for_disconnect():
        while (await request.receive())["type"] != "http.disconnect":
            pass

    worker = asyncio.create_task(operation)
    disconnect = asyncio.create_task(wait_for_disconnect())
    try:
        done, _ = await asyncio.wait({worker, disconnect}, return_when=asyncio.FIRST_COMPLETED)
        return None if disconnect in done else worker.result()
    finally:
        with anyio.CancelScope(shield=True):
            worker.cancel()
            disconnect.cancel()
            await asyncio.gather(worker, disconnect, return_exceptions=True)


async def auxiliary_response(request, operation):
    from fastapi.responses import Response

    result = await run_until_disconnect(request, operation)
    if result is None:
        return Response(status_code=499)
    status, headers, body = result
    return Response(content=body, status_code=status, headers=headers)


async def start_streaming_response(
    request, frames, *, error_response=None, response_headers: "dict[str, str] | None" = None
):
    """Return a StreamingResponse only once `frames` has produced its first frame.

    Starlette commits HTTP 200 as soon as it starts a StreamingResponse, so an
    upstream failure after that point reaches the client as a truncated SSE
    body ("incomplete chunked read") instead of the provider's error. Pulling
    the first frame first lets a pre-stream failure become a real HTTP error.
    """
    import anyio
    from fastapi.responses import JSONResponse, StreamingResponse

    from ..clients.host_services_client import HostDispatchError

    first_received = False
    try:
        first = await run_until_disconnect(request, anext(frames))
        if first is None:
            return JSONResponse({"error": "client disconnected"}, status_code=499)
        first_received = True
    except HostDispatchError as exc:
        if error_response is not None:
            response = error_response(exc)
            if response is not None:
                return response
        body, status = upstream_error_body(exc)
        return JSONResponse(body, status_code=status)
    except Exception as exc:
        # StopAsyncIteration (no events at all) lands here too.
        message = str(exc) or f"upstream stream failed: {type(exc).__name__}"
        return JSONResponse(
            {"error": {"message": message, "type": "upstream_error", "transient": True}},
            status_code=502,
        )
    finally:
        if not first_received:
            with anyio.CancelScope(shield=True):
                await frames.aclose()

    async def response_frames():
        try:
            yield first
            async for frame in frames:
                yield frame
        finally:
            await frames.aclose()

    return StreamingResponse(
        response_frames(),
        media_type="text/event-stream",
        headers=response_headers or None,
    )

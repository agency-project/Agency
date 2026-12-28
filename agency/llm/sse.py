"""Raw server-sent-event transport shared by the native-wire LLM backends."""

from __future__ import annotations

import json
from contextlib import ExitStack


def _iter_sse_frames(lines):
    """Yield ``(event_name, payload)`` for each non-empty, non-[DONE] SSE frame."""
    event_name: str | None = None
    data_lines: list[str] = []
    for line in lines:
        if not line:
            if data_lines:
                payload = "\n".join(data_lines)
                data_lines = []
                name = event_name
                event_name = None
                if payload != "[DONE]":
                    yield name, payload
            else:
                event_name = None
        elif line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].removeprefix(" "))
    if data_lines:
        payload = "\n".join(data_lines)
        if payload != "[DONE]":
            yield event_name, payload


class RawSseStream:
    """Raw SSE ``(event_name, data)`` frames over httpx, without SDK retries or
    auth mutation. ``close()`` releases the response and its client, once."""

    def __init__(self, response, cleanup: ExitStack, decode=json.loads) -> None:
        self.response = response
        self._cleanup = cleanup
        self._decode = decode

    def __iter__(self):
        for event_name, payload in _iter_sse_frames(self.response.iter_lines()):
            yield event_name, self._decode(payload)

    def close(self) -> None:
        self._cleanup.close()


def open_sse_stream(client, owner, *, decode=json.loads, check=None) -> RawSseStream:
    """Enter *owner*, a streaming-response context of *client*. On success the
    returned stream owns both; if entering or *check* fails, both are released."""
    with ExitStack() as cleanup:
        cleanup.callback(client.close)
        response = cleanup.enter_context(owner)
        if check is not None:
            check(response)
        return RawSseStream(response, cleanup.pop_all(), decode)

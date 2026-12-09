"""Bounded, bidirectional RPC on a private inherited socket."""

from __future__ import annotations

import base64
import json
import socket
import struct
import threading
import time
from concurrent.futures import Future
from select import poll, POLLOUT

from ..utils.agutil import format_exception
from ..llm.message_store import MessageBlock

PROTOCOL_VERSION = 1
MAX_CONTROL_BYTES = 16 * 1024 * 1024
MAX_DATA_BYTES = 128 * 1024 * 1024
MAX_PENDING_CALLS = 64
_WRITE_TIMEOUT = 30
_FRAME_LENGTH = struct.Struct("!I")


class EngineDisconnected(ConnectionError):
    pass


class EngineOperationError(RuntimeError):
    def __init__(self, message, *, code="operation_failed"):
        super().__init__(message)
        self.code = code


def apply_history_update(context, patch):
    store = context.message_store
    with store:
        if patch["op"] == "add":
            store.add_patch(
                patch["key"],
                [store.add_block(MessageBlock.from_payload(p)) for p in patch["blocks"]],
            )
        elif patch["op"] == "remove":
            store.remove_patch(patch["key"])
        elif patch["op"] == "clear":
            store.clear_patches()
        else:
            raise ValueError("Unrecognized history update")


def _encode(value):
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, bytes):
        return {"$bytes": base64.b64encode(value).decode("ascii")}
    if isinstance(value, tuple):
        return {"$tuple": [_encode(item) for item in value]}
    if isinstance(value, list):
        return [_encode(item) for item in value]
    if isinstance(value, dict):
        if all(isinstance(key, str) and not key.startswith("$") for key in value):
            return {key: _encode(item) for key, item in value.items()}
        return {"$mapping": [[_encode(key), _encode(item)] for key, item in value.items()]}
    raise TypeError(f"Engine IPC cannot transport {type(value).__name__}")


def _decode(value):
    if isinstance(value, list):
        return [_decode(item) for item in value]
    if not isinstance(value, dict):
        return value
    if value.keys() == {"$bytes"}:
        return base64.b64decode(value["$bytes"], validate=True)
    if value.keys() == {"$tuple"}:
        return tuple(_decode(item) for item in value["$tuple"])
    if value.keys() == {"$mapping"}:
        return {_decode(key): _decode(item) for key, item in value["$mapping"]}
    return {key: _decode(item) for key, item in value.items()}


class EngineChannel:
    def __init__(self, connection: socket.socket, *, max_bytes: int, operations=None, event=None):
        self._connection = connection
        self._max_bytes = max_bytes
        self._operations = operations if operations is not None else {}
        self._event = event
        self._condition = threading.Condition()
        self._write_lock = threading.Lock()
        self._pending: dict[int, Future] = {}
        self._active: set[int] = set()
        self._next_id = 0
        self.on_close = None
        self.closed = threading.Event()
        self._reader = threading.Thread(target=self._read, name="engine-ipc-reader", daemon=True)

    def start(self):
        self._reader.start()

    def call(self, operation: str, *args, reply_timeout=None, **kwargs):
        future = Future()
        with self._condition:
            if self.closed.is_set():
                raise EngineDisconnected("Engine IPC channel is closed")
            if len(self._pending) >= MAX_PENDING_CALLS:
                raise EngineOperationError("Too many pending engine IPC calls")
            self._next_id += 1
            identifier = self._next_id
            self._pending[identifier] = future
        try:
            self._send(["request", identifier, operation, args, kwargs])
            return future.result(timeout=reply_timeout)
        finally:
            with self._condition:
                self._pending.pop(identifier, None)

    def notify(self, operation: str, payload):
        self._send(["event", operation, payload])

    def _send(self, frame):
        payload = json.dumps(_encode(frame), ensure_ascii=True, separators=(",", ":")).encode()
        if len(payload) > self._max_bytes:
            raise EngineOperationError(f"Engine IPC frame exceeds {self._max_bytes} bytes")
        try:
            with self._write_lock:
                deadline = time.monotonic() + _WRITE_TIMEOUT
                self._write(_FRAME_LENGTH.pack(len(payload)), deadline)
                self._write(payload, deadline)
        except (OSError, ValueError) as error:
            self.close()
            raise EngineDisconnected("Engine IPC write failed") from error

    def _write(self, data, deadline):
        pending = memoryview(data)
        writable = None
        while pending:
            if time.monotonic() >= deadline:
                raise TimeoutError("Engine IPC frame write timed out")
            try:
                written = self._connection.send(pending, socket.MSG_DONTWAIT)
            except BlockingIOError:
                if writable is None:
                    writable = poll()
                    writable.register(self._connection.fileno(), POLLOUT)
                remaining_ms = int(max(0, deadline - time.monotonic()) * 1000)
                if not writable.poll(remaining_ms):
                    raise TimeoutError("Engine IPC peer stopped reading") from None
            else:
                if not written:
                    raise EngineDisconnected("Engine IPC peer stopped reading")
                pending = pending[written:]

    def _receive(self, length: int):
        data = bytearray(length)
        view = memoryview(data)
        while view:
            count = self._connection.recv_into(view)
            if not count:
                raise EOFError("Engine IPC peer exited")
            view = view[count:]
        return data

    def _read(self):
        try:
            while not self.closed.is_set():
                (length,) = _FRAME_LENGTH.unpack(self._receive(_FRAME_LENGTH.size))
                if length > self._max_bytes:
                    raise ValueError(f"Engine IPC frame exceeds {self._max_bytes} bytes")
                self._receive_frame(_decode(json.loads(self._receive(length))))
        except (OSError, EOFError, ValueError, TypeError, RuntimeError) as error:
            self.close(str(error))
        finally:
            self.close()

    def _receive_frame(self, frame):
        match frame:
            case ["reply", int(identifier), bool(ok), result]:
                if not ok and (
                    not isinstance(result, dict)
                    or not isinstance(result.get("message"), str)
                    or not isinstance(result.get("code"), str)
                ):
                    raise ValueError("Invalid engine IPC error reply")
                with self._condition:
                    future = self._pending.pop(identifier, None)
                if future is not None:
                    if ok:
                        future.set_result(result)
                    else:
                        future.set_exception(
                            EngineOperationError(result["message"], code=result["code"])
                        )
            case ["request", int(identifier), str(operation), tuple(args), dict(kwargs)]:
                with self._condition:
                    if self.closed.is_set():
                        raise EngineDisconnected("Engine IPC channel is closed")
                    if identifier in self._active or len(self._active) >= MAX_PENDING_CALLS:
                        raise ValueError("Duplicate or excessive incoming engine IPC calls")
                    self._active.add(identifier)
                try:
                    threading.Thread(
                        target=self._dispatch,
                        args=(identifier, operation, args, kwargs),
                        name=f"engine-ipc-{operation}",
                        daemon=True,
                    ).start()
                except RuntimeError:
                    self._finish_operation(identifier)
                    raise
            case ["event", str(operation), payload] if self._event is not None:
                self._event(operation, payload)
            case _:
                raise ValueError("Invalid engine IPC frame")

    def _dispatch(self, identifier, operation, args, kwargs):
        try:
            try:
                handler = self._operations.get(operation)
                if handler is None:
                    self._send(
                        [
                            "reply",
                            identifier,
                            False,
                            {
                                "code": "unsupported_operation",
                                "message": f"Unsupported engine operation: {operation}",
                            },
                        ]
                    )
                else:
                    result = handler(*args, **kwargs)
                    self._send(["reply", identifier, True, result])
            except EngineDisconnected:
                self.close()
            except BaseException as error:
                self._send(
                    [
                        "reply",
                        identifier,
                        False,
                        {
                            "code": "operation_failed",
                            "message": format_exception(error)[-16000:],
                        },
                    ]
                )
        except (EngineDisconnected, EngineOperationError):
            self.close()
        finally:
            self._finish_operation(identifier)

    def _finish_operation(self, identifier):
        with self._condition:
            self._active.discard(identifier)
            self._condition.notify_all()

    def close(self, reason="Engine IPC peer disconnected"):
        pending = None
        with self._condition:
            if not self.closed.is_set():
                self.closed.set()
                pending, self._pending = self._pending, {}
        if pending is not None:
            try:
                self._connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self._connection.close()
            for future in pending.values():
                future.set_exception(EngineDisconnected(reason))
            if self.on_close is not None:
                self.on_close(reason)

    def drain_operations(self, timeout: float | None) -> bool:
        with self._condition:
            return self._condition.wait_for(lambda: not self._active, timeout=timeout)

    def join_reader(self, timeout: float) -> None:
        if self._reader.ident is not None:
            self._reader.join(timeout)

"""The plugin control server: HTTP over a Unix socket, for the program that owns an agent.

It is separate from the host servers a run's harness talks to. Those accept the attempt token the
sandboxed harness holds; this one must never be reachable from the sandbox, because a plugin is
Python that runs on the host. So its socket lives in a directory no sandbox mounts, the socket and
the token file are owner-only, and every request needs the token.
"""

from __future__ import annotations

import hmac
import os
import secrets
import socket
import tempfile
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from ...plugin_infra import PluginNameConflictError, PluginReferenceError, UnknownPluginError
from ...utils.agutil import UDS_SUN_PATH_MAX, _agency_run_dir
from ...utils.serialized_server_construction import build_uvicorn_config
from .controller import NoActiveRunError

if TYPE_CHECKING:
    from .controller import PluginController

TOKEN_HEADER = "X-Agency-Plugin-Token"


def new_plugin_server_uds_path() -> str:
    """A fresh socket path in an owner-only directory that is not mounted into sandboxes (the
    gateway directory next to it is)."""
    import uuid

    directory = _agency_run_dir() / "plugin"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(directory, 0o700)
    path = str(directory / f"plugins-{uuid.uuid4().hex[:8]}.sock")
    if len(path) >= UDS_SUN_PATH_MAX:
        raise RuntimeError(
            f"Unix-domain socket path is {len(path)} bytes, which exceeds the "
            f"{UDS_SUN_PATH_MAX}-byte sockaddr_un.sun_path limit: {path!r}"
        )
    return path


def token_file_path(uds_path: str) -> str:
    return f"{uds_path}.token"


def _socket_has_listener(path: str) -> bool:
    """Whether something accepts connections on the Unix socket at *path*."""
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    probe.settimeout(1.0)
    try:
        probe.connect(path)
    except OSError:
        return False
    finally:
        probe.close()
    return True


class _Reference(BaseModel):
    """A registered plugin type with options, as a dictionary."""

    model_config = ConfigDict(extra="forbid")

    name: str
    options: dict = {}
    instance_name: "str | None" = None


class _AddRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reference: "str | _Reference"
    instance_name: "str | None" = None
    after: "str | None" = None
    scope: Literal["run", "agent"] = "agent"


class _RemoveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instance_name: str
    scope: Literal["run", "agent"] = "agent"
    withdraw_patches: bool = False


class _ReplaceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instance_name: str
    reference: "str | _Reference"
    scope: Literal["run", "agent"] = "agent"
    withdraw_patches: bool = False


def _reference_of(value) -> "str | dict":
    return value if isinstance(value, str) else value.model_dump()


def _respond(call) -> JSONResponse:
    """The JSON response for a controller call: 404 for an unknown plugin, 409 for a name that
    is taken or a run that is not there, 422 for anything else that goes wrong (a reference that
    does not resolve, a plugin that raises while it attaches)."""
    try:
        return JSONResponse(call())
    except UnknownPluginError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except (PluginNameConflictError, NoActiveRunError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=409)
    except (PluginReferenceError, ValueError, TypeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    except KeyError as exc:
        return JSONResponse({"error": str(exc.args[0]) if exc.args else ""}, status_code=422)
    except Exception as exc:  # noqa: BLE001 - a plugin's own error, reported to the caller
        return JSONResponse({"error": f"{type(exc).__name__}: {exc}"}, status_code=422)


class HostPluginServer:
    def __init__(
        self,
        controller: "PluginController",
        *,
        uds_path: "str | None" = None,
        token: "str | None" = None,
        startup_timeout_s: float = 10.0,
        shutdown_timeout_s: float = 10.0,
    ) -> None:
        self._controller = controller
        self._uds_path = uds_path
        self._token = token
        self._startup_timeout_s = startup_timeout_s
        self._shutdown_timeout_s = shutdown_timeout_s
        self._lifecycle_lock = threading.RLock()
        self._published_token = False
        self._server: "uvicorn.Server | None" = None
        self._thread: "threading.Thread | None" = None

    @property
    def uds_path(self) -> "str | None":
        return self._uds_path

    @property
    def token(self) -> "str | None":
        return self._token

    @property
    def running(self) -> bool:
        server, thread = self._server, self._thread
        return bool(server is not None and server.started and thread and thread.is_alive())

    # -- routes -----------------------------------------------------------------------

    def _check_token(self, candidate: "str | None") -> None:
        expected = self._token
        try:
            valid = (
                isinstance(candidate, str)
                and expected is not None
                and hmac.compare_digest(expected.encode(), candidate.encode())
            )
        except UnicodeEncodeError:
            valid = False
        if not valid:
            raise HTTPException(status_code=401, detail="missing or wrong plugin server token")

    def build_app(self) -> FastAPI:
        server = self

        def authorize(token: "str | None" = Header(default=None, alias=TOKEN_HEADER)) -> None:
            server._check_token(token)

        app = FastAPI(dependencies=[Depends(authorize)])
        controller = self._controller

        @app.get("/plugins")
        def _names() -> JSONResponse:
            return _respond(controller.names)

        @app.post("/plugins/add")
        def _add(request: _AddRequest) -> JSONResponse:
            return _respond(
                lambda: controller.add(
                    _reference_of(request.reference),
                    instance_name=request.instance_name,
                    after=request.after,
                    scope=request.scope,
                )
            )

        @app.post("/plugins/remove")
        def _remove(request: _RemoveRequest) -> JSONResponse:
            return _respond(
                lambda: controller.remove(
                    request.instance_name,
                    scope=request.scope,
                    withdraw_patches=request.withdraw_patches,
                )
            )

        @app.post("/plugins/replace")
        def _replace(request: _ReplaceRequest) -> JSONResponse:
            return _respond(
                lambda: controller.replace(
                    request.instance_name,
                    _reference_of(request.reference),
                    scope=request.scope,
                    withdraw_patches=request.withdraw_patches,
                )
            )

        return app

    # -- lifecycle --------------------------------------------------------------------

    def start(self) -> str:
        """Start serving and return the socket path. The token goes to ``<socket>.token``."""
        with self._lifecycle_lock:
            if self.running:
                return self._uds_path
            if self._uds_path is None:
                self._uds_path = new_plugin_server_uds_path()
            if self._token is None:
                self._token = secrets.token_hex(24)
            Path(self._uds_path).parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            if _socket_has_listener(self._uds_path):
                raise RuntimeError(
                    f"another process is already listening on {self._uds_path!r}; "
                    "an explicit plugin socket path serves one agent"
                )
            server = uvicorn.Server(
                build_uvicorn_config(self.build_app(), uds=self._uds_path, log_level="warning")
            )
            thread = threading.Thread(target=server.run, daemon=True, name="host-plugin-server")
            self._server, self._thread = server, thread
            thread.start()
            deadline = time.monotonic() + self._startup_timeout_s
            while time.monotonic() < deadline and not server.started and thread.is_alive():
                time.sleep(0.01)
            if not server.started:
                server.should_exit = True
                server.force_exit = True
                thread.join(timeout=self._shutdown_timeout_s)
                self._server = self._thread = None
                raise RuntimeError("the plugin server did not start within the configured timeout")
            try:
                os.chmod(self._uds_path, 0o600)
                # A stale token may have the wrong mode. Publish a fresh owner-only
                # file atomically, without following or truncating the old path.
                with tempfile.NamedTemporaryFile(
                    mode="w", dir=Path(self._uds_path).parent, delete_on_close=False
                ) as handle:
                    handle.write(self._token)
                    handle.close()
                    os.replace(handle.name, token_file_path(self._uds_path))
                    self._published_token = True
            except BaseException:
                self.stop()
                raise
            return self._uds_path

    def stop(self) -> None:
        with self._lifecycle_lock:
            server, thread = self._server, self._thread
            if server is not None:
                server.should_exit = True
            if thread is not None:
                thread.join(timeout=self._shutdown_timeout_s)
                if thread.is_alive():
                    if server is not None:
                        server.force_exit = True
                    thread.join(timeout=self._shutdown_timeout_s)
                if thread.is_alive():
                    raise RuntimeError("the plugin server did not stop within the timeout")
            self._server = self._thread = None
            # Only what this server made: a server that never started owns no files, and a
            # path someone else listens on is not ours to remove.
            if server is not None and self._uds_path is not None:
                paths = [self._uds_path]
                if self._published_token:
                    paths.insert(0, token_file_path(self._uds_path))
                    self._published_token = False
                for path in paths:
                    try:
                        os.unlink(path)
                    except FileNotFoundError:
                        pass

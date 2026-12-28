"""The plugins view's backend: which plugins exist, what an agent's plugins are, turning them on
and off, and each plugin's log.

The webui server is a separate process from the agents. It reaches an agent's plugins only through
that agent's plugin control server (a token-protected Unix socket), found from the agent's own data
log, and reads each plugin's log from the same data log. A plugin can be added only if it is one of
the plugins found in the plugins directory, so the webui never asks an agent to load code from any
other place. The control server's token is read from its owner-only file for each request and never
appears in a response.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import sqlite3
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from .plugin_diffs import patch_diffs, step_diffs

CONTROL_SERVER_TOKEN_HEADER = "X-Agency-Plugin-Token"
CONTROL_SERVER_EVENT = "plugin_server_started"
LOG_EVENT_TYPES = (
    "plugin_applied",
    "plugin_error",
    "plugin_added",
    "plugin_removed",
    "plugin_replaced",
)
DEFAULT_LOG_PAGE_SIZE = 50
MAXIMUM_LOG_PAGE_SIZE = 200
MAXIMUM_ENTRY_CHARACTERS = 20_000
KEPT_PATCHES_OF_LARGE_ENTRY = 20
CONTROL_SERVER_TIMEOUT_S = 15.0

NOT_ENABLED_MESSAGE = (
    "This agent has no plugin control server. Start the agent with "
    "agconfig.plugin.server_enabled set to turn plugins on and off from here."
)
STOPPED_MESSAGE = "This agent's plugin control server is no longer running."
UNTRUSTED_MESSAGE = (
    "This agent's plugin control server socket or token file is not owner-only, so the webui "
    "does not use it."
)
NOT_LOCAL_MESSAGE = (
    "Plugins can only be changed from this machine: open the webui at http://localhost, for "
    "example through an SSH tunnel to its port."
)
UNREACHABLE_MESSAGE = "This agent's plugin control server did not answer."


@dataclass(frozen=True)
class ControlServerLocation:
    state: Literal["available", "not_enabled", "stopped", "untrusted"]
    message: str = ""
    uds_path: "str | None" = None
    token_file: "str | None" = None


class ControlServerProblem(Exception):
    """The control server cannot be used, or it refused a request."""

    def __init__(self, status: int, message: str, state: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.state = state


# -- finding an agent's control server ---------------------------------------------------------


def _open_readonly(path: "str | Path") -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5)


def _latest_server_payload(database: "str | Path") -> "dict | None":
    if not Path(database).is_file():
        return None
    connection = _open_readonly(database)
    try:
        row = connection.execute(
            "SELECT payload FROM events WHERE type = ? ORDER BY id DESC LIMIT 1",
            (CONTROL_SERVER_EVENT,),
        ).fetchone()
    except sqlite3.Error:
        return None
    finally:
        connection.close()
    try:
        payload = json.loads(row[0]) if row else None
    except ValueError:
        return None
    return payload if isinstance(payload, dict) else None


def _owner_only(path: str, *, socket_file: bool) -> "bool | None":
    """True when *path* is a socket (or regular file) of this user that nobody else can use,
    False when it is not, None when it does not exist."""
    try:
        info = os.stat(path)
    except FileNotFoundError:
        return None
    kind_matches = stat.S_ISSOCK(info.st_mode) if socket_file else stat.S_ISREG(info.st_mode)
    return kind_matches and info.st_uid == os.getuid() and not info.st_mode & 0o077


def locate_control_server(agent_database: "str | Path") -> ControlServerLocation:
    """Where an agent's control server listens, from the agent's data log. The log is not
    trusted blindly: the token file must be the one named after the socket, and both must belong
    to this user and be owner-only, so a log can never make the webui send a token to a socket
    or read a file that is not the control server's."""
    payload = _latest_server_payload(agent_database)
    if payload is None:
        return ControlServerLocation("not_enabled", NOT_ENABLED_MESSAGE)
    uds_path, token_file = payload.get("uds_path"), payload.get("token_file")
    if (
        not isinstance(uds_path, str)
        or not os.path.isabs(uds_path)
        or token_file != f"{uds_path}.token"
    ):
        return ControlServerLocation("untrusted", UNTRUSTED_MESSAGE)
    socket_state = _owner_only(uds_path, socket_file=True)
    if socket_state is None:
        return ControlServerLocation("stopped", STOPPED_MESSAGE)
    token_state = _owner_only(token_file, socket_file=False)
    if token_state is None:
        return ControlServerLocation("stopped", STOPPED_MESSAGE)
    if not (socket_state and token_state):
        return ControlServerLocation("untrusted", UNTRUSTED_MESSAGE)
    return ControlServerLocation("available", "", uds_path, token_file)


# -- talking to it ---------------------------------------------------------------------------


def _error_text(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:500]
    if isinstance(body, dict):
        detail = body.get("error", body.get("detail"))
        if isinstance(detail, str):
            return detail
        if detail is not None:
            return json.dumps(detail)[:500]
    return json.dumps(body)[:500]


def control_server_request(
    location: ControlServerLocation, method: str, path: str, body: "dict | None" = None
) -> dict:
    """One request to the control server at *location*. Returns the JSON body of a success; a
    refusal or an unreachable server raises ``ControlServerProblem`` carrying the status to
    answer with."""
    if location.state != "available" or location.uds_path is None or location.token_file is None:
        raise ControlServerProblem(409, location.message, location.state)
    try:
        token = Path(location.token_file).read_text(encoding="utf-8").strip()
    except OSError:
        raise ControlServerProblem(409, STOPPED_MESSAGE, "stopped") from None
    try:
        with httpx.Client(
            transport=httpx.HTTPTransport(uds=location.uds_path),
            base_url="http://plugins",
            headers={CONTROL_SERVER_TOKEN_HEADER: token},
            timeout=CONTROL_SERVER_TIMEOUT_S,
        ) as client:
            response = client.request(method, path, json=body)
    except httpx.TransportError:
        raise ControlServerProblem(502, UNREACHABLE_MESSAGE, "unreachable") from None
    if response.is_success:
        return response.json()
    status = response.status_code if response.status_code in (401, 404, 409, 422) else 502
    raise ControlServerProblem(status, _error_text(response), "refused")


# -- what is available and what is on --------------------------------------------------------


def _plugins_directory(provider: "Callable[[], Path | None]") -> Path:
    from ...plugin_infra.discovery import default_plugins_directory

    return provider() or default_plugins_directory()


def available_plugins(directory: Path) -> "list[dict]":
    from ...plugin_infra.discovery import discover_plugins

    return [plugin.to_dict() for plugin in discover_plugins(directory)]


def display_names(available: "list[dict]") -> "dict[str, str]":
    """Each available plugin's registered name with the public name the plugins view shows."""
    return {plugin["name"]: plugin["display_name"] for plugin in available}


def _with_enablement(
    available: "list[dict]", active: "list[str]", configured: "list[str]", options: dict
) -> list:
    """*available* marked on or off. ``values`` holds the option values of a plugin that is on,
    and is None when it is off or the agent does not report them."""
    names = set(active) | set(configured)
    return [
        {
            **plugin,
            "instances": [plugin["name"]] if plugin["name"] in names else [],
            "enabled": plugin["name"] in names,
            "values": options.get(plugin["name"]) if plugin["name"] in names else None,
            "enabled_in_run": plugin["name"] in set(active),
            "enabled_in_configuration": plugin["name"] in set(configured),
        }
        for plugin in available
    ]


def agent_plugin_state(database: "str | Path", directory: Path) -> dict:
    """The plugins an agent has on, as its control server reports them, with every available
    plugin marked on or off. An agent whose control server cannot be used reports why and has
    nothing on."""
    available = available_plugins(directory)
    location = locate_control_server(database)
    state: dict = {
        "control_server": {"state": location.state, "message": location.message},
        "running": False,
        "active": [],
        "configured": [],
    }
    options: dict = {}
    if location.state == "available":
        try:
            names = control_server_request(location, "GET", "/plugins")
        except ControlServerProblem as problem:
            state["control_server"] = {"state": problem.state, "message": problem.message}
        else:
            state.update(
                running=bool(names.get("running")),
                active=list(names.get("active") or []),
                configured=list(names.get("configured") or []),
            )
            options = dict(names.get("options") or {})
    state["available"] = _with_enablement(available, state["active"], state["configured"], options)
    return state


# -- logs ------------------------------------------------------------------------------------


def _bounded(payload: dict) -> dict:
    """An entry no larger than a page of a browser can hold: a very long list of patches keeps
    its first few and says how many it had."""
    if len(json.dumps(payload, default=str)) <= MAXIMUM_ENTRY_CHARACTERS:
        return payload
    patches = payload.get("patches")
    if isinstance(patches, list) and len(patches) > KEPT_PATCHES_OF_LARGE_ENTRY:
        return {
            **payload,
            "patches": patches[:KEPT_PATCHES_OF_LARGE_ENTRY],
            "patches_omitted": len(patches) - KEPT_PATCHES_OF_LARGE_ENTRY,
        }
    return payload


def _plugin_of(payload: dict) -> "str | None":
    """The instance name a log row belongs to. An error row names its handler as
    ``instance.handler``."""
    who = payload.get("plugin")
    return who if isinstance(who, str) else None


def _instance_of(row_type: str, who: "str | None") -> "str | None":
    if who is not None and row_type == "plugin_error":
        return who.rsplit(".", 1)[0]
    return who


def _belongs_to(row_type: str, who: "str | None", instance_name: str) -> bool:
    if who is None:
        return False
    if row_type == "plugin_error":
        return who == instance_name or who.rsplit(".", 1)[0] == instance_name
    return who == instance_name


def plugin_logs(
    database: "str | Path",
    *,
    plugin: "str | None" = None,
    limit: int = DEFAULT_LOG_PAGE_SIZE,
    before: "str | None" = None,
    after: "str | None" = None,
    ids: "list[str] | None" = None,
) -> dict:
    """A page of plugin log rows of one agent, newest first. *plugin* keeps only that plugin
    instance's rows; *before* is the ``next_before`` of the page before; *after* keeps only the
    rows newer than that row id, so a page that is already shown can be brought up to date; *ids*
    keeps only the rows with those ids (at most one page of them), so rows already shown can be
    read again. A ``plugin_applied`` row that lists patches also carries ``diffs``, one line diff
    per patch. A row whose ``details`` hold ``text_steps`` carries ``step_diffs``, one diff per
    step, and its payload leaves the texts of the steps out."""
    limit = max(1, min(int(limit), MAXIMUM_LOG_PAGE_SIZE))
    wanted = list(ids)[:MAXIMUM_LOG_PAGE_SIZE] if ids else []
    if wanted:
        limit = MAXIMUM_LOG_PAGE_SIZE
    if not Path(database).is_file():
        return {"entries": [], "next_before": None, "plugins": []}
    marks = ",".join("?" for _ in LOG_EVENT_TYPES)
    connection = _open_readonly(database)
    try:
        rows = connection.execute(
            f"SELECT id, type, timestamp, payload FROM events WHERE type IN ({marks}) "
            + ("AND id < ? " if before else "")
            + ("AND id > ? " if after else "")
            + (f"AND id IN ({','.join('?' for _ in wanted)}) " if wanted else "")
            + "ORDER BY id DESC",
            (
                *LOG_EVENT_TYPES,
                *((before,) if before else ()),
                *((after,) if after else ()),
                *wanted,
            ),
        )
        entries: "list[dict]" = []
        more = False
        for row_id, row_type, timestamp, raw in rows:
            try:
                payload = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(payload, dict):
                continue
            who = _plugin_of(payload)
            if plugin is not None and not _belongs_to(row_type, who, plugin):
                continue
            if len(entries) == limit:
                more = True
                break
            details = payload.get("details")
            text_steps = details.get("text_steps") if isinstance(details, dict) else None
            if text_steps is not None:
                kept = {key: value for key, value in details.items() if key != "text_steps"}
                payload = {**payload, "details": kept}
            entry = {
                "id": row_id,
                "type": row_type,
                "timestamp": timestamp,
                "plugin": _instance_of(row_type, who),
                "payload": _bounded(payload),
            }
            patches = payload.get("patches")
            if row_type == "plugin_applied" and isinstance(patches, list) and patches:
                entry["diffs"] = patch_diffs(connection, patches[:KEPT_PATCHES_OF_LARGE_ENTRY])
            if isinstance(text_steps, dict):
                entry["step_diffs"] = step_diffs(text_steps)
            entries.append(entry)
        seen = {
            _instance_of(row_type, who)
            for row_type, who in connection.execute(
                f"SELECT DISTINCT type, json_extract(payload, '$.plugin') FROM events "
                f"WHERE type IN ({marks})",
                LOG_EVENT_TYPES,
            )
            if isinstance(who, str)
        }
    except sqlite3.Error:
        return {"entries": [], "next_before": None, "plugins": []}
    finally:
        connection.close()
    return {
        "entries": entries,
        "next_before": entries[-1]["id"] if more and entries else None,
        "plugins": sorted(name for name in seen if name),
    }


# -- requests --------------------------------------------------------------------------------


class _AddRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plugin: str
    options: dict = {}
    instance_name: "str | None" = None
    scope: Literal["run", "agent"] = "agent"


class _RemoveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instance_name: str
    scope: Literal["run", "agent"] = "agent"
    withdraw_patches: bool = False


class _ReplaceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instance_name: str
    plugin: str
    options: dict = {}
    scope: Literal["run", "agent"] = "agent"
    withdraw_patches: bool = False


def _problem_response(problem: ControlServerProblem) -> JSONResponse:
    return JSONResponse(
        {"error": problem.message, "control_server": problem.state}, status_code=problem.status
    )


def _is_this_machine(host: "str | None") -> bool:
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return (getattr(address, "ipv4_mapped", None) or address).is_loopback


def _refuse_a_change_from_elsewhere(request: Request) -> "JSONResponse | None":
    """The webui has no login and may listen on every interface, while a plugin runs on the host as
    the agent's user. So a change is taken only from a browser on this machine that was pointed at
    this machine by name: not through a proxy, and not from a page of another site."""
    try:
        host = urlsplit(f"//{request.headers.get('host', '')}")
        origin = request.headers.get("origin")
        local = (
            _is_this_machine(request.client.host if request.client else None)
            and _is_this_machine(host.hostname)
            and not {"forwarded", "x-forwarded-for", "x-real-ip"} & set(request.headers)
            and (origin is None or urlsplit(origin).netloc == host.netloc)
        )
    except ValueError:
        local = False
    return None if local else JSONResponse({"error": NOT_LOCAL_MESSAGE}, status_code=403)


def create_router(
    known_agents: "Callable[[], dict[str, str]]",
    plugins_directory: "Callable[[], Path | None]" = lambda: None,
) -> APIRouter:
    """The plugins routes. *known_agents* gives agent name to data log path;
    *plugins_directory* gives the directory the available plugins are found in (None is the
    default directory)."""
    router = APIRouter(prefix="/api/plugins")

    def database_of(agname: str) -> "str | None":
        return known_agents().get(agname)

    def unknown_agent(agname: str) -> JSONResponse:
        return JSONResponse({"error": f"unknown agent {agname!r}"}, status_code=404)

    def reference_of(plugin: str, options: dict) -> "dict | JSONResponse":
        directory = _plugins_directory(plugins_directory)
        known = {item["reference"]: item for item in available_plugins(directory)}
        if plugin not in known:
            return JSONResponse(
                {"error": "that plugin is not one of the plugins in the plugins directory"},
                status_code=422,
            )
        # An agent with no run in progress only records the options; a misspelled one would
        # surface at the next run, so a plugin that declares its options is checked here.
        declared = [option["name"] for option in known[plugin]["options"]]
        unknown = sorted(set(options) - set(declared))
        if declared and unknown:
            return JSONResponse(
                {"error": f"unknown option(s) {unknown}; the plugin's options are {declared}"},
                status_code=422,
            )
        return {"name": plugin, "options": options}

    @router.get("/available")
    async def available() -> JSONResponse:
        directory = _plugins_directory(plugins_directory)
        plugins = await asyncio.to_thread(available_plugins, directory)
        return JSONResponse({"directory": str(directory), "plugins": plugins})

    @router.get("/agents")
    async def agents() -> JSONResponse:
        def locate() -> list:
            return [
                {"agname": agname, "control_server": locate_control_server(database).state}
                for agname, database in sorted(known_agents().items())
            ]

        return JSONResponse({"agents": await asyncio.to_thread(locate)})

    @router.get("/agents/{agname}")
    async def agent_state(agname: str) -> JSONResponse:
        database = database_of(agname)
        if database is None:
            return unknown_agent(agname)
        directory = _plugins_directory(plugins_directory)
        state = await asyncio.to_thread(agent_plugin_state, database, directory)
        return JSONResponse({"agname": agname, **state})

    def mutate(agname: str, path: str, body: dict) -> JSONResponse:
        database = database_of(agname)
        if database is None:
            return unknown_agent(agname)
        try:
            result = control_server_request(locate_control_server(database), "POST", path, body)
        except ControlServerProblem as problem:
            return _problem_response(problem)
        return JSONResponse({"agname": agname, **result})

    @router.post("/agents/{agname}/add")
    async def add(agname: str, request: _AddRequest, http: Request) -> JSONResponse:
        refusal = _refuse_a_change_from_elsewhere(http)
        if refusal is not None:
            return refusal
        reference = reference_of(request.plugin, request.options)
        if isinstance(reference, JSONResponse):
            return reference
        body = {"reference": reference, "scope": request.scope}
        if request.instance_name:
            body["instance_name"] = request.instance_name
        return await asyncio.to_thread(mutate, agname, "/plugins/add", body)

    @router.post("/agents/{agname}/remove")
    async def remove(agname: str, request: _RemoveRequest, http: Request) -> JSONResponse:
        refusal = _refuse_a_change_from_elsewhere(http)
        if refusal is not None:
            return refusal
        return await asyncio.to_thread(mutate, agname, "/plugins/remove", request.model_dump())

    @router.post("/agents/{agname}/replace")
    async def replace(agname: str, request: _ReplaceRequest, http: Request) -> JSONResponse:
        refusal = _refuse_a_change_from_elsewhere(http)
        if refusal is not None:
            return refusal
        reference = reference_of(request.plugin, request.options)
        if isinstance(reference, JSONResponse):
            return reference
        body = {
            "instance_name": request.instance_name,
            "reference": reference,
            "scope": request.scope,
            "withdraw_patches": request.withdraw_patches,
        }
        return await asyncio.to_thread(mutate, agname, "/plugins/replace", body)

    @router.get("/agents/{agname}/logs")
    async def logs(
        agname: str,
        plugin: "str | None" = None,
        limit: int = DEFAULT_LOG_PAGE_SIZE,
        before: "str | None" = None,
        after: "str | None" = None,
        ids: "str | None" = None,
    ) -> JSONResponse:
        database = database_of(agname)
        if database is None:
            return unknown_agent(agname)
        directory = _plugins_directory(plugins_directory)
        page = await asyncio.to_thread(
            plugin_logs,
            database,
            plugin=plugin or None,
            limit=limit,
            before=before or None,
            after=after or None,
            ids=[part for part in (ids or "").split(",") if part] or None,
        )
        names = await asyncio.to_thread(lambda: display_names(available_plugins(directory)))
        return JSONResponse({"agname": agname, **page, "display_names": names})

    return router

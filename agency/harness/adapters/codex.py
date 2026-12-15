"""codex interactive PTY adapter and model-protocol translation."""

from __future__ import annotations

import anyio
import copy
import json
import os
import subprocess
import uuid
from functools import partial
from pathlib import Path

from fastapi import Request

from ...llm.response_check import tool_arguments_complete
from ...llm.message_store import with_tool_schema
from ...llm.openai_responses import RESPONSES_TOOL_CHOICE_FIELDS
from ...llm.portable_content import (
    block_remainder,
    foreign_block_fields_from_agency,
    provider_envelope,
    remainder,
)
from ...native_harness.usage import prompt_tokens
from .. import agharness
from ...llm.message_store import extract_native_auth_headers
from ..native_auth import (
    AGENCY_NATIVE_TOKEN_HEADER,
    CODEX_NATIVE_PROVIDER_NAME,
    NATIVE_PROVIDER,
)
from .base import AdapterRuntime, AttemptResult, HarnessAdapter, fetch_context_limit
from ..pins import managed_binary
from ..common import extract_bearer_token
from .pty.driver import _HookPtyDriver, run_pty_attempt
from .streaming import start_streaming_response, stream_response, upstream_error


def _supports_no_daemon(binary: str) -> bool:
    """Whether this Codex build has the shared background server, and with it
    the ``--no-daemon`` option that keeps a session's tools in the launched
    process tree. Asked without a terminal so the probe cannot read the tty."""
    try:
        help_text = subprocess.run(
            [binary, "--help"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            start_new_session=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return False
    return "--no-daemon" in help_text


# Top-level Codex CLI options that consume the following argv token as a value,
# so we can locate the subcommand (if any) in caller-supplied `cli_args`.
_CODEX_VALUE_OPTIONS = frozenset(
    {
        "-c",
        "--config",
        "--enable",
        "--disable",
        "--remote",
        "--remote-auth-token-env",
        "-i",
        "--image",
        "-m",
        "--model",
        "--local-provider",
        "-p",
        "--profile",
        "-s",
        "--sandbox",
        "-C",
        "--cd",
        "--add-dir",
        "-a",
        "--ask-for-approval",
    }
)


def _is_codex_exec(cli_args) -> bool:
    """Whether *cli_args* invokes Codex's non-interactive `exec` subcommand."""
    i = 0
    args = list(cli_args or ())
    while i < len(args):
        arg = args[i]
        if arg == "--":
            return False
        if arg in _CODEX_VALUE_OPTIONS:
            i += 2
            continue
        if arg.startswith("-"):
            i += 1
            continue
        return arg in ("exec", "e")
    return False


def codex_available() -> bool:
    return managed_binary("codex") is not None


_RESPONSES_TYPE_PREFIX = "openai_responses_"


def _responses_native_block_type(native_type: str) -> str:
    return f"{_RESPONSES_TYPE_PREFIX}{native_type}"


def _item_fields_from_wire(item: dict, *consumed: str) -> dict:
    """The fields of a Responses item a block does not consume, each under its
    own name. The item's own `id` is not a block id, so it rides as
    `responses_item_id`."""
    fields = remainder(item, "type", "id", *consumed)
    if "id" in item:
        fields["responses_item_id"] = item["id"]
    return fields


def _wire_item_fields_from_agency_block(block: dict, *consumed: str) -> dict:
    """The fields of an Agency block that belong on a Responses item, with the
    item's own `id` restored."""
    fields = block_remainder(block, "responses_item_id", *consumed)
    if "responses_item_id" in block:
        fields["id"] = block["responses_item_id"]
    return fields


# Responses content parts an Agency text block stands for.
_TEXT_PART_TYPES = ("input_text", "output_text", "text")


def _responses_content_to_agency_blocks(content) -> "list[dict]":
    if isinstance(content, str):
        return [{"type": "text", "index": 0, "text": content}]
    if not isinstance(content, list):
        return []
    blocks = []
    for item in content:
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype in _TEXT_PART_TYPES:
            block = {"type": "text", "index": len(blocks), "text": item.get("text", "")}
            part_fields = remainder(item, "type", "text")
            if part_fields:
                block["responses_part_fields"] = part_fields
            blocks.append(block)
        else:
            blocks.append(
                {"type": _responses_native_block_type(itype), "index": len(blocks), "data": item}
            )
    return blocks


def _tool_result_block_to_agency(call_id: str, content) -> dict:
    """One agency tool_result block from a Responses function_call_output.

    Multipart output (image parts and other structured content) is kept as
    raw_content the same way the Claude adapter keeps it, rather than
    flattened to text alone."""
    block = {
        "type": "tool_result",
        "index": 0,
        "tool_call_id": call_id,
        "text": _responses_content_to_text(content),
    }
    if isinstance(content, list):
        # A part the flattened text cannot stand for -- not text, or text with
        # fields beside it -- keeps the whole list.
        if any(
            not isinstance(part, dict)
            or part.get("type") not in _TEXT_PART_TYPES
            or remainder(part, "type", "text")
            for part in content
        ):
            block["raw_content"] = content
    return block


def _summary_part_fields_from_wire(part) -> dict:
    """What one reasoning summary part says beside the text its Agency thinking
    block holds. A plain summary_text part says nothing more."""
    if not isinstance(part, dict):
        return {"responses_summary_part": part}
    consumed = ("type", "text") if part.get("type") == "summary_text" else ("text",)
    return remainder(part, *consumed)


def _flatten_unknown_fragment(fragment) -> dict:
    if not isinstance(fragment, dict):
        return {}
    if "start" in fragment or "deltas" in fragment:
        flat = dict(fragment.get("start") or {})
        for delta in fragment.get("deltas") or []:
            if not isinstance(delta, dict):
                continue
            for k, v in delta.items():
                if isinstance(v, str) and isinstance(flat.get(k), str):
                    flat[k] += v
                else:
                    flat[k] = v
        return flat
    return dict(fragment)


def _unknown_block_to_responses(b: dict) -> dict:
    data = b.get("data")
    fragments = data if isinstance(data, list) else [data]
    merged: dict = {}
    for fragment in fragments:
        flat = _flatten_unknown_fragment(fragment)
        for k, v in flat.items():
            if isinstance(v, str) and isinstance(merged.get(k), str):
                merged[k] += v
            else:
                merged[k] = v
    merged["type"] = b["type"][len(_RESPONSES_TYPE_PREFIX) :]
    return merged


def _responses_content_to_text(content) -> str:
    return "".join(b["text"] for b in _responses_content_to_agency_blocks(content))


_TOOL_WIRE_NAME_MAX_LEN = 64  # Chat Completions' tool-name cap; no namespace field.


def _tool_wire_name(kind: str, name: str, namespace: "str | None" = None) -> str:
    if kind == "function" and not namespace:
        return name
    segments = ["mcp", *(namespace or "").split("."), name]
    if kind != "function":
        segments.append(kind)
    wire_name = "__".join(s for s in segments if s)
    if len(wire_name) > _TOOL_WIRE_NAME_MAX_LEN:
        # Truncate from the front: the tool name (and innermost namespace
        # segment) at the tail is the readable part worth keeping intact.
        wire_name = wire_name[-_TOOL_WIRE_NAME_MAX_LEN:]
    return wire_name


def _responses_tool_routes(request: dict) -> dict:
    """The wire name of every tool the request declares, to the tool as Codex
    declared it and the namespace it was declared in."""
    routes = {}

    def visit(tools, namespace=None):
        for tool in tools or []:
            kind = tool.get("type")
            if kind == "namespace":
                scope = ".".join(filter(None, (namespace, tool["name"])))
                visit(tool.get("tools"), scope)
            elif kind in ("function", "custom"):
                name = _tool_wire_name(kind, tool["name"], namespace)
                routes[name] = (tool, namespace)

    visit(request.get("tools"))
    inputs = request.get("input")
    if isinstance(inputs, list):
        for item in inputs:
            if isinstance(item, dict) and item.get("type") == "additional_tools":
                visit(item.get("tools"))
    return routes


def _responses_tools_to_agency(routes) -> "list[dict] | None":
    converted = []
    for name, (tool, namespace) in routes.items():
        description = tool.get("description", "")
        parameters = tool.get("parameters") or {"type": "object", "properties": {}}
        if namespace:
            description = f"{namespace}.{tool['name']}: {description}"
        if tool["type"] == "custom":
            # JSON-capable providers need an envelope; Codex receives the exact
            # string again, not JSON text masquerading as JavaScript/a patch.
            description += "\nSupply the raw tool input as the input string."
            if tool.get("format"):
                description += "\nTool input format: " + json.dumps(tool["format"])
            parameters = {
                "type": "object",
                "properties": {"input": {"type": "string"}},
                "required": ["input"],
                "additionalProperties": False,
            }
        extra_fields = {
            k: v
            for k, v in tool.items()
            if k not in ("name", "description", "parameters", "type", "format")
        }
        converted_tool = {
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        }
        # A non-empty side dict rides so a future Responses tool field
        # survives; an empty one adds nothing.
        if extra_fields:
            converted_tool["responses_tool_fields"] = extra_fields
        converted.append(converted_tool)
    return converted or None


class IncompleteToolCall(ValueError):
    """A tool call whose arguments never finished generating. It has no
    Responses representation Codex could safely receive: Codex starts a tool
    as soon as its output item arrives."""


def _tool_use_to_responses(block: dict, routes: "dict | None") -> dict:
    if block.get("incomplete") or not tool_arguments_complete(block.get("arguments")):
        raise IncompleteToolCall(
            f"tool call {block.get('id') or '?'} ({block.get('name') or '?'}) has incomplete "
            "arguments and cannot be executed"
        )
    routed_tool, namespace = (routes or {}).get(block["name"]) or (None, None)
    name = routed_tool["name"] if routed_tool else block["name"]
    kind = routed_tool["type"] if routed_tool else "function"
    item = {
        **_wire_item_fields_from_agency_block(
            block, "type", "id", "name", "arguments", "incomplete"
        ),
        "call_id": block["id"],
        "name": name,
    }
    item.setdefault("id", f"fc_{uuid.uuid4().hex}")
    if namespace:
        item["namespace"] = namespace
    if kind == "custom":
        payload = json.loads(block.get("arguments") or "{}")
        if not isinstance(payload.get("input"), str):
            raise IncompleteToolCall(
                f"custom tool call {block.get('id') or '?'} ({name}) carries no string input"
            )
        item.update(type="custom_tool_call", input=payload["input"])
    else:
        item.update(type="function_call", arguments=block.get("arguments") or "{}")
        item.setdefault("status", "completed")
    return item


# Agency stop reasons that mean the model did not finish its turn, and the
# Responses `incomplete_details.reason` Codex is told. Anything else is a
# finished turn.
_INCOMPLETE_REASONS = {
    "length": "max_output_tokens",
    "max_tokens": "max_output_tokens",
    "max_output_tokens": "max_output_tokens",
    "content_filter": "content_filter",
}


def _incomplete_reason(stop_reason) -> "str | None":
    return _INCOMPLETE_REASONS.get(stop_reason)


def _reasoning_item(block: dict) -> dict:
    # `encrypted_content` is what makes the item replayable: Codex sends it
    # back verbatim next turn and the Responses backend restores the model's
    # reasoning from it. An empty summary is omitted, not sent as "".
    return {
        "id": f"rs_{uuid.uuid4().hex}",
        **_wire_item_fields_from_agency_block(
            block, "type", "text", "signature", "responses_summary_fields"
        ),
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": block["text"]}] if block.get("text") else [],
        "encrypted_content": block.get("signature", ""),
    }


def _provider_envelope(message: dict) -> dict:
    """The provider's response fields and the blocks no Responses item can
    stand for, to ride on the response."""
    return {
        **provider_envelope(message),
        **foreign_block_fields_from_agency(
            message, "text", "thinking", "tool_use", "metadata", own_prefix=_RESPONSES_TYPE_PREFIX
        ),
    }


def _output_items_from_agency(message: dict, tool_routes) -> "list[dict]":
    """Every Responses output item for one finished assistant message, built
    before anything is sent so a block that cannot be represented fails the
    request instead of severing a stream Codex is already reading.

    Items keep the order the model produced them in. Codex replays them in
    that order, and a reasoning item is only valid directly before the
    message or tool call it led to."""
    output: "list[dict]" = []
    for b in message.get("blocks", []):
        if b["type"] == "text":
            if not b.get("text"):
                continue
            output.append(
                {
                    "id": f"msg_{uuid.uuid4().hex}",
                    "status": "completed",
                    "role": "assistant",
                    **_wire_item_fields_from_agency_block(
                        b, "type", "text", "responses_part_fields"
                    ),
                    "type": "message",
                    "content": [
                        {
                            "annotations": [],
                            **(b.get("responses_part_fields") or {}),
                            "type": "output_text",
                            "text": b.get("text", ""),
                        }
                    ],
                }
            )
        elif b["type"] == "thinking":
            output.append(_reasoning_item(b))
        elif b["type"] == "tool_use":
            output.append(_tool_use_to_responses(b, tool_routes))
        elif b["type"].startswith(_RESPONSES_TYPE_PREFIX):
            output.append(_unknown_block_to_responses(b))
    return output


# models-manager/src/model_info.rs: model_info_from_slug's max_context_window.
CODEX_UNKNOWN_MODEL_MAX_WINDOW = 272_000
# The instructions Codex gives a model it does not know
# (codex-rs/models-manager/prompt.md, unchanged from rust-v0.147.0 through
# rust-v0.172.0; Codex is Apache-2.0).
_CODEX_PROMPT = Path(__file__).with_name("codex_prompt.md")


def _without_update_plan_instructions(instructions: str) -> str:
    """codex-rs/prompts/src/update_plan_instructions.rs at rust-v0.172.0.

    Codex strips its update_plan guidance from its own prompt when that tool
    is disabled (the default), but not when a model catalog is configured,
    so a catalog entry must carry the already-stripped text."""
    lines = instructions.splitlines(keepends=True)
    rendered = []
    index = 0
    while index < len(lines):
        line = lines[index].rstrip()
        if line in (
            "## Planning",
            "## `update_plan`",
            "## Plan tool",
            "## Plan Mode vs update_plan tool",
        ):
            end = next(
                (
                    following
                    for following in range(index + 1, len(lines))
                    if lines[following].startswith("# ") or lines[following].startswith("## ")
                ),
                len(lines),
            )
            is_checklist_section = line != "## Planning" or any(
                section_line.startswith("You have access to an `update_plan` tool")
                or section_line.startswith("When `update_plan` is available, follow this section")
                for section_line in lines[index:end]
            )
            if is_checklist_section:
                index = end
                continue
        if (
            line == "Progress visibility:"
            and index + 1 < len(lines)
            and lines[index + 1].startswith("If update_plan is available")
        ):
            index += 2
            if index < len(lines) and not lines[index].strip():
                index += 1
            continue
        if line.startswith("- Use the plan tool ") or line.startswith(
            "- If you create a checklist or task list,"
        ):
            index += 1
            while index < len(lines) and lines[index][:1] in (" ", "\t"):
                index += 1
            continue
        rendered.append(lines[index])
        index += 1
    return "".join(rendered)


def codex_model_catalog(model: str, context_window: int) -> dict:
    """A one-model `model_catalog_json`: what Codex builds for a model it does
    not know (model_info_from_slug), with the real context window.
    tests/harness/test_context_window_live.py checks that Codex sends the same
    request with it as without it."""
    return {
        "models": [
            {
                "slug": model,
                "display_name": model,
                "description": None,
                "supported_reasoning_levels": [],
                "shell_type": "default",
                "visibility": "none",
                "supported_in_api": True,
                "priority": 99,
                "additional_speed_tiers": [],
                "service_tiers": [],
                "availability_nux": None,
                "upgrade": None,
                "model_messages": {
                    "instructions_template": _without_update_plan_instructions(
                        _CODEX_PROMPT.read_text()
                    )
                },
                "include_skills_usage_instructions": False,
                "include_plugin_usage_instructions": False,
                "include_apps_usage_instructions": False,
                "default_reasoning_summary": "auto",
                "support_verbosity": False,
                "default_verbosity": None,
                "apply_patch_tool_type": None,
                "web_search_tool_type": "text",
                "truncation_policy": {"mode": "bytes", "limit": 10_000},
                "supports_parallel_tool_calls": False,
                "supports_image_detail_original": False,
                "context_window": context_window,
                "max_context_window": context_window,
                "effective_context_window_percent": 95,
                "experimental_supported_tools": [],
                "supports_search_tool": False,
                "use_responses_lite": False,
            }
        ]
    }


def _responses_usage(usage: "dict | None") -> dict:
    """Responses-format usage. Codex compacts on `total_tokens` and takes
    `cached_tokens` as a part of `input_tokens` (OpenAI's convention), so
    `input_tokens` is the whole prompt whichever way the backend counted."""
    usage = usage or {}
    prompt = prompt_tokens(usage)
    output_tokens = usage.get("completion_tokens", 0)
    result = {
        "input_tokens": prompt.total,
        "output_tokens": output_tokens,
        "total_tokens": prompt.total + output_tokens,
    }
    if prompt.cache_read or usage.get("cached_tokens") is not None:
        result["input_tokens_details"] = {"cached_tokens": prompt.cache_read}
    if usage.get("reasoning_tokens") is not None:
        result["output_tokens_details"] = {"reasoning_tokens": usage["reasoning_tokens"]}
    return result


def _require_actionable(output: "list[dict]", *, structured_output_complete: bool = False) -> None:
    """A completed response must carry something Codex can act on. One with
    no message and no tool call would end the submission -- and the task -- as if
    the model had answered. The host already refuses such a response; this
    keeps the adapter from ever completing one on its own. The host may
    explicitly accept an empty finish after all structured outputs were
    submitted; that is a completed task even without assistant text."""
    if not structured_output_complete and not any(
        item.get("type") != "reasoning" for item in output
    ):
        raise ValueError("model response has no message and no tool call")


# Request fields this adapter translates. Every other field Codex sends is
# decided by Agency's own llm configuration (model, reasoning, output limit,
# storage) and is not forwarded.
_TRANSLATED_REQUEST_FIELDS = frozenset(
    {"model", "instructions", "input", "tools", "tool_choice", "stream"}
)


def _responses_tool_choice_fields(tool_choice) -> dict:
    """What Codex's own tool_choice says that Agency's neutral form cannot
    hold: it rides in the request envelope under this dialect's name, so a
    Responses backend sends it back and no other backend takes it for its own.
    A tool_choice kind this seam does not model already rides whole."""
    if not isinstance(tool_choice, dict) or tool_choice.get("type") not in ("function", "custom"):
        return {}
    fields = copy.deepcopy(remainder(tool_choice, "type", "name", "namespace"))
    return {RESPONSES_TOOL_CHOICE_FIELDS: fields} if fields else {}


def _responses_tool_choice_to_agency(tool_choice):
    if tool_choice is None:
        return None
    if isinstance(tool_choice, str):
        return tool_choice if tool_choice in ("auto", "required", "none") else None
    if isinstance(tool_choice, dict) and tool_choice.get("type") in ("function", "custom"):
        name = _tool_wire_name(
            tool_choice["type"], tool_choice.get("name", ""), tool_choice.get("namespace")
        )
        return {"type": "function", "function": {"name": name}}
    if isinstance(tool_choice, dict) and tool_choice.get("type"):
        return {"type": _responses_native_block_type(tool_choice["type"]), "data": tool_choice}
    return None


def _sse(event_type: str, data: dict) -> str:
    return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"


_TITLE_PROMPT_MARKER = "Generate a concise, single-line task title"
# Codex asks for the title as JSON with one "title" field of at most 36 characters.
_TITLE_ANSWER = json.dumps({"title": "Agency task"})


def _last_user_text(raw_request: dict) -> str:
    raw_input = raw_request.get("input")
    if isinstance(raw_input, str):
        return raw_input
    for item in reversed(raw_input if isinstance(raw_input, list) else []):
        if isinstance(item, dict) and item.get("role") == "user":
            return _responses_content_to_text(item.get("content"))
    return ""


def is_title_request(raw_request: dict, headers) -> bool:
    """Whether a request is Codex naming its thread: a call with no tools that Codex marks
    as coming from its title thread, or whose last user text is the title instruction."""
    if raw_request.get("tools"):
        return False
    try:
        metadata = json.loads(headers.get("x-codex-turn-metadata") or "{}")
    except ValueError:
        metadata = {}
    if isinstance(metadata, dict) and metadata.get("thread_source") == "thread_title":
        return True
    return _last_user_text(raw_request).startswith(_TITLE_PROMPT_MARKER)


def _provider_error_response(exc):
    from fastapi.responses import JSONResponse, Response

    body = getattr(exc, "provider_error", None)
    _message, status, _transient = upstream_error(exc)
    headers = getattr(exc, "provider_headers", None)
    if isinstance(body, str):
        return Response(body, status_code=status, headers=headers)
    if isinstance(body, dict):
        return JSONResponse(body, status_code=status, headers=headers)
    return None


# Where, under its home, Codex is told to write its own log file.
CODEX_LOG_DIRECTORY = "log"


class CodexDriver(_HookPtyDriver):
    name = "codex"
    require_completion_signal = True
    _HOOK_EVENTS = ("SessionStart", "UserPromptSubmit", "Stop")
    _HOOK_PATH = ("hooks.json",)

    def __init__(self, adapter, runtime, root, session_id, blob, max_turns):
        self._trusted_directory = False
        self._model_label = (runtime.model or "").lower()
        self._reasoning_effort = adapter.agconfig.llm.reasoning_effort
        super().__init__(adapter, runtime, root, session_id, blob, max_turns)

    def prompt_matches(self, prompt, expected):
        # Codex trims the composer before emitting UserPromptSubmit. The
        # unique Agency marker still fences submissions with identical task text.
        return (
            isinstance(prompt, str)
            and isinstance(expected, str)
            and prompt.rstrip() == expected.rstrip()
        )

    def _configure(self, adapter, runtime, max_turns):
        self.context_limit = fetch_context_limit(runtime.harness_base_url, runtime.token)
        adapter._write_codex_config(
            self.root,
            runtime.harness_base_url,
            runtime.model or "default",
            has_sandbox_mcp_tools=runtime.has_sandbox_mcp_tools,
            context_limit=self.context_limit,
        )
        self._installed_mcp_servers = agharness.mcp_config_for(
            runtime.harness_base_url,
            runtime.token,
            has_sandbox_mcp_tools=runtime.has_sandbox_mcp_tools,
        )["mcpServers"]
        self.cli_log_path = self.root / CODEX_LOG_DIRECTORY / "codex-tui.log"
        with (self.root / "config.toml").open("a") as config:
            config.write('\n[projects."/workspace"]\ntrust_level = "trusted"\n')
        self.env.update(CODEX_HOME=str(self.root), AGENCY_PROXY_API_KEY=runtime.token)
        # Codex has no CLI turn-limit flag, as with its previous adapter.
        self.argv += [
            "--no-alt-screen",
            "--dangerously-bypass-approvals-and-sandbox",
            "--dangerously-bypass-hook-trust",
        ]
        if self.session_id:
            self.argv += ["resume", self.session_id]
        self._write_hooks()

    def ready(self, handle):
        lines, x, y, _generation = handle.terminal_screen()
        trust_prompt = any(
            "Do you trust the contents of this directory?" in line or "Trust this folder?" in line
            for line in lines
        )
        if not self._trusted_directory and trust_prompt:
            cwd_variants = {self.cwd, os.path.realpath(self.cwd)}
            if any(any(variant in line for variant in cwd_variants) for line in lines) and any(
                "1. Yes, continue" in line or "1. Trust and continue" in line for line in lines
            ):
                self._trusted_directory = True
                handle.write_terminal(b"\r")
            return False
        # The loading composer is painted before config initialization. New
        # sessions defer SessionStart until submission, so wait for the native
        # model/settings footer rather than a lifecycle event that needs input.
        model = getattr(self, "_model_label", "")
        effort = getattr(self, "_reasoning_effort", None)
        configured = any(
            model in line.lower() and "·" in line and (not effort or effort in line.lower())
            for line in lines
        )
        return configured and lines[y].strip().startswith("›") and x <= 3

    def pasted(self, handle, wait_until, previous_generation):
        def rendered():
            lines, _x, _y, generation = handle.terminal_screen()
            return generation != previous_generation and any(
                "[Pasted Content" in line or "[Agency " in line for line in lines
            )

        wait_until(rendered, "native pasted input")

    def _stop_event(self, event, payload):
        event = super()._stop_event(event, payload)
        # Codex reports JSON null when a submission ends immediately after a
        # successful MCP submission. The protocol represents that as
        # an empty final string so the engine can consume the output
        # collected by submit_output.
        if event["text"] is None:
            event["text"] = ""
        return event

    def _scan_dialect_row(self, row, pending):
        payload = row.get("payload", {})
        if row.get("type") != "event_msg":
            return
        event_type = payload.get("type")
        if event_type in {"task_started", "turn_started"}:
            self._transcript_submission_id = payload.get("turn_id")
        elif event_type == "error" or (event_type == "task_complete" and payload.get("error")):
            # Native errors can omit turn_id; associate only with an observed
            # transcript start, never the host's current prompt (which may
            # have changed).
            pending.append(
                {
                    "kind": "error",
                    "submission_id": payload.get("turn_id") or self._transcript_submission_id,
                    "error": "Codex terminal error: "
                    + str(payload.get("error") or payload.get("message", "request failed")),
                }
            )

    def completed(self, event):
        super().completed(event)
        for row in self._rows():
            payload = row.get("payload", {})
            if (
                row.get("type") == "event_msg"
                and payload.get("type") == "task_complete"
                and payload.get("turn_id") == event["submission_id"]
            ):
                return True
        return False


class CodexAdapter(HarnessAdapter):
    _WIRE_DIALECT = "R"
    _CONFIG_HOME_IN_USER_DATA = True
    _DEFAULT_BINARY = "codex"
    _HARNESS = "codex"
    _PTY_DRIVER = CodexDriver
    _PROVIDER_NAME = "agency-proxy"
    _ENV_KEY_NAME = "AGENCY_PROXY_API_KEY"
    _NATIVE_TOKEN_ENV_NAME = "AGENCY_PROXY_TOKEN"

    def run_daemon_attempt(
        self,
        runtime: AdapterRuntime,
        *,
        prompt: str,
        resume_session_id: "str | None",
        prior_session_blob: "bytes | None",
        max_turns: "int | None",
    ) -> AttemptResult:
        return run_pty_attempt(
            self,
            runtime,
            prompt=prompt,
            resume_session_id=resume_session_id,
            prior_session_blob=prior_session_blob,
            max_turns=max_turns,
        )

    def cli_mode_overlay(self, runtime, state_dir, binary, context_limit):
        """Codex in the caller's own project and terminal.

        Everything Agency adds is passed as ``-c`` overrides, so the caller's
        Codex home (config, instructions, history) is used unchanged and
        Codex's own approval prompts decide whether a tool runs.
        """
        from .pty.cli_mode import CliModeOverlay, permission_hook_command

        if self.agconfig.llm.provider == NATIVE_PROVIDER:
            provider = f"model_providers.{CODEX_NATIVE_PROVIDER_NAME}"
            native_settings: "list[tuple[str, object]]" = [
                ("model_provider", CODEX_NATIVE_PROVIDER_NAME),
                (f"{provider}.name", "Agency Native"),
                (f"{provider}.base_url", f"{runtime.harness_base_url}/v1"),
                (f"{provider}.wire_api", "responses"),
                (f"{provider}.requires_openai_auth", True),
                (f"{provider}.supports_websockets", False),
            ]
            overrides: "list[str]" = []
            for key, value in native_settings:
                overrides += ["-c", f"{key}={json.dumps(value)}"]
            overrides += [
                "-c",
                f"{provider}.env_http_headers="
                f"{{{json.dumps(AGENCY_NATIVE_TOKEN_HEADER)}={json.dumps(self._NATIVE_TOKEN_ENV_NAME)}}}",
            ]
            command = json.dumps(permission_hook_command())
            for event in ("PreToolUse", "PostToolUse", "Stop", "Interrupt"):
                overrides += [
                    "-c",
                    f'hooks.{event}=[{{hooks=[{{type="command",command={command}}}]}}]',
                ]
            cli_args = runtime.agconfig.agent.cli_arguments
            return CliModeOverlay(
                argv=[
                    *(["--no-daemon"] if _supports_no_daemon(binary) else []),
                    *(["--dangerously-bypass-hook-trust"] if _is_codex_exec(cli_args) else []),
                    *overrides,
                ],
                env={self._NATIVE_TOKEN_ENV_NAME: runtime.token},
            )

        model = runtime.model or "default"
        provider = f"model_providers.{self._PROVIDER_NAME}"
        settings: "list[tuple[str, object]]" = [
            ("model", model),
            ("model_provider", self._PROVIDER_NAME),
            (f"{provider}.name", "Agency Proxy"),
            (f"{provider}.base_url", f"{runtime.harness_base_url}/v1"),
            (f"{provider}.env_key", self._ENV_KEY_NAME),
            (f"{provider}.wire_api", "responses"),
        ]
        for config_name, field in (
            ("model_reasoning_effort", "reasoning_effort"),
            ("model_reasoning_summary", "reasoning_summary"),
        ):
            value = getattr(self.agconfig.llm, field, None)
            if value is not None:
                settings.append((config_name, value))
        for name in ("request_max_retries", "stream_max_retries"):
            value = getattr(self.agconfig.llm, "codex_" + name, None)
            if value is not None:
                settings.append((f"{provider}.{name}", int(value)))
        if context_limit is not None:
            settings.append(("model_context_window", int(context_limit)))
        # Custom providers like `agency-proxy` have no built-in Codex catalog,
        # so Codex emits a missing-metadata warning unless a catalog entry is
        # supplied for the configured model slug.
        catalog_window = (
            int(context_limit) if context_limit is not None else CODEX_UNKNOWN_MODEL_MAX_WINDOW
        )
        catalog = state_dir / "model_catalog.json"
        catalog.write_text(json.dumps(codex_model_catalog(model, catalog_window)))
        settings.append(("model_catalog_json", str(catalog)))
        overrides: "list[str]" = []
        for key, value in settings:
            overrides += ["-c", f"{key}={json.dumps(value)}"]
        command = json.dumps(permission_hook_command())
        for event in ("PreToolUse", "PostToolUse", "Stop", "Interrupt"):
            overrides += [
                "-c",
                f'hooks.{event}=[{{hooks=[{{type="command",command={command}}}]}}]',
            ]
        cli_args = runtime.agconfig.agent.cli_arguments
        return CliModeOverlay(
            argv=[
                *(["--no-daemon"] if _supports_no_daemon(binary) else []),
                *(["--dangerously-bypass-hook-trust"] if _is_codex_exec(cli_args) else []),
                *overrides,
            ],
            env={self._ENV_KEY_NAME: runtime.token},
        )

    def _write_codex_config(
        self,
        config_home,
        base_url: str,
        model: str,
        *,
        has_sandbox_mcp_tools: bool = False,
        context_limit: "int | None" = None,
    ) -> None:
        toml_text = f'model = "{model}"\nmodel_provider = "{self._PROVIDER_NAME}"\n'
        # Without a log directory Codex keeps its own log in a database, not a file.
        log_directory = Path(config_home) / CODEX_LOG_DIRECTORY
        toml_text += f"log_dir = {json.dumps(str(log_directory))}\n"
        for config_name, field in (
            ("model_reasoning_effort", "reasoning_effort"),
            ("model_reasoning_summary", "reasoning_summary"),
        ):
            value = getattr(self.agconfig.llm, field, None)
            if value is not None:
                toml_text += f"{config_name} = {json.dumps(value)}\n"
        if not self.agconfig.harness_adapter.allow_subagents:
            toml_text += "features.multi_agent = false\n"
        if context_limit is not None:
            # Codex only knows the context window for its own house models --
            # for a name it doesn't recognize (any model proxied behind
            # agency), it silently assumes some default that can be far off
            # from what the actual backend supports. This is the real number.
            toml_text += f"model_context_window = {int(context_limit)}\n"
            if context_limit > CODEX_UNKNOWN_MODEL_MAX_WINDOW:
                # ...which Codex 0.147.0 caps at the unknown model's
                # max_context_window (272K). A catalog entry for the model
                # lifts the cap; it is the same fallback metadata otherwise.
                catalog = Path(config_home) / "model_catalog.json"
                catalog.write_text(json.dumps(codex_model_catalog(model, int(context_limit))))
                toml_text += f"model_catalog_json = {json.dumps(str(catalog.resolve()))}\n"
        retry_settings = ""
        for name in ("request_max_retries", "stream_max_retries"):
            value = getattr(self.agconfig.llm, "codex_" + name, None)
            if value is not None:
                retry_settings += f"{name} = {int(value)}\n"
        toml_text += (
            f"\n"
            f"[model_providers.{self._PROVIDER_NAME}]\n"
            f'name = "Agency Proxy"\n'
            f'base_url = "{base_url}/v1"\n'
            f'env_key = "{self._ENV_KEY_NAME}"\n'
            f'wire_api = "responses"\n'
            f"{retry_settings}"
            "\n"
            "[mcp_servers.agency]\n"
            f'url = "{base_url}/mcp"\n'
            f'bearer_token_env_var = "{self._ENV_KEY_NAME}"\n'
            "required = true\n"
            'default_tools_approval_mode = "approve"\n'
        )
        if has_sandbox_mcp_tools:
            toml_text += (
                "\n"
                '[mcp_servers."agency-sandbox"]\n'
                f'url = "{base_url}/sandbox/mcp"\n'
                f'bearer_token_env_var = "{self._ENV_KEY_NAME}"\n'
                "required = true\n"
                'default_tools_approval_mode = "approve"\n'
            )
        (config_home / "config.toml").write_text(toml_text)

    def register(self, app, router) -> None:
        from fastapi.responses import JSONResponse, Response

        native_mode = self.agconfig.llm.provider == NATIVE_PROVIDER

        def _auth_error():
            return JSONResponse(
                {"error": {"message": "unknown or missing bearer token"}}, status_code=401
            )

        def _authenticate(request: Request) -> "tuple[str | None, dict[str, str] | None]":
            if native_mode:
                local_token = (request.headers.get(AGENCY_NATIVE_TOKEN_HEADER) or "").strip()
                if not local_token or not router.validate_token(local_token):
                    return None, None
                native_auth = extract_native_auth_headers(request.headers)
                if not native_auth:
                    return None, None
                return local_token, native_auth
            token = extract_bearer_token(request)
            if not token or not router.validate_token(token):
                return None, None
            return token, None

        @app.post("/v1/responses")
        async def responses(request: Request):
            token, native_auth = _authenticate(request)
            if token is None:
                return _auth_error()
            body = await request.json()
            model = router.resolve_model(token) or str(body.get("model") or "")
            if not native_mode and is_title_request(body, request.headers):
                # Agency owns session titles, so Codex's title request never reaches the model.
                return self._title_response(body, model)
            native = self.agconfig.llm.provider in ("openai_responses", NATIVE_PROVIDER)
            if not native:
                await self._report_untranslated_fields(router, token, body)
            agency_context = self._format_context_harness_to_agency(
                body, request.headers, request.query_params
            )
            dispatch_kwargs = (
                {"native_auth_headers": native_auth} if native_auth is not None else {}
            )
            # Keep routing request-local: one adapter serves multiple tokens.
            tool_routes = _responses_tool_routes(body)
            if body.get("stream"):
                response_headers: "dict[str, str]" = {}
                frames = stream_response(
                    router,
                    token,
                    agency_context,
                    model,
                    partial(self._format_agency_stream_to_harness, tool_routes=tool_routes),
                    keepalive_frame=None,
                    keepalive_s=0,
                    response_headers=response_headers,
                    **dispatch_kwargs,
                )
                # This adapter already buffers through `done`; see
                # start_streaming_response for why the first frame comes first.
                return await start_streaming_response(
                    request,
                    frames,
                    error_response=_provider_error_response,
                    response_headers=response_headers,
                )
            try:
                agency_response = await anyio.to_thread.run_sync(
                    lambda: router.dispatch(token, agency_context, **dispatch_kwargs)
                )
            except Exception as exc:
                response = _provider_error_response(exc)
                if response is not None:
                    return response
                raise
            try:
                payload = self._format_context_agency_to_harness(
                    agency_response, model, tool_routes=tool_routes
                )
            except ValueError as exc:
                return JSONResponse(
                    {"error": {"message": str(exc), "type": "upstream_error", "transient": True}},
                    status_code=502,
                )
            return JSONResponse(payload, headers=agency_response.get("provider_headers") or None)

        @app.get("/v1/models")
        async def models(request: Request):
            if not native_mode:
                return JSONResponse({"error": {"message": "unsupported endpoint"}}, status_code=404)
            token, native_auth = _authenticate(request)
            if token is None:
                return _auth_error()
            status, resp_headers, resp_body = await anyio.to_thread.run_sync(
                lambda: router.native_http(
                    token,
                    "GET",
                    "/v1/models",
                    query=str(request.url.query),
                    headers=request.headers,
                    native_auth_headers=native_auth,
                )
            )
            return Response(content=resp_body, status_code=status, headers=resp_headers)

    def _title_response(self, body: dict, model: str):
        from fastapi.responses import JSONResponse, StreamingResponse

        title = {
            "type": "done",
            "message": {
                "role": "assistant",
                "blocks": [{"type": "text", "index": 0, "text": _TITLE_ANSWER}],
            },
            "stop_reason": "stop",
            "usage": {},
        }
        if body.get("stream"):
            return StreamingResponse(
                self._format_agency_stream_to_harness(iter([title]), model, tool_routes={}),
                media_type="text/event-stream",
            )
        return JSONResponse(self._format_context_agency_to_harness(title, model, tool_routes={}))

    async def _report_untranslated_fields(self, router, token, body: dict) -> None:
        """Say once, in the agent's own log, which request fields Codex set
        that Agency does not forward -- so none is dropped unseen."""
        ignored = tuple(
            sorted(
                key
                for key, value in body.items()
                if key not in _TRANSLATED_REQUEST_FIELDS and value not in (None, "", [], {})
            )
        )
        reported = self.__dict__.setdefault("_reported_untranslated", set())
        if not ignored or ignored in reported:
            return
        reported.add(ignored)
        message = (
            f"Codex request field(s) {list(ignored)} are not forwarded to the model backend; "
            "model, reasoning effort, output limit and storage come from Agency's llm "
            "configuration."
        )
        try:
            import anyio

            await anyio.to_thread.run_sync(router.log_warning, token, message)
        except Exception:  # noqa: S110 - a diagnostic must never fail a model request
            pass

    def _format_context_harness_to_agency(
        self, raw_request: dict, headers=None, query_params=None
    ) -> dict:
        if self.agconfig.llm.provider in ("openai_responses", NATIVE_PROVIDER):
            from ...llm.responses_translator import request_to_agency

            return request_to_agency(raw_request, headers, query_params)
        from ...llm.message_store import request_envelope_parts

        messages: "list[dict]" = []

        instructions = raw_request.get("instructions")
        if instructions:
            messages.append(
                {"role": "system", "blocks": [{"type": "text", "index": 0, "text": instructions}]}
            )

        consumed_input_items: "list[dict]" = []
        raw_input = raw_request.get("input")
        if isinstance(raw_input, str):
            messages.append(
                {"role": "user", "blocks": [{"type": "text", "index": 0, "text": raw_input}]}
            )
        elif isinstance(raw_input, list):
            for item in raw_input:
                if not isinstance(item, dict):
                    continue
                itype = item.get("type")
                if itype == "additional_tools":
                    # Its tools are consumed into the neutral tool list; the
                    # item itself is recorded, never replayed as content.
                    consumed_input_items.append(item)
                    continue
                if itype in ("function_call", "custom_tool_call"):
                    kind = "custom" if itype == "custom_tool_call" else "function"
                    arguments = (
                        json.dumps({"input": item.get("input", "")})
                        if kind == "custom"
                        else item.get("arguments", "{}")
                    )
                    # The namespace is part of the block's name, and the
                    # custom input part of its arguments.
                    consumed = ("namespace", "call_id", "name")
                    consumed += ("input",) if kind == "custom" else ("arguments",)
                    messages.append(
                        {
                            "role": "assistant",
                            "blocks": [
                                {
                                    **_item_fields_from_wire(item, *consumed),
                                    "type": "tool_use",
                                    "index": 0,
                                    "id": item.get("call_id", ""),
                                    "name": _tool_wire_name(
                                        kind, item.get("name", ""), item.get("namespace")
                                    ),
                                    "arguments": arguments,
                                }
                            ],
                        }
                    )
                elif itype in ("function_call_output", "custom_tool_call_output"):
                    messages.append(
                        {
                            "role": "tool",
                            "blocks": [
                                {
                                    **_item_fields_from_wire(item, "call_id", "output"),
                                    **_tool_result_block_to_agency(
                                        item.get("call_id", ""), item.get("output")
                                    ),
                                }
                            ],
                        }
                    )
                elif itype is None or itype == "message":
                    role = item.get("role", "user")
                    item_fields = _item_fields_from_wire(item, "role", "content")
                    blocks = [
                        {**item_fields, **block}
                        for block in _responses_content_to_agency_blocks(item.get("content"))
                    ]
                    messages.append({"role": role, "blocks": blocks})
                elif itype == "reasoning":
                    summary = item.get("summary") or []
                    summary_text = "".join(
                        part.get("text", "") for part in summary if isinstance(part, dict)
                    )
                    thinking = {
                        **_item_fields_from_wire(item, "summary", "encrypted_content"),
                        "type": "thinking",
                        "index": 0,
                        "text": summary_text,
                        "signature": item.get("encrypted_content") or "",
                    }
                    part_fields = [_summary_part_fields_from_wire(part) for part in summary]
                    if any(part_fields):
                        thinking["responses_summary_fields"] = part_fields
                    messages.append({"role": "assistant", "blocks": [thinking]})
                else:
                    messages.append(
                        {
                            "role": "assistant",
                            "blocks": [
                                {
                                    "type": _responses_native_block_type(itype),
                                    "index": 0,
                                    "data": item,
                                }
                            ],
                        }
                    )

        # Responses represents parallel calls as separate output items. Chat
        # Completions requires them in ONE assistant message before any replies.
        # Preserve all blocks (including interleaved reasoning/commentary), not
        # separate assistant messages that orphan the preceding tool call.
        grouped = []
        for message in messages:
            if message["role"] == "assistant" and grouped and grouped[-1]["role"] == "assistant":
                grouped[-1]["blocks"].extend(message["blocks"])
            else:
                grouped.append({**message, "blocks": list(message["blocks"])})
        for message in grouped:
            for index, block in enumerate(message["blocks"]):
                block["index"] = index
        # Whole-envelope carry: every body field the translation does not read
        # rides as request_extra; consumed originals ride as request_consumed.
        body_envelope = {
            k: v
            for k, v in raw_request.items()
            if k not in ("instructions", "input", "tools", "tool_choice")
        }
        extra, consumed, fwd_headers, query = request_envelope_parts(
            body_envelope, headers, query_params
        )
        if consumed_input_items:
            consumed["input"] = consumed_input_items
        return {
            "messages": with_tool_schema(
                grouped,
                _responses_tools_to_agency(_responses_tool_routes(raw_request)),
                _responses_tool_choice_to_agency(raw_request.get("tool_choice")),
                extra or None,
                consumed or None,
                fwd_headers or None,
                query or None,
                _responses_tool_choice_fields(raw_request.get("tool_choice")) or None,
            )
        }

    def _format_context_agency_to_harness(
        self, agency_response: dict, model: str, *, tool_routes=None
    ) -> dict:
        from ...llm.responses_translator import response_fields, visible_blocks_unchanged

        native = response_fields(agency_response["message"])
        extras = {
            key: value
            for key, value in agency_response.items()
            if key not in ("message", "usage", "stop_reason", "structured_output_complete")
        }
        if native is not None and "response" in native:
            if visible_blocks_unchanged(agency_response["message"]):
                # The provider's own response, plus every field Agency added to it.
                return {**extras, **native["response"]}
            rebuilt_output = _output_items_from_agency(agency_response["message"], tool_routes)
            return {**extras, **native["response"], "output": rebuilt_output}
        response = {
            "id": f"resp_{uuid.uuid4().hex}",
            "object": "response",
            "model": model,
            "usage": _responses_usage(agency_response.get("usage")),
        }
        # Every other field of the agency response rides under its own name.
        response.update(extras)
        # The provider's envelope fills in what this response does not define.
        response = {**_provider_envelope(agency_response["message"]), **response}
        reason = _incomplete_reason(agency_response.get("stop_reason"))
        if reason is not None:
            # A cut-off turn carries no output items: whatever was generated
            # (half a sentence, half a tool call) is not something to act on.
            return {
                **response,
                "status": "incomplete",
                "incomplete_details": {"reason": reason},
                "output": [],
            }
        output = _output_items_from_agency(agency_response["message"], tool_routes)
        _require_actionable(
            output,
            structured_output_complete=(
                agency_response.get("structured_output_complete") is True
                and agency_response.get("stop_reason") == "stop"
            ),
        )
        return {**response, "status": "completed", "output": output}

    def _format_agency_stream_to_harness(self, agency_stream, model: str, *, tool_routes=None):
        from ...llm.responses_translator import response_fields, visible_blocks_unchanged

        request_id = f"resp_{uuid.uuid4().hex}"
        for item in agency_stream:
            if item["type"] == "delta":
                # A redirect can supersede draft deltas. Responses SSE cannot
                # retract them, so wait for the authoritative host checkpoint.
                continue

            native = response_fields(item["message"])
            if (
                native is not None
                and "events" in native
                and visible_blocks_unchanged(item["message"])
            ):
                if not native["events"]:
                    # Commit the original HTTP 200, then close the empty stream.
                    # Otherwise first-frame validation synthesizes an HTTP 502.
                    yield ""
                for event in native["events"]:
                    yield _sse(event.get("type", "message"), event)
                return
            if isinstance(native, dict) and isinstance(native.get("response"), dict):
                orig_resp = native["response"]
                if isinstance(orig_resp.get("id"), str) and orig_resp["id"]:
                    request_id = orig_resp["id"]
                if isinstance(orig_resp.get("model"), str) and orig_resp["model"]:
                    model = orig_resp["model"]
            reason = _incomplete_reason(item.get("stop_reason"))
            # Built before the first frame: anything that cannot be sent to
            # Codex raises here, where it still becomes an HTTP error.
            output = (
                []
                if reason is not None
                else _output_items_from_agency(item["message"], tool_routes)
            )
            if reason is None:
                _require_actionable(
                    output,
                    structured_output_complete=(
                        item.get("structured_output_complete") is True
                        and item.get("stop_reason") == "stop"
                    ),
                )
            provider_envelope = {
                k: v
                for k, v in _provider_envelope(item["message"]).items()
                if k != "native_responses"
            }
            envelope = {"id": request_id, "object": "response", "model": model}
            yield _sse(
                "response.created",
                {
                    "type": "response.created",
                    "response": {**provider_envelope, **envelope, "status": "in_progress"},
                },
            )
            for output_index, output_item in enumerate(output):
                if output_item["type"] == "message":
                    yield _sse(
                        "response.output_item.added",
                        {
                            "type": "response.output_item.added",
                            "output_index": output_index,
                            "item": {**output_item, "status": "in_progress", "content": []},
                        },
                    )
                    yield _sse(
                        "response.output_text.delta",
                        {
                            "type": "response.output_text.delta",
                            "item_id": output_item["id"],
                            "output_index": output_index,
                            "delta": output_item["content"][0]["text"],
                        },
                    )
                else:
                    yield _sse(
                        "response.output_item.added",
                        {
                            "type": "response.output_item.added",
                            "output_index": output_index,
                            "item": output_item,
                        },
                    )
                yield _sse(
                    "response.output_item.done",
                    {
                        "type": "response.output_item.done",
                        "output_index": output_index,
                        "item": output_item,
                    },
                )
            usage = _responses_usage(item.get("usage"))
            if reason is not None:
                # Codex treats this as a failed model response and applies its
                # own retry policy; it never sees a partial tool call.
                yield _sse(
                    "response.incomplete",
                    {
                        "type": "response.incomplete",
                        "response": {
                            **provider_envelope,
                            **envelope,
                            "status": "incomplete",
                            "incomplete_details": {"reason": reason},
                            "usage": usage,
                        },
                    },
                )
                return
            yield _sse(
                "response.completed",
                {
                    "type": "response.completed",
                    "response": {
                        **provider_envelope,
                        **envelope,
                        "status": "completed",
                        "usage": usage,
                    },
                },
            )
            return


__all__ = ["CodexAdapter", "codex_available", "is_title_request"]

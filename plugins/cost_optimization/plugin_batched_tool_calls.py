"""Batched tool calls: ask the model to put independent tool calls in one turn.

A short block of calling rules goes at the end of the first user message of the run, so the model
makes every call it can write now in one response instead of one call per turn. Nothing else
about the request changes, and the harness keeps its own tools and system prompt.

The rules are a message patch on the block that ends the first user message. The patch applies to
every later request of the run, so the prompt prefix is identical from request to request and the
harness's own record of the conversation is untouched.

Each model response that makes batched tool calls (more than one call in the one response) is also
logged, with the names of the tools it called in call order and how many calls it made. The
``log_single_calls`` option logs responses that make one call too. The response itself is delivered
unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from agency.plugin_infra import Plugin, llm_egress, llm_ingress

CALLING_RULES = (
    "Calling tools:\n"
    "- Batch as many independent parallel tool calls as you can: make every call you need whose "
    "arguments you can write now, without seeing the output of the others, in the same turn, as "
    "several tool calls in one response. Examples are reading several files, searching for "
    "several names, and running one check while printing a value. Make a call in a later turn "
    "only when it needs the output of an earlier one, such as editing a file you have just read, "
    "or running a check after the edit it verifies.\n"
    "- Think what you need to know next, and ask for all of it in one turn. Don't add a call you "
    "don't need: one call is fine when you have only one thing to do."
)

PLACEMENTS = ("auto", "new_block", "join_text")


@dataclass
class BatchedToolCallsOptions:
    rules: str = CALLING_RULES
    """The text added to the first user message."""

    placement: Literal["auto", "new_block", "join_text"] = "auto"
    """``new_block`` adds the rules as a text block after the message's last block. ``join_text``
    appends them to the text of that block after a blank line, and falls back to a new block when
    that block is not a single text block. ``auto`` joins for the native harness, whose task
    message is one text, and adds a block for every other harness."""

    log_single_calls: bool = False
    """Also log a response that makes one tool call, which is not batched."""

    def __post_init__(self) -> None:
        if self.placement not in PLACEMENTS:
            raise ValueError(f"placement is one of {list(PLACEMENTS)}, not {self.placement!r}")
        if not self.rules:
            raise ValueError("rules must not be empty")


class BatchedToolCalls(Plugin):
    name = "batched_tool_calls"
    display_name = "Batched Tool Calls"
    options_type = BatchedToolCallsOptions

    @llm_egress()
    def add_calling_rules(self, context) -> None:
        views = context.blocks()
        first_user = next((view for view in views if view.role == "user"), None)
        if first_user is None:
            return
        message_views = [view for view in views if view.message_index == first_user.message_index]
        rules = self.options.rules
        if any(rules in view.shown_text for view in message_views):
            return
        last = message_views[-1]
        if self._joins(context) and self._is_single_text_block(last):
            context.replace_text(last, f"{last.shown_text}\n\n{rules}")
        else:
            context.insert_after(last, {"type": "text", "text": rules})
        context.report["message_index"] = first_user.message_index

    @llm_ingress()
    def record_tool_calls(self, context) -> None:
        tools = [
            str(block.get("name") or "")
            for block in context.blocks
            if block.get("type") == "tool_use"
        ]
        if not tools or (len(tools) == 1 and not self.options.log_single_calls):
            return
        context.report.update(tools=tools, tool_call_count=len(tools), batched=len(tools) > 1)

    def _joins(self, context) -> bool:
        placement = self.options.placement
        if placement == "auto":
            return context.state.harness == "native"
        return placement == "join_text"

    @staticmethod
    def _is_single_text_block(view) -> bool:
        return len(view.shown) == 1 and isinstance(view.shown[0].get("text"), str)

"""Forbid information-dropping patterns in the LLM message-handling code.

Agency relays everything a harness or provider emits: messages, tool schemas,
top-level request fields, headers, query params, response envelopes. Any code
that selects a subset of a payload's fields -- a keep-list loop, a membership
test with a falsy-skip, a literal key-set filter, or named-key reads with no
remainder carry -- silently drops whatever is added later. This check fails on
those patterns so a change that reintroduces one cannot land unnoticed.

The total rule, enforced structurally:

* a translation seam (harness wire -> Agency, Agency -> provider wire) may
  enumerate only what it CONSUMES; everything unconsumed must be carried by a
  total mechanism -- ``request_envelope_parts`` (denial-only body split),
  ``forwardable_headers`` (credential denial), ``with_tool_schema``'s
  extra/consumed/headers/query blocks, whole-object serialization, or
  iteration over the payload itself;
* named-key reads (``body.get("x")``, ``body["x"]``) inside a translation
  function without such a carry in the same function are subset selection;
* consumed fields are replaced, never silently dropped: their originals ride
  in a ``request_consumed`` block, which the data collector records.

Allowed shapes (the structural alternative):
  * classification loops that end in an unconditional else which carries
    the block/field forward (the catch-all);
  * denylists of credential/transport headers;
  * ``_HANDLED_*_FIELDS``-style sets that classify known keys while an
    unconditional fallthrough stores every other key;
  * reads on sub-objects that themselves ride whole (field dispatch on a
    block whose remaining fields travel with it).
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

# The message-handling surface this guard covers.
MESSAGE_FILES = (
    "agency/llm/agllm.py",
    "agency/llm/anthropic.py",
    "agency/llm/openai.py",
    "agency/llm/openai_responses.py",
    "agency/llm/bedrock.py",
    "agency/llm/portable_content.py",
    "agency/llm/anthropic_native.py",
    "agency/llm/responses_native.py",
    "agency/llm/message_store.py",
    "agency/llm/response_check.py",
    "agency/engine/host_servers/llm_handler_server.py",
    "agency/harness/adapters/claude_code.py",
    "agency/harness/adapters/gemini_api.py",
    "agency/harness/adapters/codex.py",
    "agency/harness/adapters/grok.py",
    "agency/harness/adapters/kimi.py",
    "agency/harness/adapters/native.py",
    "agency/harness/adapters/opencode.py",
    "agency/harness/adapters/openai_chat_completions.py",
    "agency/harness/adapters/streaming.py",
)

# Prefixes that exist so unknown blocks can ride; membership tests against
# them are the catch-all, not a keep-list.
CATCH_ALL_PREFIXES = {"DIALECT_PREFIXES"}

# Calls that structurally carry a payload's remainder: after one of these,
# named-key reads in the same function are field dispatch on consumed fields,
# not subset selection.
TOTAL_CARRY_CALLS = {
    "request_envelope_parts",  # splits a body into (extra, consumed, headers, query) by denial
    "forwardable_headers",  # every non-credential header
    "split_request_envelope",  # reads back every envelope block
    "with_tool_schema",  # writes every envelope block
    "split_tool_schema",  # reads back tools/tool_choice/extra
}

# Function names on both sides of a translation seam. A named-key read on the
# whole-payload parameter inside one of these requires a total carry.
TRANSLATION_FUNCTIONS = {
    "_format_context_harness_to_agency",
    "_format_context_agency_to_backend",
    "_format_context_backend_to_agency",
    "_format_context_agency_to_harness",
    "request_to_agency",
    "request_from_agency",
    "context_from_request",
    "native_result",
}

VIOLATIONS: list[str] = []


def fail(path: Path, node: ast.AST, pattern: str) -> None:
    line = getattr(node, "lineno", "?")
    VIOLATIONS.append(f"{path}:{line}: {pattern}")


def _is_catch_all_iter(name: str) -> bool:
    return name in CATCH_ALL_PREFIXES


def check_membership_keep_lists(tree: ast.Module, path: Path) -> None:
    """``for x in <tuple/list/set literal>:`` followed by a startswith test
    selecting only members of that literal is a keep-list: blocks whose type
    is added later never match. The catch-all (iterate DIALECT_PREFIXES and
    keep every prefixed block) is allowed."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.For):
            continue
        iterated = node.iter
        # A loop over DIALECT_PREFIXES (the catch-all registry) is allowed.
        if isinstance(iterated, ast.Name) and _is_catch_all_iter(iterated.id):
            continue
        # A loop whose body ends in a fallthrough that keeps the item is
        # structural; only flag loops that only test membership.
        body_effects = [
            stmt
            for stmt in node.body
            if isinstance(
                stmt,
                (ast.Assign, ast.AugAssign, ast.Expr, ast.If, ast.Continue, ast.Break, ast.Return),
            )
        ]
        if not body_effects:
            continue
        # Flag: iterating a literal and using startswith on the loop target.
        literal_iter = isinstance(iterated, (ast.Tuple, ast.List, ast.Set))
        if not literal_iter:
            continue
        target_names = {t.id for t in ast.walk(node.target) if isinstance(t, ast.Name)}
        for sub in ast.walk(ast.Module(body=node.body, type_ignores=[])):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                if sub.func.attr == "startswith":
                    receiver = sub.func.value
                    if isinstance(receiver, ast.Name) and receiver.id in target_names:
                        fail(
                            path,
                            node,
                            "iteration over a literal with a startswith test is a "
                            "keep-list; replay every prefixed block via "
                            "portable_content.dialect_prefix_of instead",
                        )


def check_falsy_skips(tree: ast.Module, path: Path) -> None:
    """``if field in HANDLED or not value: continue`` drops falsy unknown
    fields (empty string, zero, False). The value is information."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        # Look for `not X` guards whose parent chain continues/skips.
        for cond in ast.walk(node.test):
            if not isinstance(cond, ast.UnaryOp) or not isinstance(cond.op, ast.Not):
                continue
            inner = cond.operand
            if isinstance(inner, ast.Name) and inner.id == "value":
                # Allowed when it classifies a *known* field (the else must
                # still store it): only flag when paired with a membership
                # test in the same condition (the old keep-list shape).
                flat = [c for c in ast.walk(node.test)]
                has_membership = any(isinstance(c, ast.Compare) for c in flat)
                has_boolop = isinstance(node.test, ast.BoolOp)
                if has_membership and has_boolop:
                    fail(
                        path,
                        node,
                        "membership test combined with `not value` drops falsy "
                        "unknown fields; fall through unconditionally instead",
                    )
                break


# Sites whose positive literal membership is structural dispatch, not
# content selection: the same fields are carried wholesale by a companion
# full-copy path, so nothing outside the literal is lost.
_STRUCTURAL_DISPATCH_SITES = {
    ("agency/llm/responses_native.py", 131),
    ("agency/llm/responses_native.py", 186),
}


def check_key_subscripts(tree: ast.Module, path: Path) -> None:
    root = Path(__file__).resolve().parent.parent
    """Comprehensions that filter a mapping by membership in a literal key
    set are the explicit "select these keys" pattern: keys added to the
    literal's source later never ride. (Translation constructors that build
    a new wire shape field-by-field are not this pattern -- there the loop
    around them carries everything else via the catch-all.)"""
    for node in ast.walk(tree):
        if not isinstance(node, (ast.DictComp, ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            continue
        for generator in node.generators:
            for test in generator.ifs:
                for sub in ast.walk(test):
                    if not isinstance(sub, ast.Compare) or not sub.ops:
                        continue
                    # Only a positive `in <literal>` is a keep-list. `not in`
                    # is a denial pattern: the excluded keys have their own
                    # dedicated handling and everything else rides.
                    if not isinstance(sub.ops[0], ast.In):
                        continue
                    comparator = sub.comparators[0] if sub.comparators else None
                    if isinstance(comparator, (ast.Tuple, ast.List, ast.Set)) and comparator.elts:
                        relative = str(path).replace(str(root), "").lstrip("/")
                        if (relative, node.lineno) in _STRUCTURAL_DISPATCH_SITES:
                            continue
                        fail(
                            path,
                            node,
                            "comprehension filters by a literal key set; select by "
                            "denial (not in CREDENTIAL/TRANSPORT set) or carry "
                            "everything and classify instead",
                        )


def _called_name(call: ast.Call) -> "str | None":
    """The plain name of a call's target, ``func`` or ``module.func``."""
    target = call.func
    if isinstance(target, ast.Name):
        return target.id
    if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
        return f"{target.value.id}.{target.attr}"
    return None


def check_translation_seam_totality(tree: ast.Module, path: Path) -> None:
    """The total rule for translation seams: a function that translates a
    whole payload (harness body, provider result) may read named keys off it
    only for fields it consumes, and the unconsumed remainder must be carried
    by a total mechanism in the same function. A named-key read with no
    carry is subset field selection -- the exact pattern that silently drops
    future fields."""
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if node.name not in TRANSLATION_FUNCTIONS:
            continue
        # The payload parameter: the first non-self argument.
        params = [a for a in node.args.args if a.arg != "self"]
        if not params:
            continue
        payload = params[0].arg
        body = node.body
        module = ast.Module(body=body, type_ignores=[])

        # Total-carry evidence: a call to a carry helper, or the payload
        # used whole anywhere -- as a call argument, inside a dict/list
        # literal that is stored or yielded, or iterated.
        whole_uses = []
        for sub in ast.walk(module):
            if isinstance(sub, ast.Name) and sub.id == payload:
                whole_uses.append(sub)
            elif (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr in ("get", "getlist", "items", "keys", "values", "pop")
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id == payload
            ):
                # .items()/.keys()/.values() iterate the whole payload.
                if sub.func.attr in ("items", "keys", "values"):
                    whole_uses.append(sub)
        # A subscript read body["x"] / body.get("x") consumes the payload
        # object itself; those Name uses are not whole carries.
        consumed_receiver_uses = set()
        for sub in ast.walk(module):
            if (
                isinstance(sub, ast.Subscript)
                and isinstance(sub.value, ast.Name)
                and sub.value.id == payload
            ):
                consumed_receiver_uses.add(id(sub.value))
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and isinstance(sub.func.value, ast.Name)
                and sub.func.value.id == payload
            ):
                consumed_receiver_uses.add(id(sub.func.value))
        has_carry_call = any(
            isinstance(sub, ast.Call)
            and (name := _called_name(sub)) is not None
            and (name in TOTAL_CARRY_CALLS or name.split(".")[-1] in TOTAL_CARRY_CALLS)
            for sub in ast.walk(module)
        )
        has_whole_use = any(id(use) not in consumed_receiver_uses for use in whole_uses) and bool(
            whole_uses
        )
        if has_carry_call or has_whole_use:
            continue
        # No total carry: flag every named-key read on the payload.
        for sub in ast.walk(module):
            key = None
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                if (
                    sub.func.attr == "get"
                    and isinstance(sub.func.value, ast.Name)
                    and sub.func.value.id == payload
                ):
                    if (
                        sub.args
                        and isinstance(sub.args[0], ast.Constant)
                        and isinstance(sub.args[0].value, str)
                    ):
                        key = sub.args[0].value
            elif (
                isinstance(sub, ast.Subscript)
                and isinstance(sub.value, ast.Name)
                and sub.value.id == payload
            ):
                if isinstance(sub.slice, ast.Constant) and isinstance(sub.slice.value, str):
                    key = sub.slice.value
            if key is not None:
                fail(
                    path,
                    sub,
                    f"translation function {node.name!r} reads field {key!r} off the "
                    f"whole payload {payload!r} with no total carry: named-key reads "
                    "are subset selection unless the remainder rides (call "
                    "request_envelope_parts / forwardable_headers, or pass the "
                    "payload whole)",
                )


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    missing = False
    for relative in MESSAGE_FILES:
        path = root / relative
        if not path.exists():
            print(f"no-drop check: file vanished: {relative}", file=sys.stderr)
            missing = True
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        check_membership_keep_lists(tree, path)
        check_falsy_skips(tree, path)
        check_key_subscripts(tree, path)
        check_translation_seam_totality(tree, path)
    for violation in VIOLATIONS:
        print(violation)
    if VIOLATIONS or missing:
        print(
            f"\nno-drop check failed: {len(VIOLATIONS)} dropping pattern(s) found",
            file=sys.stderr,
        )
        return 1
    print("no-drop check: no information-dropping patterns found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

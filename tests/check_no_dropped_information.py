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
import re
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
    "agency/llm/anthropic_translator.py",
    "agency/llm/responses_translator.py",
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
    "agency/harness/adapters/antigravity.py",
    "agency/llm/gemini.py",
    "agency/llm/zai.py",
    "agency/native_harness/llm_client.py",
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

# Every wire dialect Agency translates to and from, plus the two ends of the
# pipeline. Agency's own format is always the other side of a seam.
_WIRES = "anthropic|chatcompletions|responses|converse|gemini|harness|backend|wire|prefixed"

# A translation seam declares its direction in its name, because the direction
# decides the rule:
#
#   <what>_to_agency, <what>_from_<wire>   the target is Agency's own format.
#       Nothing may be left behind: a field this seam does not carry is gone
#       from the record, and no later seam can put it back.
#   <what>_from_agency, <what>_to_<wire>   the target is a wire outside Agency.
#       A field the wire has no slot for may be left off it; the original
#       stays recorded (see tests/preservation_policy.py).
#
# Only the first kind is checked here.
TO_AGENCY = re.compile(rf"to_agency|_from_(?:{_WIRES})(?:_|$)")
FROM_AGENCY = re.compile(rf"from_agency|_to_(?:{_WIRES})(?:_|$)")

# Functions whose name cannot carry a wire's name because no single wire is
# their source: the host's own assembly of a provider stream.
TO_AGENCY_BY_NAME = {"accumulate_stream_item_to_agency"}

# Helpers that build one of Agency's own blocks from values already taken out
# of a payload, so there is no payload of their own to carry.
BLOCK_CONSTRUCTORS = {"_image_block", "_document_block", "_tag_metadata_block", "add_block"}

# What makes a function a translation seam at all. One that matches must say
# which way it runs; check_direction_is_declared enforces that.
TRANSLATION_FUNCTION_PATTERN = re.compile(
    r"^_?format_|_to_agency|from_agency|_to_blocks?$|_block$|_blocks$|_block_of$"
    r"|_block_fields$|_items$|_item_deltas$"
    rf"|_(?:to|from)_(?:{_WIRES})(?:_|$)"
)


def is_translation_function(name: str) -> bool:
    return name in TO_AGENCY_BY_NAME or bool(TRANSLATION_FUNCTION_PATTERN.search(name))


def translates_to_agency(name: str) -> bool:
    if name in TO_AGENCY_BY_NAME:
        return True
    return bool(TO_AGENCY.search(name)) and not FROM_AGENCY.search(name)


def translates_from_agency(name: str) -> bool:
    if name in TO_AGENCY_BY_NAME:
        return False
    return bool(FROM_AGENCY.search(name)) and not TO_AGENCY.search(name)


# Serialization of a foreign object into a plain dict is the one place a
# payload is read field by field, because it has to be whole to be carried.
SERIALIZATION_FUNCTIONS = {"_serialize_sdk_object", "_bytes_to_jsonable"}

# Containers that record a payload for the data logger. Using the payload in
# one of them is not carrying it onward.
RECORD_BLOCK_TYPES = {"metadata"}

_NOT_A_SEAM = SERIALIZATION_FUNCTIONS | BLOCK_CONSTRUCTORS

# Named reads kept on purpose, each with the reason the value is not lost.
# The check warns instead of failing, so the site stays visible and has to be
# justified again whenever the code around it moves. Prefer carrying the
# payload: an entry here is a promise that something else carries it.
ALLOWED_NAMED_READS: "dict[tuple[str, str], str]" = {
    (
        "agency/llm/anthropic.py",
        "_response_usage_and_stop_reason",
    ): "usage and stop_reason are consumed into Agency's own fields; the response itself rides whole on the metadata block",
    (
        "agency/llm/bedrock.py",
        "_converse_usage_and_stop_reason",
    ): "usage and stopReason are consumed into Agency's own fields; the response itself rides whole on the metadata block",
    (
        "agency/llm/bedrock.py",
        "_record_converse_unknown_fragment",
    ): "the buffer is Agency's own, and _buffered_converse_unknown_delta consumes every key of it",
    (
        "agency/harness/adapters/claude_code.py",
        "_stringify_anthropic_content",
    ): "the text of a tool result, whose whole content rides beside it as raw_content",
    (
        "agency/harness/adapters/codex.py",
        "_responses_content_to_text",
    ): "the text of a tool result, built from blocks that already carry every field of the content",
    (
        "agency/harness/adapters/codex.py",
        "_responses_tool_routes",
    ): "each route holds the tool whole, and an additional_tools item rides in the request envelope's consumed slot",
    (
        "agency/llm/openai.py",
        "_thinking_blocks_signature",
    ): "the signature is consumed into the thinking block's own signature slot; the thinking_blocks list rides whole as its own block beside it",
    (
        "agency/llm/openai_responses.py",
        "_stop_reason",
    ): "status, incomplete_details and the output item types are consumed into Agency's stop_reason; the response rides whole on the metadata block and its output items become blocks",
    (
        "agency/llm/responses_translator.py",
        "native_result_to_agency",
    ): "usage, status and incomplete_details are consumed into Agency's usage and stop_reason, output becomes the blocks, and the whole body rides as native_responses",
    (
        "agency/llm/anthropic_translator.py",
        "native_result_to_agency",
    ): "content becomes the blocks, usage and stop_reason are consumed into Agency's own fields, and the whole raw_result rides on the metadata block",
    (
        "agency/llm/anthropic_translator.py",
        "native_stream_to_agency",
    ): "message usage is accumulated while raw message_start/message_delta events ride whole in metadata_events, and unknown_blocks buffers are Agency's own dicts consumed in full",
}

VIOLATIONS: list[str] = []
WARNINGS: list[str] = []
ITERATION_VIOLATIONS: list[str] = []


def fail(path: Path, node: ast.AST, pattern: str, *, function: "str | None" = None) -> None:
    line = getattr(node, "lineno", "?")
    root = Path(__file__).resolve().parent.parent
    relative = str(path.resolve()).replace(f"{root}/", "")
    reason = ALLOWED_NAMED_READS.get((relative, function or ""))
    if reason is not None:
        WARNINGS.append(f"{path}:{line}: {pattern}\n    kept on purpose: {reason}")
        return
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
    ("agency/llm/responses_translator.py", 131),
    ("agency/llm/responses_translator.py", 186),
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


_NON_CARRYING_CALLS = {
    "getattr",
    "hasattr",
    "isinstance",
    "len",
    "bool",
    "type",
    "id",
    "repr",
    "str",
}


def _contains_name(node: ast.AST, names: "set[str]") -> bool:
    return any(isinstance(sub, ast.Name) and sub.id in names for sub in ast.walk(node))


def _target_names(target: ast.AST) -> "set[str]":
    return {sub.id for sub in ast.walk(target) if isinstance(sub, ast.Name)}


def _payload_derived_names(function: ast.AST, payload: str) -> "set[str]":
    """The names bound, anywhere in the function, from the payload or from a
    name already derived from it: assignment targets, loop targets, comprehension
    targets and walrus targets."""
    tainted = {payload}
    for _ in range(4):
        before = len(tainted)
        for node in ast.walk(function):
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                value = node.value
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if value is not None and _contains_name(value, tainted):
                    for target in targets:
                        tainted |= _target_names(target)
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                if _contains_name(node.iter, tainted):
                    tainted |= _target_names(node.target)
            elif isinstance(node, ast.comprehension):
                if _contains_name(node.iter, tainted):
                    tainted |= _target_names(node.target)
            elif isinstance(node, ast.NamedExpr):
                if _contains_name(node.value, tainted):
                    tainted |= _target_names(node.target)
        if len(tainted) == before:
            break
    return tainted


def _recorded_name_nodes(function: ast.AST) -> "set[int]":
    """Name nodes inside a dict literal that records the payload for the data
    logger (a block of a record type)."""
    recorded: "set[int]" = set()
    for node in ast.walk(function):
        if not isinstance(node, ast.Dict):
            continue
        marks_record = any(
            isinstance(key, ast.Constant)
            and key.value in ("type", "block_type")
            and isinstance(value, ast.Constant)
            and value.value in RECORD_BLOCK_TYPES
            for key, value in zip(node.keys, node.values)
        )
        if marks_record:
            recorded |= {id(sub) for sub in ast.walk(node) if isinstance(sub, ast.Name)}
    return recorded


def _named_reads(function: ast.AST, variable: str) -> "list[tuple[ast.AST, str]]":
    """Reads of one named field off *variable*: ``v["k"]``, ``v.get("k")``,
    ``getattr(v, "k")`` and ``v.k``."""
    reads = []
    called_attributes = {id(node.func) for node in ast.walk(function) if isinstance(node, ast.Call)}
    for node in ast.walk(function):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == variable
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str)
        ):
            reads.append((node, node.slice.value))
        elif isinstance(node, ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "get"
                and isinstance(func.value, ast.Name)
                and func.value.id == variable
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                reads.append((node, node.args[0].value))
            elif (
                isinstance(func, ast.Name)
                and func.id == "getattr"
                and len(node.args) >= 2
                and isinstance(node.args[0], ast.Name)
                and node.args[0].id == variable
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
            ):
                reads.append((node, node.args[1].value))
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.ctx, ast.Load)
            and isinstance(node.value, ast.Name)
            and node.value.id == variable
            and id(node) not in called_attributes
        ):
            reads.append((node, node.attr))
    return reads


def _carried_whole(function: ast.AST, variable: str, recorded: "set[int]") -> bool:
    """Whether *variable* itself, not one of its fields, flows onward: spread
    into a dict, passed to a call, stored in a literal, assigned, returned or
    yielded. A comparison, a truth test, a field read or a use inside a record
    for the data logger does not carry it."""
    parents: "dict[int, ast.AST]" = {}
    for node in ast.walk(function):
        for child in ast.iter_child_nodes(node):
            parents[id(child)] = node
    for node in ast.walk(function):
        if not (isinstance(node, ast.Name) and node.id == variable):
            continue
        if id(node) in recorded or not isinstance(node.ctx, ast.Load):
            continue
        parent = parents.get(id(node))
        if isinstance(parent, ast.Attribute) and parent.value is node:
            # Walking the payload's own fields carries every one of them.
            if parent.attr in ("items", "keys", "values"):
                return True
            continue
        if isinstance(parent, ast.Subscript) and parent.value is node:
            continue
        if isinstance(parent, (ast.Compare, ast.UnaryOp, ast.BoolOp, ast.If, ast.IfExp)):
            continue
        if isinstance(parent, ast.Call):
            callee = parent.func
            if isinstance(callee, ast.Name) and callee.id in _NON_CARRYING_CALLS:
                continue
            if isinstance(callee, ast.Attribute) and callee.value is node:
                if callee.attr not in ("items", "values", "keys"):
                    continue
        if isinstance(parent, (ast.For, ast.AsyncFor, ast.comprehension)) and parent.iter is node:
            continue
        return True
    return False


def check_translation_seam_totality(tree: ast.Module, path: Path) -> None:
    """The total rule for translation seams, at every stage of the pipeline.

    A translation function may read named fields only for what it consumes, and
    everything else must be carried: every payload-derived variable (the
    payload, each element of it, each field of it) that has a field read off it
    must itself flow onward whole somewhere in the function. Records for the
    data logger do not count as carrying. ``getattr`` is a field read by name
    and is not allowed at all: an SDK object is serialized whole first."""
    for node in _checked_functions(tree).values():
        for sub in ast.walk(node):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id == "getattr"
            ):
                fail(
                    path,
                    sub,
                    f"translation function {node.name!r} calls getattr: a named read "
                    "of a payload field; serialize the object whole and carry the "
                    "remainder instead",
                    function=node.name,
                )
        payloads = [a.arg for a in node.args.args if a.arg != "self"]
        if not payloads:
            continue
        recorded = _recorded_name_nodes(node)
        has_carry_call = any(
            isinstance(sub, ast.Call)
            and (name := _called_name(sub)) is not None
            and name.split(".")[-1] in TOTAL_CARRY_CALLS
            for sub in ast.walk(node)
        )
        derived = set()
        for payload in payloads:
            derived |= _payload_derived_names(node, payload)
        for variable in sorted(derived):
            reads = [r for r in _named_reads(node, variable) if r[1] != "get"]
            if not reads:
                continue
            if variable in payloads and has_carry_call:
                continue
            if _carried_whole(node, variable, recorded):
                continue
            for read, key in reads:
                if isinstance(read, ast.Call) and isinstance(read.func, ast.Name):
                    continue  # getattr is reported above
                fail(
                    path,
                    read,
                    f"translation function {node.name!r} reads field {key!r} off "
                    f"{variable!r}, which never flows onward whole: the rest of "
                    "its fields are dropped (carry it with portable_content."
                    "remainder, or pass it whole)",
                    function=node.name,
                )


def _checked_functions(tree: ast.Module) -> "dict[str, ast.AST]":
    """The to-agency seams of a module and every local helper they reach.

    A read moved into a helper is still the same read: without this, any
    finding could be closed by renaming the function that holds it."""
    defined = {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    reached = {
        name: node
        for name, node in defined.items()
        if translates_to_agency(name) and name not in _NOT_A_SEAM
    }
    frontier = list(reached)
    while frontier:
        node = defined[frontier.pop()]
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call) or not sub.args:
                continue
            called = _called_name(sub)
            called = called.split(".")[-1] if called else None
            if called is None or called in reached or called not in defined:
                continue
            # A helper the author declared outbound keeps its own rule.
            if translates_from_agency(called) or called in _NOT_A_SEAM:
                continue
            reached[called] = defined[called]
            frontier.append(called)
    return reached


def check_direction_is_declared(tree: ast.Module, path: Path) -> None:
    """A translation seam whose name says neither which way it runs is checked
    by neither rule, so it is the one place information can go missing unseen."""
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not is_translation_function(node.name) or node.name in _NOT_A_SEAM:
            continue
        if translates_to_agency(node.name) == translates_from_agency(node.name):
            fail(
                path,
                node,
                f"translation function {node.name!r} does not say which way it "
                "translates: name it <what>_to_agency / <what>_from_<wire> when "
                "the target is Agency's format, and <what>_from_agency / "
                "<what>_to_<wire> when the target is a wire",
            )


def check_payload_iteration(tree: ast.Module, path: Path) -> None:
    """Report, without failing, every place a translation function walks the
    keys or items of a payload-derived mapping, or filters a payload-derived
    collection with a condition: each one chooses which fields or elements go
    on, where the rule is to carry the whole object and only add to it. Shown
    with --iteration."""
    for node in _checked_functions(tree).values():
        tainted = set()
        for parameter in node.args.args:
            if parameter.arg != "self":
                tainted |= _payload_derived_names(node, parameter.arg)
        for sub in ast.walk(node):
            iterables = []
            if isinstance(sub, (ast.For, ast.AsyncFor)):
                iterables.append((sub.iter, False))
            elif isinstance(sub, ast.comprehension):
                iterables.append((sub.iter, bool(sub.ifs)))
            for iterable, filtered in iterables:
                over_mapping = (
                    isinstance(iterable, ast.Call)
                    and isinstance(iterable.func, ast.Attribute)
                    and iterable.func.attr in ("items", "keys", "values")
                    and _contains_name(iterable.func.value, tainted)
                )
                if over_mapping:
                    ITERATION_VIOLATIONS.append(
                        f"{path}:{iterable.lineno}: {node.name!r} walks the fields of a payload-derived mapping"
                    )
                elif filtered and _contains_name(iterable, tainted):
                    ITERATION_VIOLATIONS.append(
                        f"{path}:{iterable.lineno}: {node.name!r} filters a payload-derived collection with a condition"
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
        check_direction_is_declared(tree, path)
        check_translation_seam_totality(tree, path)
        check_payload_iteration(tree, path)
    if "--iteration" in sys.argv:
        for violation in ITERATION_VIOLATIONS:
            print(violation)
        print(f"\n{len(ITERATION_VIOLATIONS)} payload iteration site(s)", file=sys.stderr)
        return 0
    for warning in WARNINGS:
        print(f"warning: {warning}")
    for violation in VIOLATIONS:
        print(violation)
    if VIOLATIONS or missing:
        print(
            f"\nno-drop check failed: {len(VIOLATIONS)} dropping pattern(s) found",
            file=sys.stderr,
        )
        return 1
    kept = f", {len(WARNINGS)} kept on purpose" if WARNINGS else ""
    print(f"no-drop check: no information-dropping patterns found{kept}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

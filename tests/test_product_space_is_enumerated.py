"""No test hand-lists the harnesses, sandboxes or live LLM backends.

The suite covers every harness, sandbox and live backend by enumerating
tests/product_space.py, which reads the product's registries. A list of names
written into a test would silently miss whatever is registered next, so a list,
tuple or set literal naming two or more of them fails here when a test
parametrizes over it, loops over it, or assigns it to a name. Literals that
only state an expected value inside an assert are not enumerations.

The files below test the driver specifics of harnesses that share one driver
family, so each is written for exactly the harnesses it names.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tests.product_space import HARNESSES, LIVE_LLM_BACKENDS, SANDBOXES

TESTS = Path(__file__).parent
EXEMPT = {
    "product_space.py",
    "test_product_space_is_enumerated.py",
    "test_external_pty.py",
    "test_external_pty_live.py",
}
FAMILIES = {
    "harness": set(HARNESSES),
    "sandbox": set(SANDBOXES),
    "live LLM backend": set(LIVE_LLM_BACKENDS),
}


def _names(node: ast.AST) -> "set[str]":
    return {
        element.value
        for element in node.elts
        if isinstance(element, ast.Constant) and isinstance(element.value, str)
    }


def _enumerating_literals(tree: ast.AST):
    """Every list/tuple/set literal a test enumerates: a parametrize argument,
    a loop or comprehension source, or the value assigned to a name."""
    for node in ast.walk(tree):
        candidates = []
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "parametrize":
            candidates = node.args[1:2]
        elif isinstance(node, (ast.For, ast.comprehension)):
            candidates = [node.iter]
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            candidates = [node.value]
        for candidate in candidates:
            if isinstance(candidate, (ast.List, ast.Tuple, ast.Set)):
                yield candidate


def test_no_test_file_hand_lists_the_product_space():
    violations = []
    for path in sorted(TESTS.rglob("*.py")):
        relative = path.relative_to(TESTS)
        if path.name in EXEMPT or "fixtures" in relative.parts:
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in _enumerating_literals(tree):
            literal = _names(node)
            for family, known in FAMILIES.items():
                if len(literal & known) >= 2:
                    violations.append(
                        f"{relative}:{node.lineno} lists {family}s {sorted(literal & known)}"
                    )
    assert not violations, (
        "enumerate tests/product_space.py instead of listing names:\n" + "\n".join(violations)
    )

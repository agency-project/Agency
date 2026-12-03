"""Static checks for the numbered tutorial suite (live runs: tests/live/live_examples.py)."""

from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

import agency


EXAMPLES_DIR = Path(__file__).parent.parent / "examples"
LESSONS = sorted(EXAMPLES_DIR.glob("[0-9][0-9]_*.py"))
SUPPORT_FILES = [EXAMPLES_DIR / "_common.py", EXAMPLES_DIR / "run_all.py"]


@pytest.mark.parametrize("path", [*LESSONS, *SUPPORT_FILES], ids=lambda path: path.stem)
def test_example_imports(path: Path) -> None:
    sys.path.insert(0, str(EXAMPLES_DIR))
    try:
        spec = importlib.util.spec_from_file_location(f"agency_tutorial_{path.stem}", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(EXAMPLES_DIR))


def test_tutorial_is_numbered_and_documented() -> None:
    assert [path.name[:2] for path in LESSONS] == [
        f"{number:02d}" for number in range(1, len(LESSONS) + 1)
    ]
    readme = (EXAMPLES_DIR / "README.md").read_text()
    for lesson in LESSONS:
        assert lesson.name in readme


def test_tutorial_root_imports_are_public_api() -> None:
    """The examples stay small, so they need not cover every export; what they
    import from ``agency`` must be public."""
    imported: set[str] = set()
    for path in [*LESSONS, *SUPPORT_FILES]:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "agency":
                imported.update(alias.name for alias in node.names)
    assert imported
    assert imported <= set(agency.__all__)

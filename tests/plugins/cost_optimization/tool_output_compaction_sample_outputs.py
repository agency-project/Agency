"""Synthetic tool outputs for the tool-output compaction tests: realistic logs, reads, hits and
diffs built by functions, so the tests need no recorded data. Standard library only."""

from __future__ import annotations

import json


def pytest_run(failing_test="test_checkout_total", passed=240, seconds="14.82"):
    lines = [
        "============================= test session starts ==============================",
        "platform linux -- Python 3.12.3, pytest-8.3.2, pluggy-1.5.0",
        "rootdir: /workspace/shop",
        "plugins: cov-5.0.0, xdist-3.6.1",
        f"collected {passed + 1} items",
        "",
    ]
    for i in range(passed):
        lines.append(
            f"tests/test_module_{i // 20:02d}.py::test_case_{i:03d} PASSED{' ' * 20}[{(i + 1) * 100 // (passed + 1):3d}%]"
        )
    lines.append(f"tests/test_orders.py::{failing_test} FAILED{' ' * 14}[100%]")
    lines += [
        "",
        "=================================== FAILURES ===================================",
        f"_______________________________ {failing_test} _______________________________",
        "",
        "    def test_checkout_total():",
        "        cart = Cart(items=[Item('book', 12.5), Item('pen', 2.0)])",
        ">       assert cart.total() == 15.0",
        "E       assert 14.5 == 15.0",
        "E        +  where 14.5 = <bound method Cart.total of Cart(items=2)>()",
        "",
        "tests/test_orders.py:41: AssertionError",
        "=========================== short test summary info ============================",
        f"FAILED tests/test_orders.py::{failing_test} - assert 14.5 == 15.0",
        f"========================= 1 failed, {passed} passed in {seconds}s ==========================",
    ]
    return "\n".join(lines) + "\n"


def compiler_log(repeats=60):
    lines = ["make -C build all", "[ 12%] Building CXX object src/CMakeFiles/core.dir/parser.cpp.o"]
    for i in range(repeats):
        lines += [
            f"/workspace/engine/src/module_{i % 7}.cpp:{40 + i}:13: warning: unused variable 'scratch_{i}' [-Wunused-variable]",
            f"   40 |     int scratch_{i} = compute_offset({i});",
            "      |         ^~~~~~~",
        ]
    lines += [
        "/workspace/engine/src/parser.cpp:212:9: error: 'token_stream' was not declared in this scope",
        "make[2]: *** [src/CMakeFiles/core.dir/parser.cpp.o] Error 1",
        "make: *** [all] Error 2",
    ]
    return "\n".join(lines) + "\n"


def python_module(functions=22):
    lines = [
        '"""Order handling for the shop service."""',
        "",
        "from __future__ import annotations",
        "",
        "import json",
        "import logging",
        "",
        "LOGGER = logging.getLogger(__name__)",
        "",
    ]
    for i in range(functions):
        lines += [
            "",
            f"def handle_order_step_{i}(order, options=None):",
            f'    """Apply step {i} of the order workflow and return the updated order."""',
            "    options = options or {}",
            f"    LOGGER.info('step {i} for order %s', order['id'])",
            "    total = sum(item['price'] * item['quantity'] for item in order['items'])",
            f"    if total > {100 * (i + 1)}:",
            f"        order['discount'] = {i} * 0.01",
            "    else:",
            "        order['discount'] = 0.0",
            f"    order['history'].append({{'step': {i}, 'total': total}})",
            "    return order",
        ]
    return "\n".join(lines) + "\n"


def numbered(text):
    return "".join(f"{n + 1:6d}\t{line}\n" for n, line in enumerate(text.split("\n")[:-1]))


def search_hits(files=18, per_file=9):
    lines = []
    for f in range(files):
        for h in range(per_file):
            lines.append(
                f"src/shop/service_{f:02d}.py:{10 + h * 7}:    result = self.repository.fetch_order(order_id, include_items=True)  # hit {h}"
            )
    return "\n".join(lines) + "\n"


def git_diff(files=6, hunks=4):
    parts = []
    for f in range(files):
        parts += [
            f"diff --git a/src/shop/service_{f}.py b/src/shop/service_{f}.py",
            "index 3f2a1b0..9c8d7e6 100644",
            f"--- a/src/shop/service_{f}.py",
            f"+++ b/src/shop/service_{f}.py",
        ]
        for h in range(hunks):
            parts += [f"@@ -{10 + h * 40},7 +{10 + h * 40},8 @@ def handler_{h}(order):"]
            parts += [f"     context line {k} of hunk {h}" for k in range(3)]
            parts += [
                f"-    total = compute_total(order, {h})",
                f"+    total = compute_total(order, {h}, taxes=True)",
            ]
            parts += [f"     context line {k + 3} of hunk {h}" for k in range(3)]
    return "\n".join(parts) + "\n"


def json_records(count=120):
    return json.dumps(
        [
            {
                "id": i,
                "name": f"customer {i}",
                "email": f"customer{i}@example.com",
                "active": i % 3 != 0,
                "address": {"city": "Springfield", "zip": f"{10000 + i}"},
                "tags": ["a", "b"],
            }
            for i in range(count)
        ],
        indent=2,
    )


def file_listing(count=320):
    return (
        "\n".join(f"./src/shop/package_{i % 16:02d}/module_{i:03d}.py" for i in range(count)) + "\n"
    )


def repeated_lines_log(count=90):
    return (
        "\n".join(
            ["processing batch"]
            + [f"worker-3 heartbeat ok seq={i}" for i in range(count)]
            + ["done"]
        )
        + "\n"
    )


def wide_table(rows=60):
    out = ["+----+----------+--------+", "| id | name     | status |", "+----+----------+--------+"]
    out += [f"| {i:2d} | user_{i:03d} | active |" for i in range(rows)]
    out.append("+----+----------+--------+")
    return "\n".join(out) + "\n"


def traceback_log(depth=40):
    lines = ["Starting import job", "Traceback (most recent call last):"]
    for i in range(depth):
        lines += [
            f'  File "/workspace/shop/pipeline/stage_{i % 5}.py", line {20 + i}, in run_stage_{i % 5}',
            f"    return self.next_stage.run(payload, attempt={i})",
        ]
    lines += ["ValueError: payload checksum mismatch for batch 4471", ""]
    return "\n".join(lines)


def lint_log(count=70):
    lines = [
        f"src/shop/module_{i % 9}.py:{12 + i}:5: E501 line too long ({100 + i} > 88 characters)"
        for i in range(count)
    ]
    lines += [
        f"src/shop/module_{i % 9}.py:{3 + i}:1: F401 'os' imported but unused"
        for i in range(count // 2)
    ]
    lines.append(f"Found {count + count // 2} errors.")
    return "\n".join(lines) + "\n"


def install_log(count=80):
    lines = ["Collecting shop-core==2.4.1"]
    for i in range(count):
        lines += [
            f"  Downloading package_{i}-1.{i}.0-py3-none-any.whl (1{i % 10}0 kB)",
            f"     |████████████████████████████████| 1{i % 10}0 kB 4.2 MB/s",
        ]
    lines.append(f"Successfully installed {' '.join(f'package_{i}-1.{i}.0' for i in range(count))}")
    return "\n".join(lines) + "\n"


def git_log(count=60):
    parts = []
    for i in range(count):
        parts += [
            f"commit {i:040x}",
            "Author: Dev Person <dev@example.com>",
            f"Date:   Mon Mar {1 + i % 28} 10:{i % 60:02d}:00 2024 +0000",
            "",
            f"    Fix issue {i} in the order pipeline",
            "",
        ]
    return "\n".join(parts)


def many_failures_run(failures=25):
    lines = ["============================= test session starts =============================="]
    lines += [f"tests/test_orders.py::test_rule_{i} FAILED" for i in range(failures)]
    for i in range(failures):
        lines += [
            f"_______ test_rule_{i} _______",
            "E   AssertionError: expected total 15.0 but got 14.5",
            f"tests/test_orders.py:{40 + i}: AssertionError",
        ]
    lines.append(f"========= {failures} failed in 3.1s =========")
    return "\n".join(lines) + "\n"


# Each case: name, tool, command, output, and the earlier outputs of the run (tool, command,
# output), oldest first.
def golden_cases() -> "list[dict]":
    pytest_failure = ("bash", "python -m pytest tests -x", pytest_run())
    search_first = ("Grep", "fetch_order", search_hits())
    diff_first = ("bash", "git diff", git_diff())
    read_first = ("Read", "/workspace/shop/orders.py", numbered(python_module()))
    cases = [
        ("pytest_failure", *pytest_failure, []),
        ("compiler_errors", "bash", "make -C build all", compiler_log(), []),
        ("file_read_numbered", *read_first, []),
        (
            "file_read_plain",
            "bash",
            "cat /workspace/shop/orders.py",
            python_module(),
            [],
        ),
        ("search_hits_tool", *search_first, []),
        ("search_hits_bash", "bash", "grep -rn fetch_order src", search_hits(), []),
        ("git_diff", *diff_first, []),
        (
            "json_records",
            "bash",
            "curl -s https://api.example.com/customers",
            json_records(),
            [],
        ),
        ("file_listing", "bash", "find . -name '*.py'", file_listing(), []),
        ("repeated_lines", "bash", "python worker.py", repeated_lines_log(), []),
        ("table", "bash", "psql -c 'select * from users'", wide_table(), []),
        ("traceback", "bash", "python import_job.py", traceback_log(), []),
        ("lint", "bash", "ruff check src", lint_log(), []),
        ("install", "bash", "pip install shop-core", install_log(), []),
        ("git_log", "bash", "git log", git_log(), []),
        ("many_failures", "bash", "pytest", many_failures_run(), []),
        (
            "pytest_second_run",
            "bash",
            "python -m pytest tests -x",
            pytest_run(passed=241, seconds="15.1"),
            [pytest_failure],
        ),
        ("search_hits_second", "Grep", "fetch_order", search_hits(files=19), [search_first]),
        ("git_diff_second", "bash", "git diff HEAD", git_diff(hunks=5), [diff_first]),
        ("file_read_second", *read_first, [read_first]),
    ]
    return [
        {"name": name, "tool": tool, "command": command, "text": text, "earlier": earlier}
        for name, tool, command, text, earlier in cases
    ]

"""Read cgroup counters in the guest where the sandbox actually runs."""

from __future__ import annotations

from pathlib import Path


def sample_linux_cgroup(directory: Path) -> dict[str, float]:
    values = {}
    for file_name, key, token, unit in (
        ("cpu.stat", "cpu_us", "usage_usec", 1),
        ("memory.current", "mem_mb", None, 2**20),
    ):
        try:
            content = (directory / file_name).read_text()
            if token is not None:
                content = next(
                    line.split()[1] for line in content.splitlines() if line.split()[0] == token
                )
            values[key] = int(content) / unit
        except (OSError, ValueError, IndexError, StopIteration):
            continue
    try:
        counters = (directory / "io.stat").read_text().split()
        for key, name in (("io_r", "rbytes"), ("io_w", "wbytes")):
            count = [int(item.split("=", 1)[1]) for item in counters if item.startswith(name + "=")]
            if count:
                values[key] = float(sum(count))
    except (OSError, ValueError):
        pass
    return values

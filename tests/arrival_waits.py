"""A list that readers wait on until what they need has arrived, within a deadline, without
polling."""

from __future__ import annotations

import threading
from typing import Callable

DEFAULT_DEADLINE_S = 30.0


class Arrivals(list):
    """Appending wakes every reader waiting on this list."""

    def __init__(self) -> None:
        super().__init__()
        self._condition = threading.Condition()

    def append(self, item) -> None:
        with self._condition:
            super().append(item)
            self._condition.notify_all()

    def wait_for_count(self, count: int, timeout: float = DEFAULT_DEADLINE_S) -> bool:
        with self._condition:
            return self._condition.wait_for(lambda: len(self) >= count, timeout)

    def wait_for_match(
        self, matches: Callable[[object], bool], timeout: float = DEFAULT_DEADLINE_S
    ) -> bool:
        with self._condition:
            return self._condition.wait_for(lambda: any(matches(item) for item in self), timeout)

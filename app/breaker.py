"""Circuit breaker per provider.

closed     -> requests go through; consecutive failures are counted
open       -> the provider is skipped until the cool-down ends
half-open  -> after the cool-down, one request is let through as a probe:
              success closes the breaker, failure opens it again

State is kept in this process. With several gateway copies, each learns on its own,
which costs at most `failures` extra requests per copy before it opens.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable


@dataclass
class _State:
    failures: int = 0
    opened_at: float | None = None
    probing: bool = False


class CircuitBreaker:
    def __init__(self, failures: int, cooldown: float, clock: Callable[[], float] = time.monotonic):
        self.max_failures = failures
        self.cooldown = cooldown
        self.clock = clock
        self._states: dict[str, _State] = {}

    def _s(self, name: str) -> _State:
        return self._states.setdefault(name, _State())

    def state(self, name: str) -> str:
        s = self._s(name)
        if s.opened_at is None:
            return "closed"
        if self.clock() - s.opened_at >= self.cooldown:
            return "half-open"
        return "open"

    def allow(self, name: str) -> bool:
        """True if a request may go to this provider now."""
        state = self.state(name)
        if state == "closed":
            return True
        if state == "half-open" and not self._s(name).probing:
            self._s(name).probing = True  # only one probe at a time
            return True
        return False

    def record_success(self, name: str) -> None:
        self._states[name] = _State()

    def record_failure(self, name: str) -> None:
        s = self._s(name)
        s.probing = False
        s.failures += 1
        if s.opened_at is not None or s.failures >= self.max_failures:
            s.opened_at = self.clock()  # open, or re-open after a failed probe

    def snapshot(self) -> dict[str, str]:
        return {name: self.state(name) for name in self._states}

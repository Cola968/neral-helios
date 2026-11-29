"""Shared atomic HTTP request budget and absolute deadline for Web Engine V5.

All stages (discovery, follow-up, page reads) share the same budget and deadline.
"""
from __future__ import annotations

import threading
import time
from typing import Optional


class ResearchBudget:
    """Thread-safe shared budget and absolute deadline."""

    def __init__(self, max_http_requests: int = 16, total_timeout_s: float = 15.0):
        self.max_http_requests = max_http_requests
        self.deadline = time.monotonic() + total_timeout_s
        self._used = 0
        self._lock = threading.Lock()
        self._cancelled = threading.Event()

    def remaining_requests(self) -> int:
        with self._lock:
            return max(0, self.max_http_requests - self._used)

    def try_acquire(self, count: int = 1) -> bool:
        """Atomically try to reserve `count` requests. Returns False if budget or deadline exceeded."""
        if self._cancelled.is_set() or time.monotonic() >= self.deadline:
            return False
        with self._lock:
            if self._used + count > self.max_http_requests:
                return False
            self._used += count
            return True

    def release(self, count: int = 1) -> None:
        """Release unused reservations (e.g. on early cancel)."""
        with self._lock:
            self._used = max(0, self._used - count)

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    def time_left(self) -> float:
        return max(0.0, self.deadline - time.monotonic())

    def cancel(self) -> None:
        self._cancelled.set()

    def is_cancelled(self) -> bool:
        return self._cancelled.is_set() or time.monotonic() >= self.deadline

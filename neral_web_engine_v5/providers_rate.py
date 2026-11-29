"""Shared per-provider rate limiters for Web Engine V5."""
from __future__ import annotations

import threading
import time
from collections import deque


class ProviderRateLimiter:
    def __init__(self, max_calls: int, window_s: float = 60.0):
        self.max_calls = max_calls
        self.window_s = window_s
        self._calls: deque = deque()
        self._lock = threading.Lock()

    def acquire(self) -> bool:
        now = time.monotonic()
        with self._lock:
            while self._calls and now - self._calls[0] > self.window_s:
                self._calls.popleft()
            if len(self._calls) >= self.max_calls:
                return False
            self._calls.append(now)
            return True


DDG_LIMITER = ProviderRateLimiter(max_calls=8, window_s=60.0)
BING_LIMITER = ProviderRateLimiter(max_calls=6, window_s=60.0)
NEWS_LIMITER = ProviderRateLimiter(max_calls=6, window_s=60.0)
WIKI_LIMITER = ProviderRateLimiter(max_calls=4, window_s=60.0)

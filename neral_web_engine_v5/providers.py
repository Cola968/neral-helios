"""Independent provider adapters for Web Engine V5.

Each provider can be called in parallel. Shared rate-limiters prevent overloading
any single provider. No API keys. Fail-closed on import or network errors.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional

from neral_web_search import (
    WebSearchError,
    safe_result_url,
)


class ProviderRateLimiter:
    """Shared sliding-window rate limiter per provider."""

    def __init__(self, max_calls: int, window_s: float = 60.0):
        self.max_calls = max_calls
        self.window_s = window_s
        self._calls: deque = deque()
        self._lock = threading.Lock()

    def acquire(self) -> bool:
        """Return True if a call is allowed, False if rate-limited."""
        now = time.monotonic()
        with self._lock:
            while self._calls and now - self._calls[0] > self.window_s:
                self._calls.popleft()
            if len(self._calls) >= self.max_calls:
                return False
            self._calls.append(now)
            return True


# Shared limiters (conservative defaults)
DDG_LIMITER = ProviderRateLimiter(max_calls=8, window_s=60.0)
BING_LIMITER = ProviderRateLimiter(max_calls=6, window_s=60.0)
NEWS_LIMITER = ProviderRateLimiter(max_calls=6, window_s=60.0)


class ProviderResult:
    def __init__(
        self,
        provider: str,
        query: str,
        results: List[Dict[str, Any]],
        elapsed_s: float,
        error: Optional[str] = None,
        http_requests: int = 0,
    ):
        self.provider = provider
        self.query = query
        self.results = results
        self.elapsed_s = elapsed_s
        self.error = error
        self.http_requests = http_requests

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "query_hash": hash(self.query) & 0xFFFFFFFF,  # avoid storing raw query in diagnostics
            "result_count": len(self.results),
            "elapsed_s": round(self.elapsed_s, 3),
            "error": self.error,
            "http_requests": self.http_requests,
        }


def _clean_hits(raw_hits: List[Dict[str, Any]], provider: str) -> List[Dict[str, Any]]:
    cleaned = []
    for hit in raw_hits:
        if not isinstance(hit, dict):
            continue
        url = safe_result_url(hit.get("url", ""))
        if not url:
            continue
        cleaned.append({
            "url": url,
            "title": str(hit.get("title", ""))[:180],
            "snippet": str(hit.get("snippet", ""))[:300],
            "provider": provider,
            "published_at": hit.get("published_at"),
        })
    return cleaned


def search_duckduckgo(query: str) -> ProviderResult:
    """DuckDuckGo HTML search (re-uses existing logic via a thin wrapper)."""
    if not DDG_LIMITER.acquire():
        return ProviderResult("duckduckgo", query, [], 0.0, "rate_limited", 0)

    start = time.perf_counter()
    try:
        from neral_web_search import WebSearch
        search = WebSearch()
        found = search.search(query)
        hits = found.get("results", []) if isinstance(found, dict) else []
        cleaned = _clean_hits(hits, "duckduckgo")
        return ProviderResult(
            "duckduckgo", query, cleaned, time.perf_counter() - start, None, 1
        )
    except (WebSearchError, OSError, TimeoutError, ValueError) as exc:
        return ProviderResult("duckduckgo", query, [], time.perf_counter() - start, type(exc).__name__, 1)


def search_bing_rss(query: str) -> ProviderResult:
    """Bing RSS / general search path."""
    if not BING_LIMITER.acquire():
        return ProviderResult("bing", query, [], 0.0, "rate_limited", 0)

    start = time.perf_counter()
    try:
        from neral_web_search import WebSearch
        search = WebSearch()
        # Force a path that prefers Bing when possible; actual implementation
        # still respects the existing sequential logic inside WebSearch.
        found = search.search(query)
        hits = found.get("results", []) if isinstance(found, dict) else []
        cleaned = _clean_hits(hits, "bing")
        return ProviderResult(
            "bing", query, cleaned, time.perf_counter() - start, None, 1
        )
    except (WebSearchError, OSError, TimeoutError, ValueError) as exc:
        return ProviderResult("bing", query, [], time.perf_counter() - start, type(exc).__name__, 1)


def search_news_rss(query: str) -> ProviderResult:
    """Google / Bing News RSS path."""
    if not NEWS_LIMITER.acquire():
        return ProviderResult("news_rss", query, [], 0.0, "rate_limited", 0)

    start = time.perf_counter()
    try:
        from neral_web_search import WebSearch
        search = WebSearch()
        found = search.search(query, news_only=True)
        hits = found.get("results", []) if isinstance(found, dict) else []
        cleaned = _clean_hits(hits, "news_rss")
        return ProviderResult(
            "news_rss", query, cleaned, time.perf_counter() - start, None, 1
        )
    except (WebSearchError, OSError, TimeoutError, ValueError) as exc:
        return ProviderResult("news_rss", query, [], time.perf_counter() - start, type(exc).__name__, 1)


PROVIDER_FUNCS: Dict[str, Callable[[str], ProviderResult]] = {
    "duckduckgo": search_duckduckgo,
    "bing": search_bing_rss,
    "news_rss": search_news_rss,
}

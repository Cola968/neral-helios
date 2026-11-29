"""Real provider wrappers for Web Engine V5.

Re-uses the existing safe URL handling and opener from neral_web_search where
possible. Designed for parallel execution and clear stage diagnostics.
No API keys required.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

# Import existing safe helpers to avoid duplicating security logic
try:
    from neral_web_search import (
        WebSearch,
        WebSearchError,
        WebSearchRateLimitError,
        safe_result_url,
    )
except ImportError:  # pragma: no cover - only during isolated unit tests
    WebSearch = None
    WebSearchError = Exception
    WebSearchRateLimitError = Exception
    safe_result_url = lambda u: u  # type: ignore


class ProviderResult:
    def __init__(self, provider: str, query: str, results: List[Dict[str, Any]],
                 elapsed_s: float, error: Optional[str] = None):
        self.provider = provider
        self.query = query
        self.results = results
        self.elapsed_s = elapsed_s
        self.error = error

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "query": self.query,
            "result_count": len(self.results),
            "elapsed_s": round(self.elapsed_s, 3),
            "error": self.error,
            "results": self.results,
        }


def _run_single_provider(query: str, news_only: bool = False) -> ProviderResult:
    """Execute one search via the existing WebSearch class."""
    if WebSearch is None:
        return ProviderResult("unavailable", query, [], 0.0, "WebSearch not importable")

    start = time.perf_counter()
    search = WebSearch()
    try:
        found = search.search(query, news_only=news_only)
        hits = found.get("results", []) if isinstance(found, dict) else []
        cleaned = []
        for hit in hits:
            if not isinstance(hit, dict):
                continue
            url = safe_result_url(hit.get("url", ""))
            if not url:
                continue
            cleaned.append({
                "url": url,
                "title": str(hit.get("title", ""))[:180],
                "snippet": str(hit.get("snippet", ""))[:300],
                "provider": found.get("provider", "unknown"),
                "published_at": hit.get("published_at"),
            })
        return ProviderResult(
            provider=found.get("provider", "unknown"),
            query=query,
            results=cleaned,
            elapsed_s=time.perf_counter() - start,
        )
    except WebSearchRateLimitError as exc:
        return ProviderResult("rate_limited", query, [], time.perf_counter() - start, str(exc))
    except (WebSearchError, OSError, TimeoutError, ValueError) as exc:
        return ProviderResult("error", query, [], time.perf_counter() - start, type(exc).__name__)


def parallel_provider_search(
    queries: List[str],
    *,
    max_workers: int = 4,
    news_only: bool = False,
) -> List[ProviderResult]:
    """Run multiple queries (or the same query against providers) in parallel."""
    if not queries:
        return []

    results: List[ProviderResult] = []
    with ThreadPoolExecutor(max_workers=min(max_workers, len(queries))) as pool:
        futures = {pool.submit(_run_single_provider, q, news_only): q for q in queries}
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as exc:  # noqa: BLE001
                q = futures[future]
                results.append(ProviderResult("exception", q, [], 0.0, type(exc).__name__))
    return results

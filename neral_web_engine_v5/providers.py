"""Independent provider clients that reuse the tested parsers from neral_web_search.

DuckDuckGo HTML, Bing RSS (general), Bing News RSS, Google News RSS, Wikipedia.
Shared per-provider rate limiters. Explicit error classification.
"""
from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import quote_plus
from urllib.request import Request

from neral_web_search import (
    SEARCH_ENDPOINT,
    BING_ENDPOINT,
    BING_NEWS_ENDPOINT,
    NEWS_ENDPOINT,
    WebSearchError,
    fixed_search_opener,
    parse_search_results,
    parse_bing_rss,
    safe_result_url,
)

from .budget import ResearchBudget


# Shared per-provider rate limiters (restored)
from .providers_rate import DDG_LIMITER, BING_LIMITER, NEWS_LIMITER, WIKI_LIMITER


class ProviderResult:
    def __init__(
        self,
        provider: str,
        query: str,
        results: List[Dict[str, Any]],
        elapsed_s: float,
        error: Optional[str] = None,
        http_requests: int = 0,
        error_class: Optional[str] = None,
    ):
        self.provider = provider
        self.query = query
        self.results = results
        self.elapsed_s = elapsed_s
        self.error = error
        self.http_requests = http_requests
        self.error_class = error_class

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "result_count": len(self.results),
            "elapsed_s": round(self.elapsed_s, 3),
            "error": self.error,
            "error_class": self.error_class,
            "http_requests": self.http_requests,
        }


def _classify_error(exc: Exception) -> str:
    name = type(exc).__name__
    msg = str(exc).lower()
    if "timeout" in name.lower() or "timeout" in msg:
        return "timeout"
    if "captcha" in msg or "challenge" in msg or "blocked" in msg:
        return "captcha"
    if "budget" in msg or "deadline" in msg or "cancelled" in msg:
        return "budget_or_deadline"
    if "parse" in name.lower() or "xml" in name.lower() or "html" in name.lower():
        return "parse_error"
    if "http" in name.lower() or "url" in name.lower():
        return "http_error"
    return "unknown"


def _bounded_get(url: str, budget: ResearchBudget, timeout: float = 4.0) -> bytes:
    if not budget.try_acquire(1):
        raise WebSearchError("budget_exceeded")
    if budget.is_cancelled():
        budget.release(1)
        raise WebSearchError("cancelled")

    remaining = min(timeout, budget.time_left())
    if remaining <= 0.2:
        budget.release(1)
        raise WebSearchError("deadline")

    opener = fixed_search_opener()
    req = Request(url, headers={"User-Agent": "NERAL-WebEngineV5/1.0"})
    try:
        with opener.open(req, timeout=remaining) as resp:
            status = getattr(resp, "status", 200)
            if status >= 400:
                raise WebSearchError(f"http_{status}")
            data = resp.read(600_000)
            if not data:
                raise WebSearchError("empty_response")
            return data
    except Exception:
        raise


def search_duckduckgo(query: str, budget: ResearchBudget) -> ProviderResult:
    if not DDG_LIMITER.acquire():
        return ProviderResult("duckduckgo", query, [], 0.0, "rate_limited", 0, "rate_limited")
    start = time.perf_counter()
    try:
        url = f"{SEARCH_ENDPOINT}?q={quote_plus(query)}"
        raw = _bounded_get(url, budget)
        markup = raw.decode("utf-8", errors="replace")
        hits = parse_search_results(markup)
        cleaned = [
            {
                "url": safe_result_url(h.get("url", "")),
                "title": h.get("title", "")[:180],
                "snippet": h.get("snippet", "")[:300],
                "provider": "duckduckgo",
            }
            for h in hits
            if safe_result_url(h.get("url", ""))
        ]
        return ProviderResult("duckduckgo", query, cleaned, time.perf_counter() - start, None, 1)
    except Exception as exc:
        return ProviderResult(
            "duckduckgo", query, [], time.perf_counter() - start,
            type(exc).__name__, 1, _classify_error(exc)
        )


def search_bing_rss(query: str, budget: ResearchBudget) -> ProviderResult:
    """General Bing RSS (not news-only)."""
    if not BING_LIMITER.acquire():
        return ProviderResult("bing_rss", query, [], 0.0, "rate_limited", 0, "rate_limited")
    start = time.perf_counter()
    try:
        url = f"{BING_ENDPOINT}?q={quote_plus(query)}&format=rss"
        raw = _bounded_get(url, budget)
        xml = raw.decode("utf-8", errors="replace")
        hits = parse_bing_rss(xml)
        cleaned = [
            {
                "url": safe_result_url(h.get("url", "")),
                "title": h.get("title", "")[:180],
                "snippet": h.get("snippet", "")[:300],
                "provider": "bing_rss",
                "published_at": h.get("published_at"),
            }
            for h in hits
            if safe_result_url(h.get("url", ""))
        ]
        return ProviderResult("bing_rss", query, cleaned, time.perf_counter() - start, None, 1)
    except Exception as exc:
        return ProviderResult(
            "bing_rss", query, [], time.perf_counter() - start,
            type(exc).__name__, 1, _classify_error(exc)
        )


def search_bing_news(query: str, budget: ResearchBudget) -> ProviderResult:
    if not NEWS_LIMITER.acquire():
        return ProviderResult("bing_news", query, [], 0.0, "rate_limited", 0, "rate_limited")
    start = time.perf_counter()
    try:
        url = f"{BING_NEWS_ENDPOINT}?q={quote_plus(query)}&format=rss"
        raw = _bounded_get(url, budget)
        xml = raw.decode("utf-8", errors="replace")
        hits = parse_bing_rss(xml)
        cleaned = [
            {
                "url": safe_result_url(h.get("url", "")),
                "title": h.get("title", "")[:180],
                "snippet": h.get("snippet", "")[:300],
                "provider": "bing_news",
                "published_at": h.get("published_at"),
            }
            for h in hits
            if safe_result_url(h.get("url", ""))
        ]
        return ProviderResult("bing_news", query, cleaned, time.perf_counter() - start, None, 1)
    except Exception as exc:
        return ProviderResult(
            "bing_news", query, [], time.perf_counter() - start,
            type(exc).__name__, 1, _classify_error(exc)
        )


def search_google_news(query: str, budget: ResearchBudget) -> ProviderResult:
    if not NEWS_LIMITER.acquire():
        return ProviderResult("google_news", query, [], 0.0, "rate_limited", 0, "rate_limited")
    start = time.perf_counter()
    try:
        url = f"{NEWS_ENDPOINT}?q={quote_plus(query)}&hl=de&gl=DE&ceid=DE:de"
        raw = _bounded_get(url, budget)
        xml = raw.decode("utf-8", errors="replace")
        hits = parse_bing_rss(xml)  # Google News RSS is compatible with the Bing RSS parser
        cleaned = [
            {
                "url": safe_result_url(h.get("url", "")),
                "title": h.get("title", "")[:180],
                "snippet": h.get("snippet", "")[:300],
                "provider": "google_news",
                "published_at": h.get("published_at"),
            }
            for h in hits
            if safe_result_url(h.get("url", ""))
        ]
        return ProviderResult("google_news", query, cleaned, time.perf_counter() - start, None, 1)
    except Exception as exc:
        return ProviderResult(
            "google_news", query, [], time.perf_counter() - start,
            type(exc).__name__, 1, _classify_error(exc)
        )


def search_wikipedia(query: str, budget: ResearchBudget) -> ProviderResult:
    """Wikipedia fact fallback (summary only)."""
    if not WIKI_LIMITER.acquire():
        return ProviderResult("wikipedia", query, [], 0.0, "rate_limited", 0, "rate_limited")
    start = time.perf_counter()
    try:
        # Use the existing search_wikipedia if available, otherwise skip
        from neral_web_search import WebSearch
        search = WebSearch()
        hits = search.search_wikipedia(query)
        cleaned = [
            {
                "url": safe_result_url(h.get("url", "")),
                "title": h.get("title", "")[:180],
                "snippet": h.get("snippet", "")[:300],
                "provider": "wikipedia",
            }
            for h in hits
            if safe_result_url(h.get("url", ""))
        ]
        return ProviderResult("wikipedia", query, cleaned, time.perf_counter() - start, None, 1)
    except Exception as exc:
        return ProviderResult(
            "wikipedia", query, [], time.perf_counter() - start,
            type(exc).__name__, 1, _classify_error(exc)
        )


PROVIDER_FUNCS: Dict[str, Callable[[str, ResearchBudget], ProviderResult]] = {
    "duckduckgo": search_duckduckgo,
    "bing_rss": search_bing_rss,
    "bing_news": search_bing_news,
    "google_news": search_google_news,
    "wikipedia": search_wikipedia,
}

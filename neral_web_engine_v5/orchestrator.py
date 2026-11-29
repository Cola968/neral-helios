"""Real parallel search orchestrator for Web Engine V5."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FutureTimeout
from typing import Any, Dict, List

from .providers import PROVIDER_FUNCS, ProviderResult


class ParallelSearchOrchestrator:
    """Run independent providers in parallel under a hard time and request budget."""

    def __init__(self, max_http_requests: int = 12, total_timeout_s: float = 12.0):
        self.max_http_requests = max_http_requests
        self.total_timeout_s = total_timeout_s

    def search(
        self,
        queries: List[str],
        *,
        providers: List[str] | None = None,
    ) -> Dict[str, Any]:
        """Execute queries × providers in parallel, respect budget and deadline."""
        if not queries:
            return {
                "status": "empty",
                "results": [],
                "diagnostics": {"reason": "no_queries", "http_requests": 0},
            }

        providers = providers or list(PROVIDER_FUNCS.keys())
        start = time.monotonic()
        all_results: List[ProviderResult] = []
        http_used = 0

        tasks = []
        for query in queries:
            for provider in providers:
                if provider not in PROVIDER_FUNCS:
                    continue
                tasks.append((query, provider))

        # Cap by remaining budget
        tasks = tasks[: self.max_http_requests]

        with ThreadPoolExecutor(max_workers=min(6, len(tasks) or 1)) as pool:
            futures = {
                pool.submit(PROVIDER_FUNCS[prov], q): (q, prov)
                for q, prov in tasks
            }
            try:
                for future in as_completed(futures, timeout=self.total_timeout_s):
                    try:
                        result = future.result(timeout=0.1)
                        all_results.append(result)
                        http_used += result.http_requests
                    except Exception as exc:  # noqa: BLE001
                        q, prov = futures[future]
                        all_results.append(
                            ProviderResult(prov, q, [], 0.0, type(exc).__name__, 0)
                        )
            except FutureTimeout:
                pass  # deadline reached; return what we have

        # Merge and deduplicate
        seen = set()
        merged: List[Dict[str, Any]] = []
        for pr in all_results:
            for hit in pr.results:
                url = hit.get("url")
                if url and url not in seen:
                    seen.add(url)
                    merged.append(hit)

        return {
            "status": "ok" if merged else "empty",
            "results": merged,
            "diagnostics": {
                "http_requests": http_used,
                "providers_contacted": list({pr.provider for pr in all_results}),
                "elapsed_s": round(time.monotonic() - start, 3),
                "provider_details": [pr.to_dict() for pr in all_results],
                "deadline_hit": (time.monotonic() - start) >= self.total_timeout_s - 0.05,
            },
        }

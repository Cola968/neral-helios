"""Parallel orchestrator using independent providers and shared ResearchBudget."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List

from .budget import ResearchBudget
from .providers import PROVIDER_FUNCS, ProviderResult


class ParallelSearchOrchestrator:
    """Run independent providers under a shared budget and absolute deadline."""

    def __init__(self, budget: ResearchBudget):
        self.budget = budget

    def search(self, queries: List[str]) -> Dict[str, Any]:
        if not queries or self.budget.is_cancelled():
            return {
                "status": "empty",
                "results": [],
                "diagnostics": {"http_requests": self.budget.used, "reason": "cancelled_or_empty"},
            }

        start = time.monotonic()
        all_results: List[ProviderResult] = []

        tasks = []
        for query in queries:
            for provider in PROVIDER_FUNCS:
                if self.budget.remaining_requests() <= 0:
                    break
                tasks.append((query, provider))

        with ThreadPoolExecutor(max_workers=min(6, len(tasks) or 1)) as pool:
            futures = {}
            for q, prov in tasks:
                if self.budget.is_cancelled() or self.budget.remaining_requests() <= 0:
                    break
                futures[pool.submit(PROVIDER_FUNCS[prov], q, self.budget)] = (q, prov)

            # Collect until deadline
            try:
                for future in as_completed(futures, timeout=self.budget.time_left() + 0.1):
                    if self.budget.is_cancelled():
                        break
                    try:
                        result = future.result(timeout=0.05)
                        all_results.append(result)
                    except Exception as exc:  # noqa: BLE001
                        q, prov = futures[future]
                        all_results.append(
                            ProviderResult(prov, q, [], 0.0, type(exc).__name__, 0)
                        )
            except Exception:
                self.budget.cancel()

            # Best-effort cancel of remaining futures
            for future in futures:
                future.cancel()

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
                "http_requests": self.budget.used,
                "providers_contacted": list({pr.provider for pr in all_results}),
                "elapsed_s": round(time.monotonic() - start, 3),
                "provider_details": [pr.to_dict() for pr in all_results],
                "cancelled": self.budget.is_cancelled(),
            },
        }

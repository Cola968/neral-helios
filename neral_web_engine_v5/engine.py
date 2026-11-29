"""High-level Web Engine V5 entry point.

Combines adaptive routing, query planning, parallel providers, basic follow-up
and structured diagnostics. Still experimental and not wired into the live path.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .planner import QueryPlanner
from .providers import parallel_provider_search
from .router import AdaptiveRouter


class WebEngineV5:
    """Experimental research pipeline. CPU-only."""

    def __init__(self, budget_per_question: int = 8):
        self.router = AdaptiveRouter()
        self.planner = QueryPlanner()
        self.budget_per_question = budget_per_question

    def research(
        self,
        question: str,
        *,
        conversation_context: Optional[str] = None,
        attachments: bool = False,
        benchmark: bool = False,
    ) -> Dict[str, Any]:
        """Run the full pipeline and return results + diagnostics."""
        diagnostics: Dict[str, Any] = {
            "stages": [],
            "errors": [],
            "budget_used": 0,
        }

        # Stage 1: Routing
        if not self.router.needs_search(
            question,
            conversation_context=conversation_context,
            attachments=attachments,
            benchmark=benchmark,
        ):
            diagnostics["stages"].append({"stage": "routing", "decision": "skip"})
            return {"status": "skipped", "results": [], "diagnostics": diagnostics}

        public_query = self.router.extract_public_query(question)
        if not public_query:
            diagnostics["stages"].append({"stage": "privacy", "decision": "blocked"})
            return {"status": "blocked_privacy", "results": [], "diagnostics": diagnostics}

        diagnostics["stages"].append({"stage": "routing", "decision": "search", "public_query": public_query})

        # Stage 2: Planning
        planned = self.planner.plan(public_query)
        diagnostics["stages"].append({"stage": "planning", "queries": planned})

        # Stage 3: Parallel search (respect budget)
        queries_to_run = planned[: self.budget_per_question]
        provider_results = parallel_provider_search(queries_to_run)
        diagnostics["budget_used"] = len(queries_to_run)
        diagnostics["provider_details"] = [r.to_dict() for r in provider_results]

        all_hits: List[Dict[str, Any]] = []
        seen_urls = set()
        for pr in provider_results:
            if pr.error:
                diagnostics["errors"].append({"provider": pr.provider, "error": pr.error})
            for hit in pr.results:
                url = hit.get("url")
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    all_hits.append(hit)

        # Stage 4: Simple follow-up if too few results
        if len(all_hits) < 2 and len(queries_to_run) < self.budget_per_question:
            follow_up = [q + " Nachrichten" for q in planned[:1]]
            diagnostics["stages"].append({"stage": "follow_up", "queries": follow_up})
            extra = parallel_provider_search(follow_up)
            diagnostics["budget_used"] += len(follow_up)
            for pr in extra:
                if pr.error:
                    diagnostics["errors"].append({"provider": pr.provider, "error": pr.error})
                for hit in pr.results:
                    url = hit.get("url")
                    if url and url not in seen_urls:
                        seen_urls.add(url)
                        all_hits.append(hit)

        status = "ok" if all_hits else "empty"
        return {
            "status": status,
            "results": all_hits[:12],
            "diagnostics": diagnostics,
            "query_count": len(queries_to_run),
        }

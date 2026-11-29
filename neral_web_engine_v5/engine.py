"""Web Engine V5 entry point with shared budget, ranking and privacy checks."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .budget import ResearchBudget
from .orchestrator import ParallelSearchOrchestrator
from .planner import QueryPlanner
from .ranking import rank_results
from .router import AdaptiveRouter


class WebEngineV5:
    """Experimental research pipeline. CPU-only."""

    def __init__(self, max_http_requests: int = 16, total_timeout_s: float = 15.0):
        self.router = AdaptiveRouter()
        self.planner = QueryPlanner()
        self.max_http_requests = max_http_requests
        self.total_timeout_s = total_timeout_s

    def research(
        self,
        question: str,
        *,
        conversation_context: Optional[str] = None,
        attachments: bool = False,
        benchmark: bool = False,
    ) -> Dict[str, Any]:
        diagnostics: Dict[str, Any] = {"stages": [], "errors": []}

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

        # Privacy check on the planned queries as well
        planned = [q for q in self.planner.plan(public_query) if self.router.extract_public_query(q)]
        if not planned:
            return {"status": "blocked_privacy", "results": [], "diagnostics": diagnostics}

        diagnostics["stages"].append({"stage": "planning", "query_count": len(planned)})

        budget = ResearchBudget(self.max_http_requests, self.total_timeout_s)
        orchestrator = ParallelSearchOrchestrator(budget)

        orch_result = orchestrator.search(planned)
        diagnostics["orchestrator"] = orch_result.get("diagnostics", {})
        all_hits = orch_result.get("results", [])

        # Targeted follow-up under the same budget
        if len(all_hits) < 2 and planned and not budget.is_cancelled():
            follow_up = self._targeted_followup(planned[0], conversation_context)
            follow_up = [q for q in follow_up if self.router.extract_public_query(q)]
            if follow_up:
                diagnostics["stages"].append({"stage": "follow_up", "query_count": len(follow_up)})
                extra = orchestrator.search(follow_up)
                seen = {h.get("url") for h in all_hits}
                for hit in extra.get("results", []):
                    if hit.get("url") not in seen:
                        all_hits.append(hit)
                        seen.add(hit.get("url"))
                diagnostics["follow_up_diagnostics"] = extra.get("diagnostics", {})

        # Apply ranking
        intent_news = any(w in public_query.casefold() for w in ("nachrichten", "aktuell", "news"))
        ranked = rank_results(public_query, all_hits, intent_is_news=intent_news)

        # Page-reader hook (discovery vs read distinction)
        # Actual reading is left to the caller or a later stage to keep this module CPU-light.
        # The engine marks hits as discovered; a separate reader stage can enrich them.
        for hit in ranked:
            hit.setdefault("page_read", False)
            hit.setdefault("evidence_supported", False)

        status = "ok" if ranked else "empty"
        return {
            "status": status,
            "results": ranked,
            "diagnostics": diagnostics,
            "query_count": len(planned),
            "http_requests_used": budget.used,
        }

    def _targeted_followup(self, primary_query: str, context: Optional[str]) -> List[str]:
        """Generate a privacy-checked follow-up query."""
        if context and len(primary_query.split()) <= 6:
            # Only use short capitalized tokens that pass privacy check
            candidates = [
                w for w in context.split()
                if 4 < len(w) < 30 and w[0].isupper() and self.router.extract_public_query(w)
            ][:2]
            if candidates:
                return [primary_query + " " + " ".join(candidates)]
        return [primary_query + " offiziell"] if len(primary_query) < 140 else []

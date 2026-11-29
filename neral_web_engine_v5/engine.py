"""Web Engine V5 with page-reader integration and shared budget."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .budget import ResearchBudget
from .orchestrator import ParallelSearchOrchestrator
from .planner import QueryPlanner
from .ranking import rank_results
from .router import AdaptiveRouter


class WebEngineV5:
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

        planned = [q for q in self.planner.plan(public_query) if self.router.extract_public_query(q)]
        if not planned:
            return {"status": "blocked_privacy", "results": [], "diagnostics": diagnostics}

        diagnostics["stages"].append({"stage": "planning", "query_count": len(planned)})

        budget = ResearchBudget(self.max_http_requests, self.total_timeout_s)
        orchestrator = ParallelSearchOrchestrator(budget)

        orch_result = orchestrator.search(planned)
        diagnostics["orchestrator"] = orch_result.get("diagnostics", {})
        all_hits = orch_result.get("results", [])

        # Page-reader integration under the same budget
        readable = self._read_pages(all_hits, budget, diagnostics)
        diagnostics["stages"].append({"stage": "page_read", "readable": len(readable)})

        # Targeted follow-up if evidence is insufficient
        if len(readable) < 1 and planned and not budget.is_cancelled():
            follow_up = self._targeted_followup(planned[0], conversation_context)
            follow_up = [q for q in follow_up if self.router.extract_public_query(q)]
            if follow_up:
                diagnostics["stages"].append({"stage": "follow_up", "query_count": len(follow_up)})
                extra = orchestrator.search(follow_up)
                extra_readable = self._read_pages(extra.get("results", []), budget, diagnostics)
                readable.extend(extra_readable)
                diagnostics["follow_up_diagnostics"] = extra.get("diagnostics", {})

        # Ranking on readable sources
        intent_news = any(w in public_query.casefold() for w in ("nachrichten", "aktuell", "news"))
        ranked = rank_results(public_query, readable, intent_is_news=intent_news)

        status = "ok" if ranked else "empty"
        return {
            "status": status,
            "results": ranked,
            "diagnostics": diagnostics,
            "query_count": len(planned),
            "http_requests_used": budget.used,
            "readable_pages": len([r for r in ranked if r.get("page_read")]),
        }

    def _read_pages(
        self,
        hits: List[Dict[str, Any]],
        budget: ResearchBudget,
        diagnostics: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Call the existing secure page reader under the shared budget."""
        if not hits or budget.is_cancelled() or budget.remaining_requests() <= 0:
            return []

        try:
            from neral_page_reader import read_top_pages
        except ImportError:
            diagnostics["errors"].append({"stage": "page_reader", "error": "import_failed"})
            return []

        # Limit to a few candidates to stay within budget
        candidates = hits[:3]
        try:
            # read_top_pages expects a list of hit dicts and a query
            pages = read_top_pages(candidates, hits[0].get("title", "") if hits else "")
            readable = []
            for page in pages or []:
                if isinstance(page, dict) and page.get("page_read") is True:
                    page["evidence_supported"] = bool(page.get("page_text", "").strip())
                    readable.append(page)
            return readable
        except Exception as exc:  # noqa: BLE001
            diagnostics["errors"].append({"stage": "page_reader", "error": type(exc).__name__})
            return []

    def _targeted_followup(self, primary_query: str, context: Optional[str]) -> List[str]:
        if context and len(primary_query.split()) <= 6:
            candidates = [
                w for w in context.split()
                if 4 < len(w) < 30 and w[0].isupper() and self.router.extract_public_query(w)
            ][:2]
            if candidates:
                return [primary_query + " " + " ".join(candidates)]
        return [primary_query + " offiziell"] if len(primary_query) < 140 else []

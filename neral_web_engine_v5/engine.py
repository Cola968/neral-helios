"""High-level Web Engine V5 entry point.

Uses the real ParallelSearchOrchestrator. Includes targeted follow-up
(not a blanket 'Nachrichten' suffix) and structured diagnostics.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .orchestrator import ParallelSearchOrchestrator
from .planner import QueryPlanner
from .router import AdaptiveRouter


class WebEngineV5:
    """Experimental research pipeline. CPU-only."""

    def __init__(
        self,
        max_http_requests: int = 12,
        total_timeout_s: float = 12.0,
    ):
        self.router = AdaptiveRouter()
        self.planner = QueryPlanner()
        self.orchestrator = ParallelSearchOrchestrator(
            max_http_requests=max_http_requests,
            total_timeout_s=total_timeout_s,
        )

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
        }

        # Stage 1: Routing + privacy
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

        diagnostics["stages"].append(
            {"stage": "routing", "decision": "search"}
        )

        # Stage 2: Planning
        planned = self.planner.plan(public_query)
        diagnostics["stages"].append({"stage": "planning", "query_count": len(planned)})

        # Stage 3: Parallel search
        orch_result = self.orchestrator.search(planned)
        diagnostics["orchestrator"] = orch_result.get("diagnostics", {})
        all_hits = orch_result.get("results", [])

        # Stage 4: Targeted follow-up if sparse results
        if len(all_hits) < 2 and planned:
            follow_up = self._targeted_followup(planned[0], conversation_context)
            if follow_up:
                diagnostics["stages"].append({"stage": "follow_up", "query_count": len(follow_up)})
                extra = self.orchestrator.search(follow_up)
                # Merge
                seen = {h.get("url") for h in all_hits}
                for hit in extra.get("results", []):
                    if hit.get("url") not in seen:
                        all_hits.append(hit)
                        seen.add(hit.get("url"))
                diagnostics["follow_up_diagnostics"] = extra.get("diagnostics", {})

        status = "ok" if all_hits else "empty"
        return {
            "status": status,
            "results": all_hits[:12],
            "diagnostics": diagnostics,
            "query_count": len(planned),
        }

    def _targeted_followup(
        self, primary_query: str, context: Optional[str]
    ) -> List[str]:
        """Generate a more specific follow-up instead of a blanket news suffix."""
        # Simple heuristic: if context exists and query is short, try to expand
        if context and len(primary_query.split()) <= 6:
            # Extract a couple of content words from context (very light)
            words = [
                w for w in context.split()
                if len(w) > 4 and w[0].isupper()
            ][:2]
            if words:
                return [primary_query + " " + " ".join(words)]
        # Otherwise a slightly more specific variant
        return [primary_query + " offiziell"] if len(primary_query) < 140 else []

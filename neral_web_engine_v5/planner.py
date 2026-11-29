"""Query planner that can break a complex question into 2–4 targeted sub-queries."""
from __future__ import annotations

import re
from typing import List


class QueryPlanner:
    """Very lightweight rule-based planner. Will be improved in later phases."""

    def plan(self, question: str) -> List[str]:
        """Return a list of search queries (1 for simple, 2–4 for complex)."""
        if not isinstance(question, str) or not question.strip():
            return []

        # Simple case: short factual question
        if len(question.split()) <= 8:
            return [question.strip()[:160]]

        # Placeholder decomposition – real version will be smarter
        parts = re.split(r"(?i)\b(?:und|sowie|sowie|plus|auch)\b", question)
        queries = [p.strip()[:160] for p in parts if len(p.strip()) > 10]
        if not queries:
            queries = [question.strip()[:160]]

        # Cap at 4
        return queries[:4]

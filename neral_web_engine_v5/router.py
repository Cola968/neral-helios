"""Adaptive search routing for Web Engine V5.

Separates "does this question need public information?" from privacy checks.
Still conservative by default. Conversation context is accepted but currently
only used for simple coreference heuristics.
"""
from __future__ import annotations

import re
from typing import Optional


class AdaptiveRouter:
    """Decide whether a public search should be attempted."""

    _PRIVATE = re.compile(
        r"(?i)\b(?:mein(?:e|er|en|em|es)?|unser(?:e|er|en|em|es)?|my|our|"
        r"passwort|password|api.?key|token|adresse|address|privat\w*|"
        r"geheim\w*|secret\w*)\b"
    )

    def needs_search(
        self,
        question: str,
        *,
        conversation_context: Optional[str] = None,
        attachments: bool = False,
        benchmark: bool = False,
    ) -> bool:
        """Return True if a public search is likely useful and safe."""
        if benchmark or attachments or not isinstance(question, str):
            return False
        if not (2 <= len(question.strip()) <= 800):
            return False
        if self._PRIVATE.search(question):
            return False
        # Very light heuristic – will be replaced by a better classifier later
        lower = question.casefold()
        triggers = (
            "suche", "recherchiere", "aktuell", "nachrichten", "wann", "wer ist",
            "wie hoch", "was ist neu", "stand", "entwicklung",
        )
        if any(t in lower for t in triggers):
            return True
        # Simple follow-up detection
        if conversation_context and len(question.split()) <= 6:
            return True
        return False

    def extract_public_query(self, question: str) -> Optional[str]:
        """Strip private/personal framing and return a public search string."""
        if self._PRIVATE.search(question):
            return None
        # Placeholder – real implementation will use more careful rewriting
        cleaned = re.sub(r"(?i)\b(?:bitte|kannst du|könntest du|schreibe|analysiere)\b", "", question)
        cleaned = " ".join(cleaned.split())
        return cleaned[:200] if cleaned else None

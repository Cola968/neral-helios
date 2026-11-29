"""BM25 + simple quality/freshness ranking for Web Engine V5 results."""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from typing import Any, Dict, List


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\b[^\W\d_]{3,}\b", text.casefold())


def bm25_score(query: str, document: str, avg_len: float = 50.0, k1: float = 1.5, b: float = 0.75) -> float:
    """Classic BM25 score."""
    q_terms = _tokenize(query)
    d_terms = _tokenize(document)
    if not q_terms or not d_terms:
        return 0.0
    tf: Dict[str, int] = {}
    for t in d_terms:
        tf[t] = tf.get(t, 0) + 1
    score = 0.0
    dl = len(d_terms)
    for term in set(q_terms):
        f = tf.get(term, 0)
        if f == 0:
            continue
        idf = math.log(1 + (1.0 / (1 + f)))  # simplified IDF for single doc
        score += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / avg_len))
    return score


def freshness_score(published_at: str | None) -> float:
    """Higher score for more recent publications. Returns 0–1."""
    if not published_at:
        return 0.3
    try:
        # Very light parser; real code should use email.utils or dateutil
        dt = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
        age_days = (datetime.now(timezone.utc) - dt).days
        if age_days < 0:
            return 1.0
        return max(0.0, 1.0 - age_days / 365.0)
    except Exception:
        return 0.3


def rank_results(
    query: str,
    hits: List[Dict[str, Any]],
    *,
    top_k: int = 10,
) -> List[Dict[str, Any]]:
    """Score and sort hits by BM25 + freshness."""
    scored = []
    for hit in hits:
        text = f"{hit.get('title', '')} {hit.get('snippet', '')}"
        bm = bm25_score(query, text)
        fr = freshness_score(hit.get("published_at"))
        total = 0.7 * bm + 0.3 * fr
        scored.append((total, hit))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [h for _, h in scored[:top_k]]

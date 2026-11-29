"""Corpus-based BM25 and intent-aware freshness ranking."""
from __future__ import annotations

import math
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\b[^\W\d_]{3,}\b", text.casefold())


def build_corpus_stats(documents: List[str]) -> Dict[str, Any]:
    """Compute document frequency and average length for a corpus."""
    df: Counter = Counter()
    total_len = 0
    for doc in documents:
        terms = set(_tokenize(doc))
        total_len += len(_tokenize(doc))
        for t in terms:
            df[t] += 1
    n = len(documents)
    avg_len = total_len / n if n else 50.0
    return {"df": df, "n": n, "avg_len": avg_len}


def bm25_score(
    query: str,
    document: str,
    corpus: Dict[str, Any],
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    """Standard BM25 with corpus IDF."""
    q_terms = _tokenize(query)
    d_terms = _tokenize(document)
    if not q_terms or not d_terms or corpus["n"] == 0:
        return 0.0
    tf = Counter(d_terms)
    dl = len(d_terms)
    score = 0.0
    n = corpus["n"]
    df = corpus["df"]
    avg_len = corpus["avg_len"]
    for term in set(q_terms):
        f = tf.get(term, 0)
        if f == 0:
            continue
        doc_freq = df.get(term, 0)
        idf = math.log((n - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0)
        score += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / avg_len))
    return score


def freshness_score(
    published_at: Optional[str],
    *,
    intent_is_news: bool = False,
) -> float:
    """Freshness 0–1. Future or invalid dates score low. News intent weights recency higher."""
    if not published_at:
        return 0.4 if not intent_is_news else 0.2
    try:
        dt = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
        now = datetime.now(timezone.utc)
        if dt > now:
            return 0.1  # future date – suspicious
        age_days = (now - dt).days
        if age_days < 0:
            return 0.1
        decay = 30.0 if intent_is_news else 365.0
        return max(0.0, 1.0 - age_days / decay)
    except Exception:
        return 0.2  # invalid date


def rank_results(
    query: str,
    hits: List[Dict[str, Any]],
    *,
    top_k: int = 10,
    intent_is_news: bool = False,
) -> List[Dict[str, Any]]:
    """Rank by corpus BM25 + intent-aware freshness."""
    if not hits:
        return []
    docs = [f"{h.get('title', '')} {h.get('snippet', '')}" for h in hits]
    corpus = build_corpus_stats(docs)
    scored = []
    for hit, doc in zip(hits, docs):
        bm = bm25_score(query, doc, corpus)
        fr = freshness_score(hit.get("published_at"), intent_is_news=intent_is_news)
        total = 0.75 * bm + 0.25 * fr
        scored.append((total, hit))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [h for _, h in scored[:top_k]]

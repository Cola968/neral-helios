"""CPU-only baseline runner for Web Engine V5 vs legacy path.

30 public development questions of varying difficulty.
Records routing, providers, request counts, result quality proxies,
errors and latency statistics. Does not call language models.
Run locally: python scripts/neral_web_v5_baseline.py
"""
from __future__ import annotations

import json
import statistics
import time
from typing import Any, Dict, List

from neral_v43_live_web import route_live_query, search_live_sources
from neral_web_engine_v5 import WebEngineV5
from neral_web_search import WebSearch


# 30 public development questions (not from any protected benchmark)
DEV_QUESTIONS: List[Dict[str, str]] = [
    {"id": "q01", "category": "news", "question": "Welche aktuellen Nachrichten gibt es zum Flughafen BER?"},
    {"id": "q02", "category": "news", "question": "Was gibt es Neues am Flughafen MUC?"},
    {"id": "q03", "category": "news", "question": "Aktuelle Nachrichten zur NASA Artemis Mission"},
    {"id": "q04", "category": "news", "question": "Welche aktuellen Nachrichten gibt es zu künstlicher Intelligenz in Deutschland?"},
    {"id": "q05", "category": "fact", "question": "In welchem Jahr landete Apollo 11 auf dem Mond?"},
    {"id": "q06", "category": "software", "question": "Welche Version von Python ist aktuell?"},
    {"id": "q07", "category": "software", "question": "Welche Version von PostgreSQL ist aktuell?"},
    {"id": "q08", "category": "weather", "question": "Wie ist das Wetter morgen in Berlin?"},
    {"id": "q09", "category": "aviation", "question": "Welche Airlines fliegen vom BER nach Kanada?"},
    {"id": "q10", "category": "complex", "question": "Warum baut Condor Berlin-Abu Dhabi aus und welche weiteren Langstrecken könnten sich daraus bis 2030 ergeben?"},
    {"id": "q11", "category": "followup", "question": "Und was ist mit Condor?"},
    {"id": "q12", "category": "analysis", "question": "Schreibe eine Analyse zur aktuellen Entwicklung von Airbus."},
    {"id": "q13", "category": "research", "question": "Recherchiere für meine Präsentation zu Schwarzen Löchern."},
    {"id": "q14", "category": "news", "question": "Aktuelle Nachrichten zur Archäologie"},
    {"id": "q15", "category": "energy", "question": "Welche aktuellen Nachrichten gibt es zu Photovoltaik?"},
    {"id": "q16", "category": "politics", "question": "Welche aktuellen Nachrichten gibt es zum Deutschen Bundestag?"},
    {"id": "q17", "category": "sport", "question": "Welche aktuellen Nachrichten gibt es zur Fußball Bundesliga?"},
    {"id": "q18", "category": "space", "question": "Was ist der aktuelle Stand der ESA-Missionen?"},
    {"id": "q19", "category": "tech", "question": "Welche neuen Entwicklungen gibt es bei Open-Source-Sprachmodellen?"},
    {"id": "q20", "category": "fact", "question": "Wann wurde das World Wide Web erfunden?"},
    {"id": "q21", "category": "complex", "question": "Welche Rolle spielt Etihad bei Condors Langstreckenplänen und welche Flugzeuge stehen Condor zur Verfügung?"},
    {"id": "q22", "category": "news", "question": "Aktuelle Nachrichten zum Klimawandel in Europa"},
    {"id": "q23", "category": "software", "question": "Was ist neu in Rust 1.80?"},
    {"id": "q24", "category": "aviation", "question": "Welche aktuellen Nachrichten gibt es zum Flughafen Frankfurt?"},
    {"id": "q25", "category": "fact", "question": "Wie hoch ist die aktuelle Inflationsrate in Deutschland?"},
    {"id": "q26", "category": "followup", "question": "Was bedeutet das für 2027?"},
    {"id": "q27", "category": "research", "question": "Suche aktuelle wissenschaftliche Erkenntnisse zu QLoRA."},
    {"id": "q28", "category": "news", "question": "Welche aktuellen Nachrichten gibt es zu erneuerbaren Energien?"},
    {"id": "q29", "category": "complex", "question": "Vergleiche die aktuelle Strategie von Lufthansa und Condor im Langstreckengeschäft."},
    {"id": "q30", "category": "general", "question": "Was ist der aktuelle Goldpreis?"},
]


def _run_legacy(question: str) -> Dict[str, Any]:
    start = time.perf_counter()
    routed = route_live_query(question)
    result = (
        search_live_sources(WebSearch(), routed)
        if routed
        else {"status": "not_routed", "sources": [], "provider": None}
    )
    elapsed = time.perf_counter() - start
    sources = result.get("sources", []) or []
    return {
        "routed": bool(routed),
        "status": result.get("status"),
        "provider": result.get("provider"),
        "readable_pages": sum(1 for s in sources if s.get("page_read")),
        "result_count": len(sources),
        "elapsed_s": round(elapsed, 3),
        "error": result.get("error"),
    }


def _run_v5(engine: WebEngineV5, question: str) -> Dict[str, Any]:
    start = time.perf_counter()
    result = engine.research(question)
    elapsed = time.perf_counter() - start
    diags = result.get("diagnostics", {})
    orch = diags.get("orchestrator", {})
    return {
        "status": result.get("status"),
        "result_count": len(result.get("results", [])),
        "http_requests": orch.get("http_requests", 0),
        "providers": orch.get("providers_contacted", []),
        "elapsed_s": round(elapsed, 3),
        "deadline_hit": orch.get("deadline_hit", False),
        "stages": [s.get("stage") for s in diags.get("stages", [])],
    }


def main() -> None:
    engine = WebEngineV5()
    legacy_times: List[float] = []
    v5_times: List[float] = []
    rows: List[Dict[str, Any]] = []

    for item in DEV_QUESTIONS:
        q = item["question"]
        legacy = _run_legacy(q)
        v5 = _run_v5(engine, q)
        legacy_times.append(legacy["elapsed_s"])
        v5_times.append(v5["elapsed_s"])
        rows.append({
            "id": item["id"],
            "category": item["category"],
            "legacy": legacy,
            "v5": v5,
        })
        print(f"{item['id']} legacy={legacy['status']} v5={v5['status']} "
              f"legacy_t={legacy['elapsed_s']} v5_t={v5['elapsed_s']}", flush=True)

    def stats(values: List[float]) -> Dict[str, float]:
        if not values:
            return {}
        s = sorted(values)
        return {
            "median": round(statistics.median(s), 3),
            "p95": round(s[int(0.95 * (len(s) - 1))], 3),
            "max": round(max(s), 3),
            "mean": round(statistics.mean(s), 3),
        }

    summary = {
        "question_count": len(DEV_QUESTIONS),
        "legacy_latency": stats(legacy_times),
        "v5_latency": stats(v5_times),
        "legacy_routed": sum(1 for r in rows if r["legacy"]["routed"]),
        "v5_ok": sum(1 for r in rows if r["v5"]["status"] == "ok"),
        "rows": rows,
    }

    print("\n=== BASELINE SUMMARY ===")
    print(json.dumps({
        "legacy_latency": summary["legacy_latency"],
        "v5_latency": summary["v5_latency"],
        "legacy_routed": summary["legacy_routed"],
        "v5_ok": summary["v5_ok"],
    }, indent=2))

    with open("web_v5_baseline_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("Results written to web_v5_baseline_results.json")


if __name__ == "__main__":
    main()

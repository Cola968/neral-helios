# Web Engine V5 – Progress & Remaining Issues

Date: 2026-11-29  
Branch: `feat/web-engine-v5`

## Completed in this iteration

### Priority 1 – Baseline Runner
- `scripts/neral_web_v5_baseline.py` created.
- 30 public development questions (news, fact, complex, follow-up, analysis).
- Compares legacy `route_live_query` + `search_live_sources` against `WebEngineV5`.
- Captures routing, status, result counts, HTTP request estimates, latency.
- Outputs JSON summary with median / p95 / max latency.
- **Not yet executed on the developer machine.** Results file will be generated locally.

### Priority 2 – Phase 1 completion
- Independent provider adapters (`providers.py`) with shared per-provider rate limiters (`ProviderRateLimiter`).
- Real `ParallelSearchOrchestrator` that runs provider functions concurrently under a hard total timeout and HTTP request budget.
- Engine wired to the real orchestrator.
- Targeted follow-up (`_targeted_followup`) instead of blanket "Nachrichten" suffix.
- Privacy and search-intent separation preserved; benchmark and attachment isolation intact.
- Unsafe import fallbacks removed from the critical path.
- Expanded unit tests (router, planner, rate limiter, BM25 ranking).

### Priority 3 – Ranking (started)
- `ranking.py` with working BM25 and freshness scoring.
- `rank_results()` ready to be applied to merged hits.
- Page-reader integration still pending (next step).

## Remaining issues / next steps

1. **Live baseline execution**  
   Run `python scripts/neral_web_v5_baseline.py` on the Windows machine and commit the results JSON (or attach to PR). Measure real provider success rate, captcha blocks, and latency distribution.

2. **True independent provider implementations**  
   Current adapters still call the existing sequential `WebSearch.search()`. A cleaner split (dedicated DuckDuckGo HTML parser, dedicated RSS clients) would make parallelism fully independent.

3. **Page-reader integration**  
   Distinguish "found" vs "read" vs "meaningful" sources. Wire the existing secure `neral_page_reader` into the engine so diagnostics report readable pages, not only discovery hits.

4. **Semantic ranking**  
   BM25 is implemented. Optional local embedding similarity (CPU, small model or existing infrastructure) still open.

5. **Better context resolution**  
   Follow-up subject resolution is still heuristic. A lightweight coreference step using the conversation context is needed.

6. **End-to-end model evaluation**  
   Separate authorization required. Current runner does not call Amber/Quartz/Obsidian.

## Constraints respected
- No changes to main, model weights, adapters, Blind200, Reference50, ObsidianHard.
- No merge, no production activation, no GPU training.
- Python only, CPU-only web path.
- No hardcoded answers or benchmark-specific rules.

**No claim of production readiness or superiority until the local baseline has been measured and reviewed.**

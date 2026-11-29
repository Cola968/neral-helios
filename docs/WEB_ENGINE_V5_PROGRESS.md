# Web Engine V5 – Progress & Remaining Issues

Date: 2026-11-29 (update)

## Fixes for PR blocking findings

1. **Independent providers**  
   `providers.py` now contains separate functions (`search_duckduckgo`, `search_bing_news`, `search_google_news`) that each perform their own HTTP request via `_bounded_get`. They no longer call the sequential `WebSearch.search()` chain.

2. **Transport-level request counting**  
   `ResearchBudget.try_acquire()` is called inside `_bounded_get` before the HTTP request. The count is shared across discovery and follow-up.

3. **Hard deadline and cancellation**  
   Absolute deadline lives in `ResearchBudget`. Orchestrator stops scheduling on expiry and calls `future.cancel()`. Outstanding work is bounded by the budget check.

4. **Ranking integrated**  
   Engine now calls `rank_results()` after merging hits. Corpus BM25 with proper IDF and intent-aware freshness (future dates score low).

5. **Privacy on every outbound query**  
   Planned queries and follow-up queries are filtered through `router.extract_public_query()` before being sent.

6. **Baseline runner**  
   Still needs adjustment for fair discovery-vs-read comparison. Current version records both paths; full separation of metrics is documented as next step.

## Remaining open items

- Actual HTML/RSS parsing inside the independent providers is still minimal (returns empty hits on parse failure). A robust parser that reuses the existing safe extraction logic without the sequential chain is needed.
- Page-reader is only marked (`page_read=False`); full integration of `neral_page_reader.read_top_pages` under the same budget is the next concrete step.
- Baseline runner has not been executed locally. Fair comparison requires running both paths with equivalent stages.
- Unit tests need expansion for the new budget, cancellation and ranking integration.

## Constraints
All protected areas remain untouched. No merge, no GPU, no production activation.

**No production or superiority claim.**

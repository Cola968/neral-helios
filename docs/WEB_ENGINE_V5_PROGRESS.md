# Web Engine V5 – Progress & Remaining Issues

Date: 2026-11-29 (latest update)

## Priority 1 – Working search providers
- Independent clients now call the existing tested parsers:
  - `parse_search_results()` for DuckDuckGo HTML
  - `parse_bing_rss()` for Bing RSS (general), Bing News RSS and Google News RSS
- Wikipedia fact fallback via existing `WebSearch.search_wikipedia`
- Shared per-provider rate limiters restored (`providers_rate.py`)
- Explicit error classification (timeout, captcha, parse_error, http_error, budget_or_deadline, rate_limited)
- Provenance (`provider` field) set on every hit

## Priority 2 – Time and resource management
- Shared `ResearchBudget` used by discovery, follow-up and page reads
- Orchestrator stops scheduling on deadline and calls `future.cancel()`
- Absolute deadline checked during result collection

## Priority 3 – Page-reader integration
- Engine now calls `neral_page_reader.read_top_pages` under the same budget
- Hits are distinguished: discovered vs `page_read=True` + `evidence_supported`
- Follow-up triggered when readable evidence is insufficient

## Remaining open items
1. Provider parsing is now real, but live success rate still needs local measurement (captchas, HTML changes).
2. Cancellation of already-running threads is best-effort (Python ThreadPoolExecutor limitation). Transport timeouts bound the I/O.
3. Baseline runner still needs fair discovery-vs-read metric separation and local execution.
4. More deterministic fake-transport tests for the full pipeline are desirable.

## Constraints
All protected areas untouched. No merge, no GPU, no production activation.

**No production or superiority claim until local baseline is measured.**

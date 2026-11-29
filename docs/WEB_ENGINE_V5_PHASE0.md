# Phase 0 – Root-cause analysis (Web Engine V5)

Date: 2026-11-29  
Branch: `feat/web-engine-v5`

## Observed failure modes (from code review + previous analysis)

1. **Rigid routing** (`route_live_query` in `neral_v43_live_web.py`)
   - Regex-based triggers + hard blocks on words like „schreibe“, „meine“, length > 320, attachments.
   - Follow-up questions often fail to route.

2. **Sequential provider fallback**
   - DuckDuckGo HTML is tried first; Bing / News RSS only if it returns nothing acceptable.
   - A single blocked or low-quality provider can dominate the outcome.

3. **Aggressive filtering & excerpting**
   - `live_topic_matches` requires all lexical groups.
   - Page reader and live context reduce content to very short windows (1100 chars normal path).

4. **Rate limiting**
   - Default 6 requests / 60 s per `WebSearch` instance. Intensive testing or multi-query research hits the limit.

5. **Insufficient tests**
   - `scripts/neral_v43_web_acceptance.py` checks routing + page read, but does not call the language model.

## Baseline plan (to be executed locally)

- Run the existing acceptance script and the live diagnostic script against a fixed set of public questions.
- Record:
  - Routing success rate
  - Number of readable pages
  - End-to-end latency (search + read)
  - Error classes (rate_limit, timeout, empty, blocked)
- Compare against the new `WebEngineV5.research()` once providers are fully exercised.

## Status

Phase 0 documentation complete. Live baseline measurements still require execution on the developer machine (network + Windows environment). No claim that the new engine already outperforms the old path.

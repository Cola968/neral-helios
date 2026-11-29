# NERAL Web Engine V5

Isolated development branch for a more intelligent, faster and more reliable public web research pipeline.

**Status:** Phase 0 + Phase 1 skeleton (2026-11-29). Not yet integrated into the live chat path. No claim of production readiness.

## Goals
- Adaptive routing with conversation context
- Separate public-search privacy check
- Query planner that can emit 2–4 targeted sub-queries
- Parallel provider queries with merged ranking
- Per-question request budget + provider-level limits
- Automatic follow-up search when pages cannot be read
- Precise stage-level diagnostics
- No required API keys (DuckDuckGo / RSS / public sources)
- No regression of math, code or reasoning paths
- VRAM budget stays ≤ 10.5 GiB (web engine is CPU-only)

## Protected areas (must not be touched)
- `main` branch
- NERAL 1.0 runtime / model weights / adapters
- Blind200, Reference50, ObsidianHard
- Any running training process

## Phase 0 – Root-cause analysis (in progress)
- Reproduce current web-search failures locally
- Measure baseline latency and success rate
- Audit existing components for redundant or contradictory filters

## Phase 1 – New search architecture (skeleton started)
- `neral_web_engine_v5/` package
- Adaptive router
- Query planner
- Parallel search orchestrator
- Per-query budget

## Phase 2 – Research quality (planned)
- BM25 + optional local semantic ranking
- Improved HTML/PDF reader
- Sentence-level evidence selection
- Contradiction detection, primary-source preference, date handling

## Phase 3 – Independent quality gate (planned)
- 100 new public test questions (never used for training or special-case rules)
- Full model answers (Amber / Quartz / Obsidian)
- Side-by-side comparison against current web path

## Development principles
- No hardcoded answers
- No benchmark-specific special rules
- All improvements must be general
- Document every measured result; never claim success without tests

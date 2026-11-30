# V4.8 readiness: CPU-reviewed fixes, Windows acceptance pending

Base review snapshot: 0f6dff045959f11e50fbd882533d9200ff176563.
This branch is a review/patch branch. It is not a training authorization or
a complete runnable Windows checkout. The snapshot redacts private paths and
does not include all local-only runtime modules. The original release_manifest
describes the base snapshot, not the modified branch. Apply only the reviewed
diff to the existing native local worktree; never replace the local tree or
use the redacted path strings as runtime configuration. No model weights or
private data are included.

## Evidence and bottlenecks

V4.7 reached 500/500 steps, 9088 MiB training peak and 9944 MiB evaluation
peak. Dev-75: 31/75 at 100, 37/75 at 200, 300, 400, 500. Dev-25: 10, 11,
10, 10, 10/25 respectively; its losses are self-correction. The +7 Dev-75
gains are all logic, not mathematics or self-correction. The best development
candidate is step 200, not automatically the best independent model. Do not
promote or continue step 500 without the independent 54-case comparison of
V4.6 and V4.7 steps 200/500. Freeze comparison settings; if testing thinking
or a longer output budget, make that a separately paired, labeled protocol.

The sanitized step telemetry reports 384 ordinary intervals after step 100,
median 12.931 s, mean 13.156 s. Ordinary 25-step boundaries generally
109–158 s. Step 400→401 was 1440.594 s including evaluation and other wait.
The step 200→201 gap includes an interruption and must not be attributed to
model-load time alone. The code used isolated 25-step processes, not a single
continuous Trainer despite the older README. Logs also report unavailable
causal_conv1d and flash-linear-attention optimized kernels; do not install
unqualified packages or switch backend automatically.

## Changes in this branch

- Durable controller state advances to the verified checkpoint BEFORE evaluation.
  Pending evaluation is explicit; failed runs are NOT automatically resumed.
  Separate optimizer completion from Stable health. Preserve the 25-step save
  cadence and 100-step evaluation boundaries. New optional worker_interval
  25/50/100 allows longer process lifetime. Default stays 25; the 50/100 option
  is a candidate for the native qualified caller, not enabled by these changes.
  Do not simply set this on the completed V4.7 run. Controller records phase
  timings (preflight, worker, idle, checkpoint, evaluation).
- Recover Stable with exclusive per-attempt log directories; do not launch a
  duplicate after an unconfirmed attempt; preserve recovery error and original
  failure. Windows policy restrictions must be respected, never bypassed.
- Fix IPC pause acknowledgment, early-exit validation, and supervised native
  pause/resume with fresh WDDM checks. Training VRAM release is distinct from
  total free VRAM; Stable may itself consume GPU memory. Do not promise
  GPU capacity for a game while Stable is resident.
- Forward measured native token and example counters per optimizer step.
  Correct model title, resume ETA, checkpoints, benchmark and phase display;
  mark unavailable measurements instead of fabricating them.
- CPU-only verified preference candidate selector: independent reviewed
  training families, non-overlapping protected prompt/family inventory, four
  attempts maximum, same checkpoint, real verifier, native context limits,
  domain token budgets and family caps. A stopped verified correct response
  and a stopped verified incorrect response are required; do not mistake
  truncation, timeout or unknown verification for a reasoning error. The
  selector is not a generator, semantic verifier, full contamination audit or
  training gate. Returned private pairs must remain local.

## Tomorrow's acceptance sequence

1. Merge/cherry-pick only the reviewed patch into the current local code,
   reconcile actual file versions and retain private configuration. Run all
   relevant existing CPU regression suites plus the new tests; verify no path
   placeholders remain in runtime code. Check artifact seals and record the
   actual native code fingerprints. No GPU operation if these fail.
2. Validate Stable in the normal authorized Windows environment. Require exact
   owned listener and HTTP 200; preserve logs. If AppLocker blocks the launcher,
   report the error and do not bypass it. Verify no duplicate processes. Stop
   only the intended owned instance for training.
3. Requalify changed code with the existing three-sample conservative memory
   gate, negative allocation test and bitwise resume canary. Start free
   >=10240 MiB, qualification <=10502 MiB, hard limit 10752 MiB. Keep
   conservative min across sources, process identity checks, independent
   watchdog and fresh release checks. Cache historical evidence only if the
   complete relevant fingerprint and conditions match; never reuse live
   capacity measurements.
4. Qualify 50/100-step worker lifetime on a disposable experiment using the
   same globally pinned scheduler and sample order. Assert complete 25-step
   checkpoint files inside the segment, actual pause/resume, no duplicate
   workers, identical adapter/optimizer/scheduler/RNG/sampler semantics, and
   frozen standalone evaluator. Compare measured time, not estimated savings.
   Longer lifetime reduces potential launches from 20 to 5 across 500 steps;
   do not relax VRAM, checkpoint or quality limits. Do not substitute the
   incompatible integrated evaluator for the standalone reference path.
5. On the local private evaluation records classify actual truncation flags,
   output-token counts and verifier failures. Never train on Dev-25, Dev-75
   or independent holdout tasks, answers, or paraphrased task copies.
6. Build a small independent training-source pool, review licenses and
   provenance, check exact and near-duplicate/structural overlap against the
   entire protected index, and pin the native tokenizer and verifier code.
   Test genuine model attempts and use the selector. Proposed starting
   preference pair-token allocation (hypothesis): 45% math, 30% self-correction,
   15% logic, 10% code/retention. Do not fill missing quota with fabricated or
   unverified labels. Keep verified SFT replay/retention as a separately audited
   arm rather than assuming DPO alone preserves all abilities. Prefer a small
   100–200-step pilot after approval; use checkpoints and independent evaluation
   to determine whether additional compute is worthwhile. The V4.7 loss fell
   without further Dev gains after step 200.
7. Only then authorize V4.8 with a fresh dataset seal, explicit parent and new
   experiment configuration. The V4.7 runner is pinned to the old dataset,
   old checkpoint, and 500-step schedule; never repurpose its confirmation to
   start V4.8. A native V4.8 trainer binding is still required.

## Verification status

Controller regression reproduction on the archived base source with matching
manifest SHA-256: old code failed four new tests, patched code passed. The
19 controller tests plus one tiny CPU backend test and 12 pure helper tests
(progress, recovery, preference selection) passed in an isolated CPU workspace
(32 tests). The full repository/native Windows integration suite, GPU
qualification, actual UI and Stable launcher have NOT been run in this review.
The real private model attempts, verified preference dataset, independent
benchmark and promotion decision are still pending. No new training started.

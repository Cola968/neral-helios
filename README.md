# V4.7 training infrastructure and sanitized results

This branch contains a review snapshot of the current V4.7 QLoRA worker, Training Center, process controller, WDDM gate and their regression tests, plus sanitized run metrics.

## Privacy and release boundary

- No model weights, training examples, private training files, benchmark tasks, per-example predictions, raw answers, credentials, or GPU UUIDs are included.
- Evaluation records contain aggregate counts/timing/VRAM by domain and checkpoint only. Task IDs and individual results were discarded during aggregation.
- Absolute local filesystem paths were replaced with `${NERAL_PRIVATE_PATH}` or `<LOCAL_PATH_REDACTED>`. Configure local paths only in the private runtime environment before use; these review copies are intentionally not turnkey deployments.
- SHA-256 values are included only as non-reversible integrity identifiers for the dataset, evaluation suites, source files, and adapter artifact.
- Technical diagnostics retain warning/error class and sanitized messages; any answer-like field is removed.

## Training results included

- Per-step loss, gradient norm, learning rate, elapsed timestamps/intervals and measured GPU telemetry.
- Per-segment durations, loss, trainable-parameter count and peak VRAM.
- Domain-level paired baseline results for Dev-25 and Dev-75 at checkpoints 100, 200, 300, 400 and 500.
- Sanitized technical warning/error records.

No tests, inference, or training were run to create this release snapshot.

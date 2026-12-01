# NERAL Entwicklungszentrale – Training Monitor

Separate, read-only extension for the existing local Windows installation. The existing remote Neral-50M I1 monitor is not replaced; the current local V4.9 trainer and original development-center UI are not present in the inspected repository snapshot. No automatic changes to Stable, model weights, training configuration, processes or GPU allocations.

## Start before training

From this directory with the existing Python interpreter:

    python -m unittest discover -v
    python monitor.py --run-dir "D:/PATH/TO/EXPERIMENT" --checkpoint "D:/PATH/TO/CHECKPOINT" --dataset "D:/PATH/TO/DATA.jsonl"

The preflight is filesystem-only: existing run directory, checkpoint path, nonempty dataset, and free space (default 10 GiB). It is NOT a training release gate. In the actual local trainer also verify checkpoint hashes, adapter/tokenizer/base-model compatibility, exact resume metadata, independently verified and family-disjoint data, GPU exclusivity and 1024 MiB minimum measured free VRAM throughout an isolated smoke test using the existing training-engine gates. Never change Stable or clear GPU ownership automatically.

    python monitor.py --run-dir "D:/PATH/TO/EXPERIMENT" --port 8790

Open http://127.0.0.1:8790. Only loopback is bound, and the Host header is checked. Do not expose this port via tunnels or proxy. The page polls every five seconds after each request. It reads metrics.jsonl or trainer_state.json (Hugging Face global_step/max_steps/log_history) from the specified run directory and the last 100 lines of train.log; use --log-name for a different log basename. Point the monitor to the real output directory; some HF trainers save trainer_state.json only inside checkpoint directories. In that case explicitly connect the local trainer's on_log callback to append one complete JSON object per line to metrics.jsonl, with step, loss, grad_norm, learning_rate and measured tokens_per_second; flush each record. Do not compute fictional throughput. A recent metric does not prove a running process; missing data stays unknown. The monitor is CPU-only, except a bounded nvidia-smi subprocess; no GPU allocation. Log signatures may be historical, not current errors. The monitor does not alter or pause training.

## Diagnostics in ChatGPT

Download the sanitized JSON using the dashboard link, or:

    python monitor.py --run-dir "D:/PATH/TO/EXPERIMENT" --export "D:/PATH/TO/neral-diagnostics.json"

Upload this JSON to the chat. Raw logs remain local and may contain sensitive information.

Optional remote access: the existing neral-helios repository is PUBLIC. Do not publish any logs or metrics there. Create or choose a separate PRIVATE GitHub repository accessible to your authorized GitHub connector, and create an open issue titled exactly NERAL live telemetry (sanitized). With GitHub CLI installed and authenticated locally, start in a separate terminal:

    python relay.py --run-dir "D:/PATH/TO/EXPERIMENT" --repo OWNER/PRIVATE-REPO --issue 1 --once --consent-share-metrics

After reviewing the snapshot and permissions, remove --once to update every 60 seconds. Only the current issue body is updated; GitHub may retain edit history. The relay verifies private visibility and the dedicated issue on each update, refuses public repositories, sends only allowlisted numbers and fixed diagnostic codes, and never sends raw logs, prompts, credentials, file paths or model weights. No training process control. The local terminal must remain running. Network outages are reported without touching training. Do not share a token in chat. Stop the relay before changing visibility. Privacy checks cannot prevent a later manual visibility change.

For a real remote diagnosis, ChatGPT needs the connected private repository and issue number. No connection to the user's Windows machine or live remote issue is established by this code alone.

## Morning sequence

1. Preserve exact checkpoint/resume records and the pinned local environment.
2. Run CPU unit tests and the filesystem preflight. Compare data/adapter hashes and run existing curriculum and release gates.
3. Start local monitor, confirm real metric/log paths, then run one isolated GPU smoke step. Review actual peak VRAM, loss, gradient norm and throughput.
4. Resume the interrupted evaluation with exact-config cached answers. Do not open the sealed holdout during selection.
5. Start training only after actual GPU/quality gates pass. If errors occur, inspect the diagnostic code and matching local log, reproduce in isolation, fix and test before retrying. No blind package updates or automatic retraining.

This contribution does not demonstrate a training speedup or a successful Windows/GPU run. The separate previous training engine remains unchanged.

## Additional preflight integrity and Trainer integration

The optional preflight_integrity.py checks an explicit trusted JSON manifest containing files (relative path to SHA-256 mapping) and packages (distribution name to exact version mapping). Pin these values from a known-good checkpoint and environment, never generate expected hashes from potentially damaged files immediately before validation. Include adapter/model artifacts, tokenizer/config, dataset and exact resume records as applicable. Run:

    python preflight_integrity.py --root "D:/PATH/TO/ARTIFACTS" --manifest "D:/PATH/TO/TRUSTED-MANIFEST.json"

Missing or mismatched pins fail with exit status 2. Hashing large files costs disk I/O; run before GPU work, not during it. A pass establishes only the explicitly pinned artifacts, not compatibility or training readiness.

If the actual local trainer is a Hugging Face Trainer, add the development-center directory to its import path and attach the callback before training:

    from trainer_hooks import create_callback
    trainer.add_callback(create_callback(run_dir))

Use the existing pinned logging cadence or choose one after measuring overhead. The callback appends only allowlisted numeric metrics on global rank zero and does not change model/trainer control. It does not invent tokens/s and marks nonfinite metrics without invalid JSON. Do not mix multiple writers into the same metrics file. Confirm compatibility with the actual installed Transformers version in a local smoke run. API reference: https://huggingface.co/docs/transformers/en/main_classes/callback .

24 CPU unit tests pass in the Composio sandbox; four earlier HTTP smoke checks passed with the original monitor. Actual Windows, GPU, private repository connectivity, browser rendering and the real Trainer callback remain to be verified locally. No original development-center UI has been replaced.


## Durable evaluation recovery

Optional recovery.py stores one immutable result per completed task in a SQLite WAL journal (evaluation.sqlite in the selected run directory). Supply exact, trusted fingerprints for checkpoint, dataset, tokenizer, prompt template, generation configuration and evaluator; include the ordered task IDs. Any identity change requires a new journal. A resumed evaluator explicitly calls heartbeat("evaluating"), iterates only pending() IDs, and calls record(task_id, {"correct": bool, ...}) after the actual evaluator has completed and verified that task. Do not mark infrastructure failures as completed wrong answers. Call finish("completed") only when no tasks remain, finish("paused") for an orderly pause, or finish("failed", code=...) for known failures. Keep one evaluator writer under the existing GPU resource manager. Refresh heartbeat from the actual evaluator periodically (including during long generation if supported); recent heartbeat is not proof of process liveness, and a stale heartbeat never kills a process. Do not overwrite or migrate the existing resume-state.json without verifying its exact config and task results. Use one journal per checkpoint/config; point the monitor at that directory. Raw task responses remain local; remote export includes only aggregate state/counts and fixed error codes. Do not copy SQLite files while a writer is active; use SQLite backup or close the writer and checkpoint the WAL.

38 CPU tests passed, including 14 recovery tests; an additional abrupt-exit subprocess test retained the completed task and resumed the remaining one. Windows, actual GPU runner and integration with original UI are not yet tested. No model or Stable changes.

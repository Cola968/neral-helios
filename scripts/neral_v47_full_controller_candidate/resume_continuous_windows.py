"""Resume V4.7 from a verified global-step checkpoint on native Windows."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from . import run_full
from .controller import GateError
from .local_backend import (BASE, CONFIRM, DATA, DATA_SHA, ORDER, ROOT, WORK,
                            LocalBackend, atomic_json, external_paired_sample, read_json, sha,
                            sha_tree,
                            collect_wddm_start_gate, controlled_wddm_negative_test, nvidia_sample)

SOURCE_RUN = ROOT / "full-run-subprocess-20261129-v1"
SOURCE_CHECKPOINT = SOURCE_RUN / "controller-recovery-step50" / "checkpoint-50"
SOURCE_IDENTITY = SOURCE_RUN / "resume-identity.json"
STEP100_CHECKPOINT = ROOT / "full-run-continuous-step50-20261130T082353Z" / "backend" / "checkpoint-100"
FROZEN_BASELINES = {
    "baseline-dev25.json": "b83759c09e533658777a6af9f1185949b95b2473bf54a38ccdeb69d20fa2cb39",
    "baseline-dev75.json": "fdef8c79529b075c8d73836aa9b47f29f4911fe0fb935ba7268e381f48360e76",
}
FROZEN_SUITES = {
    "dev25": "4444ee08d008663434e9ae1416f6ab117057db4ae97dc670600a36f979b4faf2",
    "dev_confirm": "16e9ebf2316499f870af4a5ce281c63193724957e6ab95ccebd3a5970ef4699b",
}
FROZEN_GRADER = "d18562ba1b680943f119bc07af8e86f924c869218d856a03678a5605b5e1ac8c"


def run_single_continuous(backend, checkpoint, output, on_step, *, target=500,
                          start_step=None, pending_evaluation_state=None):
    """One Trainer call that resumes its saved global schedule without resetting it."""
    checkpoint = Path(checkpoint)
    state = read_json(checkpoint / "trainer_state.json")
    actual_start = state.get("global_step") if start_step is None else start_step
    if (type(actual_start) is not int or type(target) is not int
            or not 0 < actual_start < target <= 500 or state.get("global_step") != actual_start
            or state.get("max_steps") != 500):
        raise GateError("Continuous resume must match a complete checkpoint in the global 1..500 schedule")
    return backend.train(actual_start, target, checkpoint, Path(output), on_step,
                         pending_evaluation_state=pending_evaluation_state)


def tree_sha(root: Path) -> str:
    entries = []
    for path in sorted(Path(root).rglob("*")):
        if path.is_symlink():
            raise GateError("Checkpoint contains a symlink")
        if path.is_file():
            entries.append((path.relative_to(root).as_posix(), sha(path)))
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


def bind_resume_identity(identity: dict, order_path: Path, checkpoint: Path) -> dict:
    """Bind a historical identity to the prepared order hash already sealed in step 50."""
    if not isinstance(identity, dict):
        raise GateError("Resume identity is malformed")
    bound = dict(identity)
    order_hash = sha(order_path)
    if "order_sha256" in bound and bound["order_sha256"] != order_hash:
        raise GateError("Resume identity order hash differs from the prepared order")
    marker = read_json(Path(checkpoint) / "pause_manifest.json")
    checkpoint_identity = marker.get("identity")
    if not isinstance(checkpoint_identity, dict) or checkpoint_identity.get("order_sha256") != order_hash:
        raise GateError("Step-50 checkpoint is not bound to the prepared order file")
    bound["order_sha256"] = order_hash
    if checkpoint_identity != bound:
        differing = sorted(key for key in set(checkpoint_identity) | set(bound)
                           if checkpoint_identity.get(key) != bound.get(key))
        raise GateError("Step-50 identity fields differ: " + ", ".join(differing))
    return bound


def load_baselines(root: Path, suites: Path) -> dict[int, dict[str, bool]]:
    manifest = read_json(suites / "manifest.json")["suites"]
    result = {}
    for n, file, partition in ((25, "baseline-dev25.json", "dev25"),
                               (75, "baseline-dev75.json", "dev_confirm")):
        if sha(root / "baseline" / file) != FROZEN_BASELINES[file]:
            raise GateError(f"Frozen {file} bytes changed")
        receipt = read_json(root / "baseline" / file)
        expected = {row["id"] for row in manifest[partition]["members"]}
        actual = {row["id"]: row["correct"] for row in receipt["baseline"]}
        if len(actual) != n or set(actual) != expected or any(type(v) is not bool for v in actual.values()):
            raise GateError(f"Saved raw-base Dev-{n} receipt does not match its sealed suite")
        result[n] = actual
    return result


def build_reference_contract(root: Path, suites: Path, base_hashes: dict) -> dict:
    """Pin the standalone reference evaluator to the already frozen protocol."""
    from scripts.neral_v47_regression import read_frozen_plan
    from scripts.neral_v47_dev_inference import SETTINGS
    suite_files = {name: suites / f"{name}.jsonl"
                   for name in ("dev25", "dev_confirm", "holdout")}
    plan = read_frozen_plan(suites / "manifest.json", suite_files, DATA)
    if plan.get("grader_sha256") != FROZEN_GRADER:
        raise GateError("Frozen grader fingerprint changed")
    for name, expected in FROZEN_SUITES.items():
        if plan["suites"][name]["sha256"] != expected:
            raise GateError(f"Frozen {name} suite fingerprint changed")
    baseline_files = {name: sha(root / "baseline" / name) for name in FROZEN_BASELINES}
    if baseline_files != FROZEN_BASELINES:
        raise GateError("Frozen baseline result files changed")
    tokenizer_names = {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                       "added_tokens.json", "vocab.json", "merges.txt", "chat_template.jinja"}
    tokenizer_files = {str(path): sha(path) for path in sorted(BASE.rglob("*"))
                       if path.is_file() and (path.name in tokenizer_names or path.suffix == ".model")}
    if not tokenizer_files:
        raise GateError("No local tokenizer assets found for reference binding")
    code_paths = [WORK / "scripts/neral_v47_dev_inference.py",
                  WORK / "scripts/neral_v46_eval.py",
                  WORK / "scripts/neral_v47_regression.py",
                  Path(__file__), Path(__file__).with_name("local_backend.py"),
                  Path(__file__).with_name("controller.py")]
    code_hashes = {str(path): sha(path) for path in code_paths}
    return dict(dataset_sha256=DATA_SHA,
        suite_manifest_sha256=sha(suites / "manifest.json"),
        suite_sha256={name: plan["suites"][name]["sha256"] for name in FROZEN_SUITES},
        grader_sha256=plan["grader_sha256"], baseline_file_sha256=baseline_files,
        evaluator_code_sha256=code_hashes, tokenizer_files_sha256=tokenizer_files,
        base_shard_sha256=base_hashes, settings=dict(SETTINGS),
        frozen_plan_policy=plan["policy"])


def run_resume_acceptance(source_checkpoint: Path, root: Path, suites: Path, expected, baselines,
                          wddm_luid):
    from .resume_wsl import checkpoint_semantic_hashes
    source_checkpoint = Path(source_checkpoint)
    start = read_json(source_checkpoint / "trainer_state.json").get("global_step")
    if type(start) is not int or not 0 < start <= 498:
        raise GateError("Resume canary requires a valid global-step checkpoint before step 499")
    middle, target = start + 1, start + 2
    reference_root = Path(root) / "resume-acceptance" / "uninterrupted"
    split_root = Path(root) / "resume-acceptance" / "pause-resume"
    reference_root.mkdir(parents=True)
    split_root.mkdir(parents=True)
    reference = LocalBackend(reference_root, suites, expected, expected, baselines,
                             continuous=True, wddm_luid=wddm_luid)
    reference_events = []
    ref_checkpoint = run_single_continuous(reference, source_checkpoint, reference_root,
        lambda step, loss, peak: reference_events.append((step, loss, peak)) or False, target=target)
    reference.assert_idle()
    split = LocalBackend(split_root, suites, expected, expected, baselines,
                         continuous=True, wddm_luid=wddm_luid)
    split_events = []
    step_middle = split.train(start, middle, source_checkpoint, split_root,
        lambda step, loss, peak: split_events.append((step, loss, peak)) or False)
    split.assert_idle()
    step_final = split.train(middle, target, step_middle, split_root,
        lambda step, loss, peak: split_events.append((step, loss, peak)) or False)
    split.assert_idle()
    if sha(ref_checkpoint / "adapter_model.safetensors") != sha(step_final / "adapter_model.safetensors"):
        raise GateError("Continuous-resume canary adapter differs from pause/resume reference")
    ref_state = checkpoint_semantic_hashes(ref_checkpoint)
    split_state = checkpoint_semantic_hashes(step_final)
    if ref_state != split_state:
        raise GateError("Continuous-resume canary optimizer/scheduler/RNG/sampler state differs")
    if (Path(ref_checkpoint).name != f"checkpoint-{target}"
            or Path(step_final).name != f"checkpoint-{target}"):
        raise GateError(f"Canary branches did not end at global step {target}")
    return dict(passed=True, source_step=start, target_step=target,
                uninterrupted_steps=[middle, target], split_steps=[middle, target],
                adapter_bitwise_equal=True, optimizer_scheduler_rng_sampler_equal=True,
                uninterrupted_events=reference_events, split_events=split_events,
                state_sha256=ref_state)


def run(args):
    if args.confirm != CONFIRM:
        raise PermissionError("The exact previously authorized V4.7 500-step run is required")
    if os.name != "nt":
        raise RuntimeError("This entrypoint runs only on native Windows; WSL is unsupported")
    if not ROOT.is_dir() or not BASE.is_dir() or not WORK.is_dir():
        raise GateError("Private V4.7 root, base model, or worktree is unavailable")
    if sha(DATA) != DATA_SHA:
        raise GateError("Sealed V4.7 training data hash mismatch")
    prep, gate, plan, base_hashes, worker_plan = run_full.validate_static(BASE)
    resume_checkpoint = Path(getattr(args, "resume_checkpoint", None) or STEP100_CHECKPOINT).resolve()
    if resume_checkpoint != STEP100_CHECKPOINT.resolve():
        raise GateError("This resume is pinned to the verified global step-100 checkpoint")
    expected = bind_resume_identity(read_json(SOURCE_IDENTITY), ORDER, resume_checkpoint)
    from scripts.neral_v47_pause import validate_checkpoint
    cursor = validate_checkpoint(resume_checkpoint, expected)
    state = read_json(resume_checkpoint / "trainer_state.json")
    start_step = state.get("global_step")
    if (start_step != 100 or state.get("max_steps") != 500 or cursor != 1000):
        raise GateError("Resume must use the complete, globally scheduled step-100 checkpoint")
    if expected.get("train_sha256") != DATA_SHA or expected.get("base_sha256") != base_hashes:
        raise GateError("Checkpoint identity differs from the sealed V4.7 train/base")
    schedule = read_json(ORDER)
    if len(schedule.get("order", [])) != 5000 or sha(ORDER) != prep.get("order_sha256"):
        raise GateError("Pinned 5,000-example training order is incomplete or changed")
    suites = SOURCE_RUN / "suites"
    baselines = load_baselines(SOURCE_RUN, suites)
    reference_contract = build_reference_contract(SOURCE_RUN, suites, base_hashes)

    resume_out_arg = getattr(args, "resume_evaluation_state", None)
    if resume_out_arg is not None:
        out = Path(resume_out_arg).resolve()
        if out.is_symlink() or not out.is_dir() or not out.is_relative_to(ROOT.resolve()):
            raise GateError("Evaluation continuation must identify an existing private run directory")
        previous_manifest = read_json(out / "run-manifest.json")
        if (previous_manifest.get("status") != "failed"
                or previous_manifest.get("error_type") != "KeyError"
                or previous_manifest.get("training_started") is not False
                or previous_manifest.get("source_step") != 100
                or previous_manifest.get("source_checkpoint_sha256") != tree_sha(resume_checkpoint)):
            raise GateError("Only the verified no-training step-100 evaluation failure can be continued")
        for required in (out / "controller" / "checkpoint-100",
                         out / "wddm-qualification.json", out / "resume-canary.json",
                         out / "controller" / "evaluation" / "dev25-step-100.json"):
            if not required.exists() or required.is_symlink():
                raise GateError(f"Required previous-run evidence is missing or unsafe: {required.name}")
        if tree_sha(out / "controller" / "checkpoint-100") != tree_sha(resume_checkpoint):
            raise GateError("Saved private step-100 checkpoint copy changed")
        qualification = read_json(out / "wddm-qualification.json")
        canary = read_json(out / "resume-canary.json")
        if (qualification.get("start_gate", {}).get("assessment", {}).get("ready") is not True
                or qualification.get("controlled_negative_test", {}).get("passed") is not True
                or canary.get("passed") is not True
                or canary.get("source_step") != 100 or canary.get("target_step") != 102
                or canary.get("adapter_bitwise_equal") is not True
                or canary.get("optimizer_scheduler_rng_sampler_equal") is not True):
            raise GateError("Previously qualified WDDM or bitwise-resume evidence is incomplete")
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = ROOT / f"full-run-reference-gated-step100-{stamp}"
        if out.exists() or out.is_symlink() or not out.resolve().is_relative_to(ROOT.resolve()):
            raise GateError("Use a fresh private Windows run directory")
        out.mkdir()
    checkpoint_hash = tree_sha(resume_checkpoint)
    identity_hash = hashlib.sha256(json.dumps(expected, sort_keys=True,
        separators=(",", ":")).encode()).hexdigest()
    controller_code = [Path(__file__), Path(__file__).with_name("local_backend.py"),
                       Path(__file__).with_name("controller.py"),
                       Path(__file__).with_name("wddm_windows.py"),
                       Path(__file__).with_name("wddm_idle_alternative.py")]
    if resume_out_arg is None:
        atomic_json(out / "run-manifest.json", dict(status="cpu_preflight_passed",
            mode="isolated_trainer_then_reference_evaluator", source_step=100,
            source_checkpoint_sha256=checkpoint_hash, dataset_sha256=DATA_SHA,
            order_sha256=sha(ORDER), baseline_sha256=hashlib.sha256(
                json.dumps(baselines, sort_keys=True).encode()).hexdigest(),
            frozen_reference_contract=reference_contract,
            resume_identity_sha256=identity_hash, training_started=False,
            optimizer_steps_completed=100, checkpoint_interval=25, evaluation_interval=100,
            max_peak_mib=10502, hard_limit_mib=10752))
        manifest = read_json(out / "run-manifest.json")
        manifest["controller_code_sha256"] = {path.name: sha(path) for path in controller_code}
        atomic_json(out / "run-manifest.json", manifest)
    else:
        previous_contract = previous_manifest.get("frozen_reference_contract", {})
        for key in ("dataset_sha256", "suite_manifest_sha256", "suite_sha256", "grader_sha256",
                    "baseline_file_sha256", "tokenizer_files_sha256", "base_shard_sha256",
                    "settings", "frozen_plan_policy"):
            if previous_contract.get(key) != reference_contract.get(key):
                raise GateError(f"Frozen reference contract changed during evaluation continuation: {key}")
        previous_manifest.update(status="evaluation_continuation_preflight_passed",
            continuation_reference_contract=reference_contract,
            continuation_controller_code_sha256={path.name: sha(path) for path in controller_code})
        atomic_json(out / "run-manifest.json", previous_manifest)

    pause_attempted = False
    backend = None
    stable_status = None
    try:
        from scripts.neral_v47_run_gate import health
        from .wddm_windows import resolve_adapter_luid
        wddm_luid = resolve_adapter_luid(nvidia_sample()["uuid"])
        if health() != 200:
            raise GateError("Stable must be healthy before the controlled maintenance pause")
        pause_attempted = True
        run_full.stop_stable()
        start_gate = collect_wddm_start_gate(wddm_luid)
        if resume_out_arg is None:
            negative_test = controlled_wddm_negative_test(wddm_luid)
            atomic_json(out / "wddm-qualification.json", {"adapter_luid": wddm_luid,
                "start_gate": start_gate, "controlled_negative_test": negative_test})
        else:
            atomic_json(out / "wddm-resume-requalification.json", {"adapter_luid": wddm_luid,
                "start_gate": start_gate,
                "reused_prior_negative_test": True,
                "reused_prior_negative_test_sha256": sha(out / "wddm-qualification.json")})

        from scripts.neral_training_center import TrainingCenterSession
        from .controller import Controller, Policy
        controller_root = out / "controller"
        controller_root.mkdir(exist_ok=True)
        staged_checkpoint = controller_root / "checkpoint-100"
        if resume_out_arg is None:
            shutil.copytree(resume_checkpoint, staged_checkpoint)
        if tree_sha(staged_checkpoint) != checkpoint_hash:
            raise GateError("Private step-100 checkpoint copy is not byte-identical")
        validate_checkpoint(staged_checkpoint, expected)

        # Exercise save/exit/reload from the actual validated resume point. Both
        # branches use disposable run directories and the original global
        # 500-step scheduler; the sealed step-100 checkpoint is never modified.
        if resume_out_arg is None:
            resume_canary = run_resume_acceptance(staged_checkpoint, out, suites,
                expected, baselines, wddm_luid)
            atomic_json(out / "resume-canary.json", resume_canary)
        else:
            resume_canary = read_json(out / "resume-canary.json")

        session = TrainingCenterSession(out / "training-center", total_examples=5000,
            pause_resume_enabled=True, managed_pause=True)
        backend = LocalBackend(controller_root, suites, expected, expected, baselines,
            session, continuous=False, wddm_luid=wddm_luid)
        backend.reference_contract = reference_contract
        policy = Policy(DATA_SHA, out.name)
        controller = Controller(DATA, controller_root, policy, backend, baselines,
            pause_requested=lambda: session.command() in ("pause", "game"))

        # The old persisted step-100 outputs lacked full evaluator/configuration
        # binding, so this is a fresh reference-path run before any new optimizer step.
        evaluation100 = controller.evaluate(100, staged_checkpoint)
        if not backend.reference_evaluation_bindings:
            raise GateError("Step-100 reference evaluation produced no bound result")
        checkpoint_hashes = controller.hashes(staged_checkpoint, 100)
        controller_state = dict(identity=controller.identity, step=100, status="paused",
            evaluations={"100": evaluation100}, checkpoint_hashes=checkpoint_hashes)
        atomic_json(controller_root / "controller_state.json", controller_state)
        atomic_json(out / "reference-gate-step100.json", dict(step=100,
            checkpoint_tree_sha256=checkpoint_hash, decision=evaluation100,
            evaluation_bindings=list(backend.reference_evaluation_bindings),
            passed=True, started_training=False))

        manifest = read_json(out / "run-manifest.json")
        manifest.update(status="step100_reference_gate_passed", step100_quality=evaluation100,
            resume_canary=resume_canary,
            step100_reference_bindings=list(backend.reference_evaluation_bindings),
            source_checkpoint_revalidated=True)
        atomic_json(out / "run-manifest.json", manifest)

        session.start_window(WORK, os.sys.executable)
        manifest = read_json(out / "run-manifest.json")
        manifest["training_center_opened"] = True
        manifest["training_started"] = True
        atomic_json(out / "run-manifest.json", manifest)
        state = controller.run(resume=True)
        while state.get("status") == "paused":
            session.suspend_clock()
            session.emit("status", status="paused", global_step=state["step"],
                pause_resume_enabled=True, managed_pause=True,
                checkpoint_status="Verified checkpoint; training stopped; Stable restored")
            while session.command() != "resume":
                time.sleep(.5)
            if health() != 200:
                raise GateError("Stable is not healthy before resumed maintenance")
            backend.stable_restore_attempted = False
            backend.stable_restore_error = None
            run_full.stop_stable()
            resumed_gate = collect_wddm_start_gate(wddm_luid)
            atomic_json(out / f"wddm-ui-resume-step-{state['step']}.json", resumed_gate)
            state = controller.run(resume=True)
        final_step = int(state.get("step", 0))
        if final_step not in range(100, 501):
            raise GateError("Controller returned an invalid global optimizer step")
        if state.get("status") == "completed" and final_step != 500:
            raise GateError("Controller reported completion before global step 500")
        if state.get("status") == "completed" and not (controller_root / "final-adapter").is_dir():
            raise GateError("Step-500 final adapter was not saved")
        stable_status = 200 if health() == 200 else None
        if stable_status != 200:
            raise GateError("Stable recovery did not return observed HTTP 200")
        session.suspend_clock()
        session.emit("status",status="training_complete",global_step=final_step,
            pause_resume_enabled=False,managed_pause=False,
            checkpoint_status=f"Verified checkpoint: step {final_step}; Stable healthy")
        final_manifest = read_json(out / "run-manifest.json")
        final_manifest.update(status=state["status"], training_status=state["training_status"], training_started=True,
            optimizer_steps_completed=final_step, last_global_step=final_step,
            controller_state=state, reference_evaluation_bindings=list(backend.reference_evaluation_bindings),
            post_train_gpu=external_paired_sample(), stable_http_status=stable_status,
            checkpoint=str(controller_root / f"checkpoint-{final_step}")
                if final_step < 500 else str(controller_root / "checkpoint-500"))
        atomic_json(out / "run-manifest.json", final_manifest)
        return final_manifest
    except BaseException as exc:
        current = read_json(out / "run-manifest.json")
        current.update(status="failed", error_type=type(exc).__name__, error=str(exc),
            training_started=bool(backend is not None and backend.optimizer_steps_completed > 0),
            optimizer_steps_completed=max(100, getattr(backend, "optimizer_steps_completed", 0)))
        if backend is not None:
            current["reference_evaluation_bindings"] = list(backend.reference_evaluation_bindings)
            current["last_worker_error"] = backend.last_worker_error
            state_path = out / "controller" / "controller_state.json"
            if state_path.is_file():
                controller_state = read_json(state_path)
                current["controller_state"] = controller_state
                current["last_verified_step"] = controller_state.get("step")
                current["training_status"] = controller_state.get("training_status")
            if backend.session is not None:
                backend.session.suspend_clock()
                backend.session.emit("status",status="stopped_with_error",
                    pause_resume_enabled=False,managed_pause=False)
        atomic_json(out / "run-manifest.json", current)
        raise
    finally:
        if pause_attempted:
            # Never spawn another Stable launcher when a prior attempt is unconfirmed.
            # Preserve the original training exception and record recovery separately.
            from scripts.neral_training_recovery import should_attempt_recovery
            from scripts.neral_v47_run_gate import health
            active_error = os.sys.exc_info()[0] is not None
            status = health()
            attempted = bool(getattr(backend, "stable_restore_attempted", False))
            recovery_error = getattr(backend, "stable_restore_error", None)
            if should_attempt_recovery(status, attempted):
                try:
                    status = run_full.restore_stable(out)
                except Exception as exc:
                    recovery_error = type(exc).__name__ + ": " + str(exc)
            current = read_json(out / "run-manifest.json")
            current.update(stable_http_status=status, stable_restored=status==200,
                           stable_restore_error=recovery_error)
            atomic_json(out / "run-manifest.json", current)
            if status != 200 and not active_error:
                raise GateError("Stable recovery did not return observed HTTP 200")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm", required=True)
    parser.add_argument("--resume-checkpoint", type=Path,
                        help="Verified private global-step checkpoint; defaults to pinned step 100")
    parser.add_argument("--resume-evaluation-state", type=Path,
                        help="Required only when resuming at a 100-step Dev boundary")
    args = parser.parse_args()
    print(json.dumps(run(args), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

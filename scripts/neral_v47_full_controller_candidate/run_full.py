"""Bind the reviewed 500-step schedule to the qualified local Qwen worker."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import shlex
import subprocess
import sys
import time
import uuid

from .controller import Controller, Policy, GateError
from .local_backend import (
    BASE, CONFIRM, DATA, DATA_SHA, ORDER, ROOT, LocalBackend,
    atomic_json, external_paired_sample, read_json, sha, training_has_started,
)
from .wddm_idle_alternative import assess_directional_sample

WORK = Path(__file__).resolve().parents[2]
PREPARATION = ROOT / "full-500-preparation-20261129-v2.json"
GATE = ROOT / "gpu-gate-cpu-embedding-20261129-v3"
SERVE_PATH = Path(r"${NERAL_PRIVATE_PATH}")
SERVE_PY = Path(r"${NERAL_PRIVATE_PATH}")
GATE_CONFIRM = "NERAL-V47-SEALED-GATE-3"


def resolve_manifest_path(root, relative):
    """Resolve a manifest-relative path consistently on Windows and Linux."""
    if not isinstance(relative, str) or not relative or "\x00" in relative:
        raise GateError("Invalid code fingerprint path in preparation manifest")
    windows = PureWindowsPath(relative)
    normalized = relative.replace("\\", "/")
    posix = PurePosixPath(normalized)
    if windows.drive or windows.root or posix.is_absolute():
        raise GateError("Absolute code fingerprint paths are forbidden")
    parts = posix.parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise GateError("Unsafe code fingerprint path in preparation manifest")
    root = Path(root).resolve(strict=True)
    candidate = root.joinpath(*parts)
    current = root
    for part in parts:
        current = current / part
        if current.is_symlink():
            raise GateError("Symlink in code fingerprint path is forbidden")
    resolved = candidate.resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise GateError("Code fingerprint path escapes the worktree or is not a file")
    return resolved


def verify_code_fingerprints(root, fingerprints, digest_file=sha):
    if not isinstance(fingerprints, dict) or not fingerprints:
        raise GateError("Preparation manifest has no code fingerprints")
    verified = {}
    for relative, expected in fingerprints.items():
        if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise GateError(f"Invalid SHA-256 fingerprint for {relative!r}")
        path = resolve_manifest_path(root, relative)
        actual = digest_file(path)
        if actual != expected:
            raise GateError(f"Qualified code fingerprint mismatch: {relative} expected={expected} actual={actual}")
        verified[relative] = actual
    return verified


def local_grading_image_id(which=shutil.which, check_output=subprocess.check_output,
                           platform_name=os.name, environ=os.environ):
    """Read and validate the pinned grading image ID on the host Docker engine.

    WSL Docker Desktop integration is not enabled for this distro. The approved
    launcher therefore obtains the real ID with Windows docker.exe and passes
    that measurement into WSL; this function still validates its format and the
    caller compares it to the sealed suite manifest. Native Windows uses Docker
    directly.
    """
    if platform_name == "posix":
        image_id = environ.get("NERAL_V47_DOCKER_IMAGE_ID", "").strip()
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
            raise GateError("WSL requires a SHA-256 image ID obtained by the Windows Docker CLI")
        return image_id
    cli = which("docker.exe") or which("docker")
    if not cli:
        raise GateError("Docker CLI is unavailable in this environment")
    try:
        image_id = check_output(
            [cli, "image", "inspect", "python:3.11-alpine", "--format", "{{.Id}}"],
            text=True, encoding="utf-8", timeout=15,
        ).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        raise GateError(f"Cannot verify local python:3.11-alpine grading image: {exc}") from exc
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
        raise GateError("Docker returned an invalid grading image ID")
    return image_id


def validate_static(checkpoint):
    prep = read_json(PREPARATION)
    if prep.get("data_sha256") != DATA_SHA or sha(DATA) != DATA_SHA:
        raise GateError("Sealed 5,000-row dataset hash mismatch")
    if sha(ORDER) != prep.get("order_sha256"):
        raise GateError("Fixed training order hash mismatch")
    gate_report = read_json(GATE / "gate-report.json")
    if (gate_report.get("result") != "passed" or not gate_report.get("bitwise_resume")
            or not gate_report.get("live_dev25") or gate_report.get("overall_gate_peak_mib", 99999) > 10502
            or sha(GATE / "gate-report.json") != prep.get("gpu_gate_sha256")):
        raise GateError("The qualified 3-step gate is absent, stale or failed")
    verify_code_fingerprints(WORK, prep.get("code_sha256"))
    plan = read_json(ROOT / "sealed-5000-gpu-preflight-cpu.json")
    if plan.get("dataset_sha256") != DATA_SHA or plan.get("dataset_ready") is not True:
        raise GateError("Sealed CPU data acceptance changed")
    if len(read_json(ORDER).get("order", [])) != 5000:
        raise GateError("Expected a complete 5,000-example fixed order")
    # PEFT imports bitsandbytes, which queries CUDA device capabilities even
    # for a meta-device model. Keep that library initialization out of this
    # CPU-only controller by running the static shape audit in a disposable
    # child that exits before any training process is started.
    env = os.environ.copy()
    env.update(PYTHONUTF8="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    audit = subprocess.run(
        [sys.executable, "-B", "-m",
         "scripts.neral_v47_full_controller_candidate.preflight_process",
         "--checkpoint", str(checkpoint), "--data", str(DATA),
         "--manifest", str(DATA.parent / "manifest.json")],
        cwd=WORK, env=env, capture_output=True, text=True, encoding="utf-8",
        timeout=180, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        check=False,
    )
    if audit.returncode:
        raise GateError(f"Disposable CPU shape audit failed ({audit.returncode}): {audit.stderr[-1200:]}")
    try:
        worker_plan = json.loads(audit.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise GateError("Disposable CPU shape audit returned invalid JSON") from exc
    if (worker_plan.get("dataset_ready") is not True
            or worker_plan["trainable_parameters_meta"] != plan["trainable_parameters_meta"]
            or worker_plan["text_projection_count"] != plan["text_projection_count"]
            or worker_plan["vision_trainable_parameters"] != 0):
        raise GateError("CPU meta-device text-only LoRA audit differs from the sealed plan")
    from transformers import AutoTokenizer
    from scripts.neral_v47_data import jsonl
    from scripts.neral_qlora_sft_profile import encode_assistant_turns
    rows = list(jsonl(DATA))
    by_id = {row["id"]: row for row in rows}
    rows = [by_id[row_id] for row_id in read_json(ORDER)["order"]]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True,
                                               trust_remote_code=False)
    encoded = encode_assistant_turns(rows, tokenizer, max_seq_length=1024)
    if (len(encoded) != 5000
            or any(len(item["input_ids"]) != row["sequence_tokens"]
                   or len(item["input_ids"]) > 1024
                   or item["assistant_target_tokens"] != row["assistant_target_tokens"]
                   for row, item in zip(rows, encoded, strict=True))):
        raise GateError("CPU native tokenizer/assistant-mask audit differs from the sealed dataset")
    from scripts.neral_qlora_train_peft import verify_mixed_base
    base_hashes = verify_mixed_base(checkpoint)
    if not isinstance(base_hashes, dict) or len(base_hashes) < 4:
        raise GateError("Base checkpoint integrity inventory is incomplete")
    source_suites = read_json(ROOT / "sealed-suites-v1" / "manifest.json")
    if local_grading_image_id() != source_suites.get("docker_image"):
        raise GateError("Sealed local grading image identity differs")
    return prep, gate_report, plan, base_hashes, worker_plan


def start_window(session):
    session.start_window(WORK, sys.executable)
    session.begin(500, 1)


def stop_stable():
    from scripts.neral_v47_run_gate import CONTROL, PORT, health, owned_listener, ps, wait_released
    import subprocess
    target = owned_listener()
    subprocess.run([sys.executable, "-B", "-c", CONTROL, *map(str, target)],
                   check=True, timeout=10)
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline and health() is not None:
        time.sleep(.25)
    if health() is not None:
        raise GateError("Stable did not stop through its owned console")
    readings = wait_released()
    if any(row["free"] < 10240 for row in readings):
        raise GateError("nvidia-smi free-memory gate failed")
    return dict(listener=target, readings=readings)


def restore_stable(out):
    from scripts.neral_v47_run_gate import health, restore
    if health() == 200:
        return 200
    out = Path(out).resolve()
    if not out.is_relative_to(ROOT.resolve()):
        raise GateError("Stable recovery logs must remain in the private V4.7 root")
    out.mkdir(parents=True, exist_ok=True)
    return restore(out)


def baseline_receipts(out, suites, checkpoint, base_hashes, order):
    gate_identity = GATE / "resume-identity.json"
    baseline_backend = LocalBackend(out / "baseline-worker", suites,
        expected=dict(train_sha256=DATA_SHA, base_sha256=base_hashes,
                      order=order, accumulation=10, memory_profile="frozen_cpu_input_embedding_bf16_v1"),
        pause_identity=read_json(gate_identity), baselines={})
    receipts = {}
    for n, partition in ((25, "dev25"), (75, "dev_confirm")):
        path = out / "baseline" / f"baseline-dev{n}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        receipt = baseline_backend._run_dev(partition, checkpoint, path, gate_identity)
        actual = {x["id"]: x["correct"] for x in receipt["baseline"]}
        members = read_json(suites / "manifest.json")["suites"][partition]["members"]
        if (len(actual) != n or set(actual) != {x["id"] for x in members}
                or any(type(v) is not bool for v in actual.values())):
            raise GateError(f"Invalid raw-Qwen paired baseline on Dev-{n}")
        receipts[n] = actual
    baseline_backend.assert_idle()
    return receipts


def should_restore_after_stop(pause_attempted, stable_paused, health_status):
    """Always invoke recovery after a stop attempt, even if stop_stable raised."""
    return bool(pause_attempted or stable_paused or health_status != 200)


def run(args):
    if args.confirm != CONFIRM:
        raise PermissionError("The exact previously authorized V4.7 500-step run is required")
    out = args.out.resolve()
    if not out.is_relative_to(ROOT) or out.exists() or out.is_symlink():
        raise GateError("Use a new private V4.7 run directory")
    checkpoint = args.checkpoint.resolve()
    if checkpoint != BASE.resolve():
        raise GateError("Only the pinned local Qwen3.5-9B checkpoint is accepted")
    print("V47 full-run CPU/hash preflight started",flush=True)
    prep, gate_report, plan, base_hashes, worker_plan = validate_static(checkpoint)
    print("V47 full-run CPU/hash preflight passed",flush=True)
    out.mkdir(parents=True)
    controller_root = out / "controller"
    suites = out / "suites"
    from scripts.neral_v47_run_gate import rebound_suites, health, owned_listener
    if health() != 200:
        raise GateError("Stable must be healthy before its controlled pause")
    target = owned_listener()
    suite_dir, suite_seal = rebound_suites(ROOT, DATA, out)
    if suite_dir != suites:
        raise GateError("Unexpected development suite location")
    order = read_json(ORDER)["order"]
    from scripts.neral_v47_pause import identity
    pause_identity = identity(DATA, [checkpoint / name for name in base_hashes], order, 10)
    pause_identity["order_sha256"] = sha(ORDER)
    pause_identity["memory_profile"] = "frozen_cpu_input_embedding_bf16_v1"
    pause_identity["trainable_parameters"] = worker_plan["trainable_parameters_meta"]
    atomic_json(out / "resume-identity.json", pause_identity)
    center_dir = out / "training-center"
    from scripts.neral_training_center import TrainingCenterSession
    session = TrainingCenterSession(center_dir, total_examples=5000,
                                    pause_resume_enabled=True, managed_pause=True)
    stable_paused = False
    pause_attempted = False
    backend = None
    first_sample = None
    final_sample = None
    launch_record = out / "launch-acceptance.json"
    failure_record = out / "gpu-start-abort.json"
    try:
        print("Pausing only the identity-verified Stable listener",flush=True)
        pause_attempted = True
        stopped = stop_stable()
        stable_paused = True
        first_sample = external_paired_sample()
        first_memory = assess_directional_sample(first_sample)
        first_sample["directional_memory"] = first_memory.__dict__
        if first_memory.conservative_free_mib < 10240:
            raise GateError(f"Post-Stable VRAM probes below minimum: {first_sample}")
        print(json.dumps({"stable_paused":True,"vram":first_sample},sort_keys=True),flush=True)
        # The raw-Qwen side of each baseline receipt is measured live using
        # the already verified 2-step checkpoint with its adapter disabled.
        gate_checkpoint = Path(read_json(GATE / "pause" / "metrics.json")["checkpoint"])
        if not gate_checkpoint.is_relative_to(ROOT):
            raise GateError("Gate baseline checkpoint is outside private storage")
        print("Running paired raw-Qwen Dev-25 and Dev-75 baselines",flush=True)
        baselines = baseline_receipts(out, suites, gate_checkpoint, base_hashes, order)
        final_sample = external_paired_sample()
        final_memory = assess_directional_sample(final_sample)
        final_sample["directional_memory"] = final_memory.__dict__
        if final_memory.conservative_free_mib < 10240:
            raise GateError(f"VRAM start check failed after paired baselines: {final_sample}")
        code_files = [
            Path(__file__), Path(__file__).with_name("controller.py"),
            Path(__file__).with_name("local_backend.py"),
            WORK / "scripts/neral_v47_gpu_probe.py", WORK / "scripts/neral_v47_loss.py",
            WORK / "scripts/neral_v47_pause.py", WORK / "scripts/neral_v47_regression.py",
            WORK / "scripts/neral_qlora_train_peft.py",
        ]
        acceptance = dict(can_launch=False, authorized_by_current_user_instruction=True,
            dataset_sha256=DATA_SHA, preparation_sha256=sha(PREPARATION),
            gate_report_sha256=sha(GATE / "gate-report.json"), base_hashes=base_hashes,
            training_order_sha256=sha(ORDER), suites=suite_seal["suites"],
            code_sha256={str(p.relative_to(WORK)) if p.is_relative_to(WORK) else str(p): sha(p)
                         for p in code_files}, stable_listener=target,
            stable_pause=stopped, vram_before_baselines=first_sample,
            vram_at_launch=final_sample, checkpoint_every=25, development_every=100,
            steps=500, max_peak_mib=10502, hard_limit_mib=10752,
            memory_profile="frozen_cpu_input_embedding_bf16_v1",
            trainable_parameters=worker_plan["trainable_parameters_meta"],
            text_projection_count=worker_plan["text_projection_count"],
            baselines_sha256=hashlib.sha256(json.dumps(baselines, sort_keys=True).encode()).hexdigest())
        atomic_json(out / "launch-acceptance.json", acceptance)
        start_window(session)
        acceptance["can_launch"] = True
        acceptance["training_center_opened"] = True
        atomic_json(out / "launch-acceptance.json", acceptance)
        print("V47 full-run acceptance passed; starting 500 optimizer steps",flush=True)
        backend = LocalBackend(controller_root, suites, pause_identity, pause_identity,
                               baselines, session)
        policy = Policy(DATA_SHA, out.name)
        controller = Controller(DATA, controller_root, policy, backend, baselines,
            pause_requested=lambda: session.command() in ("pause", "game"))
        state = controller.run()
        while state.get("status") == "paused":
            session.suspend_clock()
            session.emit("status", status="paused", global_step=state["step"],
                         pause_resume_enabled=True, managed_pause=True,
                         checkpoint_status="Complete checkpoint hashed; Stable restored")
            while session.command() != "resume":
                time.sleep(.5)
            if health() != 200:
                raise GateError("Stable is not healthy before resumed maintenance")
            backend.stable_restore_attempted = False
            backend.stable_restore_error = None
            stop_stable(); stable_paused = True
            sample = external_paired_sample()
            memory = assess_directional_sample(sample)
            sample["directional_memory"] = memory.__dict__
            if memory.conservative_free_mib < 10240:
                raise GateError("Resume VRAM gate failed")
            state = controller.run(resume=True)
        if state.get("status") != "completed" or state.get("step") != 500:
            raise GateError("The controller did not complete exactly 500 steps")
        session.emit("status", status="training_complete", global_step=500,
                     adapter_path=str(controller_root / "final-adapter"),
                     checkpoint_status="500-step run complete; Stable restored")
        acceptance = read_json(launch_record)
        acceptance["training_started"] = training_has_started(backend)
        acceptance["optimizer_steps_completed"] = getattr(backend, "optimizer_steps_completed", 0)
        atomic_json(launch_record, acceptance)
        return state
    except BaseException as exc:
        accepted = read_json(launch_record) if launch_record.is_file() else {}
        if not failure_record.exists():
            atomic_json(failure_record, dict(can_launch=accepted.get("can_launch", False),
                training_started=training_has_started(backend),
                optimizer_steps_completed=(getattr(backend, "optimizer_steps_completed", 0) if backend else 0),
                training_completed=False, dataset_sha256=DATA_SHA,
                post_pause_vram=first_sample, at_launch_vram=final_sample,
                error_type=type(exc).__name__, error=str(exc)))
        raise
    finally:
        if should_restore_after_stop(pause_attempted, stable_paused, health()):
            from scripts.neral_training_recovery import should_attempt_recovery
            active_error = sys.exc_info()[0] is not None
            status = health()
            attempted = bool(getattr(backend, "stable_restore_attempted", False))
            recovery_error = getattr(backend, "stable_restore_error", None)
            if should_attempt_recovery(status, attempted):
                try:
                    status = restore_stable(controller_root)
                except Exception as exc:
                    recovery_error = type(exc).__name__ + ": " + str(exc)
            if failure_record.is_file():
                record=read_json(failure_record)
                record.update(stable_restored_http=status, stable_restore_error=recovery_error)
                atomic_json(failure_record,record)
            if status != 200 and not active_error:
                raise GateError("Stable restore did not return observed HTTP 200")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--confirm", required=True)
    args = p.parse_args()
    print(json.dumps(run(args), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()

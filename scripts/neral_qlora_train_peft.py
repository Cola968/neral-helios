"""Explicit local HF Transformers + PEFT 4-bit QLoRA for Qwen3.5-9B.

Text-only Qwen3_5ForCausalLM path. Separate from Unsloth; do not pretend
the model has been proven to fit RTX 4070 until a real GPU smoke passes.
No optimizer/model checkpoints overwrites. Never reads holdout as training.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
import time
import sys
from pathlib import Path

from scripts.neral_qlora_train import (
    FixedTokenDataset, TRAINING_SEED, encode_answer_only,
    validated_training_rows,
)
from scripts.neral_v46_profile import PROFILE as V46_PROFILE

PINNED_TRAIN_SHA256 = "2a6c2219f4c52365be8a3a60bd080877c5d3fecef37371024d8936e31b18ec79"
BASE_MODEL = "Qwen/Qwen3.5-9B"
MIXED_PROFILE = "v45-mixed-sft-772"
MIXED_GPU_CONFIRM = "NERAL-V45-MIXED-772-GPU-ACCEPTANCE"
MIXED_FULL_CONFIRM = "NERAL-V45-MIXED-772-FULL-2-EPOCHS"
MIXED_EVAL_SHA256 = "9923ed662f19b992f137eb47cbe3dc20e533291c259b6811b3089a2778e5a3c9"
MIXED_MIN_FREE = 10_240
MIXED_MAX_USED = 10_752


def mixed_gpu_inputs(args):
    phase = args.mixed_gpu_phase
    if phase == "full":
        if args.confirm_mixed_gpu != MIXED_FULL_CONFIRM:
            raise PermissionError("The two-epoch run requires its separate full-training confirmation")
        if (args.epochs, args.context, args.max_steps, args.checkpoint_interval) != (2, 1536, 0, 25):
            raise ValueError("Mixed full training requires two epochs, context 1536 and checkpoints every 25 steps")
    else:
        if args.confirm_mixed_gpu != MIXED_GPU_CONFIRM or phase is None:
            raise PermissionError("Mixed GPU acceptance requires its dedicated confirmation and phase")
        if (args.epochs != 1 or args.context != 1536
                or args.max_steps != (1 if phase == "smoke" else 2)
                or args.checkpoint_interval is not None):
            raise ValueError("Mixed GPU acceptance permits only the one-step smoke and two-step resume comparison")
    if any(getattr(args, name) is not None for name in (
        "confirm_once", "confirm_full_once", "confirm_resume_once",
        "validation_jsonl", "validation_manifest", "manifest",
    )):
        raise ValueError("Mixed GPU acceptance does not accept pilot authorization or checkpoint options")
    if args.holdout is not None and args.train.resolve() == args.holdout.resolve():
        raise ValueError("Training and holdout must differ")
    private = os.environ.get("LOCALAPPDATA")
    if not private:
        raise PermissionError("Private local data root is unavailable")
    root = (Path(private) / "NERAL-private" / "v45-sft").resolve()
    if (args.out.is_symlink() or not args.out.resolve().is_relative_to(root)
            or args.out.resolve() == root):
        raise PermissionError("Mixed GPU output must be a dedicated directory under private V4.5 storage")
    from scripts.neral_qlora_v45_mixed_772_profile import validate
    blob = args.train.read_bytes()
    report = validate(blob)
    if phase == "full":
        args.mixed_baseline_evidence = validate_mixed_baseline(args.holdout, args.mixed_baseline_dir, root)
    elif args.mixed_baseline_dir is not None:
        raise ValueError("Mixed baseline results are only accepted for the full run")
    if phase == "resume":
        from scripts.neral_training_checkpoint_policy import validate_resume_checkpoint
        checkpoint = args.out / "logs" / "checkpoint-1"
        if args.resume_from_checkpoint != checkpoint:
            raise ValueError("Resume requires the reference run's checkpoint-1")
        validate_resume_checkpoint(checkpoint, args.out / "logs",
            train_sha256=report["sha256"], base_model=BASE_MODEL, total_steps=2,
            seed=TRAINING_SEED, checkpoint_interval=1)
        reference = json.loads((args.out / "training_manifest.json").read_text(encoding="utf-8"))
        if (reference.get("mixed_gpu_phase") != "reference" or reference.get("optimizer_steps") != 2
                or reference.get("train_sha256") != report["sha256"]):
            raise ValueError("A completed matching reference run is required")
        if any((args.out / name).exists() for name in (
            "adapter-resumed-2", "training_manifest-resumed-2.json", "resume-session", "resume-logs",
        )):
            raise FileExistsError("Resume output already exists")
    elif args.resume_from_checkpoint is not None or args.out.exists():
        raise ValueError("A fresh run requires a fresh output folder and no resume checkpoint")
    return [json.loads(line) for line in blob.splitlines()], report["sha256"]


def validate_mixed_baseline(holdout, baseline_dir, private_root):
    if holdout is None or baseline_dir is None:
        raise ValueError("The frozen 500-case suite and completed paired baseline results are required before training")
    if not baseline_dir.resolve().is_relative_to(private_root) or baseline_dir.is_symlink():
        raise ValueError("Baseline results must stay in private V4.5 storage")
    blob = holdout.read_bytes()
    if hashlib.sha256(blob).hexdigest() != MIXED_EVAL_SHA256:
        raise ValueError("Frozen mixed evaluation suite SHA-256 mismatch")
    case_ids = {json.loads(line)["id"] for line in blob.splitlines()}
    if len(case_ids) != 500:
        raise ValueError("Frozen mixed evaluation suite must contain 500 unique IDs")
    from scripts.neral_v44_paired_quality_eval import load_model_results
    protocol_path = baseline_dir / "protocol.json"
    if not protocol_path.is_file():
        raise FileNotFoundError("Paired baseline has not completed: protocol.json is missing")
    protocol_blob = protocol_path.read_bytes()
    protocol = json.loads(protocol_blob)
    if protocol.get("suite_sha256") != MIXED_EVAL_SHA256 or not protocol.get("generation_settings"):
        raise ValueError("Baseline protocol must bind generation settings to the frozen suite")
    arms = []
    evidence = {"suite_sha256": MIXED_EVAL_SHA256,
                "protocol_sha256": hashlib.sha256(protocol_blob).hexdigest()}
    for model_id in ("base", "v44"):
        predictions = baseline_dir / f"{model_id}.jsonl"
        file_sha = hashlib.sha256(predictions.read_bytes()).hexdigest()
        results = load_model_results(predictions,
            model_id=model_id, run_id=protocol["run_id"], suite_hash=MIXED_EVAL_SHA256)
        if results.keys() != case_ids:
            raise ValueError(f"Missing independently graded cases for {model_id}")
        if hashlib.sha256(predictions.read_bytes()).hexdigest() != file_sha:
            raise ValueError(f"Baseline results changed during validation for {model_id}")
        evidence[f"{model_id}_sha256"] = file_sha
        arms.append(results)
    if any(arms[0][key]["grader_id"] != arms[1][key]["grader_id"] for key in case_ids):
        raise ValueError("Baseline arms must have matching graders")
    return evidence


def mixed_vram_used():
    from scripts.neral_training_center import sample_gpu
    sample = sample_gpu()
    used, total = sample["vram_used_mib"], sample["vram_total_mib"]
    if used is None or total is None:
        raise RuntimeError("Mixed SFT cannot read GPU memory telemetry")
    if used >= MIXED_MAX_USED:
        raise RuntimeError(f"Mixed SFT GPU memory reached {used:g} MiB (limit {MIXED_MAX_USED} MiB)")
    return used


def verify_mixed_base(checkpoint):
    if checkpoint is None or not checkpoint.is_dir():
        raise FileNotFoundError("A local Qwen checkpoint directory is required")
    provenance = json.loads((checkpoint / "neral_provenance.json").read_text(encoding="utf-8"))
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = set(index["weight_map"].values())
    records = {item["name"]:item for item in provenance["files"]}
    if provenance.get("model") != BASE_MODEL or not shards or not shards <= records.keys():
        raise ValueError("Base checkpoint provenance does not cover the indexed shards")
    hashes = {}
    for name in sorted(shards):
        path = checkpoint / name
        if Path(name).name != name or path.is_symlink():
            raise ValueError("Unexpected base shard path")
        size = path.stat().st_size
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != records[name]["sha256"]:
            raise ValueError(f"Base shard SHA-256 mismatch: {name}")
        if size != records[name]["bytes"]:
            print(f"Base shard size metadata differs for {name}: "
                  f"{size} vs {records[name]['bytes']} bytes; SHA-256 matched",
                  file=sys.stderr, flush=True)
        hashes[name] = digest
    return hashes


def v46_gpu_inputs(args):
    from scripts.neral_v46_profile import CONFIRM, TRAIN_SHA256, validate_train, validate_eval
    if args.confirm_v46 != CONFIRM or args.v46_phase is None:
        raise PermissionError("V4.6 requires its local confirmation and explicit smoke/full phase")
    expected_steps, expected_interval = (1, None) if args.v46_phase == "smoke" else (0, 25)
    if (args.epochs, args.context, args.max_steps, args.checkpoint_interval) != (
            1,1536,expected_steps,expected_interval):
        raise ValueError("Invalid V4.6 schedule")
    if any(getattr(args, name) is not None for name in (
        "confirm_once", "confirm_full_once", "confirm_resume_once", "resume_from_checkpoint",
        "validation_jsonl", "validation_manifest", "confirm_mixed_gpu", "mixed_gpu_phase",
        "mixed_baseline_dir",
    )):
        raise ValueError("Options from other profiles are not allowed with V4.6")
    if args.model != BASE_MODEL or args.holdout is None or args.manifest is None:
        raise ValueError("V4.6 requires its frozen holdout and manifest and the original Qwen3.5-9B base")
    private = os.environ.get("LOCALAPPDATA")
    if not private:
        raise PermissionError("Private local data root is unavailable")
    root = (Path(private)/"NERAL-private"/"v46-sft").resolve()
    if (args.out.is_symlink() or args.out.exists() or args.out.resolve()==root
            or not args.out.resolve().is_relative_to(root)):
        raise PermissionError("V4.6 needs a fresh private output directory")
    rows = validate_train(args.train)
    _, suite_sha = validate_eval(args.holdout,args.manifest)
    if args.v46_phase == "full":
        if args.v46_smoke_manifest is None or not args.v46_smoke_manifest.resolve().is_relative_to(root):
            raise PermissionError("V4.6 full training requires a private smoke manifest")
        smoke = json.loads(args.v46_smoke_manifest.read_bytes())
        if (smoke.get("profile")!=V46_PROFILE or smoke.get("authorization_scope")!="smoke"
                or smoke.get("optimizer_steps")!=1 or smoke.get("train_sha256")!=TRAIN_SHA256
                or smoke.get("suite_sha256")!=suite_sha or not math.isfinite(smoke.get("train_loss",math.nan))
                or not 0<smoke.get("sampled_gpu_peak_mib",0)<MIXED_MAX_USED
                or smoke.get("initial_adapter_sha256")==smoke.get("final_adapter_sha256")):
            raise PermissionError("V4.6 smoke manifest did not pass the required gates")
    args.v46_suite_sha = suite_sha
    return rows,TRAIN_SHA256


def mixed_profile_preflight(args):
    if not args.check_only:
        raise PermissionError(f"{MIXED_PROFILE} requires --check-only until GPU acceptance is authorized")
    if args.context != 1536 or args.max_steps not in (0, 1):
        raise ValueError("Mixed SFT preflight requires context 1536 and a smoke or epoch schedule")
    if any(getattr(args, name) is not None for name in (
        "confirm_once", "confirm_full_once", "confirm_resume_once", "resume_from_checkpoint",
        "checkpoint_interval", "validation_jsonl", "validation_manifest", "manifest",
    )):
        raise ValueError("Mixed SFT preflight uses the pinned dataset directly and accepts no training or resume options")
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError("Output folder exists: no accidental overwrite")
    if args.holdout is not None and args.train.resolve() == args.holdout.resolve():
        raise ValueError("Training and holdout must differ")
    if args.checkpoint is None or not args.checkpoint.is_dir():
        raise FileNotFoundError("A local Qwen checkpoint directory is required")

    from scripts.neral_qlora_v45_mixed_772_profile import validate
    from scripts.neral_qlora_sft_profile import encode_assistant_turns
    from transformers import AutoTokenizer

    blob = args.train.read_bytes()
    report = validate(blob)
    rows = [json.loads(line) for line in blob.splitlines()]
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.checkpoint), use_fast=True, local_files_only=True, trust_remote_code=False)
    encoded = encode_assistant_turns(rows, tokenizer, max_seq_length=args.context)
    lengths = sorted(len(row["input_ids"]) for row in encoded)
    report.update(
        status="train_inputs_validated", base_model=BASE_MODEL,
        trainer_integration_verified=True, native_tokenizer_run_here=True,
        gpu_training_started=False, holdout_trained=False, context_tokens=args.context,
        tokenized_rows=len(encoded), total_tokens=sum(lengths), max_tokens=lengths[-1],
        median_tokens=(lengths[(len(lengths)-1)//2]+lengths[len(lengths)//2])/2,
        p95_tokens=lengths[math.ceil(.95*len(lengths))-1],
        assistant_target_tokens=sum(row["assistant_target_tokens"] for row in encoded),
        proposed_gpu_settings=dict(batch_size=1, gradient_accumulation_steps=10,
                                   lora_rank=8, lora_alpha=16, nf4_double_quant=True,
                                   min_free_vram_mib=10240, max_total_vram_mib=10752),
        planned_optimizer_steps=args.max_steps or math.ceil(len(rows)/10)*args.epochs,
    )
    return report

def check_local_inputs(train:Path,holdout:Path,out:Path,*,steps:int,epochs:int,context:int):
    if out.exists() or out.is_symlink():
        raise FileExistsError("Output folder exists: no accidental overwrite")
    if train.resolve() == holdout.resolve():
        raise ValueError("Training and holdout must differ")
    if epochs not in (1,2) or not 0<=steps<=2 or not 1024<=context<=2048:
        raise ValueError("Use 1/2 epochs, optionally 1/2 smoke steps, context 1024-2048")
    rows=validated_training_rows(train,holdout)
    if hashlib.sha256(train.read_bytes()).hexdigest()!=PINNED_TRAIN_SHA256:
        raise ValueError("Dataset SHA256 differs from frozen oracle corpus")
    return rows

def create_config(model_id:str):
    if model_id != BASE_MODEL:
        raise ValueError("Model base identity not allowed to drift")
    import torch
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(load_in_4bit=True,
          bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,
          bnb_4bit_compute_dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported()
                                  else torch.float16))

def prepare_memory_bounded(model, prepare, *, min_elements=100_000_000):
    # PEFT upcasts every unquantized parameter. Qwen3.5 has two 248320x4096
    # frozen matrices; upcasting them on GPU adds ~3.8 GiB each. Temporarily
    # stage only those matrices on CPU, then restore their original BF16 dtype.
    # Norms retain PEFT's FP32 preparation; training remains entirely on CUDA.
    staged=[]
    seen=set()
    for module in (model.get_input_embeddings(),model.get_output_embeddings()):
        if module is not None and id(module) not in seen and module.weight.numel()>=min_elements:
            seen.add(id(module))
            staged.append((module,module.weight.device,module.weight.dtype))
            module.to("cpu")
    model=prepare(model,use_gradient_checkpointing=True,
                  gradient_checkpointing_kwargs={"use_reentrant":False})
    for module,device,dtype in staged:
        module.to(device=device,dtype=dtype)
        if module.weight.requires_grad:
            raise RuntimeError("Base embeddings must remain frozen")
    return model


def answer_only_loss(model, inputs, num_items_in_batch=None):
    """Exact shifted CE on supervised positions; omit masked prompt logits.

    The decoder still sees the entire untruncated context. With batch one,
    Qwen's native logits_to_keep selects only positions predicting answers.
    Normalize by Trainer's accumulation-window token count when supplied.
    """
    import torch
    inputs=dict(inputs)
    labels=inputs.pop("labels")
    if labels.ndim!=2 or labels.shape[0]!=1:
        raise ValueError("Answer-only loss requires the configured batch size one")
    positions=torch.nonzero(labels[0,1:]!=-100,as_tuple=True)[0]
    if positions.numel()==0: raise ValueError("No supervised next-token labels")
    targets=labels[:,1:].index_select(1,positions)
    outputs=model(**inputs,logits_to_keep=positions,use_cache=False)
    logits=outputs.logits.float()
    loss=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),
          targets.reshape(-1),reduction="sum")
    denominator=num_items_in_batch if num_items_in_batch is not None else targets.numel()
    loss=loss/denominator
    return loss,outputs


def adapter_fingerprint(model)->str:
    import torch
    digest=hashlib.sha256()
    for name,param in model.named_parameters():
        if param.requires_grad:
            digest.update(name.encode("utf8"))
            digest.update(param.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def optimizer_schedule(rows:int, epochs:int, max_steps:int, gradient_accumulation:int=8)->dict:
    # Integer warmup_steps works across Transformers 5 releases. The one-step
    # smoke must use a nonzero learning rate and actually update the adapter.
    if gradient_accumulation<1: raise ValueError("gradient_accumulation must be positive")
    steps=max_steps or math.ceil(rows/gradient_accumulation)*epochs
    return {"warmup_steps":0 if max_steps else math.ceil(.03*steps)}


def main()->int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile",choices=("formal","sft-pilot-v4",MIXED_PROFILE,V46_PROFILE),default="formal",
                   help="The mixed profile is available for CPU preflight")
    p.add_argument("--train",type=Path,required=True)
    p.add_argument("--holdout",type=Path)
    p.add_argument("--manifest",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--model",default=BASE_MODEL)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--epochs",type=int,choices=(1,2),default=1)
    p.add_argument("--max-steps",type=int,choices=(0,1,2,60),default=0)
    p.add_argument("--context",type=int,choices=(1024,1536,2048),default=2048)
    p.add_argument("--confirm-once")
    p.add_argument("--confirm-full-once")
    p.add_argument("--confirm-resume-once")
    p.add_argument("--validation-jsonl",type=Path)
    p.add_argument("--validation-manifest",type=Path)
    p.add_argument("--checkpoint-interval",type=int)
    p.add_argument("--resume-from-checkpoint",type=Path)
    p.add_argument("--check-only",action="store_true")
    p.add_argument("--confirm-mixed-gpu")
    p.add_argument("--mixed-gpu-phase", choices=("smoke", "reference", "resume", "full"))
    p.add_argument("--mixed-baseline-dir", type=Path)
    p.add_argument("--confirm-v46")
    p.add_argument("--v46-phase", choices=("smoke","full"))
    p.add_argument("--v46-smoke-manifest",type=Path)
    args=p.parse_args()
    if args.profile==V46_PROFILE:
        rows, train_sha256 = v46_gpu_inputs(args)
        if args.check_only:
            from transformers import AutoTokenizer
            from scripts.neral_qlora_sft_profile import encode_assistant_turns
            tokenizer=AutoTokenizer.from_pretrained(args.checkpoint,local_files_only=True,trust_remote_code=False)
            encoded=encode_assistant_turns(rows,tokenizer,max_seq_length=args.context)
            print(json.dumps(dict(profile=V46_PROFILE,rows=len(encoded),max_tokens=max(len(r["input_ids"]) for r in encoded),
                                  assistant_tokens=sum(r["assistant_target_tokens"] for r in encoded),
                                  train_sha256=train_sha256,suite_sha256=args.v46_suite_sha)))
            return 0
        from scripts.neral_training_center import sample_gpu
        memory=sample_gpu()
        if (memory["vram_total_mib"] is None or memory["vram_used_mib"] is None
                or memory["vram_total_mib"]-memory["vram_used_mib"]<MIXED_MIN_FREE):
            raise RuntimeError("V4.6 needs at least 10,240 MiB free before model load")
        before=verify_mixed_base(args.checkpoint)
        print(json.dumps({"base_sha256_before":before}),flush=True)
        try:
            return run_gpu(args,rows,train_sha256,10,args.v46_phase)
        finally:
            if verify_mixed_base(args.checkpoint)!=before:
                raise RuntimeError("V4.6 base weights changed")
            print(json.dumps({"base_sha256_after":before,"base_unchanged":True}),flush=True)
    if args.confirm_v46 or args.v46_phase or args.v46_smoke_manifest:
        p.error("V4.6 authorization requires its own profile")
    if args.profile == MIXED_PROFILE:
        if args.model != BASE_MODEL:
            raise ValueError("Only the exact Qwen3.5-9B post-trained base is supported")
        if args.check_only:
            if args.confirm_mixed_gpu or args.mixed_gpu_phase or args.mixed_baseline_dir:
                raise ValueError("GPU options are not accepted in CPU preflight")
            print(json.dumps(mixed_profile_preflight(args), sort_keys=True))
            return 0
        rows, train_sha256 = mixed_gpu_inputs(args)
        from scripts.neral_training_center import sample_gpu
        sample = sample_gpu()
        used, total = sample["vram_used_mib"], sample["vram_total_mib"]
        if used is None or total is None or total - used < MIXED_MIN_FREE:
            raise RuntimeError(f"Mixed GPU acceptance needs {MIXED_MIN_FREE} MiB free (used={used}, total={total})")
        before = verify_mixed_base(args.checkpoint)
        print(json.dumps({"base_sha256_before":before},sort_keys=True),flush=True)
        try:
            return run_gpu(args, rows, train_sha256, 10, args.mixed_gpu_phase)
        finally:
            after = verify_mixed_base(args.checkpoint)
            if before != after:
                raise RuntimeError("Mixed SFT base checkpoint changed")
            print(json.dumps({"base_sha256_after":after,"base_unchanged":True},sort_keys=True),flush=True)
    if args.confirm_mixed_gpu or args.mixed_gpu_phase or args.mixed_baseline_dir:
        p.error("Mixed GPU authorization is valid only with v45-mixed-sft-772")
    if args.holdout is None:
        p.error("--holdout is required for formal and sft-pilot-v4")
    gradient_accumulation=8
    train_sha256=PINNED_TRAIN_SHA256
    if args.profile=="formal":
        rows=check_local_inputs(args.train,args.holdout,args.out,
              steps=args.max_steps,epochs=args.epochs,context=args.context)
    else:
        if args.manifest is None:
            raise ValueError("--manifest is required for SFT pilot-v2")
        if args.context!=1024:
            raise ValueError("SFT pilot-v4 is fixed to context length 1024")
        from scripts.neral_qlora_sft_profile import (
            encode_assistant_turns, validate_sft_inputs, validate_training_authorization)
        authorization=validate_training_authorization(
            epochs=args.epochs,max_steps=args.max_steps,confirm_once=args.confirm_once,
            confirm_full_once=args.confirm_full_once,confirm_resume_once=args.confirm_resume_once,
            resume=args.resume_from_checkpoint is not None,check_only=args.check_only)
        rows,train_sha256=validate_sft_inputs(
            args.train,args.holdout,args.manifest,args.out,
            require_acceptance=not args.check_only,
            allow_existing_out=args.resume_from_checkpoint is not None)
        gradient_accumulation=10
        if bool(args.validation_jsonl)!=bool(args.validation_manifest):
            raise ValueError("Validation JSONL and manifest must be supplied together")
        resumable=bool(args.checkpoint_interval is not None or args.resume_from_checkpoint is not None)
        if resumable and (args.validation_jsonl is None or not args.max_steps):
            raise ValueError("Resumable training needs explicit validation data and bounded max_steps")
        if resumable and (args.max_steps<30 or args.max_steps not in (60,)):
            raise ValueError("The current reviewed SFT checkpoint profile is limited to the 60-step pilot schedule")
        if resumable and args.checkpoint_interval is None:
            args.checkpoint_interval=10
        resume_identity=None
        if args.resume_from_checkpoint is not None:
            from scripts.neral_training_checkpoint_policy import validate_resume_checkpoint
            valid=validate_resume_checkpoint(args.resume_from_checkpoint,args.out/"logs",
                train_sha256=train_sha256,base_model=BASE_MODEL,total_steps=args.max_steps,
                seed=TRAINING_SEED,checkpoint_interval=args.checkpoint_interval)
            resume_identity={k:valid[k] for k in ("train_sha256","base_model","total_steps","seed","checkpoint_interval")}
        if args.profile=="formal" and (args.validation_jsonl or args.checkpoint_interval or args.resume_from_checkpoint or args.confirm_resume_once):
            raise PermissionError("Checkpoint resume is available only to the separately reviewed SFT profile")
    if args.profile=="formal" and args.confirm_full_once is not None:
        raise PermissionError("Full-pilot authorization is valid only for sft-pilot-v4")
    if args.model!=BASE_MODEL:
        raise ValueError("Only the exact Qwen3.5-9B post-trained base is supported")
    if args.check_only:
        result={"status":"train_inputs_validated","rows":len(rows),
                "holdout_trained":False,"base_model":BASE_MODEL,"profile":args.profile}
        if args.profile=="sft-pilot-v4":
            if args.checkpoint is None or not args.checkpoint.is_dir():
                raise FileNotFoundError("A local checkpoint directory is required for CPU tokenizer validation")
            from transformers import AutoTokenizer
            tokenizer=AutoTokenizer.from_pretrained(
                str(args.checkpoint),use_fast=True,local_files_only=True,trust_remote_code=False)
            encoded=encode_assistant_turns(rows,tokenizer,max_seq_length=args.context)
            if args.validation_jsonl is not None:
                from scripts.neral_sft_validation import load_validation_rows
                validation_rows,validation_sha=load_validation_rows(args.validation_jsonl,args.validation_manifest,rows)
                validation_encoded=encode_assistant_turns(validation_rows,tokenizer,max_seq_length=args.context)
            else:
                validation_rows=[]; validation_sha=None; validation_encoded=[]
            lengths=[len(x["input_ids"]) for x in encoded]
            result.update(tokenizer=type(tokenizer).__name__,tokenized_rows=len(encoded),
                          max_tokens=max(lengths),mean_tokens=round(sum(lengths)/len(lengths),2),
                          assistant_target_tokens=sum(x["assistant_target_tokens"] for x in encoded),
                          gpu_training_started=False,context_tokens=1024,
                          batch_size=1,gradient_accumulation_steps=10,
                          optimizer_steps=(args.max_steps or math.ceil(len(rows)/10)*args.epochs),
                          authorization_scope=(authorization if args.profile=="sft-pilot-v4" else "formal"),
                          learning_rate=5e-5,optimizer="paged_adamw_8bit",
                          gradient_checkpointing=True,nf4_double_quant=True,
                          lora_rank=8,lora_alpha=16,target_modules="all-linear")
            result.update(validation_rows=len(validation_rows),validation_sha256=validation_sha,
                          resumable_training=bool(args.checkpoint_interval is not None or args.resume_from_checkpoint is not None),
                          checkpoint_interval=args.checkpoint_interval,
                          validation_max_tokens=max((len(x["input_ids"]) for x in validation_encoded),default=None))
        print(json.dumps(result,sort_keys=True))
        return 0
    return run_gpu(args, rows, train_sha256, gradient_accumulation,
                   authorization if args.profile == "sft-pilot-v4" else "formal")


def run_gpu(args, rows, train_sha256, gradient_accumulation, authorization):
    v46 = args.profile == V46_PROFILE
    mixed = args.profile in (MIXED_PROFILE,V46_PROFILE)
    phase = args.v46_phase if v46 else args.mixed_gpu_phase if mixed else None
    samples = []
    if mixed:
        from scripts.neral_qlora_sft_profile import encode_assistant_turns
    import torch
    from packaging.version import Version
    import transformers
    if Version(transformers.__version__) < Version("5.0"):
        raise RuntimeError("Qwen3.5 needs transformers >=5; update isolated D env")
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Exactly one CUDA GPU required")
    free,total=torch.cuda.mem_get_info()
    if args.profile=="sft-pilot-v4" or mixed:
        if total<11*(1024**3) or free<10_240*(1024**2):
            raise RuntimeError("SFT pilot-v2 requires at least 10,240 MiB free VRAM")
        external_used=total-free
        allocator_budget=10_752*(1024**2)-external_used
        if phase == "full":
            # Keep room for CUDA allocations outside PyTorch's allocator and desktop fluctuations.
            allocator_budget -= 512 * 1024**2
        if allocator_budget<=0:
            raise RuntimeError("Current external GPU use leaves no budget under 10,752 MiB")
        allocator_fraction=min(.95,allocator_budget/total)
    else:
        if total<11*(1024**3) or free<9*(1024**3):
            raise RuntimeError("Stop resident Ollama models first: require >=9GiB free")
        external_used=total-free
        allocator_fraction=min(.95,9*1024**3/total)
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Trainer, TrainerCallback, TrainingArguments
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    torch.cuda.set_per_process_memory_fraction(allocator_fraction,0)
    transformers.set_seed(TRAINING_SEED)
    started=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    tokenizer=AutoTokenizer.from_pretrained(str(args.checkpoint), use_fast=True, local_files_only=True)
    examples=(encode_answer_only(rows,tokenizer,max_seq_length=args.context)
              if args.profile=="formal" else
              encode_assistant_turns(rows,tokenizer,max_seq_length=args.context))
    validation_examples=[]; validation_sha256=None
    if args.profile=="sft-pilot-v4" and args.validation_jsonl is not None:
        from scripts.neral_sft_validation import load_validation_rows
        validation_rows,validation_sha256=load_validation_rows(args.validation_jsonl,args.validation_manifest,rows)
        validation_examples=encode_assistant_turns(validation_rows,tokenizer,max_seq_length=args.context)
    print("QLORA_TEXT_TOKENS_VALIDATED",len(examples),flush=True)
    if mixed:
        samples.append(mixed_vram_used())
    model=Qwen3_5ForCausalLM.from_pretrained(
        str(args.checkpoint),local_files_only=True,quantization_config=create_config(BASE_MODEL),
        dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16),
        device_map={"":0},low_cpu_mem_usage=True)
    if mixed:
        samples.append(mixed_vram_used())
    model.config.use_cache=False
    model=prepare_memory_bounded(model,prepare_model_for_kbit_training)
    if mixed:
        samples.append(mixed_vram_used())
    # Qwen3.5 text decoder includes hybrid gated-delta and attention layers.
    # "all-linear" is independent of brittle layer-specific names.
    model=get_peft_model(model,LoraConfig(
        task_type="CAUSAL_LM",inference_mode=False,
        r=8,lora_alpha=16,lora_dropout=0,
        target_modules="all-linear",bias="none"))
    # Refuse unsupported/misconfigured adapter whose trainable count is zero.
    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable<=0 or trainable>60_000_000:
        raise RuntimeError("Unexpected Qwen3.5 LoRA trainable count")
    print("QLORA_TRAINABLE_PARAMETERS",trainable,flush=True)
    def collate(items):
        pad=tokenizer.pad_token_id
        if pad is None:
            raise RuntimeError("Missing tokenizer.pad_token_id")
        n=max(len(x["input_ids"]) for x in items)
        return {
            "input_ids":torch.tensor([x["input_ids"]+[pad]*(n-len(x["input_ids"])) for x in items],dtype=torch.long),
            "attention_mask":torch.tensor([x["attention_mask"]+[0]*(n-len(x["attention_mask"])) for x in items],dtype=torch.long),
            "labels":torch.tensor([x["labels"]+[-100]*(n-len(x["labels"])) for x in items],dtype=torch.long),
        }
    # Only after model, tokenization and GPU setup pass create output directory.
    args.out.mkdir(parents=True,exist_ok=(args.resume_from_checkpoint is not None))
    settings=TrainingArguments(output_dir=str(args.out/("resume-logs" if phase=="resume" else "logs")),
        per_device_train_batch_size=1,gradient_accumulation_steps=gradient_accumulation,
        num_train_epochs=args.epochs,
        max_steps=(args.max_steps if args.max_steps else -1),
        learning_rate=2e-5 if v46 else 5e-5,lr_scheduler_type="cosine",
        **optimizer_schedule(len(rows),args.epochs,args.max_steps,gradient_accumulation),weight_decay=.01,
        optim="paged_adamw_8bit",
        bf16=bool(torch.cuda.is_bf16_supported()),
        fp16=not bool(torch.cuda.is_bf16_supported()),
        gradient_checkpointing=True,gradient_checkpointing_kwargs={"use_reentrant":False},save_strategy="no",
        logging_steps=1,report_to="none",
        seed=TRAINING_SEED,remove_unused_columns=False)
    resume_identity=None
    if phase in ("reference", "full"):
        interval = 1 if phase == "reference" else args.checkpoint_interval
        total_steps = 2 if phase == "reference" else math.ceil(len(rows)/gradient_accumulation)*args.epochs
        settings.save_strategy = "steps"
        settings.save_steps = interval
        settings.save_only_model = False
        resume_identity = dict(train_sha256=train_sha256, base_model=BASE_MODEL,
                               total_steps=total_steps, seed=TRAINING_SEED, checkpoint_interval=interval)
    if not mixed and (args.checkpoint_interval is not None or args.resume_from_checkpoint is not None):
        from scripts.neral_training_checkpoint_policy import options_for_resumable_sft,validate_resume_checkpoint
        total_steps=args.max_steps or math.ceil(len(rows)/gradient_accumulation)*args.epochs
        checkpoint_options=options_for_resumable_sft(steps=total_steps,interval=args.checkpoint_interval or 10)
        for key,value in checkpoint_options.items():setattr(settings,key,value)
        if args.resume_from_checkpoint is None:
            resume_identity={"train_sha256":train_sha256,"base_model":BASE_MODEL,
                             "total_steps":total_steps,"seed":TRAINING_SEED,
                             "checkpoint_interval":args.checkpoint_interval or 10}
    from scripts.neral_training_center import TrainingCenterSession, build_trainer_callback
    center_out = args.out / "resume-session" if phase == "resume" else args.out
    if phase == "resume":
        center_out.mkdir()
    center=TrainingCenterSession(center_out,total_examples=(
        args.max_steps*gradient_accumulation if mixed and args.max_steps else len(rows)*args.epochs),
        pause_resume_enabled=(not mixed and str(settings.save_strategy).lower() not in ("no","savestrategy.no")))
    class MixedVramCallback(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            samples.append(mixed_vram_used())

        def on_optimizer_step(self, args, state, control, **kwargs):
            samples.append(mixed_vram_used())

        def on_step_end(self, args, state, control, **kwargs):
            if phase == "full":
                torch.cuda.empty_cache()

    class AnswerOnlyTrainer(Trainer):
        def __init__(self,**kwargs):
            super().__init__(**kwargs)
            self.model_accepts_loss_kwargs=True
            self.training_center=None
        def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
            if mixed:
                samples.append(mixed_vram_used())
            if self.training_center is not None:
                self.training_center.record_batch(int(inputs["input_ids"].shape[0]),
                    int(inputs["attention_mask"].sum().item()))
            loss,outputs=answer_only_loss(model,inputs,num_items_in_batch)
            return (loss,outputs) if return_outputs else loss
    callback=build_trainer_callback(TrainerCallback,center,resume_identity=resume_identity)
    trainer=AnswerOnlyTrainer(model=model,args=settings,
                    train_dataset=FixedTokenDataset(examples),
                    eval_dataset=(FixedTokenDataset(validation_examples) if validation_examples else None),
                    data_collator=collate,
                    callbacks=[callback, MixedVramCallback()] if mixed else [callback])
    trainer.training_center=center
    center.start_window(repo_root=Path(__file__).resolve().parents[1],python_executable=sys.executable)
    initial_adapter_sha=adapter_fingerprint(model)
    torch.cuda.synchronize()
    training_started=time.perf_counter()
    try:
        result=trainer.train(resume_from_checkpoint=(str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None))
    except BaseException as exc:
        center.emit("status",status="training_failed",error_type=type(exc).__name__,error=str(exc))
        center.log(f"Training failed: {type(exc).__name__}: {exc}",level="ERROR")
        raise
    torch.cuda.synchronize()
    training_seconds=time.perf_counter()-training_started
    if mixed:
        samples.append(mixed_vram_used())
    final_adapter_sha=adapter_fingerprint(model)
    if initial_adapter_sha == final_adapter_sha or not math.isfinite(result.training_loss):
        raise RuntimeError("No finite, effective adapter update observed")
    if not args.max_steps and result.global_step != math.ceil(len(rows)/gradient_accumulation)*args.epochs:
        raise RuntimeError("Incomplete requested training epoch")
    if args.max_steps and result.global_step != args.max_steps:
        raise RuntimeError("Smoke optimizer step count mismatch")
    adapter=(args.out/f"adapter-resumed-{result.global_step}"
             if args.resume_from_checkpoint is not None else args.out/"adapter")
    if adapter.exists() or adapter.is_symlink():
        raise FileExistsError("Refusing to overwrite an existing adapter output")
    model.save_pretrained(str(adapter),safe_serialization=True)
    tokenizer.save_pretrained(str(adapter))
    if not (adapter/"adapter_config.json").is_file():
        raise RuntimeError("PEFT adapter file missing")
    manifest={"status":"adapter_saved_not_exported_or_evaluated",
       "profile":args.profile,
       "base_model":BASE_MODEL,"model_family":"Qwen3.5 text-only",
       "method":"transformers_peft_4bit_nf4","epochs":args.epochs,
       "max_steps":args.max_steps,"rows":len(rows),"rank":8,
       "authorization_scope":authorization,
       "trainable_parameters":trainable,"seed":TRAINING_SEED,
       "train_sha256":train_sha256,"holdout_used_in_training":False,
       "loss_method":"exact_supervised_position_cross_entropy",
       "allocator_limit_gib":(allocator_budget/(1024**3) if args.profile=="sft-pilot-v4" or mixed else 9),
       "external_gpu_baseline_bytes":external_used,"gradient_accumulation_steps":gradient_accumulation,
       "frozen_large_matrices_dtype":"bfloat16",
       "training_seconds":training_seconds,
       "initial_adapter_sha256":initial_adapter_sha,"final_adapter_sha256":final_adapter_sha,
       "train_loss":result.training_loss,
       "optimizer_steps":result.global_step,"elapsed_seconds":time.perf_counter()-started,
       "peak_allocated_bytes":torch.cuda.max_memory_allocated(),
       "peak_reserved_bytes":torch.cuda.max_memory_reserved(),
       "torch_version":torch.__version__,"transformers_version":transformers.__version__}
    manifest_path=(args.out/f"training_manifest-resumed-{result.global_step}.json"
                   if args.resume_from_checkpoint is not None else args.out/"training_manifest.json")
    if manifest_path.exists():raise FileExistsError("Refusing to overwrite an existing training manifest")
    manifest.update(validation_sha256=validation_sha256)
    if mixed:
        manifest.update(mixed_gpu_phase=phase, sampled_gpu_peak_mib=max(samples),
                        trainer_step_metrics=trainer.state.log_history)
    if phase == "full" and not v46:
        manifest["baseline_evidence"] = args.mixed_baseline_evidence
    if v46:
        manifest.update(suite_sha256=args.v46_suite_sha,initial_learning_rate=2e-5,
                        checkpoint_interval=args.checkpoint_interval)
    if phase == "resume":
        reference = json.loads((args.out / "training_manifest.json").read_text(encoding="utf-8"))
        manifest["matches_reference_adapter"] = reference["final_adapter_sha256"] == final_adapter_sha
    manifest_path.write_text(
        json.dumps(manifest,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    center.emit("status",status="adapter_saved_not_exported_or_evaluated",optimizer_steps=result.global_step,
        adapter_path=str(adapter),adapter_saved=True,checkpoint_status=("No resumable Trainer checkpoint (smoke profile)"
        if str(settings.save_strategy).lower() in ("no","savestrategy.no") else "Checkpoint state recorded by callback"))
    center.log("Adapter saved locally; no export or publication was performed.")
    print("QLORA_PEFT_ADAPTER_SAVED_UNEVALUATED",flush=True)
    if phase == "resume" and not manifest["matches_reference_adapter"]:
        raise RuntimeError("Resumed adapter differs from the uninterrupted reference")
    return 0

if __name__=="__main__":
    raise SystemExit(main())

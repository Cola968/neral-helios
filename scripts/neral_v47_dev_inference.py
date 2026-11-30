"""Run a sealed V4.7 development suite in a separate local inference process."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time

from scripts.neral_v46_eval import grade, image_id
from scripts.neral_v47_data import jsonl
from scripts.neral_v47_pause import validate_checkpoint, write_json
from scripts.neral_v47_regression import read_frozen_plan
from scripts.neral_v47_sources import private_root, sha_file

SETTINGS = dict(do_sample=False, enable_thinking=False, max_new_tokens=384, context_limit=1536)
CONFIRM = "NERAL-V47-SEALED-DEVELOPMENT-ONLY"


def load_inputs(args):
    private = private_root()
    if not args.out.resolve().is_relative_to(private) or args.out.exists():
        raise ValueError("Use a fresh private result file")
    plan_path = args.suites / "manifest.json"
    files = {name: args.suites / f"{name}.jsonl" for name in ("dev25", "dev_confirm", "holdout")}
    plan = read_frozen_plan(plan_path, files, args.train)
    grader = Path(__file__).with_name("neral_v46_eval.py")
    if sha_file(grader) != plan["grader_sha256"]:
        raise ValueError("The grader differs from the frozen plan")
    rows = list(jsonl(files[args.partition]))
    if [dict(id=row["id"], domain=row["domain"]) for row in rows] != plan["suites"][args.partition]["members"]:
        raise ValueError("Development membership differs from its manifest")
    return plan, rows


def run(args):
    from transformers import AutoTokenizer

    plan, rows = load_inputs(args)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True, trust_remote_code=False)
    rendered = [tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=True,
                enable_thinking=SETTINGS["enable_thinking"], return_dict=True) for row in rows]
    if any(len(item["input_ids"]) + SETTINGS["max_new_tokens"] > SETTINGS["context_limit"] for item in rendered):
        raise ValueError("The development suite cannot fit the frozen protocol context")
    suite_sha = plan["suites"][args.partition]["sha256"]
    if args.check_only:
        write_json(args.out, dict(check_only=True, suite_sha256=suite_sha, rows=len(rows),
                                  max_input_tokens=max(len(item["input_ids"]) for item in rendered)))
        return
    if args.confirm != CONFIRM or args.adapter is None or args.resume_identity is None:
        raise PermissionError("Real inference requires the local confirmation and a verified checkpoint identity")
    if not args.adapter.resolve().is_relative_to(private_root()):
        raise PermissionError("Only a private Research checkpoint is eligible")
    expected = json.loads(args.resume_identity.read_bytes())
    if expected["train_sha256"] != plan["train_sha256"]:
        raise ValueError("Training checkpoint and frozen plan differ")
    validate_checkpoint(args.adapter, expected)
    checkpoint_hash = sha_file(args.adapter / "pause_manifest.json")
    if image_id() != plan["docker_image"]:
        raise ValueError("Sealed grading sandbox image changed")

    import torch
    from peft import PeftModel
    from transformers import Qwen3_5ForCausalLM
    from scripts.neral_qlora_train_peft import (BASE_MODEL, MIXED_MIN_FREE, MIXED_MAX_USED,
        create_config, mixed_vram_used, verify_mixed_base)

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("One local CUDA GPU is required")
    free, total = torch.cuda.mem_get_info()
    if free < MIXED_MIN_FREE * 2**20:
        raise RuntimeError(f"Development inference requires {MIXED_MIN_FREE} MiB free")
    ceiling = MIXED_MAX_USED * 2**20 - (total - free) - 512 * 2**20
    if ceiling <= 0:
        raise RuntimeError("No allocator budget under the VRAM ceiling")
    before = verify_mixed_base(args.base)
    if before != expected["base_sha256"]:
        raise ValueError("Checkpoint and base model integrity do not match")
    torch.cuda.set_per_process_memory_fraction(ceiling / total)
    results = []
    baseline = []
    try:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        base = Qwen3_5ForCausalLM.from_pretrained(args.base, local_files_only=True, dtype=dtype,
            quantization_config=create_config(BASE_MODEL), device_map={"": 0})
        model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False, local_files_only=True)
        model.eval()
        with torch.inference_mode():
            arms=((baseline,model.disable_adapter()),(results,nullcontext())) if args.paired_base else ((results,nullcontext()),)
            for receipt,context in arms:
                with context:
                    for row, encoded in zip(rows, rendered, strict=True):
                        started = time.monotonic()
                        inputs = {key: torch.tensor([values], device="cuda") for key, values in encoded.items()}
                        input_tokens = inputs["input_ids"].shape[1]
                        mixed_vram_used()
                        result = model.generate(**inputs, do_sample=SETTINGS["do_sample"],
                                                max_new_tokens=SETTINGS["max_new_tokens"])[0, input_tokens:]
                        used = mixed_vram_used()
                        tokens = result.tolist()
                        end = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")}
                        truncated = len(tokens) == SETTINGS["max_new_tokens"] and tokens[-1] not in end
                        correct = not truncated and grade(row, tokenizer.decode(tokens, skip_special_tokens=True),
                                                          plan["docker_image"])
                        receipt.append(dict(id=row["id"], correct=correct, truncated=truncated, vram_mib=used,
                                            output_tokens=len(tokens), seconds=time.monotonic()-started))
    finally:
        if verify_mixed_base(args.base) != before:
            raise RuntimeError("Base model integrity changed across development inference")
    write_json(args.out, dict(checkpoint_sha256=checkpoint_hash, suite_sha256=suite_sha,
                              settings=SETTINGS, results=results, baseline=baseline))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "train", "suites", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("adapter", "resume-identity"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--partition", choices=("dev25", "dev_confirm"), required=True)
    parser.add_argument("--confirm")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--paired-base", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

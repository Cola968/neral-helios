"""Plan V4.7 text-only LoRA and its worst-case GPU checks without loading weights."""
import argparse
from collections import Counter
import json
from pathlib import Path

from scripts.neral_v47_balance import WEIGHTS, group_for
from scripts.neral_v47_data import jsonl
from scripts.neral_v47_sources import private_root, sha_file


def eligible_text_projections(model):
    from torch.nn import Linear

    projections={}
    for path,module in model.named_modules():
        parts=path.split(".")
        if (parts[0]!="model" or "layers" not in parts
                or any(part in {"visual","vision_tower","vision_model","vision_encoder","multi_modal_projector"}
                       for part in parts)
                or not isinstance(module,Linear)):
            continue
        projections[path]=(module.in_features,module.out_features)
    if not projections:
        raise ValueError("No eligible text projections")
    return projections


def text_lora_config(projections):
    from peft import LoraConfig

    return LoraConfig(task_type="CAUSAL_LM",r=8,lora_alpha=16,lora_dropout=0,
                     target_modules=sorted(projections),bias="none")


def assert_only_text_trainable(model, eligible):
    expected={f"base_model.model.{name}.{kind}.default.weight":size
              for name,(inputs,outputs) in eligible.items()
              for kind,size in (("lora_A",8*inputs),("lora_B",8*outputs))}
    seen={name:p.numel() for name,p in model.named_parameters() if p.requires_grad}
    if seen!=expected:
        raise RuntimeError("LoRA trainability does not match the audited text-only targets")
    return sum(seen.values())


def build_plan(checkpoint, candidate, manifest):
    import torch
    from peft import get_peft_model
    from transformers import AutoConfig,Qwen3_5ForCausalLM

    metadata=json.loads(manifest.read_bytes())
    data_sha=sha_file(candidate)
    if metadata["sha256"]!=data_sha:
        raise ValueError("Candidate bytes changed")
    rows=list(jsonl(candidate))
    counts=dict(Counter(row["domain"] for row in rows))
    if counts!=metadata["counts"] or len(rows)!=metadata["rows"]:
        raise ValueError("Candidate rows differ from the intake manifest")
    amounts=Counter()
    for row in rows:
        amounts[group_for(row)[0]]+=row["assistant_target_tokens"]
    total=sum(amounts.values())
    if not total:
        raise ValueError("No supervised target tokens")
    balanced=(len(rows)==5000 and amounts["new"]==337127
        and all(abs(100*amounts[g]/total-target)<=2 for g,target in WEIGHTS.items()))
    config=AutoConfig.from_pretrained(checkpoint,local_files_only=True,trust_remote_code=False)
    if config.model_type!="qwen3_5":
        raise ValueError("Expected local Qwen3.5 model configuration")
    # Meta tensors carry shapes and trainability flags without allocating
    # real model weights, including GPU memory.
    with torch.device("meta"):
        base=Qwen3_5ForCausalLM(config.text_config)
        eligible=eligible_text_projections(base)
        adapter=get_peft_model(base,text_lora_config(eligible))
    trainable=assert_only_text_trainable(adapter,eligible)
    if any(p.device.type!="meta" for p in adapter.parameters()):
        raise RuntimeError("Shape audit unexpectedly materialized weights")
    longest=sorted(rows,key=lambda row:(-row["sequence_tokens"],row["id"]))[:20]
    if len(longest)<20 or any(not 1<=row["sequence_tokens"]<=1024 for row in longest):
        raise ValueError("Need twenty valid native sequences")
    return dict(profile="v47-verified-sft",dataset_sha256=data_sha,dataset_ready=balanced and metadata.get("cpu_data_accepted") is True,
        counts=counts,token_balance_passed=balanced,trainable_parameters_meta=trainable,text_projection_count=len(eligible),
        targets=sorted(eligible),vision_trainable_parameters=0,
        settings=dict(rank=8,alpha=16,nf4_double_quant=True,batch_size=1,gradient_accumulation=10,
                      learning_rate=2e-5,lr_scheduler="cosine",epochs=1,context=1024),
        required_free_mib=10240,max_total_vram_mib=10752,
        longest_rows=[dict(id=row["id"],tokens=row["sequence_tokens"]) for row in longest],
        stages=[
            "Repeat against the final accepted dataset hash; verify base weights, check available VRAM, and assert trainability after NF4 load.",
            "Use the twenty real longest rows in the recorded order and the two-step schedule, with batch one and accumulation ten. Observe model load and first optimizer allocation.",
            "After step one publish and validate the complete checkpoint. Exit the owned worker and confirm measured VRAM release.",
            "Resume in a new process. Authenticate adapter, optimizer, scheduler, RNG, ordering and cursor. Measure step two with restored optimizer state.",
            "Compare final adapter and consumed IDs with an uninterrupted two-step reference, and record GPU high-water telemetry for each stage.",
        ],gpu_started=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","data","manifest","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    if not args.out.resolve().is_relative_to(private_root()) or args.out.is_symlink():
        raise ValueError("V4.7 preflight output must stay in its private root")
    plan=build_plan(args.checkpoint,args.data,args.manifest)
    with args.out.open("x",encoding="utf-8") as stream:
        json.dump(plan,stream,indent=2)
    print(json.dumps({key:plan[key] for key in ("dataset_ready","trainable_parameters_meta",
          "text_projection_count","vision_trainable_parameters","gpu_started")}))


if __name__=="__main__":
    main()

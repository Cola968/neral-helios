"""Bounded local two-step V4.7 memory and exact resume acceptance."""
import argparse
import json
import math
from pathlib import Path
import sys
import time

from scripts.neral_qlora_train import FixedTokenDataset, TRAINING_SEED
from scripts.neral_qlora_train_peft import (
    BASE_MODEL, MIXED_MAX_USED, MIXED_MIN_FREE, adapter_fingerprint, create_config,
    mixed_vram_used, prepare_memory_bounded, verify_mixed_base,
)
from scripts.neral_qlora_sft_profile import encode_assistant_turns
from scripts.neral_training_center import TrainingCenterSession, build_trainer_callback, write_control
from scripts.neral_v47_data import jsonl
from scripts.neral_v47_loss import AssistantTokenWindowMixin, chunked_qwen_answer_loss, offload_frozen_input_embedding
from scripts.neral_v47_pause import PAUSED_EXIT, pause_callback, run_pausable_trainer, validate_checkpoint, write_json
from scripts.neral_v47_preflight import eligible_text_projections, text_lora_config, assert_only_text_trainable
from scripts.neral_v47_sources import private_root, sha_file

CONFIRM="NERAL-V47-WORST-CASE-TWO-STEPS"
MIN_PROBE_HEADROOM_MIB=250
GATE_DATA_SHA="17d312cd96771e8a4537c27f73a0d75348ffdcb4a3a3796ccf629155ce65add8"
GATE_CANARY_SHA="de2ac348773a03b335a592f32e517980fbb792a4d1f255a9a69baca56756f441"


def gate_rows(data,canary,plan):
    if sha_file(data)!=GATE_DATA_SHA or plan["dataset_sha256"]!=GATE_DATA_SHA or sha_file(canary)!=GATE_CANARY_SHA:
        raise ValueError("Sealed Gate data or canary hash differs")
    rows=list(jsonl(data))
    chosen=list(jsonl(canary))
    ordered=sorted(rows,key=lambda r:(-r["sequence_tokens"],-r["assistant_target_tokens"],r["id"]))
    if len(rows)!=5000 or chosen!=ordered[:20]:
        raise ValueError("The sealed canary is not the actual twenty longest rows")
    return chosen+ordered[20:30]


def selected_rows(data, plan):
    if sha_file(data)!=plan["dataset_sha256"]:
        raise ValueError("Worst-case preflight data SHA-256 changed")
    rows=sorted(jsonl(data),key=lambda r:(-r["sequence_tokens"],r["id"]))[:20]
    if (len(rows)!=20 or [dict(id=r["id"],tokens=r["sequence_tokens"]) for r in rows]!=plan["longest_rows"]
            or any(not 1<=r["sequence_tokens"]<=1024 for r in rows)):
        raise ValueError("Worst-case sequences differ from preflight")
    return rows


def run(args):
    from transformers import AutoTokenizer
    plan=json.loads(args.plan.read_bytes())
    gate=args.canary is not None
    rows=gate_rows(args.data,args.canary,plan) if gate else selected_rows(args.data,plan)
    steps=3 if gate else 2
    pause_step=2 if gate else 1
    tokenizer=AutoTokenizer.from_pretrained(args.checkpoint,local_files_only=True,trust_remote_code=False)
    examples=encode_assistant_turns(rows,tokenizer,max_seq_length=1024)
    for row,encoded in zip(rows,examples,strict=True):
        if len(encoded["input_ids"])!=row["sequence_tokens"]:
            raise RuntimeError("Worst-case token length changed")
        encoded["row_id"]=row["id"]
    if args.check_only:
        print(json.dumps(dict(rows=len(rows),min_tokens=min(r["sequence_tokens"] for r in rows),
              max_tokens=max(r["sequence_tokens"] for r in rows),phase=args.phase,training_ready=False)))
        return 0
    if args.confirm!=("NERAL-V47-SEALED-GATE-3" if gate else CONFIRM):
        raise PermissionError("Worst-case GPU test requires its bounded local confirmation")
    if args.cpu_embeddings and not gate:
        raise ValueError("CPU embeddings are only enabled for the pinned local gate")
    if args.out.exists() or not args.out.resolve().is_relative_to(private_root()):
        raise ValueError("Use a fresh private folder")
    if (args.phase=="resume")!=(args.resume_from_checkpoint is not None):
        raise ValueError("Only the resume phase takes checkpoint one")

    import torch
    import transformers
    from peft import get_peft_model,prepare_model_for_kbit_training
    from torch.utils.data import SequentialSampler
    from transformers import Qwen3_5ForCausalLM,Trainer,TrainerCallback,TrainingArguments

    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Exactly one local CUDA device is required")
    free,total=torch.cuda.mem_get_info()
    if free<MIXED_MIN_FREE*2**20:
        raise RuntimeError(f"Worst-case test needs {MIXED_MIN_FREE} MiB free, found {free//2**20} MiB")
    budget=MIXED_MAX_USED*2**20-(total-free)-512*2**20
    if budget<=0:
        raise RuntimeError("No allocator budget under the GPU ceiling")
    torch.cuda.set_per_process_memory_fraction(budget/total,0)
    before=verify_mixed_base(args.checkpoint)
    expected=dict(train_sha256=plan["dataset_sha256"],base_sha256=before,
        order=[r["id"] for r in rows],accumulation=10)
    if args.cpu_embeddings:
        expected["memory_profile"]="frozen_cpu_input_embedding_bf16_v1"
    if args.phase=="resume":
        if not args.resume_from_checkpoint.resolve().is_relative_to(private_root()):
            raise ValueError("Resume must use a private checkpoint")
        if validate_checkpoint(args.resume_from_checkpoint,expected)!=pause_step*10:
            raise ValueError("Worst-case resume cursor does not match the allowed boundary")

    samples=[mixed_vram_used()]
    consumed=[]
    step_seconds=[]
    try:
        torch.cuda.reset_peak_memory_stats()
        transformers.set_seed(TRAINING_SEED)
        bf16=torch.cuda.is_bf16_supported()
        base=Qwen3_5ForCausalLM.from_pretrained(args.checkpoint,local_files_only=True,
            quantization_config=create_config(BASE_MODEL),dtype=torch.bfloat16 if bf16 else torch.float16,
            device_map={"":0},low_cpu_mem_usage=True)
        samples.append(mixed_vram_used())
        base.config.use_cache=False
        if args.cpu_embeddings:
            offload_frozen_input_embedding(base)
            torch.cuda.empty_cache()
            samples.append(mixed_vram_used())
        base=prepare_memory_bounded(base,prepare_model_for_kbit_training)
        eligible=eligible_text_projections(base)
        model=get_peft_model(base,text_lora_config(eligible))
        trainable=assert_only_text_trainable(model,eligible)
        if trainable!=plan["trainable_parameters_meta"]:
            raise RuntimeError("NF4 trainability differs from the shape audit")
        session=TrainingCenterSession(args.out,total_examples=len(rows),pause_resume_enabled=True,managed_pause=True)
        settings=TrainingArguments(output_dir=str(args.out/"trainer"),per_device_train_batch_size=1,
            gradient_accumulation_steps=10,max_steps=steps,learning_rate=2e-5,lr_scheduler_type="cosine",
            weight_decay=.01,optim="paged_adamw_8bit",bf16=bf16,fp16=not bf16,report_to="none",
            gradient_checkpointing=True,gradient_checkpointing_kwargs={"use_reentrant":False},
            save_strategy="no",logging_steps=1,seed=TRAINING_SEED,remove_unused_columns=False)

        class OrderedTrainer(AssistantTokenWindowMixin,Trainer):
            loss_implementation=staticmethod(chunked_qwen_answer_loss)
            def _get_train_sampler(self,train_dataset=None):
                return SequentialSampler(train_dataset if train_dataset is not None else self.train_dataset)

            def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
                batch=dict(inputs)
                consumed.append(batch.pop("row_id")[0])
                session.record_batch(1,int(batch["attention_mask"].sum().item()))
                samples.append(mixed_vram_used())
                return super().compute_loss(model,batch,return_outputs,num_items_in_batch)

        def collate(batch):
            one,=batch
            return {name:torch.tensor([one[name]],dtype=torch.long) for name in (
                "input_ids","attention_mask","labels")} | {"row_id":[one["row_id"]]}

        class Limits(TrainerCallback):
            def on_train_begin(self,options,state,control,**kw):
                if args.cpu_embeddings:
                    placed=kw["model"].get_base_model()
                    # Trainer and Accelerate have now installed their devices.
                    # Move only the frozen lookup back to CPU after placement.
                    offload_frozen_input_embedding(placed)
                    torch.cuda.empty_cache()
                    samples.append(mixed_vram_used())

            def on_step_begin(self,args,state,control,**kw):
                self.started=time.perf_counter()

            def on_pre_optimizer_step(self,args,state,control,**kw):
                samples.append(mixed_vram_used())
            def on_optimizer_step(self,args,state,control,**kw):
                samples.append(mixed_vram_used())
            def on_step_end(self,options,state,control,**kw):
                torch.cuda.synchronize()
                step_seconds.append(dict(step=state.global_step,seconds=time.perf_counter()-self.started))
                if gate and state.global_step==2:
                    kw["optimizer"].zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    samples.append(mixed_vram_used())
                else:
                    torch.cuda.empty_cache()
                if args.phase=="pause" and state.global_step==pause_step:
                    write_control(session.control,"pause")
                return control

        pause=pause_callback(TrainerCallback,session,args.out/"published-checkpoints",expected)
        log=build_trainer_callback(TrainerCallback,session)
        # The existing log callback keeps metrics. Only the V4.7 callback owns pause.
        log.on_step_end=lambda *a,**kw: None
        log.on_save=lambda *a,**kw: None
        trainer=OrderedTrainer(model=model,args=settings,train_dataset=FixedTokenDataset(examples),
            data_collator=collate,callbacks=[Limits(),pause,log])
        if not gate:
            session.start_window(Path(__file__).resolve().parents[1],sys.executable)
        initial=adapter_fingerprint(model)
        start=time.monotonic()
        status,result=run_pausable_trainer(trainer,pause,expected,resume=args.resume_from_checkpoint)
        torch.cuda.synchronize()
        samples.append(mixed_vram_used())
        final=adapter_fingerprint(model)
        boundary=pause_step*10
        target=(expected["order"][:boundary] if args.phase=="pause" else
                expected["order"][boundary:] if args.phase=="resume" else expected["order"])
        if consumed!=target or result.global_step!=(pause_step if args.phase=="pause" else steps):
            raise RuntimeError("Worst-case sample order or optimizer step mismatch")
        if not math.isfinite(result.training_loss) or initial==final:
            raise RuntimeError("No finite adapter update")
        if args.phase=="pause" and (status!=PAUSED_EXIT or pause.paused_checkpoint is None):
            raise RuntimeError("Worker failed to publish pause state")
        observed_headroom=MIXED_MAX_USED-max(samples)
        report=dict(phase=args.phase,global_step=result.global_step,phase_examples=len(consumed),consumed=consumed,
            initial_adapter_sha256=initial,final_adapter_sha256=final,trainable_parameters=trainable,
            sampled_peak_mib=max(samples),sampled_headroom_mib=observed_headroom,
            sampled_headroom_passed=observed_headroom>=MIN_PROBE_HEADROOM_MIB,
            torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),loss=result.training_loss,
            loss_implementation="frozen_qwen_head_chunked_exact_cross_entropy",
            cpu_embeddings=args.cpu_embeddings,step_seconds=step_seconds,seconds=time.monotonic()-start,checkpoint=str(pause.paused_checkpoint) if pause.paused_checkpoint else None)
        write_json(args.out/"metrics.json",report)
        print(json.dumps(report),flush=True)
        return status
    finally:
        if verify_mixed_base(args.checkpoint)!=before:
            raise RuntimeError("Base weight integrity changed during the GPU probe")
        print("BASE_HASHES_UNCHANGED",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","plan","checkpoint","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--phase",choices=("reference","pause","resume"),required=True)
    p.add_argument("--resume-from-checkpoint",type=Path)
    p.add_argument("--canary",type=Path)
    p.add_argument("--cpu-embeddings",action="store_true")
    p.add_argument("--confirm")
    p.add_argument("--check-only",action="store_true")
    raise SystemExit(run(p.parse_args()))


if __name__=="__main__":
    main()

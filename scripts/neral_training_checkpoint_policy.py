"""Conservative opt-in validation checkpoint selection for future local QLoRA.

No training or GPU operations here. Historical v6/v61 TrainingArguments
are unchanged by default. Research experiments may select the adapter from
the *best held-out validation loss* checkpoint, never automatically promote.
"""
from __future__ import annotations

import math
import hashlib
import json
from pathlib import Path
import re


def options_for_training(*,steps:int,interval:int|None,
                         max_steps_limit:int=120)->dict:
    if type(max_steps_limit) is not int or max_steps_limit not in (120,240):
        raise ValueError("Only reviewed 120- or 240-step manual policies")
    if type(steps) is not int or not 1<=steps<=max_steps_limit:
        raise ValueError("Only bounded, manual experimental training schedules")
    if interval is None:
        return {"eval_strategy":"no","save_strategy":"no"}
    if steps<30 or (type(interval) is not int or
            interval<10 or interval>steps//3 or steps%interval):
        raise ValueError("Only aligned, >=3-evaluation checkpoint schedules")
    return {
        "eval_strategy":"steps","eval_steps":interval,
        "save_strategy":"steps","save_steps":interval,
        "load_best_model_at_end":True,
        "metric_for_best_model":"eval_loss",
        "greater_is_better":False,
        "save_total_limit":2,
    }


def options_for_resumable_sft(*,steps:int,interval:int)->dict:
    """Opt-in step checkpoints for pilot SFT, including eval loss and full state."""
    if type(steps) is not int or steps<30 or type(interval) is not int or interval<5 or interval>steps//3 or steps%interval:
        raise ValueError("Resumable SFT needs aligned checkpoints and at least three validation points")
    return {"eval_strategy":"steps","eval_steps":interval,
            "save_strategy":"steps","save_steps":interval,
            "save_total_limit":max(4,steps//interval+1),
            "save_only_model":False,"load_best_model_at_end":False}


def validate_best_checkpoint(path:str|Path,loss:float,root:Path,
                             *,steps:int,interval:int,
                             max_steps_limit:int=120)->int:
    """Return verified private best step, never return public weight paths."""
    options_for_training(steps=steps,interval=interval,
                         max_steps_limit=max_steps_limit)
    p,root=Path(path),Path(root)
    if (root.is_symlink() or not root.is_dir() or
            p.is_symlink() or not p.is_dir() or
            p.parent.resolve()!=root.resolve()):
        raise ValueError("Checkpoint must be real and under private Trainer root")
    m=re.fullmatch(r"checkpoint-([0-9]{1,5})",p.name)
    if not m or (step:=int(m.group(1))) not in range(interval,steps+1,interval):
        raise ValueError("Unrecognized or misaligned selected checkpoint")
    if type(loss) not in (int,float) or not math.isfinite(float(loss)) or loss<0:
        raise ValueError("Missing or nonfinite held-out validation loss")
    return step


def validate_resume_checkpoint(path:str|Path,root:Path,*,train_sha256:str,
                               base_model:str,total_steps:int,seed:int,
                               checkpoint_interval:int)->dict:
    """Validate a complete Transformers/PEFT checkpoint before resume.

    Trainer's ``resume_from_checkpoint`` restores optimizer, scheduler, RNG and
    TrainerState. We require those files and a matching run manifest so an
    adapter-only save can never be mistaken for a resumable checkpoint.
    """
    p,root=Path(path),Path(root)
    if (root.is_symlink() or not root.is_dir() or p.is_symlink() or
            not p.is_dir() or p.parent.resolve()!=root.resolve()):
        raise ValueError("Resume checkpoint must be a real direct child of the private Trainer root")
    match=re.fullmatch(r"checkpoint-([0-9]{1,5})",p.name)
    if not match:
        raise ValueError("Unrecognized Trainer checkpoint name")
    step=int(match.group(1))
    if not 1<=step<=total_steps:
        raise ValueError("Checkpoint step is outside the authorized schedule")
    required=("optimizer.pt","scheduler.pt","rng_state.pth","trainer_state.json",
              "adapter_config.json","adapter_model.safetensors","resume_manifest.json")
    if any(not (p/name).is_file() or (p/name).is_symlink() for name in required):
        raise ValueError("Checkpoint is incomplete; optimizer, scheduler, RNG and adapter state are all required")
    try:
        state=json.loads((p/"trainer_state.json").read_text(encoding="utf-8"))
        manifest=json.loads((p/"resume_manifest.json").read_text(encoding="utf-8"))
    except (OSError,json.JSONDecodeError) as exc:
        raise ValueError("Checkpoint metadata is invalid") from exc
    expected={"train_sha256":train_sha256,"base_model":base_model,
              "total_steps":total_steps,"seed":seed,
              "checkpoint_interval":checkpoint_interval,"global_step":step}
    if any(manifest.get(k)!=v for k,v in expected.items()) or state.get("global_step")!=step:
        raise ValueError("Resume checkpoint identity or Trainer step mismatch")
    return {**expected,"checkpoint":str(p.resolve()),"state_files":list(required)}


def write_resume_manifest(path:str|Path,*,train_sha256:str,base_model:str,
                          total_steps:int,seed:int,checkpoint_interval:int,
                          global_step:int)->Path:
    """Write the run identity marker only after Trainer wrote all state files."""
    p=Path(path)
    required=("optimizer.pt","scheduler.pt","rng_state.pth","trainer_state.json",
              "adapter_config.json","adapter_model.safetensors")
    if any(not (p/name).is_file() for name in required):
        raise ValueError("Refusing to mark an incomplete Trainer checkpoint resumable")
    state=json.loads((p/"trainer_state.json").read_text(encoding="utf-8"))
    if state.get("global_step")!=global_step:
        raise ValueError("Trainer checkpoint state step mismatch")
    data={"train_sha256":train_sha256,"base_model":base_model,
          "total_steps":total_steps,"seed":seed,"checkpoint_interval":checkpoint_interval,
          "global_step":global_step,
          "optimizer":"Transformers Trainer checkpoint","state_files":list(required)}
    target=p/"resume_manifest.json"
    target.write_text(json.dumps(data,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    return target

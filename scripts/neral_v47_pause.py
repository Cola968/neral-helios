"""Publish complete pause checkpoints and supervise disposable Trainer workers."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

PAUSED_EXIT = 75
QUALITY_EXIT = 76
STATE_FILES = (
    "optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json",
    "adapter_config.json", "adapter_model.safetensors",
)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def identity(train, weights, order, accumulation):
    if not order or len(set(order)) != len(order) or accumulation < 1:
        raise ValueError("The training order needs unique IDs and positive accumulation")
    return dict(train_sha256=sha(train),base_sha256={p.name:sha(p) for p in weights},
                order=list(order),accumulation=accumulation)


def write_json(path, value):
    with Path(path).open("x",encoding="utf-8") as stream:
        json.dump(value,stream,sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())


def publish_checkpoint(source, root, expected, step):
    source,root=Path(source),Path(root)
    if type(step) is not int or step < 1 or source.name != f"checkpoint-{step}" or source.is_symlink():
        raise ValueError("Invalid checkpoint boundary")
    root.mkdir(parents=True,exist_ok=True)
    final=root/source.name
    if final.exists() or final.is_symlink():
        raise FileExistsError(final)
    with tempfile.TemporaryDirectory(prefix=".staging-",dir=root) as scratch:
        staging=Path(scratch)/source.name
        staging.mkdir()
        hashes={}
        for name in STATE_FILES:
            original=source/name
            if original.is_symlink() or not original.is_file() or not original.stat().st_size:
                raise ValueError(f"Missing complete Trainer state file: {name}")
            dest=staging/name
            with original.open("rb") as src,dest.open("xb") as dst:
                shutil.copyfileobj(src,dst)
                dst.flush()
                os.fsync(dst.fileno())
            hashes[name]=sha(dest)
        order=dict(ids=expected["order"],cursor=min(step*expected["accumulation"],len(expected["order"])))
        write_json(staging/"data_order.json",order)
        hashes["data_order.json"]=sha(staging/"data_order.json")
        write_json(staging/"pause_manifest.json",dict(identity=expected,step=step,files=hashes))
        validate_checkpoint(staging,expected)
        os.rename(staging,final)
    return final


def validate_checkpoint(path, expected):
    path=Path(path)
    match=re.fullmatch(r"checkpoint-([1-9]\d*)",path.name)
    if path.is_symlink() or not path.is_dir() or not match:
        raise ValueError("Invalid checkpoint directory")
    marker=path/"pause_manifest.json"
    if marker.is_symlink():
        raise ValueError("Checkpoint manifest is a symlink")
    manifest=json.loads(marker.read_bytes())
    step=int(match[1])
    if manifest["identity"]!=expected or manifest["step"]!=step:
        raise ValueError("Dataset, base weights, order, schedule or step changed")
    if set(manifest["files"])!=set(STATE_FILES)|{"data_order.json"}:
        raise ValueError("Checkpoint file list is incomplete")
    for name,digest in manifest["files"].items():
        member=path/name
        if member.is_symlink() or not member.is_file() or sha(member)!=digest:
            raise ValueError(f"Checkpoint integrity failed: {name}")
    state=json.loads((path/"trainer_state.json").read_bytes())
    order=json.loads((path/"data_order.json").read_bytes())
    if state["global_step"]!=step or order!=dict(ids=expected["order"],
            cursor=min(step*expected["accumulation"],len(expected["order"]))):
        raise ValueError("Checkpoint data cursor mismatch")
    return order["cursor"]


def pause_callback(base, session, checkpoint_root, expected):
    """Use after registering Trainer's ordinary step and log callbacks."""
    class Callback(base):
        paused_checkpoint=None

        def on_step_end(self,args,state,control,**kw):
            self.mode=session.command()
            if self.mode in ("pause","game") and state.global_step<state.max_steps:
                control.should_save=True
                control.should_training_stop=True
                session.emit("status",status="pause_requested",pause_resume_enabled=False,
                    checkpoint_status="Writing full checkpoint",managed_pause=True)
            return control

        def on_save(self,args,state,control,**kw):
            if getattr(self,"mode",None) in ("pause","game") and state.global_step<state.max_steps:
                source=Path(args.output_dir)/f"checkpoint-{state.global_step}"
                existing=Path(checkpoint_root)/source.name
                self.paused_checkpoint=(existing if existing.exists() else
                    publish_checkpoint(source,checkpoint_root,expected,state.global_step))
                validate_checkpoint(self.paused_checkpoint,expected)
                session.emit("checkpoint",checkpoint_path=str(self.paused_checkpoint),
                    checkpoint_status="Complete checkpoint verified")
            return control
    return Callback()


def confirm_vram_release(probe, idle_used, *, timeout=25, tolerance_mib=128, clock=time.monotonic, sleep=time.sleep):
    deadline=clock()+timeout
    last=None
    stable=0
    while clock()<deadline:
        last=probe()
        stable=stable+1 if last is not None and last<=idle_used+tolerance_mib else 0
        if stable>=2:
            return last
        sleep(.5)
    raise RuntimeError(f"VRAM release unconfirmed; idle baseline={idle_used}, last reading={last}")


def supervise(argv, session, checkpoint_root, read_identity, *, probe=None, min_free_mib=10240,
              max_total_mib=10752, poll_interval=.25, start_from=None, quality_review=None):
    """Run one owned worker at a time. GPU workers remain opt-in at their entry point."""
    baseline=read_identity()
    resume=Path(start_from) if start_from is not None else None
    if resume is not None and resume.resolve().parent!=Path(checkpoint_root).resolve():
        raise ValueError("Resume must use a published checkpoint in this run")
    while True:
        if read_identity()!=baseline:
            raise ValueError("Training or base files changed before worker start")
        idle=None
        if probe:
            current=probe()
            idle,total=current["vram_used_mib"],current["vram_total_mib"]
            if idle is None or total is None or total-idle<min_free_mib or idle>=max_total_mib:
                raise RuntimeError("Insufficient free VRAM for the resumed worker")
        cmd=[*argv]
        if resume is not None:
            validate_checkpoint(resume,baseline)
            cmd.extend(["--resume-from-checkpoint",str(resume)])
        result=subprocess.run(cmd,check=False)
        if result.returncode not in (PAUSED_EXIT,QUALITY_EXIT):
            if result.returncode:
                raise RuntimeError(f"Training worker exit code {result.returncode}")
            return
        choices=sorted(Path(checkpoint_root).glob("checkpoint-*"),key=lambda p:int(p.name.split("-")[-1]))
        if not choices or (resume is not None and choices[-1]==resume):
            raise RuntimeError("Worker exited paused without a new published checkpoint")
        resume=choices[-1]
        cursor=validate_checkpoint(resume,baseline)
        used=confirm_vram_release(lambda:probe()["vram_used_mib"],idle) if probe else None
        mode=session.command()
        if result.returncode==PAUSED_EXIT or mode in ("game","pause"):
            session.emit("status",status="game_ready" if mode=="game" else "paused",pause_resume_enabled=True,
                         managed_pause=True,checkpoint_status="Verified paused checkpoint",examples_processed=cursor,
                         worker_exited=True,vram_release_confirmed=probe is not None,gpu_used_mib=used)
            while session.command()!="resume":
                if getattr(session,"ui",None) is not None and session.ui.poll() is not None:
                    return
                time.sleep(poll_interval)
        if result.returncode==QUALITY_EXIT:
            if quality_review is None:
                raise RuntimeError("Quality worker exit requires a configured regression reviewer")
            session.emit("status",status="validating_dev",managed_pause=True,worker_exited=True,
                         vram_release_confirmed=probe is not None,checkpoint_status="Running separate development evaluation")
            decision=quality_review(resume)
            if decision["action"]=="stop" and decision.get("confirmed") is True:
                session.emit("status",status="confirmed_regression",managed_pause=True,
                             checkpoint_status="Training stopped; verified return point recorded",
                             return_checkpoint=str(decision["best_checkpoint"]))
                return
            if decision["action"]!="continue":
                raise ValueError("Invalid regression decision")
            if cursor==len(baseline["order"]):
                session.emit("status",status="quality_complete",managed_pause=True,
                             checkpoint_status="Last step validated",final_checkpoint=str(resume))
                return


def run_managed_training(argv, output, read_identity, *, total_examples, probe=None, start_from=None,
                         quality_review=None):
    from scripts.neral_training_center import TrainingCenterSession

    session=TrainingCenterSession(output,total_examples=total_examples,pause_resume_enabled=True,managed_pause=True)
    session.start_window(Path(__file__).resolve().parents[1],sys.executable,cpu_only=probe is None)
    return supervise(argv,session,session.out/"published-checkpoints",read_identity,
                     probe=probe,start_from=start_from,quality_review=quality_review)


def run_pausable_trainer(trainer, callback, expected, resume=None, quality=None):
    """Return a status for the supervisor. Caller still owns final adapter saving."""
    if resume is not None:
        validate_checkpoint(resume,expected)
    result=trainer.train(resume_from_checkpoint=str(resume) if resume is not None else None)
    if quality is not None and quality.ready is not None:
        validate_checkpoint(quality.ready,expected)
        return QUALITY_EXIT,result
    if callback.paused_checkpoint is not None:
        validate_checkpoint(callback.paused_checkpoint,expected)
        return PAUSED_EXIT,result
    return 0,result

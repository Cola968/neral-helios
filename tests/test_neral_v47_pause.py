"""CPU verification for stop-at-checkpoint and restart semantics."""
import json
import sys
import threading
import time

import pytest

from scripts.neral_training_center import TrainingCenterSession, write_control
from scripts.neral_v47_pause import (
    STATE_FILES, confirm_vram_release, identity, pause_callback, publish_checkpoint,
    run_pausable_trainer, supervise, validate_checkpoint,
)


def fixture_identity(tmp_path):
    data=tmp_path/"rows.jsonl"
    data.write_bytes(b"fixed-data\n")
    weights=tmp_path/"weights"
    weights.write_bytes(b"fixed-base")
    return lambda: identity(data,[weights],list(range(8)),2)


def test_atomic_publish_rejects_incomplete_and_modified_states(tmp_path):
    expected=fixture_identity(tmp_path)()
    src=tmp_path/"checkpoint-1"
    src.mkdir()
    dest=tmp_path/"sealed"
    for name in STATE_FILES:
        if name!="rng_state.pth":
            (src/name).write_bytes(b"state")
    (src/"trainer_state.json").write_text('{"global_step":1}',encoding="utf-8")
    with pytest.raises(ValueError,match="rng_state"):
        publish_checkpoint(src,dest,expected,1)
    assert not (dest/"checkpoint-1").exists()
    (src/"rng_state.pth").write_bytes(b"state")
    path=publish_checkpoint(src,dest,expected,1)
    assert validate_checkpoint(path,expected)==2
    with pytest.raises(ValueError,match="changed"):
        validate_checkpoint(path,{**expected,"order":list(reversed(expected["order"]))})
    (path/"optimizer.pt").write_bytes(b"modified")
    with pytest.raises(ValueError,match="optimizer"):
        validate_checkpoint(path,expected)


def test_game_mode_stops_owned_process_and_resumes_only_after_command(tmp_path):
    read_identity=fixture_identity(tmp_path)
    session=TrainingCenterSession(tmp_path/"ui",total_examples=8,pause_resume_enabled=True,managed_pause=True)
    source=tmp_path/"checkpoint-1"
    source.mkdir()
    for name in STATE_FILES:
        (source/name).write_bytes(b"cpu-only state")
    (source/"trainer_state.json").write_text('{"global_step":1}',encoding="utf-8")
    root=tmp_path/"sealed"
    target=publish_checkpoint(source,root,read_identity(),1)
    write_control(session.control,"game")
    worker=tmp_path/"worker.py"
    marker=tmp_path/"resumed.txt"
    worker.write_text(
        "import pathlib,sys\n"
        "if '--resume-from-checkpoint' not in sys.argv: sys.exit(75)\n"
        "pathlib.Path(sys.argv[1]).write_text(sys.argv[-1], encoding='utf-8')\n",
        encoding="utf-8",
    )
    errors=[]
    def launch():
        try:
            supervise([sys.executable,str(worker),str(marker)],session,root,read_identity,poll_interval=.02)
        except Exception as exc:
            errors.append(exc)
    thread=threading.Thread(target=launch,daemon=True)
    thread.start()
    end=time.monotonic()+5
    events=[]
    while time.monotonic()<end:
        if session.events.exists():
            events=[json.loads(line) for line in session.events.read_bytes().splitlines()]
            if any(row.get("status")=="game_ready" for row in events):
                break
        time.sleep(.02)
    assert any(row.get("worker_exited") and row.get("status")=="game_ready" for row in events)
    assert not marker.exists()
    write_control(session.control,"resume")
    thread.join(5)
    assert not thread.is_alive() and not errors
    assert marker.read_text(encoding="utf-8")==str(target)


def test_vram_confirmation_requires_two_good_readings():
    readings=iter((4500,None,1100,1080))
    assert confirm_vram_release(lambda:next(readings),1000,sleep=lambda _:None)==1080
    times=iter((0,1,2,3))
    with pytest.raises(RuntimeError,match="unconfirmed"):
        confirm_vram_release(lambda:9000,1000,timeout=3,clock=lambda:next(times),sleep=lambda _:None)


def test_training_center_buttons_send_managed_commands(tmp_path):
    from scripts.neral_training_center import App
    session=TrainingCenterSession(tmp_path,total_examples=8,pause_resume_enabled=True,managed_pause=True)
    app=App(session.events,session.control,session.ready,session.error,cpu_only=True)
    app.root.withdraw()
    try:
        app.apply(dict(kind="status",status="training",managed_pause=True,pause_resume_enabled=True))
        app.pause.invoke()
        assert session.command()=="pause"
        app.game.invoke()
        assert session.command()=="game"
        app.apply(dict(kind="status",status="game_ready",managed_pause=True,pause_resume_enabled=True))
        assert app.game.instate(["disabled"]) and app.pause.instate(["disabled"])
        app.resume.invoke()
        assert session.command()=="resume"
    finally:
        app.close()


def test_cpu_trainer_pause_resume_keeps_exact_data_order_and_weights(tmp_path):
    torch=pytest.importorskip("torch")
    from peft import LoraConfig, get_peft_model
    from torch import nn
    from torch.utils.data import Dataset, SequentialSampler
    from transformers import Trainer, TrainerCallback, TrainingArguments

    class Rows(Dataset):
        def __len__(self): return 8
        def __getitem__(self,i):
            return dict(input_ids=torch.tensor([float(i),1.]),labels=torch.tensor([float(i%3)]))

    class Tiny(nn.Module):
        def __init__(self, seen):
            super().__init__()
            self.linear=nn.Linear(2,1)
            self.dropout=nn.Dropout(.2)
            self.seen=seen
        def forward(self,input_ids,labels,**kwargs):
            self.seen.append(int(input_ids[0,0]))
            value=self.linear(self.dropout(input_ids))
            return dict(loss=(value-labels).square().mean(),logits=value)

    class FixedOrderTrainer(Trainer):
        def _get_train_sampler(self,train_dataset=None):
            return SequentialSampler(train_dataset if train_dataset is not None else self.train_dataset)

    def build(name,seen,callbacks=()):
        torch.manual_seed(123)
        model=get_peft_model(Tiny(seen),LoraConfig(r=1,target_modules=["linear"]))
        args=TrainingArguments(output_dir=str(tmp_path/name),use_cpu=True,per_device_train_batch_size=1,
            gradient_accumulation_steps=2, num_train_epochs=1,save_strategy="no",
            logging_strategy="no",report_to="none",optim="adamw_torch",
            lr_scheduler_type="cosine",seed=42,disable_tqdm=True,remove_unused_columns=False)
        return FixedOrderTrainer(model=model,args=args,train_dataset=Rows(),callbacks=list(callbacks))

    baseline_seen=[]
    baseline=build("baseline",baseline_seen)
    assert baseline.train().global_step==4
    expected=fixture_identity(tmp_path)()
    first_seen=[]
    session=TrainingCenterSession(tmp_path/"ui",total_examples=8,pause_resume_enabled=True,managed_pause=True)
    write_control(session.control,"pause")
    callback=pause_callback(TrainerCallback,session,tmp_path/"sealed",expected)
    partial=build("partial",first_seen,[callback])
    status,result=run_pausable_trainer(partial,callback,expected)
    assert status==75 and result.global_step==1
    path=callback.paused_checkpoint
    assert validate_checkpoint(path,expected)==2
    rest_seen=[]
    restarted=build("restart",rest_seen)
    restart_callback=pause_callback(TrainerCallback,session,tmp_path/"sealed",expected)
    status,result=run_pausable_trainer(restarted,restart_callback,expected,resume=path)
    assert status==0 and result.global_step==4
    assert baseline_seen==first_seen+rest_seen==list(range(8))
    for a,b in zip(baseline.model.parameters(),restarted.model.parameters(),strict=True):
        assert torch.equal(a,b)
    assert baseline.lr_scheduler.state_dict()==restarted.lr_scheduler.state_dict()

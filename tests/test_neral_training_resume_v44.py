import json
from pathlib import Path

import pytest

from scripts.neral_training_checkpoint_policy import validate_resume_checkpoint, write_resume_manifest, options_for_resumable_sft


def checkpoint(root:Path,step=10):
    path=root/f"checkpoint-{step}"; path.mkdir()
    for name in ("optimizer.pt","scheduler.pt","rng_state.pth","adapter_config.json","adapter_model.safetensors"):
        (path/name).write_bytes(b"cpu-test-placeholder")
    (path/"trainer_state.json").write_text(json.dumps({"global_step":step}),encoding="utf-8")
    return path


def test_resume_marker_requires_all_optimizer_scheduler_rng_and_adapter_state(tmp_path):
    root=tmp_path/"private"; root.mkdir(); path=checkpoint(root)
    write_resume_manifest(path,train_sha256="a"*64,base_model="Qwen/Qwen3.5-9B",total_steps=60,seed=123,checkpoint_interval=10,global_step=10)
    result=validate_resume_checkpoint(path,root,train_sha256="a"*64,base_model="Qwen/Qwen3.5-9B",total_steps=60,seed=123,checkpoint_interval=10)
    assert result["global_step"]==10
    assert {"optimizer.pt","scheduler.pt","rng_state.pth"}.issubset(result["state_files"])


def test_resumable_schedule_has_three_aligned_validation_and_full_state_saves():
    options=options_for_resumable_sft(steps=60,interval=10)
    assert options["save_steps"]==options["eval_steps"]==10
    assert options["save_only_model"] is False and options["load_best_model_at_end"] is False
    for steps,interval in ((29,5),(60,7),(60,30),(60,0)):
        with pytest.raises(ValueError):options_for_resumable_sft(steps=steps,interval=interval)


def test_resume_rejects_missing_state_wrong_dataset_wrong_step_and_outside_root(tmp_path):
    root=tmp_path/"private"; root.mkdir(); path=checkpoint(root)
    write_resume_manifest(path,train_sha256="a"*64,base_model="Qwen/Qwen3.5-9B",total_steps=60,seed=123,checkpoint_interval=10,global_step=10)
    (path/"rng_state.pth").unlink()
    with pytest.raises(ValueError,match="incomplete"): validate_resume_checkpoint(path,root,train_sha256="a"*64,base_model="Qwen/Qwen3.5-9B",total_steps=60,seed=123,checkpoint_interval=10)
    (path/"rng_state.pth").write_bytes(b"state")
    with pytest.raises(ValueError,match="identity"): validate_resume_checkpoint(path,root,train_sha256="b"*64,base_model="Qwen/Qwen3.5-9B",total_steps=60,seed=123,checkpoint_interval=10)
    other=tmp_path/"checkpoint-10"; other.mkdir()
    with pytest.raises(ValueError,match="direct child"): validate_resume_checkpoint(other,root,train_sha256="a"*64,base_model="Qwen/Qwen3.5-9B",total_steps=60,seed=123,checkpoint_interval=10)


def test_training_center_keeps_validation_loss_and_records_actual_benchmark_metadata(tmp_path):
    from scripts.neral_training_center import TrainingCenterSession
    session=TrainingCenterSession(tmp_path,total_examples=10,pause_resume_enabled=True)
    metrics=session.metrics(1,10,.1,{"eval_loss":.42})
    assert metrics["eval_loss"]==.42
    result=session.record_benchmark("dev-reasoning",8,10,suite_sha256="c"*64,model_id="actual-model")
    assert result["accuracy"]==.8
    row=json.loads(session.events.read_text(encoding="utf-8").splitlines()[0])
    assert row["kind"]=="benchmark" and row["model_id"]=="actual-model" and row["suite_sha256"]=="c"*64


def test_transformers_cpu_resume_restores_optimizer_scheduler_rng_and_final_weights(tmp_path):
    torch=pytest.importorskip("torch")
    from torch import nn
    from torch.utils.data import Dataset
    from transformers import Trainer,TrainingArguments,TrainerCallback

    class TinyDataset(Dataset):
        def __len__(self):return 4
        def __getitem__(self,i):return {"input_ids":torch.tensor([float(i),1.]),"labels":torch.tensor([float(i%2)])}
    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__();self.dropout=nn.Dropout(.2);self.linear=nn.Linear(2,1)
        def forward(self,input_ids,labels):
            output=self.linear(self.dropout(input_ids.float()))
            return {"loss":((output-labels.float())**2).mean(),"logits":output}
    def make_args(out,steps):
        return TrainingArguments(output_dir=str(out),use_cpu=True,per_device_train_batch_size=1,
            max_steps=steps,save_strategy="steps",save_steps=1,save_total_limit=4,
            logging_strategy="no",report_to="none",optim="adamw_torch",
            lr_scheduler_type="linear",seed=42,disable_tqdm=True)
    torch.manual_seed(123)
    uninterrupted=Trainer(model=TinyModel(),args=make_args(tmp_path/"uninterrupted",3),train_dataset=TinyDataset())
    uninterrupted.train()
    class StopAfterOne(TrainerCallback):
        def on_step_end(self,args,state,control,**kwargs):
            if state.global_step==1:control.should_training_stop=True
            return control
    torch.manual_seed(123)
    partial=Trainer(model=TinyModel(),args=make_args(tmp_path/"resumed",3),train_dataset=TinyDataset(),callbacks=[StopAfterOne()])
    partial_result=partial.train()
    assert partial_result.global_step==1
    checkpoint=tmp_path/"resumed"/"checkpoint-1"
    assert all((checkpoint/name).is_file() for name in ("optimizer.pt","scheduler.pt","rng_state.pth","trainer_state.json"))
    resumed=Trainer(model=TinyModel(),args=make_args(tmp_path/"resumed",3),train_dataset=TinyDataset())
    result=resumed.train(resume_from_checkpoint=str(checkpoint))
    assert result.global_step==3
    for left,right in zip(uninterrupted.model.parameters(),resumed.model.parameters()):
        assert torch.allclose(left,right,rtol=1e-6,atol=1e-7)

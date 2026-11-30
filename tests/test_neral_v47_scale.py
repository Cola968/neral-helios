import io
import json
import sqlite3
import sys
from pathlib import Path

import pytest

from scripts.neral_v47_balance import group_for, mix, WEIGHTS
from scripts.neral_v47_loss import AssistantTokenWindowMixin, domain_validation_loss
from scripts.neral_v47_regression import inference_receipt, quality_decision, paired


def test_mixer_hits_token_targets_and_is_deterministic():
    def run():
        db=sqlite3.connect(":memory:")
        db.execute("CREATE TABLE eligible(id,grp,kind,tokens,priority,prompt_hash,payload)")
        for group,count in WEIGHTS.items():
            for index in range(count*3):
                row=f"{group}-{index}"
                db.execute("INSERT INTO eligible VALUES(?,?,?,?,?,?,?)",
                    (row,group,group,10,str(index),row,json.dumps(dict(id=row))))
        stream=io.StringIO()
        report=mix(db,100,stream)
        assert report["training_ready"] and report["shares_percent"]==WEIGHTS
        return stream.getvalue(),report
    assert run()==run()


def test_mixer_blocks_missing_group_and_does_not_promote_anchors():
    db=sqlite3.connect(":memory:")
    db.execute("CREATE TABLE eligible(id,grp,kind,tokens,priority,prompt_hash,payload)")
    db.execute("INSERT INTO eligible VALUES('1','new','new_skill',10,'a','b','{}')")
    result=mix(db,5,io.StringIO())
    assert not result["training_ready"] and result["selected_rows"]==0 and "general" in result["missing_groups"]
    anchor=dict(domain="general_dialogue_anchor",provenance=dict(kind="new_synthetic_assistant_authored"))
    assert group_for(anchor)==("general","synthetic_anchor")
    with pytest.raises(ValueError,match="real model"):
        group_for(dict(domain="replay",messages=[],provenance={}))


def test_streaming_selector_scales_to_250000_rows():
    db=sqlite3.connect(":memory:")
    db.execute("CREATE TABLE eligible(id PRIMARY KEY,grp,kind,tokens,priority,prompt_hash,payload)")
    db.execute("CREATE INDEX by_group ON eligible(grp,priority,id)")
    for group,weight in WEIGHTS.items():
        db.execute("""WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM n WHERE i < ?)
            INSERT INTO eligible SELECT ? || i, ?, ?, 10, printf('%08d',i), ? || i,
            json_object('id',? || i) FROM n""",(weight*2500,group,group,group,group,group))
    class NullOutput:
        count=0
        def write(self,value): self.count+=1
    output=NullOutput()
    result=mix(db,250000,output)
    assert output.count==250000 and result["training_ready"] and result["shares_percent"]==WEIGHTS


def test_quality_threshold_requires_confirmed_paired_degradation():
    def members(n,prefix):
        return [dict(id=f"{prefix}-{i}",domain="math" if i%2 else "code") for i in range(n)]
    dev=members(25,"dev")
    confirm=members(100,"confirm")
    plan=dict(suites=dict(dev25=dict(members=dev),dev_confirm=dict(members=confirm)))
    best=dict(dev25={x["id"]:True for x in dev},dev_confirm={x["id"]:True for x in confirm},
              validation_loss=dict(code=1,math=1),checkpoint="last-known-good")
    current=dict(dev25=best["dev25"].copy(),checkpoint="new")
    current["dev25"]["dev-0"]=False
    def forbidden():
        pytest.fail("A single Canary error must not start confirmation")
    assert quality_decision(plan,best,current,dict(code=1,math=1),forbidden)["action"]=="continue"
    current["dev25"].update({"dev-2":False,"dev-4":False,"dev-6":False})
    calls=[]
    def no_regression():
        calls.append(1)
        return best["dev_confirm"]
    assert quality_decision(plan,best,current,dict(code=1,math=1),no_regression)["action"]=="continue"
    assert calls==[1]
    result=quality_decision(plan,best,current,dict(code=1,math=1),
                            lambda: {x["id"]:int(x["id"].split("-")[1])>=20 for x in confirm})
    assert result["action"]=="stop" and result["confirmed"] and result["best_checkpoint"]=="last-known-good"
    with pytest.raises(ValueError,match="every sealed ID"):
        paired(confirm,{},best["dev_confirm"])


def test_independent_process_receipt_is_hash_bound(tmp_path):
    script=tmp_path/"grader.py"
    script.write_text(
        "import json, pathlib, sys\n"
        "pathlib.Path(sys.argv[-1]).write_text(json.dumps({'checkpoint_sha256':'a','suite_sha256':'b',"
        "'results':[{'id':'fixed','correct':True}]}))\n",encoding="utf-8")
    cmd=[sys.executable,str(script)]
    assert inference_receipt(cmd,tmp_path/"ok.json",checkpoint_hash="a",suite_hash="b",timeout=5)=={"fixed":True}
    with pytest.raises(ValueError,match="identity"):
        inference_receipt(cmd,tmp_path/"bad.json",checkpoint_hash="a",suite_hash="c",timeout=5)


def test_quality_boundary_saves_then_releases_worker_before_review(tmp_path):
    from types import SimpleNamespace
    from scripts.neral_training_center import TrainingCenterSession
    from scripts.neral_v47_pause import QUALITY_EXIT, STATE_FILES, supervise
    from scripts.neral_v47_regression import quality_callback

    session=TrainingCenterSession(tmp_path/"session",total_examples=1100,pause_resume_enabled=True)
    expected=dict(train_sha256="a"*64,base_sha256={"base":"b"*64},
                  order=list(range(1100)),accumulation=10)
    src=tmp_path/"trainer"/"checkpoint-100"
    src.mkdir(parents=True)
    for name in STATE_FILES:
        (src/name).write_bytes(b"state")
    (src/"trainer_state.json").write_text('{"global_step":100}',encoding="utf-8")
    publisher=quality_callback(object,session,tmp_path/"sealed",expected,lambda model:{"math":.5})
    args=SimpleNamespace(output_dir=src.parent)
    state=SimpleNamespace(global_step=99)
    control=SimpleNamespace(should_save=False,should_training_stop=False)
    publisher.on_step_end(args,state,control)
    assert not control.should_save and not control.should_training_stop
    state.global_step=100
    publisher.on_step_end(args,state,control)
    assert control.should_save and control.should_training_stop
    clear_events=[]
    model=SimpleNamespace(parameters=lambda:iter(()))
    optimizer=SimpleNamespace(zero_grad=lambda **kwargs:clear_events.append(kwargs))
    publisher.on_save(args,state,control,model=model,optimizer=optimizer)
    assert clear_events==[{"set_to_none":True}]
    assert (tmp_path/"sealed"/"validation-loss-100.json").is_file()
    review_calls=[]
    def review(checkpoint):
        events=[json.loads(line) for line in session.events.read_bytes().splitlines()]
        assert events[-1]["status"]=="validating_dev"
        assert events[-1]["worker_exited"]
        assert checkpoint==publisher.ready
        review_calls.append(checkpoint)
        return dict(action="stop",confirmed=True,best_checkpoint="known-good")
    supervise([sys.executable,"-c",f"raise SystemExit({QUALITY_EXIT})"],session,
        tmp_path/"sealed",lambda:expected,quality_review=review)
    assert review_calls==[publisher.ready]
    last=json.loads(session.events.read_bytes().splitlines()[-1])
    assert last["status"]=="confirmed_regression" and last["return_checkpoint"]=="known-good"


def test_real_trainer_accumulation_matches_shifted_token_objective(tmp_path):
    torch=pytest.importorskip("torch")
    from torch import nn
    from torch.utils.data import SequentialSampler
    from transformers import Trainer,TrainingArguments
    from types import SimpleNamespace
    from scripts.neral_qlora_train_peft import answer_only_loss

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight=nn.Parameter(torch.tensor([.2,-.15,.4]))
        def forward(self,input_ids,logits_to_keep,use_cache):
            scales=input_ids[:,logits_to_keep].float()+1
            return SimpleNamespace(logits=scales[...,None]*self.weight)

    rows=[]
    for i in range(23):
        labels=torch.tensor([-100,-100 if i%2 else 0,1 if i%3==0 else -100,i%3])
        rows.append(dict(input_ids=torch.tensor([i%3,0,2,1]),labels=labels))

    class OrderedTrainer(AssistantTokenWindowMixin,Trainer):
        def _get_train_sampler(self,train_dataset=None):
            return SequentialSampler(train_dataset if train_dataset is not None else self.train_dataset)

    actual=Model()
    settings=TrainingArguments(output_dir=str(tmp_path/"train"),use_cpu=True,
        per_device_train_batch_size=1,gradient_accumulation_steps=10,num_train_epochs=1,
        max_grad_norm=0,learning_rate=.03,lr_scheduler_type="constant",save_strategy="no",
        logging_strategy="no",report_to="none",remove_unused_columns=False,disable_tqdm=True)
    trainer=OrderedTrainer(model=actual,args=settings,train_dataset=rows,
        optimizers=(torch.optim.SGD(actual.parameters(),lr=.03),None))
    assert trainer.train().global_step==3
    reference=Model()
    optim=torch.optim.SGD(reference.parameters(),lr=.03)
    for start in range(0,len(rows),10):
        batches=[{key:value[None] for key,value in row.items()} for row in rows[start:start+10]]
        denominator=sum(int(b["labels"][0,1:].ne(-100).sum()) for b in batches)
        for batch in batches:
            answer_only_loss(reference,batch,denominator)[0].backward()
        optim.step()
        optim.zero_grad()
    assert torch.allclose(actual.weight,reference.weight,atol=1.e-7,rtol=0)
    losses=domain_validation_loss(actual,
        [("math",{key:value[None] for key,value in row.items()}) for row in rows[:3]])
    assert 0<losses["math"]<5 and actual.training


def test_chunked_qwen_loss_matches_native_logits_and_lora_gradients():
    torch=pytest.importorskip("torch")
    from peft import get_peft_model
    from transformers import Qwen3_5ForCausalLM,Qwen3_5TextConfig
    from scripts.neral_qlora_train_peft import answer_only_loss
    from scripts.neral_v47_loss import chunked_qwen_answer_loss
    from scripts.neral_v47_preflight import eligible_text_projections,text_lora_config

    torch.manual_seed(4701)
    config=Qwen3_5TextConfig(vocab_size=48,hidden_size=16,intermediate_size=24,num_hidden_layers=1,
        num_attention_heads=2,num_key_value_heads=1,head_dim=8,layer_types=["full_attention"],
        attn_implementation="eager")
    base=Qwen3_5ForCausalLM(config)
    model=get_peft_model(base,text_lora_config(eligible_text_projections(base)))
    ids=torch.arange(40)[None,:]%48
    labels=ids.clone()
    labels[:,:4]=-100
    batch=dict(input_ids=ids,labels=labels,attention_mask=torch.ones_like(ids))
    full,_=answer_only_loss(model,batch,41)
    full.backward()
    original={name:parameter.grad.detach().clone() for name,parameter in model.named_parameters()
              if parameter.requires_grad}
    model.zero_grad()
    chunked,_=chunked_qwen_answer_loss(model,batch,41)
    chunked.backward()
    assert torch.allclose(full,chunked,atol=1e-6,rtol=1e-6)
    assert all(torch.allclose(original[name],parameter.grad,atol=1e-6,rtol=1e-5)
               for name,parameter in model.named_parameters() if parameter.requires_grad)


def test_frozen_embedding_path_preserves_exact_forward_and_gradient():
    torch=pytest.importorskip("torch")
    from transformers import Qwen3_5ForCausalLM,Qwen3_5TextConfig
    from peft import get_peft_model
    from scripts.neral_v47_loss import chunked_qwen_answer_loss,offload_frozen_input_embedding
    from scripts.neral_v47_preflight import eligible_text_projections,text_lora_config

    torch.manual_seed(4709)
    config=Qwen3_5TextConfig(vocab_size=48,hidden_size=16,intermediate_size=24,num_hidden_layers=1,
        num_attention_heads=2,num_key_value_heads=1,head_dim=8,layer_types=["full_attention"],
        attn_implementation="eager",tie_word_embeddings=False)
    base=Qwen3_5ForCausalLM(config)
    model=get_peft_model(base,text_lora_config(eligible_text_projections(base)))
    ids=torch.arange(30)[None,:]
    batch=dict(input_ids=ids,labels=ids.clone(),attention_mask=torch.ones_like(ids))
    reference,_=chunked_qwen_answer_loss(model,batch)
    reference.backward()
    expected={name:p.grad.detach().clone() for name,p in model.named_parameters() if p.requires_grad}
    model.zero_grad(set_to_none=True)
    offload_frozen_input_embedding(base)
    candidate,_=chunked_qwen_answer_loss(model,batch)
    candidate.backward()
    assert torch.equal(reference,candidate)
    assert all(torch.equal(expected[name],p.grad) for name,p in model.named_parameters() if p.requires_grad)

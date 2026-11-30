"""Private immutable suite contracts and paired V4.7 quality decisions."""
from collections import Counter, defaultdict
import json
from math import comb, isfinite
from pathlib import Path
import subprocess

from scripts.neral_sft_corpus_pipeline import digest, normalize, structural
from scripts.neral_v47_data import jsonl
from scripts.neral_v47_pause import QUALITY_EXIT, publish_checkpoint, validate_checkpoint, write_json
from scripts.neral_v47_sources import sha_file

PARTITIONS=("dev25","dev_confirm","holdout")
INTERVAL=100
POLICY=dict(canary_net_total=3,canary_net_domain=2,loss_increase=.10,
            minimum_gain_loss=.05,minimum_domain_loss=.10,alpha=.05)


def partition_identities(files, train, *, verify_reference):
    if set(files)!=set(PARTITIONS):
        raise ValueError("Exactly Dev-25, confirmation development and holdout are required")
    blocked_ids=set()
    blocked_prompts=set()

    def fingerprint(row):
        prompt=" ".join(m["content"] for m in row["messages"] if m["role"]=="user")
        return {digest(normalize(prompt)),digest(structural(prompt))}

    for row in jsonl(train):
        blocked_ids.add(row["id"])
        blocked_prompts.update(fingerprint(row))
    identities={}
    for name in PARTITIONS:
        members=[]
        current_prompts=set()
        current_exact=set()
        for row in jsonl(files[name]):
            ids=row["id"]
            keys=fingerprint(row)
            prompt=" ".join(m["content"] for m in row["messages"] if m["role"]=="user")
            exact=digest(normalize(prompt))
            if ids in blocked_ids or blocked_prompts.intersection(keys) or exact in current_exact or not prompt:
                raise ValueError(f"Duplicate or exposed task ID: {ids}")
            if row.get("split")!=name or not row.get("domain") or not verify_reference(row):
                raise ValueError(f"Unverified reference in {name}: {ids}")
            blocked_ids.add(ids)
            current_prompts.update(keys)
            current_exact.add(exact)
            members.append(dict(id=ids,domain=row["domain"]))
        if (name=="dev25" and len(members)!=25) or (name=="dev_confirm" and len(members)<=25) or not members:
            raise ValueError(f"Insufficient suite size: {name}")
        identities[name]=dict(sha256=sha_file(files[name]),members=members)
        blocked_prompts.update(current_prompts)
    return identities


def read_frozen_plan(path, files, train):
    plan=json.loads(Path(path).read_bytes())
    if (plan["train_sha256"]!=sha_file(train) or plan["policy"]!=POLICY
            or set(plan["suites"])!=set(PARTITIONS)):
        raise ValueError("Frozen plan, data or policy mismatch")
    for name in PARTITIONS:
        if sha_file(files[name])!=plan["suites"][name]["sha256"]:
            raise ValueError(f"Sealed {name} bytes changed")
    return plan


def paired(members, reference, current):
    ids={x["id"] for x in members}
    if set(reference)!=ids or set(current)!=ids or any(type(x) is not bool for x in (*reference.values(),*current.values())):
        raise ValueError("Paired receipts must include verified booleans for every sealed ID")
    groups=defaultdict(list)
    for row in members:
        groups[row["domain"]].append(row["id"])
    groups["__overall__"]=sorted(ids)
    result={}
    for domain,keys in groups.items():
        wins=sum(current[i] and not reference[i] for i in keys)
        losses=sum(reference[i] and not current[i] for i in keys)
        discordant=wins+losses
        # One-sided paired binomial: deterioration was fixed as the hypothesis
        # before any generated responses were seen.
        p=sum(comb(discordant,i) for i in range(losses,discordant+1))/(2**discordant)
        result[domain]=dict(rows=len(keys),wins=wins,losses=losses,net_loss=losses-wins,p=p)
    return result


def quality_decision(plan, best, current, candidate_loss, request_confirmation):
    """The caller owns worker shutdown. Never reads the protected holdout."""
    suites=plan["suites"]
    canary=paired(suites["dev25"]["members"],best["dev25"],current["dev25"])
    losses=best["validation_loss"]
    if (set(candidate_loss)!=set(losses) or not losses
            or any(not isfinite(v) or v<0 for v in (*candidate_loss.values(),*losses.values()))):
        raise ValueError("Validation loss needs finite values for matching domains")
    loss_gate=any(candidate_loss[k]>max(losses[k]*(1+POLICY["loss_increase"]),losses[k]+.02) for k in losses)
    flagged=loss_gate or any(r["net_loss"] >= (
        POLICY["canary_net_total"] if n=="__overall__" else POLICY["canary_net_domain"]) for n,r in canary.items())
    if not flagged:
        return dict(action="continue",canary=canary,confirmed=False,best_checkpoint=best["checkpoint"])
    confirm=request_confirmation()
    larger=paired(suites["dev_confirm"]["members"],best["dev_confirm"],confirm)
    corrected_alpha=POLICY["alpha"]/len(larger)
    worse=[name for name,r in larger.items() if r["net_loss"]/r["rows"]>=(
        POLICY["minimum_gain_loss"] if name=="__overall__" else POLICY["minimum_domain_loss"])
        and r["p"]<=corrected_alpha]
    improve=larger["__overall__"]["net_loss"]<0 and not worse
    return dict(action="stop" if worse else "continue",canary=canary,confirmation=larger,
        confirmed=bool(worse),regressed_domains=sorted(worse),loss_gate=loss_gate,
        best_checkpoint=current["checkpoint"] if improve else best["checkpoint"],
        best_dev_confirm=confirm if improve else best["dev_confirm"])


def inference_receipt(argv, out, *, checkpoint_hash, suite_hash, timeout):
    out=Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    result=subprocess.run([*argv,"--out",str(out)],check=False,timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"Independent inference failed with code {result.returncode}")
    receipt=json.loads(out.read_bytes())
    if receipt["checkpoint_sha256"]!=checkpoint_hash or receipt["suite_sha256"]!=suite_hash:
        raise ValueError("Independent inference receipt identity mismatch")
    records=receipt["results"]
    if len({x["id"] for x in records})!=len(records) or any(type(x["correct"]) is not bool for x in records):
        raise ValueError("Invalid independent inference grades")
    return {x["id"]:x["correct"] for x in records}


def reviewer(plan_path, files, train, expected, best, argv_for, output, *, timeout=1800):
    """Return the supervisor's review callback, bound to real subprocess receipts."""
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    incumbent=dict(best)

    def review(checkpoint):
        validate_checkpoint(checkpoint,expected)
        plan=read_frozen_plan(plan_path,files,train)
        step=int(checkpoint.name.split("-")[-1])
        if step%INTERVAL:
            raise ValueError("Evaluation is not at a scheduled quality boundary")
        checkpoint_hash=sha_file(checkpoint/"pause_manifest.json")
        loss_file=checkpoint.parent/f"validation-loss-{step}.json"
        loss=json.loads(loss_file.read_bytes())
        if loss["step"]!=step or loss["checkpoint_manifest_sha256"]!=checkpoint_hash:
            raise ValueError("Domain losses are from a different checkpoint")

        def evaluate(name):
            if name not in ("dev25","dev_confirm"):
                raise ValueError("The holdout is not used for training decisions")
            suite=plan["suites"][name]
            return inference_receipt(argv_for(checkpoint,files[name],name),
                output/f"{name}-{step}.json", checkpoint_hash=checkpoint_hash,
                suite_hash=suite["sha256"],timeout=timeout)

        canary=evaluate("dev25")
        decision=quality_decision(plan,incumbent,dict(checkpoint=str(checkpoint),dev25=canary),
                                  loss["domains"],lambda:evaluate("dev_confirm"))
        write_json(output/f"decision-{step}.json",dict(decision,checkpoint=str(checkpoint),
                   validation_loss=loss["domains"],checkpoint_sha256=checkpoint_hash))
        if decision.get("best_checkpoint")==str(checkpoint) and "best_dev_confirm" in decision:
            incumbent.update(checkpoint=str(checkpoint),dev25=canary,dev_confirm=decision["best_dev_confirm"],
                             validation_loss=loss["domains"])
        return decision
    return review


def quality_callback(base, session, checkpoint_root, expected, domain_validation_loss):
    """Stop after a full 100-step checkpoint. The supervisor runs inference."""
    class Callback(base):
        ready=None

        def on_step_end(self,args,state,control,**kwargs):
            if state.global_step>0 and state.global_step%INTERVAL==0:
                control.should_save=True
                control.should_training_stop=True
            return control

        def on_save(self,args,state,control,**kwargs):
            step=state.global_step
            if step<=0 or step%INTERVAL:
                return control
            import torch

            # on_save runs after the completed optimizer boundary and checkpoint write.
            optimizer=kwargs.get("optimizer")
            if optimizer is None:
                raise RuntimeError("Quality evaluation requires the completed optimizer")
            optimizer.zero_grad(set_to_none=True)
            model=kwargs["model"]
            if any(parameter.is_cuda for parameter in model.parameters()):
                torch.cuda.empty_cache()
            losses=domain_validation_loss(model)
            if not losses or any(not isfinite(v) or v<0 for v in losses.values()):
                raise ValueError("Quality boundary requires valid domain losses")
            source=Path(args.output_dir)/f"checkpoint-{step}"
            target=Path(checkpoint_root)/source.name
            if not target.exists():
                target=publish_checkpoint(source,checkpoint_root,expected,step)
            validate_checkpoint(target,expected)
            write_json(target.parent/f"validation-loss-{step}.json",dict(step=step,
                checkpoint_manifest_sha256=sha_file(target/"pause_manifest.json"),domains=losses))
            self.ready=target
            session.emit("checkpoint",checkpoint_path=str(target),checkpoint_status="Quality checkpoint validated")
            return control
    return Callback()

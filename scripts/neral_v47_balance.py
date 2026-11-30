"""Deterministic one-pass indexing and Assistant-token mixing for V4.7."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3

from scripts.neral_sft_corpus_pipeline import normalize, digest
from scripts.neral_v47_data import jsonl
from scripts.neral_v47_sources import private_root, sha_file

WEIGHTS = dict(new=50, prior=20, general=20, correction=10)
SIZES = (5_000,10_000,25_000,50_000,100_000,250_000)


def group_for(row):
    """Assign once, with correction taking precedence over past provenance."""
    domain=row["domain"]
    source=row["provenance"]
    if domain=="self_correction":
        if not row.get("verification"):
            raise ValueError("Self-correction evidence missing")
        return "correction","verified_correction"
    if domain in ("dialogue","general_dialogue_anchor","general_knowledge","replay"):
        if domain=="replay":
            evidence=row.get("replay_evidence",{})
            response="\n".join(m["content"] for m in row["messages"] if m["role"]=="assistant")
            if (not evidence.get("model_id") or not evidence.get("run_id")
                    or evidence.get("response_sha256")!=digest(response)):
                raise ValueError("Model replay requires real model, run and answer evidence")
            return "general","model_replay"
        kind=source.get("kind") or source.get("source_provenance",{}).get("kind")
        return "general","synthetic_anchor" if kind in (
            "new_synthetic_assistant_authored","synthetic_dialogue") or domain=="general_dialogue_anchor" else "general"
    if source.get("source")=="NERAL V4.6" or source.get("group")=="previous_verified_training":
        return "prior","previous_verified_training"
    if domain in ("math","logic","code","reasoning"):
        return "new","new_skill"
    raise ValueError(f"Unrecognized training domain: {domain}")


def shifted_count(labels):
    return sum(label!=-100 for label in labels[1:])


def index_rows(db, rows, encoder, seed):
    db.execute("""CREATE TABLE eligible (
        id TEXT PRIMARY KEY, grp TEXT NOT NULL, kind TEXT NOT NULL, tokens INTEGER NOT NULL,
        priority TEXT NOT NULL, prompt_hash TEXT UNIQUE NOT NULL, payload TEXT NOT NULL)""")
    db.execute("CREATE INDEX eligible_group_order ON eligible(grp,priority,id)")
    duplicate_prompts=0
    for row in rows:
        if row.get("split")!="train":
            raise ValueError("The mixer accepts only screened training rows")
        group,kind=group_for(row)
        labels=encoder(row)["labels"]
        tokens=shifted_count(labels)
        if (len(labels)>1024 or not 0<tokens<len(labels)
                or tokens!=row["assistant_target_tokens"] or labels[0]!=-100):
            raise ValueError(f"Native target count or context mismatch: {row['id']}")
        prompt=" ".join(m["content"] for m in row["messages"] if m["role"]=="user")
        priority=digest(f"{seed}\0{row['id']}")
        prompt_hash=digest(normalize(prompt))
        existing=db.execute("SELECT id,prompt_hash FROM eligible WHERE id=? OR prompt_hash=?",
                            (row["id"],prompt_hash)).fetchall()
        if any(i==row["id"] and h!=prompt_hash for i,h in existing):
            raise ValueError(f"Conflicting training ID: {row['id']}")
        if existing:
            duplicate_prompts+=1
            continue
        db.execute("INSERT INTO eligible VALUES(?,?,?,?,?,?,?)",(row["id"],group,kind,tokens,priority,
            prompt_hash,json.dumps(row,ensure_ascii=False,sort_keys=True)))
    db.commit()
    return duplicate_prompts


def mix(db, count, stream, *, tolerance_percentage_points=1.0, required_ids=()):
    """Stream deficit-weighted selections. A partial mix is never marked ready."""
    if count<1:
        raise ValueError("Positive requested sample count required")
    inventory={group:dict(rows=0,tokens=0) for group in WEIGHTS}
    for g,n,t in db.execute("SELECT grp,COUNT(*),SUM(tokens) FROM eligible GROUP BY grp"):
        inventory[g]=dict(rows=n,tokens=t)
    inventory_total=sum(record["tokens"] for record in inventory.values())
    inventory_shares={g:100*record["tokens"]/inventory_total if inventory_total else 0
                      for g,record in inventory.items()}
    amounts=Counter()
    examples=Counter()
    kinds=Counter()
    required=set(required_ids)
    if len(required)>count:
        raise ValueError("Pinned inventory exceeds the requested dataset size")
    retained=[]
    for row_id in sorted(required):
        item=db.execute("SELECT grp,kind,tokens,payload FROM eligible WHERE id=?",(row_id,)).fetchone()
        if item is None:
            raise ValueError(f"Missing pinned training row: {row_id}")
        retained.append(item)
    cursors={g:iter(db.execute("SELECT id,kind,tokens,payload FROM eligible WHERE grp=? ORDER BY priority,id",(g,)))
             for g in WEIGHTS}
    def take(cursor):
        return next((item[1:] for item in cursor if item[0] not in required),None)

    heads={g:item for g,c in cursors.items() if (item:=take(c)) is not None}
    # Leave an unbalanced complement in the separate intake database.
    # Once a group runs out, continue only while the missing group still has
    # enough token mass to cover the target up to the declared tolerance.
    total=0

    def append(group,kind,tokens,payload):
        row=json.loads(payload)
        row["token_balance_group"]=group
        row["token_balance_kind"]=kind
        stream.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+"\n")
        amounts[group]+=tokens
        examples[group]+=1
        kinds[kind]+=1

    for group,kind,tokens,payload in retained:
        append(group,kind,tokens,payload)
        total+=tokens
    while heads and sum(examples.values())<count:
        group=min(heads,key=lambda g:(amounts[g]*100/WEIGHTS[g],g))
        kind,tokens,payload=heads[group]
        new_total=total+tokens
        unavailable=[g for g in WEIGHTS if g not in heads]
        if any(100*amounts[g]/new_total<WEIGHTS[g]-tolerance_percentage_points for g in unavailable):
            break
        append(group,kind,tokens,payload)
        total=new_total
        replacement=take(cursors[group])
        if replacement is None:
            del heads[group]
        else:
            heads[group]=replacement
    shares={g:100*amounts[g]/total if total else 0 for g in WEIGHTS}
    delta={g:shares[g]-WEIGHTS[g] for g in WEIGHTS}
    accepted=sum(examples.values())
    return dict(requested_rows=count,selected_rows=accepted,token_inventory=inventory,
        inventory_shares_percent=inventory_shares,
        inventory_delta_percentage_points={g:inventory_shares[g]-WEIGHTS[g] for g in WEIGHTS},
        missing_groups=[g for g in WEIGHTS if not inventory[g]["rows"]],shares_percent=shares,
        target_percent=WEIGHTS,delta_percentage_points=delta,tolerance_percentage_points=tolerance_percentage_points,
        assistant_tokens=total,selected_tokens_by_group=dict(amounts),pinned_rows=len(retained),rows_by_group=dict(examples),selected_kinds=dict(kinds),
        training_ready=accepted==count and all(abs(x)<=tolerance_percentage_points for x in delta.values()))


def main():
    from transformers import AutoTokenizer
    from scripts.neral_qlora_sft_profile import encode_assistant_turns

    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("data","manifest"):
        parser.add_argument("--"+name,type=Path,required=True,action="append")
    for name in ("checkpoint","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--count",type=int,choices=SIZES,default=5000)
    parser.add_argument("--seed",type=int,default=47050)
    parser.add_argument("--pin-screened-sha256")
    parser.add_argument("--tolerance-pp",type=float,default=1.0,choices=(1.0,2.0))
    args=parser.parse_args()
    if not args.out.resolve().is_relative_to(private_root()) or args.out.is_symlink():
        raise ValueError("Token balance output must stay private")
    if len(args.data)!=len(args.manifest):
        raise ValueError("Each input needs its matching intake manifest")
    inputs=[]
    for path,receipt in zip(args.data,args.manifest,strict=True):
        manifest=json.loads(receipt.read_bytes())
        data_sha=sha_file(path)
        if data_sha!=manifest["sha256"]:
            raise ValueError("Screened data changed")
        inputs.append((data_sha,path,manifest))
    inputs.sort(key=lambda item:(item[0]!=args.pin_screened_sha256,item[0]))
    required=[]
    if args.pin_screened_sha256:
        if inputs[0][0]!=args.pin_screened_sha256:
            raise ValueError("Pinned screened data SHA-256 is not among the verified inputs")
        required=[row["id"] for row in jsonl(inputs[0][1])]
    tokenizer=AutoTokenizer.from_pretrained(args.checkpoint,local_files_only=True,trust_remote_code=False)
    args.out.mkdir(exist_ok=False)
    db=sqlite3.connect(args.out/"balance.sqlite3")
    with db:
        rows=(row for source_hash,path,_ in inputs for row in jsonl(path)
              if not args.pin_screened_sha256 or source_hash==args.pin_screened_sha256 or group_for(row)[0]!="new")
        duplicates=index_rows(db,rows,lambda row:encode_assistant_turns([row],tokenizer,max_seq_length=1024)[0],args.seed)
        temporary=args.out/"mix.pending"
        with temporary.open("x",encoding="utf-8",newline="\n") as stream:
            result=mix(db,args.count,stream,tolerance_percentage_points=args.tolerance_pp,required_ids=required)
        result["balance_ready"]=result["training_ready"]
        result["training_ready"]=False
        result["release_status"]="requires_final_contamination_and_owner_signoff"
        filename="train-balanced.jsonl" if result["balance_ready"] else "balance-preview.jsonl"
        temporary.rename(args.out/filename)
        gaps={json.dumps(item,sort_keys=True) for _,_,manifest in inputs
              for item in manifest.get("missing_public_sources",[])}
        result.update(data_sha256=[sha for sha,_,_ in inputs],selection_sha256=sha_file(args.out/filename),seed=args.seed,
                      duplicate_prompts_skipped=duplicates,
                      input_screening_status=[manifest.get("status") for _,_,manifest in inputs],
                      missing_public_sources=[json.loads(item) for item in sorted(gaps)])
        (args.out/"balance-report.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    db.close()
    print(json.dumps({k:v for k,v in result.items() if k!="missing_public_sources"}),flush=True)


if __name__=="__main__":
    main()

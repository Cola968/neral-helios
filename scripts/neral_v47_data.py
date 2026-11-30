"""CPU intake with durable per-row decisions and explicit V4.7 quotas."""
import argparse
import ast
from collections import Counter
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
import random
import re
import sqlite3
import statistics

from scripts.neral_sft_corpus_pipeline import digest, load_protected_index, normalize, shingles, structural
from scripts.neral_v47_sources import SOURCES, private_root, sha_file

TARGET = dict(math=1500, logic=1250, code=1000, self_correction=500, dialogue=750)
V46_SHA = "d72aabb336c63291f85e9102a0b670b6c5f9c890eb3b91d86fc33900eec8f679"
EVAL54_SHA = "c4e2add48cd4aef08c87830624f7b7172c0000248ab131e4f116a2d01f11caf7"


def jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def cached_rows(path):
    import pyarrow.parquet as pq
    if path.suffix == ".parquet":
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
            yield from batch.to_pylist()
    else:
        yield from jsonl(path)


def user_texts(row):
    prompts = [m["content"] for m in row["messages"] if m["role"]=="user"]
    return {*prompts," ".join(prompts)}


def public_index(path, holdouts):
    result=load_protected_index(path)
    for dataset in holdouts:
        for row in jsonl(dataset):
            for text in user_texts(row):
                result["protected_exact"].add(digest(normalize(text)))
                result["protected_structural"].add(digest(structural(text)))
                result["protected_shingles"].update(shingles(text))
    return result


def as_fraction(text):
    value=str(text).strip().strip("$").strip()
    value=re.sub(r"\\(?:dfrac|tfrac|frac)\{([+-]?\d+)\}\{(\d+)\}",r"\1/\2",value)
    value=value.replace(r"\,","").replace(" ","")
    if not re.fullmatch(r"[+-]?\d{1,30}(?:[./]\d{1,30})?",value):
        raise ValueError("unsupported exact answer")
    return Fraction(value)


def final_box(text):
    p=text.rfind(r"\boxed{")
    if p<0 or len(text)-p>240:
        raise ValueError("missing explicit terminal box")
    start=p+len(r"\boxed{")
    level=1
    for i in range(start,len(text)):
        level+=(text[i]=="{")-(text[i]=="}")
        if level==0:
            return text[start:i]
    raise ValueError("unclosed box")


def math_row(slot, raw):
    if slot==0:
        if not isinstance(raw.get("finish_reasons"),list):
            return None,"missing_finish_reason"
        candidates=[text for text,correct,complete,reason in zip(raw["generations"],raw["correctness_math_verify"],
            raw["is_reasoning_complete"],raw["finish_reasons"]) if correct is True and complete is True and reason=="stop"]
        candidates.sort(key=len)
        gold=raw["answer"]
    else:
        candidates=[raw["generated_solution"]]
        gold=raw["expected_answer"]
    if not candidates:
        return None,"no_complete_correct_generation"
    for answer in candidates:
        if not isinstance(answer,str) or not answer.strip() or answer.count("<think>")>answer.count("</think>"):
            continue
        try:
            if as_fraction(final_box(answer))==as_fraction(gold):
                return dict(domain="math",messages=[dict(role="user",content=raw["problem"]),
                    dict(role="assistant",content=answer)],language="en",
                    verification="independent exact rational final-value comparison; reasoning text retained"),None
        except (ValueError,ZeroDivisionError):
            pass
    return None,"final_answer_unverified"


def dialogue_row(raw, parents):
    parent=parents.get(raw.get("parent_id"))
    if (parent is None or parent.get("parent_id") is not None or parent["role"]!="prompter"
            or raw.get("rank")!=0 or raw["role"]!="assistant" or raw["lang"] not in ("de","en")
            or parent["lang"]!=raw["lang"]):
        return None,"not_first_rank_reviewed_root_pair"
    for row in (parent,raw):
        if row.get("deleted") or row.get("synthetic") or row.get("review_result") is not True or row["review_count"]<2:
            return None,"review_or_provenance_missing"
        labels={key: (value,count) for key,value,count in zip(
            row["labels"]["name"],row["labels"]["value"],row["labels"]["count"])}
        if any(labels.get(k,(1,0))[0]!=0 or labels.get(k,(1,0))[1]<2 for k in
                ("pii","spam","toxicity","not_appropriate","lang_mismatch")):
            return None,"safety_labels_failed_or_missing"
        if labels.get("quality",(0,0))[0] < .8:
            return None,"community_quality_below_threshold"
        if row is raw and (labels.get("helpfulness",(0,0))[0] < .8 or labels.get("fails_task",(1,0))[0]!=0):
            return None,"community_helpfulness_below_threshold"
    prompt=parent["text"]
    if not re.match(r"(?i)^(?:please )?(write|draft|rephrase|schreibe|formuliere|verfasse)\b",prompt.strip()):
        return None,"requires_independent_factual_or_topic_review"
    if not re.search(r"(?i)\b(poem|story|invitation|thank.you|gedicht|geschichte|einladung|danksagung)\b",prompt):
        return None,"requires_independent_factual_or_topic_review"
    return dict(domain="dialogue",language=raw["lang"],messages=[dict(role="user",content=prompt),
        dict(role="assistant",content=raw["text"])],
        verification="source community reviewed, rank 0, narrow writing subset; independent language review pending"),None


def generated_logic(limit=240):
    import z3
    rng=random.Random(47123)
    names=("Ada","Ben","Cora","Davi","Ema","Finn")
    all_orders=[dict(zip(names,p)) for p in itertools.permutations(range(1,7))]
    seen=set()
    for attempt in range(limit*24):
        answer=rng.choice(all_orders)
        remaining=all_orders
        rules=[]
        choices=[]
        for a,b in itertools.permutations(names,2):
            if answer[a]<answer[b]:
                choices.append(("before",a,b,0))
            if answer[a]+2==answer[b]:
                choices.append(("gap2",a,b,0))
            if abs(answer[a]-answer[b])>1 and a<b:
                choices.append(("apart",a,b,0))
        choices.extend(("slot",a,"",answer[a]) for a in names if answer[a] in (2,5))

        def rule(kind,a,b,v,x):
            if kind=="before": return x[a]<x[b]
            if kind=="gap2": return x[a]+2==x[b]
            if kind=="apart":
                return (abs(x[a]-x[b])>1 if isinstance(x[a],int)
                        else z3.Abs(x[a]-x[b])>1)
            return x[a]==v

        rng.shuffle(choices)
        for item in choices:
            narrowed=[x for x in remaining if rule(*item,x)]
            if len(narrowed)<len(remaining):
                rules.append(item)
                remaining=narrowed
            if len(remaining)==1:
                break
        # Separate constraint patterns, with at least three kinds of clue.
        sig=tuple(sorted((k,answer[a],answer[b] if b else v) for k,a,b,v in rules))
        if len(remaining)!=1 or len({r[0] for r in rules})<3 or sig in seen:
            continue
        seen.add(sig)
        x={n:z3.Int(n) for n in names}
        s=z3.Solver()
        s.add(z3.Distinct(*x.values()),*(z3.And(x[n]>=1,x[n]<=6) for n in names))
        s.add(*(rule(*item,x) for item in rules))
        if s.check()!=z3.sat:
            raise RuntimeError("Logic enumeration disagreement")
        s.add(z3.Or(*(x[n]!=answer[n] for n in names)))
        if s.check()!=z3.unsat:
            raise RuntimeError("Logic uniqueness disagreement")
        def clause(item):
            kind,a,b,v=item
            if kind=="before":return f"{a} goes earlier than {b}."
            if kind=="gap2":return f"{b} goes exactly two positions after {a}."
            if kind=="apart":return f"{a} and {b} cannot be adjacent."
            return f"{a} is in slot {v}."
        order=" > ".join(sorted(names,key=answer.get))
        question=("Assign Ada, Ben, Cora, Davi, Ema and Finn to slots 1 through 6, one person per slot. "
                  +" ".join(map(clause,rules))+" Give the only possible order from first to last.")
        yield str(attempt),dict(domain="logic",language="en",messages=[dict(role="user",content=question),
            dict(role="assistant",content=order)],verification="unique model by Z3 and independent permutation enumeration")
        if len(seen)>=limit:
            return


def ingest(args):
    from transformers import AutoTokenizer
    from scripts.neral_qlora_sft_profile import encode_assistant_turns
    from scripts.neral_v46_eval import direct_docker, image_id

    root=private_root()
    root.mkdir(parents=True,exist_ok=True)
    if sha_file(args.v46)!=V46_SHA or sha_file(args.eval54)!=EVAL54_SHA:
        raise ValueError("Protected source bindings changed")
    inputs=[args.index,args.v46,args.eval54,*args.prior]
    binding=dict(inputs={str(path):sha_file(path) for path in inputs},pipeline_sha256=sha_file(__file__),
                 tokenizer={n:sha_file(args.checkpoint/n) for n in ("tokenizer.json","tokenizer_config.json","chat_template.jinja")})
    index=public_index(args.index,[args.eval54,*args.prior])
    tokenizer=AutoTokenizer.from_pretrained(args.checkpoint,local_files_only=True,trust_remote_code=False)
    database=root/"intake.sqlite3"
    db=sqlite3.connect(database)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=FULL")
    db.executescript("""CREATE TABLE IF NOT EXISTS config(key TEXT PRIMARY KEY,value TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS decisions(source TEXT NOT NULL, rowid_text TEXT NOT NULL, reason TEXT NOT NULL,
        domain TEXT, prompt_hash TEXT UNIQUE, data TEXT, PRIMARY KEY(source,rowid_text));""")
    old=db.execute("SELECT value FROM config WHERE key='binding'").fetchone()
    expected=json.dumps(binding,sort_keys=True)
    if old and old[0]!=expected:
        raise ValueError("Persistent intake inputs or validator changed")
    db.execute("INSERT OR IGNORE INTO config VALUES('binding',?)",(expected,))
    db.commit()
    counts=Counter(dict(db.execute("SELECT domain,COUNT(*) FROM decisions WHERE reason='accepted' GROUP BY domain")))

    def submit(source,key,row,reason,meta):
        if db.execute("SELECT 1 FROM decisions WHERE source=? AND rowid_text=?",(source,key)).fetchone():
            return
        h=None
        domain=None
        if row is not None:
            domain=row["domain"]
            prompt=" ".join(m["content"] for m in row["messages"] if m["role"]=="user")
            h=digest(normalize(prompt))
            if counts[domain]>=TARGET[domain]:
                reason="quota_filled"
            elif db.execute("SELECT 1 FROM decisions WHERE prompt_hash=?",(h,)).fetchone():
                reason="duplicate_prompt"
            else:
                for item in user_texts(row):
                    g=shingles(item)
                    if (digest(normalize(item)) in index["protected_exact"]
                            or digest(structural(item)) in index["protected_structural"]
                            or g and len(g & index["protected_shingles"])/len(g)>=.65):
                        reason="protected_overlap"
                        break
            if not reason:
                try:
                    row.update(id=f"v47-{digest(source+'|'+key)[:20]}",split="train",provenance=meta)
                    encoded=encode_assistant_turns([row],tokenizer,max_seq_length=1024)[0]
                    row["sequence_tokens"]=len(encoded["input_ids"])
                    row["assistant_target_tokens"]=encoded["assistant_target_tokens"]
                except (ValueError,RuntimeError) as exc:
                    reason="over_1024_no_truncation" if "exceeds" in str(exc) else "native_mask_failed"
            if not reason:
                counts[domain]+=1
        db.execute("INSERT INTO decisions VALUES(?,?,?,?,?,?)",(source,key,reason or "accepted",domain,
            h if not reason else None,json.dumps(row,ensure_ascii=False) if not reason else None))
        db.commit()

    def scanned(name):
        totals=dict(db.execute("SELECT reason,COUNT(*) FROM decisions WHERE source=? GROUP BY reason",(name,)))
        print(json.dumps(dict(source=name,checked=sum(totals.values()),decisions=totals,accepted_by_domain=dict(counts))),flush=True)

    v46_rows=list(jsonl(args.v46))
    build_file=args.v46.with_name("build_repair.py")
    code_spec=next(ast.literal_eval(n.value) for n in ast.parse(build_file.read_text(encoding="utf-8")).body
        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="CODE" for t in n.targets))
    vectors={n:tests for n,_,_,tests in code_spec}
    image=image_id()
    for row in v46_rows:
        source_id=row["id"]
        domain=row["domain"]
        if db.execute("SELECT 1 FROM decisions WHERE source='neral-v46' AND rowid_text=?",(source_id,)).fetchone():
            continue
        old=dict(row["provenance"])
        meta=dict(source="NERAL V4.6",revision=V46_SHA,license="project-generated",source_id=source_id,
                  source_provenance=old)
        row["language"]=old.get("language","EN" if old.get("family") in ("english","english_multi") else "DE").lower()
        if domain=="code":
            name=old["family"]
            candidate=re.fullmatch(r"```python\n(.*?)```",row["messages"][-1]["content"].strip(),re.S)
            if not candidate or name not in vectors:
                submit("neral-v46",source_id,None,"missing_standalone_tests",meta)
                continue
            ast.parse(candidate[1])
            if not direct_docker(candidate[1],dict(family=name,hidden_tests=vectors[name]),image):
                submit("neral-v46",source_id,None,"strict_docker_tests_failed",meta)
                continue
            row["verification"]="Python AST and four independent authored vectors in offline Docker"
        elif domain in ("math","self_correction"):
            row["verification"]="reused verified V4.6 row bound to original data hash and original certificate"
        else:
            submit("neral-v46",source_id,None,"requires_new_z3_or_dialogue_review",meta)
            continue
        submit("neral-v46",source_id,row,None,meta)
    scanned("neral-v46")
    name="local-z3-47123"
    for key,row in generated_logic():
        submit(name,key,row,None,dict(source=name,revision=binding["pipeline_sha256"],license="project-generated",source_id=key,seed=47123))
    scanned(name)

    receipts=[]
    for slot,(name,revision,license_name,filename) in enumerate(SOURCES):
        receipt_path=root/f"source-{slot}.json"
        if not receipt_path.exists():
            print(f"{name}: cached file unavailable",flush=True)
            continue
        receipt=json.loads(receipt_path.read_bytes())
        path=Path(receipt["path"])
        if (receipt["revision"]!=revision or receipt["filename"]!=filename or receipt["license"]!=license_name
                or not path.resolve().is_relative_to(root/"shards") or sha_file(path)!=receipt["sha256"]):
            raise ValueError(f"Cache identity mismatch: {name}")
        receipts.append({k:v for k,v in receipt.items() if k!="path"})
        parents={o["message_id"]:o for o in cached_rows(path) if o["lang"] in ("de","en")
                 and o["role"]=="prompter" and o["parent_id"] is None} if slot==4 else {}
        for i,raw in enumerate(cached_rows(path)):
            if i>=args.scan_limit and slot!=4:
                break
            key=f"{revision}:{filename}:{i}"
            if db.execute("SELECT 1 FROM decisions WHERE source=? AND rowid_text=?",(name,key)).fetchone():
                continue
            if slot in (0,1):
                row,reason=math_row(slot,raw)
            elif slot==4:
                row,reason=dialogue_row(raw,parents)
                if row:
                    reason="local_dialogue_review_pending"
            else:
                # These particular shards do not supply independently runnable
                # oracles tied to the solution. No blanket code verification.
                row,reason=None,"no_independent_tests_or_upstream_license_mapping"
            submit(name,key,row,reason,dict(source=name,revision=revision,license=license_name,
                source_id=key,shard_sha256=receipt["sha256"],url=f"${NERAL_PRIVATE_PATH}"))
            if (i+1)%2000==0:
                scanned(name)
        scanned(name)
    rows=[json.loads(row[0]) for row in db.execute("SELECT data FROM decisions WHERE reason='accepted' ORDER BY source,rowid_text")]
    output=root/args.output
    output.mkdir(exist_ok=False)
    dataset=output/("train-5000.jsonl" if dict(counts)==TARGET else "screened-partial.jsonl")
    dataset.write_bytes("".join(json.dumps(row,ensure_ascii=False,sort_keys=True)+"\n" for row in rows).encode())
    lengths=sorted(row["sequence_tokens"] for row in rows)
    manifest=dict(status="candidate_requires_data_review" if dict(counts)==TARGET else "partial_not_training_ready",
        sha256=sha_file(dataset),rows=len(rows),targets=TARGET,counts=dict(counts),
        token_stats=dict(total=sum(lengths),assistant=sum(r["assistant_target_tokens"] for r in rows),
            median=statistics.median(lengths) if lengths else None,p95=lengths[math.ceil(.95*len(lengths))-1] if lengths else None,
            maximum=max(lengths,default=0)),language_counts=dict(Counter(r["language"] for r in rows)),bindings=binding,
        protected_index_complete=index["coverage_complete"],missing_public_sources=index["missing_public_sources"],
        sources=receipts,rejections=dict(db.execute("SELECT reason,COUNT(*) FROM decisions WHERE reason!='accepted' GROUP BY reason")),
        docker_image=image)
    (output/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in manifest.items() if k not in ("sources","bindings","missing_public_sources")}),flush=True)
    db.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("index","v46","eval54","checkpoint"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--prior",type=Path,action="append",default=[])
    parser.add_argument("--scan-limit",type=int,default=10000)
    parser.add_argument("--output",default="candidate-v1")
    args=parser.parse_args()
    if not re.fullmatch(r"[a-z0-9-]+",args.output) or args.scan_limit<1:
        raise ValueError("Invalid output folder or scan limit")
    ingest(args)


if __name__=="__main__":
    main()

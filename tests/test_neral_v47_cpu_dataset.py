import json
import random
from hashlib import sha256

import pytest

from scripts.neral_sft_corpus_pipeline import digest,normalize,shingles
from scripts.neral_v47_intake import screen
from scripts.neral_v47_luna import main as luna_main, read_grade_file
from scripts.neral_v47_repair_synthesis import arithmetic,code_repair,logic,vector_paths


def test_local_jsonl_luna_cli_matches_pinned_manifest(tmp_path, monkeypatch):
    root=tmp_path/"NERAL-private"/"v47-sft"
    root.mkdir(parents=True)
    monkeypatch.setenv("LOCALAPPDATA",str(tmp_path))
    suite=root/"suite.jsonl"
    members=[dict(id=f"x{i}",discipline=f"d{i%10}") for i in range(500)]
    suite.write_text("".join(json.dumps(row)+"\n" for row in members),encoding="utf-8")
    meta=dict(suite_sha256=sha256(suite.read_bytes()).hexdigest(),
              grader_sha256="b"*64,settings={"enable_thinking":False})
    (root/"manifest.json").write_text(json.dumps(dict(meta,members=members)),encoding="utf-8")
    for label,model,miss in (("baseline","c",0),("neral","d",25)):
        rows=[dict(meta,type="metadata",model_sha256=model*64)]
        rows.extend(dict(id=row["id"],correct=i>=miss) for i,row in enumerate(members))
        (root/f"{label}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf-8")
    report=root/"report.json"
    monkeypatch.setattr("sys.argv",["luna","gate","--suite-path",str(suite),
        "--baseline",str(root/"baseline.jsonl"),"--neral-system",str(root/"neral.jsonl"),"--out",str(report)])
    luna_main()
    result=json.loads(report.read_bytes())
    assert result["veto"] and result["overall"]["delta_pp"]==-5
    assert len(result["disciplines"])==10


def test_thinking_jsonl_with_separate_arms_rejects_mixed_metadata(tmp_path):
    path=tmp_path/"thinking.jsonl"
    rows=[]
    for mode in ("off","on"):
        rows.extend([dict(arm=mode,type="metadata",suite_sha256="a"*64,grader_sha256="b"*64,
            settings={"enable_thinking":mode=="on"},model_sha256="c"*64,case_seeds={"id":1}),
            dict(arm=mode,id="id",correct=True)])
    def write():
        path.write_text("".join(json.dumps(row)+"\n" for row in rows),encoding="utf-8")
    write()
    assert set(read_grade_file(path,thinking=True))=={"off","on"}
    rows.append(dict(arm="on",id="other",correct=False,model_sha256="e"*64))
    write()
    with pytest.raises(ValueError,match="Conflicting"):
        read_grade_file(path,thinking=True)


def test_hash_only_contiguous_ten_gram_is_excluded_despite_low_global_ratio():
    phrase="This carefully chosen sequence contains ten individually distinct words today"
    surrounding=" ".join(f"context{i}" for i in range(30))
    row=dict(messages=[dict(role="user",content=phrase+" "+surrounding)])
    index=dict(protected_exact=set(),protected_structural=set(),protected_shingles=shingles(phrase))
    seen={"exact":set(),"shape":set()}
    assert screen(row,index,seen)=="protected_possible_10gram"
    seen["exact"].add(digest(normalize(row["messages"][0]["content"])))
    assert screen(row,index,seen)=="internal_exact_or_shape"


@pytest.mark.parametrize("maker", [arithmetic,logic,code_repair])
def test_repair_verifier_rejects_initial_and_checks_actual_correction(maker):
    rng=random.Random(470627)
    for path in vector_paths(rng):
        if case:=maker(rng,path):
            _,_,_,feedback,answer,evidence=case
            assert evidence["initial"]!=evidence["verified_answer"]
            assert feedback and answer
            return
    pytest.fail("No independently verified repair generated")

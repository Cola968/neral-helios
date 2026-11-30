import io
import sqlite3
import json

import pytest

from scripts.neral_v47_balance import mix
from scripts.neral_v47_luna import evaluate_receipts, exact_two_sided, thinking_comparison, thinking_plan


def luna_fixture():
    suite="a"*64
    manifest=dict(suite_sha256=suite, grader_sha256="b"*64,
                  settings=dict(do_sample=False,enable_thinking=False),
                  members=[dict(id=f"q{i}",discipline=f"d{i%10}") for i in range(500)])
    def receipt(model, failures=0, settings=manifest["settings"], **extra):
        return dict(suite_sha256=suite,grader_sha256=manifest["grader_sha256"],settings=settings,
                    model_sha256=model*64,results=[dict(id=f"q{i}",correct=i>=failures) for i in range(500)],
                    **extra)
    return suite,manifest,receipt


def test_luna_veto_is_inclusive_and_reports_two_sided_probability():
    suite,manifest,receipt=luna_fixture()
    assert exact_two_sided(0,6)==1/32
    assert exact_two_sided(2,2)==1
    result=evaluate_receipts(manifest,suite,receipt("c"),receipt("d",25))
    assert result["overall"]["delta_pp"]==-5
    assert result["veto"] and len(result["disciplines"])==10
    assert not evaluate_receipts(manifest,suite,receipt("c"),receipt("d",24))["veto"]
    invalid=receipt("d")
    invalid["results"][499]=invalid["results"][0]
    with pytest.raises(ValueError,match="exactly one"):
        evaluate_receipts(manifest,suite,receipt("c"),invalid)


def test_thinking_pre_post_aligned_comparison():
    suite,manifest,receipt=luna_fixture()
    plan=thinking_plan(manifest,suite,max_new_tokens=300,context_limit=1024,seed=47)
    def run(model,off,on):
        return {mode:receipt(model, failures, plan["arms"][mode],case_seeds=plan["case_seeds"])
                for mode,failures in (("off",off),("on",on))}
    before,after=run("c",50,45),run("d",50,40)
    result=thinking_comparison(manifest,plan,before,after)
    assert result["thinking_effect_change_pp"]==1
    assert len(plan["counterbalance"]["off_first"])==250
    after["on"]["settings"]=plan["arms"]["off"]
    with pytest.raises(ValueError,match="settings"):
        thinking_comparison(manifest,plan,before,after)


def test_pinned_rows_retained_even_if_current_mix_is_incomplete():
    db=sqlite3.connect(":memory:")
    db.execute("CREATE TABLE eligible(id,grp,kind,tokens,priority,prompt_hash,payload)")
    db.execute("INSERT INTO eligible VALUES('kept','new','new_skill',20,'a','b','{\"id\":\"kept\"}')")
    stream=io.StringIO()
    report=mix(db,5,stream,required_ids=("kept",),tolerance_percentage_points=2)
    assert json.loads(stream.getvalue())["id"]=="kept"
    assert report["selected_tokens_by_group"]=={"new":20}
    assert report["pinned_rows"]==1 and not report["training_ready"]
    with pytest.raises(ValueError,match="Missing pinned"):
        mix(db,5,io.StringIO(),required_ids=("missing",))

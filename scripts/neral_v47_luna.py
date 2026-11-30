"""Score sealed Luna receipts and a pre/post Thinking A/B without touching prompts."""

import argparse
import hashlib
import json
from collections import Counter
from fractions import Fraction
from math import comb
from pathlib import Path

from scripts.neral_v47_sources import private_root, sha_file

CONTRACT = "neral-luna-500-paired-v1"


def read_json(path):
    return json.loads(Path(path).read_bytes())


def read_grade_file(path, *, thinking=False):
    if Path(path).suffix.lower()!=".jsonl":
        return read_json(path)
    metadata_fields=("suite_sha256","grader_sha256","settings","model_sha256")
    if thinking:
        metadata_fields+=("case_seeds",)
    arms={}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row=json.loads(line)
            mode=row.get("arm") if thinking else "paired"
            if thinking and mode not in ("off","on"):
                raise ValueError("Thinking grades require arm=off or arm=on")
            is_metadata=row.get("type")=="metadata"
            arm=arms.get(mode)
            if arm is None:
                if any(key not in row for key in metadata_fields):
                    raise ValueError("JSONL grades require pinned receipt metadata before scores")
                arm={key:row[key] for key in metadata_fields}
                arm["results"]=[]
                arms[mode]=arm
            elif is_metadata or any(key in row and row[key]!=arm[key] for key in metadata_fields):
                raise ValueError("Conflicting JSONL receipt metadata")
            if not is_metadata:
                arm["results"].append({"id":row["id"], "correct":row["correct"]})
    if set(arms)!=({"off","on"} if thinking else {"paired"}):
        raise ValueError("JSONL grade arms are missing")
    return arms if thinking else arms["paired"]


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")


def suite_members(manifest, suite_sha):
    members = manifest["members"]
    ids = [item["id"] for item in members]
    disciplines = Counter(item["discipline"] for item in members)
    if (manifest["suite_sha256"] != suite_sha or len(ids) != 500 or len(set(ids)) != 500
            or len(disciplines) != 10 or any(not isinstance(v, str) or not v.strip()
                                             for v in (*ids, *disciplines))):
        raise ValueError("Luna requires the pinned suite and 500 unique IDs in ten disciplines")
    return members


def grades(receipt, ids, suite_sha, grader_sha, settings):
    if (receipt["suite_sha256"] != suite_sha or receipt["grader_sha256"] != grader_sha
            or receipt["settings"] != settings or not valid_sha(receipt["model_sha256"])):
        raise ValueError("Receipt suite, grader, model or run settings do not match")
    values = {}
    for record in receipt["results"]:
        if record["id"] in values or type(record["correct"]) is not bool:
            raise ValueError("Each case requires exactly one boolean grade")
        values[record["id"]] = record["correct"]
    if values.keys() != set(ids):
        raise ValueError("Incomplete or unexpected Luna case IDs")
    return values


def exact_two_sided(wins, losses):
    n = wins + losses
    return min(Fraction(1), Fraction(2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)), 2**n))


def paired_counts(ids, old, new):
    wins = sum(new[key] and not old[key] for key in ids)
    losses = sum(old[key] and not new[key] for key in ids)
    delta = Fraction(100 * (wins - losses), len(ids))
    return dict(rows=len(ids), reference_correct=sum(old[key] for key in ids),
                candidate_correct=sum(new[key] for key in ids), wins=wins, losses=losses,
                delta_pp=float(delta), mcnemar_exact_two_sided_p=float(exact_two_sided(wins, losses)))


def evaluate(members, old, new):
    overall = paired_counts([item["id"] for item in members], old, new)
    disciplines = sorted({item["discipline"] for item in members})
    return dict(overall=overall, veto=100 * (overall["losses"] - overall["wins"]) >= 5 * overall["rows"],
                veto_threshold_pp=-5, disciplines={
                    name: paired_counts([item["id"] for item in members if item["discipline"] == name], old, new)
                    for name in disciplines})


def evaluate_receipts(manifest, suite_sha, reference, candidate):
    members = suite_members(manifest, suite_sha)
    ids = [m["id"] for m in members]
    settings = manifest["settings"]
    grader_sha = manifest["grader_sha256"]
    if not valid_sha(grader_sha):
        raise ValueError("The reference grader must be pinned")
    old = grades(reference, ids, suite_sha, grader_sha, settings)
    new = grades(candidate, ids, suite_sha, grader_sha, settings)
    if reference["model_sha256"] == candidate["model_sha256"]:
        raise ValueError("Reference and candidate must be distinct pinned model states")
    return dict(contract=CONTRACT, suite_sha256=suite_sha, grader_sha256=grader_sha,
                reference_model_sha256=reference["model_sha256"], candidate_model_sha256=candidate["model_sha256"],
                **evaluate(members, old, new))


def thinking_plan(manifest, suite_sha, *, max_new_tokens, context_limit, seed):
    members = suite_members(manifest, suite_sha)
    if not 0 < max_new_tokens < context_limit:
        raise ValueError("The shared generation cap must fit the context")
    seeds = {m["id"]: int.from_bytes(hashlib.sha256(f"{seed}:{m['id']}".encode()).digest()[:4], "big")
             for m in members}
    order = sorted(seeds, key=lambda key: (seeds[key], key))
    settings = dict(manifest["settings"], max_new_tokens=max_new_tokens, context_limit=context_limit)
    return dict(contract="neral-v47-thinking-pre-post-v1", suite_sha256=suite_sha,
                grader_sha256=manifest["grader_sha256"], case_seeds=seeds,
                counterbalance=dict(off_first=order[::2], on_first=order[1::2]),
                common_settings=settings, arms={mode: dict(settings, enable_thinking=(mode == "on"))
                                               for mode in ("off", "on")})


def thinking_comparison(manifest, plan, before, after):
    """Apply the same case grader and total generation cap to all four arms."""
    members = suite_members(manifest, plan["suite_sha256"])
    ids = [m["id"] for m in members]
    scores = {}
    for phase, arms in (("before", before), ("after", after)):
        if arms["off"]["model_sha256"] != arms["on"]["model_sha256"]:
            raise ValueError("Thinking A/B arms must share the same model state")
        for mode in ("off", "on"):
            receipt = arms[mode]
            if receipt["case_seeds"] != plan["case_seeds"]:
                raise ValueError("Thinking A/B case seeds changed")
            scores[phase, mode] = grades(receipt, ids, plan["suite_sha256"],
                                         plan["grader_sha256"], plan["arms"][mode])
    if before["off"]["model_sha256"] == after["off"]["model_sha256"]:
        raise ValueError("Pre/post Thinking requires different model states")
    result = {phase: evaluate(members, scores[phase, "off"], scores[phase, "on"])
              for phase in ("before", "after")}
    for mode in ("off", "on"):
        result[f"training_effect_{mode}"] = evaluate(members, scores["before", mode], scores["after", mode])
    result["thinking_effect_change_pp"] = round(result["after"]["overall"]["delta_pp"]
                                                 - result["before"]["overall"]["delta_pp"], 8)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("gate", "thinking-plan", "thinking-score"))
    parser.add_argument("--suite-path","--suite",dest="suite",type=Path,required=True)
    parser.add_argument("--baseline","--reference",dest="reference",type=Path)
    parser.add_argument("--neral-system","--candidate",dest="candidate",type=Path)
    for name in ("manifest","out","plan"):
        parser.add_argument("--"+name,type=Path,required=name=="out")
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--context-limit", type=int, default=1536)
    parser.add_argument("--seed", type=int, default=47)
    args = parser.parse_args()
    if not args.out.resolve().is_relative_to(private_root()) or args.out.is_symlink():
        raise PermissionError("The report must stay in the private Research folder")
    manifest = read_json(args.manifest or args.suite.with_name("manifest.json"))
    suite_sha = sha_file(args.suite)
    members = suite_members(manifest, suite_sha)
    if args.mode == "thinking-plan":
        report = thinking_plan(manifest, suite_sha, max_new_tokens=args.max_new_tokens,
                               context_limit=args.context_limit, seed=args.seed)
    else:
        if args.reference is None or args.candidate is None:
            parser.error("Comparison requires both --reference and --candidate")
        if args.mode == "thinking-score":
            if args.plan is None:
                parser.error("Thinking score requires --plan")
            plan = read_json(args.plan)
            suite_members(manifest, plan["suite_sha256"])
            if plan["suite_sha256"] != suite_sha or set(plan["case_seeds"]) != {m["id"] for m in members}:
                raise ValueError("Thinking plan differs from the sealed evaluator")
            report = thinking_comparison(manifest, plan, read_grade_file(args.reference,thinking=True),
                                         read_grade_file(args.candidate,thinking=True))
        else:
            report = evaluate_receipts(manifest, suite_sha, read_grade_file(args.reference), read_grade_file(args.candidate))
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(report, out, indent=2, sort_keys=True)
        out.write("\n")


if __name__ == "__main__":
    main()

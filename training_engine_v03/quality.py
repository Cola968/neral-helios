"""Conservative CPU-only audit and advisory gates; never trains or starts GPU jobs.
All provenance flags must be populated by trusted, independent local adapters.
"""
from dataclasses import dataclass
import re
from engine import parse_value

MARKER = re.compile(r'^(?:(?:final(?: answer)?|antwort|endergebnis)\s*[:=]\s*|(?:the answer is|die antwort ist|das ergebnis ist)\s+)(.*)$', re.I)
BOX = re.compile(r'\\boxed\{\s*([+-]?\d{1,100})\s*\}', re.ASCII)

@dataclass(frozen=True)
class Parsed:
    status: str
    value: int | None = None


def clean(line):
    line=line.strip().replace('−','-')
    if line.startswith('**') and line.endswith('**') and line.count('**')==2:
        line=line[2:-2].strip()
    else:
        line=re.sub(r'^\*\*((?:final(?: answer)?|antwort|endergebnis)\s*[:=])\*\*',r'\1',line,flags=re.I)
    return line.strip()


def value_of(s):
    s=s.strip()
    if s.endswith('.') and not s.endswith('..'): s=s[:-1].rstrip()
    if s.startswith(r'\[') and s.endswith(r'\]'): s=s[2:-2].strip()
    return parse_value(s)


def parse_integer(text, finish_reason):
    if finish_reason not in ('stop','eos'): return Parsed('incomplete')
    if not isinstance(text,str) or not text.strip(): return Parsed('unparseable')
    lines=[clean(line) for line in text.splitlines() if clean(line)]
    if not lines: return Parsed('unparseable')
    markers=[MARKER.fullmatch(line) for line in lines]
    explicit=[value_of(m.group(1)) for m in markers if m]
    if explicit:
        if None in explicit or len(set(explicit))!=1 or not markers[-1]: return Parsed('unparseable')
        value=explicit[0]
    elif len(lines)==1 or BOX.fullmatch(lines[-1]) or (lines[-1].startswith(r'\[') and BOX.fullmatch(lines[-1][2:-2].strip())) or (lines[-1].startswith('$') and BOX.search(lines[-1])):
        value=value_of(lines[-1])
    else: return Parsed('unparseable')
    if value is None or any(int(v)!=value for line in lines for v in BOX.findall(line)):
        return Parsed('unparseable')
    return Parsed('parsed',value)


def audit_attempts(attempts, gold_by_task):
    counts=dict.fromkeys(('correct','incorrect','incomplete','unparseable','missing_gold'),0)
    seen=set(); wrong=set(); rows=[]
    for a in attempts:
        ident=(a['task_id'],a['sample'],a.get('retry_count',0),a.get('generation_variant','original'))
        if ident in seen: raise ValueError(f'duplicate attempt {ident}')
        seen.add(ident)
        p=parse_integer(a.get('text'),a.get('finish_reason'))
        gold=gold_by_task.get(a['task_id'])
        if type(gold) is not int: status='missing_gold'
        elif p.status!='parsed': status=p.status
        else: status='correct' if p.value==gold else 'incorrect'
        counts[status]+=1
        if status=='incorrect': wrong.add(a['task_id'])
        rows.append({'identity':ident,'status':status,'value':p.value})
    total=sum(counts.values()); parsed=counts['correct']+counts['incorrect']
    return {'counts':counts,'total':total,'accuracy_all':counts['correct']/total if total else None,'accuracy_parseable':counts['correct']/parsed if parsed else None,'unique_tasks_with_wrong':len(wrong),'rows':rows}


def retry_plan(attempt, *, cap=1024, max_retries=1):
    """Returns a *new* job identity; never modifies or executes the previous job."""
    p=parse_integer(attempt.get('text'),attempt.get('finish_reason'))
    old=attempt.get('max_new_tokens'); retries=attempt.get('retry_count',0)
    if type(old) is not int or old<=0 or type(cap) is not int or cap<old or type(retries) is not int or retries<0: raise ValueError('invalid budget')
    if retries>=max_retries or p.status=='parsed': return None
    if p.status=='incomplete':
        if attempt.get('finish_reason') not in ('length','max_tokens') or old>=cap: return None
        budget=min(old*2,cap); variant='longer_budget_v1'
    else: budget=old; variant='explicit_final_v1'
    return {'task_id':attempt['task_id'],'sample':attempt['sample'],'retry_count':retries+1,'max_new_tokens':budget,'generation_variant':variant,'prompt_suffix':'Finish with a separate line: FINAL: <integer>. Do not guess.' if variant=='explicit_final_v1' else ''}


def pair_gate(task, chosen, rejected, *, checkpoint):
    """Checks declared trusted evidence and integer endpoints; not a proof verifier."""
    errors=[]
    if task.get('split')!='train' or not all(task.get(k) is True for k in ('license_approved','independently_verified','contamination_clear')) or not task.get('id') or not task.get('family') or not task.get('reference_hash') or type(task.get('gold')) is not int: errors.append('task_not_qualified')
    prompt=task.get('prompt_hash')
    if not prompt or chosen.get('prompt_hash')!=prompt or rejected.get('prompt_hash')!=prompt: errors.append('prompt_mismatch')
    if chosen.get('source') not in ('verified_reference','model') or chosen.get('reference_hash')!=task.get('reference_hash') or not chosen.get('reference_hash') or (chosen.get('source')=='model' and (not chosen.get('checkpoint') or not chosen.get('attempt_id'))): errors.append('chosen_provenance')
    if not checkpoint or rejected.get('source')!='model' or rejected.get('checkpoint')!=checkpoint or not rejected.get('attempt_id'): errors.append('rejected_provenance')
    if chosen.get('answer_mode') not in ('worked','answer_only') or chosen.get('answer_mode')!=rejected.get('answer_mode'): errors.append('response_mode_mismatch')
    if chosen.get('answer_mode')=='worked' and chosen.get('solution_verified') is not True: errors.append('unverified_solution')
    a=parse_integer(chosen.get('text'),chosen.get('finish_reason')); b=parse_integer(rejected.get('text'),rejected.get('finish_reason'))
    if a.status!='parsed' or a.value!=task.get('gold'): errors.append('chosen_not_correct')
    if b.status!='parsed' or b.value==task.get('gold'): errors.append('rejected_not_wrong')
    if chosen.get('answer_mode')=='worked' and (len((chosen.get('text') or '').strip().splitlines())<2 or len((rejected.get('text') or '').strip().splitlines())<2): errors.append('worked_response_requires_review')
    if chosen.get('answer_mode')=='answer_only' and any(len((r.get('text') or '').strip().splitlines())!=1 for r in (chosen,rejected)): errors.append('answer_only_requires_review')
    return errors


def unique_pair_gate(rows, *, checkpoint, minimum=50):
    if type(minimum) is not int or minimum<=0: raise ValueError('invalid minimum')
    eligible=0; tasks=set(); families=set(); seen=set(); failures=[]
    for t,c,r in rows:
        err=pair_gate(t,c,r,checkpoint=checkpoint)
        key=(t.get('id'),r.get('attempt_id'))
        if key in seen: err.append('duplicate_attempt')
        seen.add(key)
        if err: failures.append({'task':t.get('id'),'errors':err}); continue
        eligible+=1; tasks.add(t['id']); families.add(t['family'])
    return {'eligible_pairs':eligible,'unique_tasks':len(tasks),'families':len(families),'ready':len(tasks)>=minimum,'rejected_rows':failures,'minimum_unique_tasks':minimum}

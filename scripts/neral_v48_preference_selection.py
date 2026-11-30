"""Select compact verified preference pairs from independent training attempts.

CPU only. Callers must bind real local generation, native tokenization, reviewed
source provenance, trusted verifiers and a complete private contamination index.
This selector is NOT evidence that those external inputs are trustworthy and
never authorizes training. Do not publish returned pairs or private prompts.
"""
import hashlib
import json
import re
import unicodedata
from collections import Counter


def _hash(s):
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def _sha(s):
    return isinstance(s,str) and re.fullmatch('[0-9a-f]{64}',s) is not None


def prompt_hash(prompt):
    if not isinstance(prompt,list) or not prompt:
        raise ValueError('Missing prompt')
    if any(not isinstance(m,dict) or set(m)!={'role','content'} or
           not isinstance(m['content'],str) or not m['content'].strip() for m in prompt):
        raise ValueError('Invalid prompt message')
    roles=[m['role'] for m in prompt]
    body=roles[1:] if roles[0]=='system' else roles
    if not body or body!=['user','assistant']*(len(body)//2)+['user']:
        raise ValueError('Prompt must end with user request')
    normalized=[' '.join(unicodedata.normalize('NFKC',m['content']).casefold().split())
                for m in prompt if m['role']=='user']
    return _hash(json.dumps(normalized,ensure_ascii=False,separators=(',',':')))


def select_pairs(tasks, *, verify, count_tokens, checkpoint_sha256,
                 protected_prompt_hashes, protected_families, approved_families,
                 domain_token_budgets, max_context_tokens, max_pairs_per_family):
    if (not _sha(checkpoint_sha256) or not protected_prompt_hashes or
            any(not _sha(x) for x in protected_prompt_hashes) or not protected_families or
            not approved_families or not domain_token_budgets or
            any(type(n) is not int or n<1 for n in domain_token_budgets.values()) or
            type(max_context_tokens) is not int or max_context_tokens<1 or
            type(max_pairs_per_family) is not int or max_pairs_per_family<1):
        raise ValueError('Explicit protected index, reviewed families and token budgets required')
    candidates=[]; ids=set(); prompts=set(); stats=Counter()
    for t in tasks:
        family=t['family']; domain=t['domain']; ident=t['id']; prompt=t['prompt']
        fingerprint=prompt_hash(prompt)
        if (t['split']!='train' or family not in approved_families or family in protected_families
                or fingerprint in protected_prompt_hashes or ident in ids or fingerprint in prompts
                or domain not in domain_token_budgets or not isinstance(ident,str) or not ident):
            raise ValueError('Unapproved, protected or duplicate training task')
        ids.add(ident); prompts.add(fingerprint)
        attempts=t['attempts']
        if not isinstance(attempts,list) or not 1<=len(attempts)<=4:
            raise ValueError('Expected one to four actual model attempts')
        good=[]; bad=[]; seen=set()
        for a in attempts:
            if a['checkpoint_sha256']!=checkpoint_sha256:
                raise ValueError('Attempt checkpoint identity changed')
            response=a['answer']
            if a['finish_reason']!='stop' or not isinstance(response,str) or not response.strip():
                stats['incomplete_attempts']+=1; continue
            key=_hash(' '.join(response.split()))
            if key in seen: continue
            seen.add(key)
            cost=count_tokens(prompt,response)
            if type(cost) is not int or not 0<cost<=max_context_tokens:
                stats['context_rejected']+=1; continue
            verdict=verify(t,response)
            if verdict is True: good.append((cost,key,response))
            elif verdict is False: bad.append((cost,key,response))
            elif verdict is None: stats['unverified_attempts']+=1
            else: raise ValueError('Verifier must return True, False or None')
        if not good or not bad:
            stats['no_verified_pair']+=1; continue
        positive=min(good)
        negative=min(bad,key=lambda x:(abs(x[0]-positive[0]),x[0],x[1]))
        cost=positive[0]+negative[0]
        candidates.append((cost,fingerprint,domain,family,ident,prompt,positive[2],negative[2]))
    pairs=[]; used=Counter(); family_counts=Counter()
    for cost,fingerprint,domain,family,ident,prompt,chosen,rejected in sorted(candidates):
        if used[domain]+cost>domain_token_budgets[domain] or family_counts[family]>=max_pairs_per_family:
            stats['budget_or_family_cap']+=1; continue
        used[domain]+=cost; family_counts[family]+=1
        pairs.append(dict(task_id=ident,domain=domain,family=family,prompt=prompt,
                          chosen=[dict(role='assistant',content=chosen)],
                          rejected=[dict(role='assistant',content=rejected)]))
    return pairs,dict(training_authorized=False,status='candidate_selection_only',
        input_tasks=len(ids),selected_pairs=len(pairs),pair_tokens=sum(used.values()),
        tokens_by_domain=dict(used),rejected_counts=dict(stats))

"""Deterministic CPU-only curriculum selection; not a data verifier or trainer."""
from collections import Counter, defaultdict
from release_gate import _norm


FLAGS = ('independently_verified', 'solution_verified', 'license_approved', 'contamination_clear')


def select_curriculum(candidates, evaluation_rows, targets, *, family_cap=5, min_families=30):
    """Select qualified rows with domain/difficulty quotas and a global family cap.

    All identifiers and flags must come from trusted independent verification and
    split manifests. This greedy selector may leave feasible quotas unfilled;
    it fails closed in that case. No rows are generated and no holdout is read
    by this module; the caller provides existing exclusion metadata.
    """
    if type(family_cap) is not int or family_cap < 1 or type(min_families) is not int or min_families < 1:
        raise ValueError('Positive integer limits required')
    quotas = {}
    for key, count in targets.items():
        if not isinstance(key, tuple) or len(key) != 2 or type(count) is not int or count < 1:
            raise ValueError('Positive domain/difficulty quotas required')
        cell = tuple(_norm(x) for x in key)
        if cell in quotas: raise ValueError('Duplicate normalized quota')
        quotas[cell] = count
    if not quotas: raise ValueError('Empty quotas')
    exclusions = {k: {_norm(r[k]) for r in evaluation_rows} for k in ('id', 'family', 'prompt')}
    rejected = Counter(); eligible = []; pools = defaultdict(list)
    for r in candidates:
        try:
            ident, family, prompt, domain, difficulty = (_norm(r[k]) for k in ('id','family','prompt','domain','difficulty'))
            _norm(r['source_revision']); _norm(r['reference_hash'])
        except (KeyError, ValueError, TypeError):
            rejected['invalid_metadata'] += 1; continue
        if r.get('split') != 'train' or not all(r.get(k) is True for k in FLAGS):
            rejected['unqualified'] += 1; continue
        if any(value in exclusions[k] for k, value in [('id',ident),('family',family),('prompt',prompt)]):
            rejected['evaluation_overlap'] += 1; continue
        if (domain,difficulty) not in quotas:
            rejected['not_requested'] += 1; continue
        eligible.append((ident,family,prompt,(domain,difficulty),r))
    ids = Counter(x[0] for x in eligible); prompts = Counter(x[2] for x in eligible)
    for item in eligible:
        if ids[item[0]] > 1 or prompts[item[2]] > 1:
            rejected['duplicate'] += 1; continue
        pools[item[3]].append(item)
    selected = []; used = Counter(); fills = {}; missing = {}
    # Most constrained cells first; then prefer less represented families.
    for cell in sorted(quotas, key=lambda x: (len(pools[x])/quotas[x],x)):
        available = pools[cell].copy(); got = 0
        while got < quotas[cell]:
            feasible = [x for x in available if used[x[1]] < family_cap]
            if not feasible: break
            pick = min(feasible, key=lambda x: (used[x[1]],x[1],x[0]))
            available.remove(pick); selected.append(pick[-1]); used[pick[1]] += 1; got += 1
        label = '/'.join(cell); fills[label] = got
        if got < quotas[cell]: missing[label] = quotas[cell]-got
    return {'ready': not missing and len(used) >= min_families, 'selected': selected,
            'family_counts': dict(sorted(used.items())), 'fills': fills, 'missing': missing,
            'rejected': dict(sorted(rejected.items())), 'min_families': min_families, 'family_cap': family_cap}

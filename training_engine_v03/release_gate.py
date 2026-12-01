"""CPU-only, opt-in gates. No model access, no GPU reservations or promotion."""
from collections import Counter, defaultdict
from math import comb, isfinite
import unicodedata


def _norm(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Nonempty string required')
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def audit_splits(splits):
    if len(splits) < 2 or any(not rows for rows in splits.values()):
        raise ValueError('At least two nonempty splits required')
    families, prompts, ids = defaultdict(set), defaultdict(set), defaultdict(set)
    counts = {}
    duplicates = []
    for split, rows in splits.items():
        seen_ids, seen_prompts = set(), set()
        for row in rows:
            ident, family, prompt = (_norm(row[k]) for k in ('id', 'family', 'prompt'))
            _norm(row['domain'])
            if ident in seen_ids or prompt in seen_prompts:
                duplicates.append(split)
            seen_ids.add(ident); seen_prompts.add(prompt)
            ids[ident].add(split); families[family].add(split); prompts[prompt].add(split)
        counts[split] = {'rows': len(rows), 'families': len({_norm(r['family']) for r in rows}),
                         'domains': dict(Counter(_norm(r['domain']) for r in rows))}
    collisions = {k: sum(len(v) > 1 for v in m.values()) for k, m in
                  [('family', families), ('prompt', prompts), ('id', ids)]}
    return {'passed': not any(collisions.values()) and not duplicates,
            'cross_split_collisions': collisions, 'within_split_duplicates': dict(Counter(duplicates)),
            'counts': counts}


def compare(baseline, candidate, *, min_n=50, min_gain_pp=5, alpha=.05, max_domain_drop_pp=5):
    """Paired exact one-sided McNemar/binomial; development gate, not a release certificate.

    Mapping task ID -> (domain, correctness bool). Incomplete outputs count as false.
    Caller must authenticate common evaluation config, task IDs and split provenance.
    """
    if not baseline or set(baseline) != set(candidate):
        raise ValueError('Exact same nonempty task IDs required')
    if min_n < 1 or not 0 < alpha < 1 or not 0 <= min_gain_pp <= 100 or not 0 <= max_domain_drop_pp <= 100:
        raise ValueError('Invalid policy')
    stats = defaultdict(lambda: [0, 0, 0]); wins = losses = 0
    for ident, (domain, before) in baseline.items():
        other, after = candidate[ident]
        if _norm(domain) != _norm(other) or type(before) is not bool or type(after) is not bool:
            raise ValueError('Domain mismatch or unknown status')
        s = stats[_norm(domain)]; s[0] += 1; s[1] += before; s[2] += after
        wins += not before and after; losses += before and not after
    n = len(baseline); delta = 100 * (wins-losses)/n; discord = wins+losses
    p = sum(comb(discord, k) for k in range(wins, discord+1)) / 2**discord if discord else 1.0
    domains = {d: {'n': s[0], 'baseline': s[1], 'candidate': s[2], 'delta_pp': 100*(s[2]-s[1])/s[0]} for d,s in stats.items()}
    reasons = []
    if n < min_n: reasons.append('sample_size')
    if delta < min_gain_pp: reasons.append('effect_size')
    if p > alpha: reasons.append('paired_significance')
    if any(v['delta_pp'] < -max_domain_drop_pp for v in domains.values()): reasons.append('domain_regression')
    return {'passed': not reasons, 'reasons': reasons, 'n': n, 'wins': wins, 'losses': losses,
            'delta_pp': delta, 'p_one_sided': p, 'domains': domains}


def memory_gate(min_free_mib, exclusive, telemetry_complete, *, reserve_mib=1024):
    """Review measured minimum free VRAM throughout smoke run, not idle VRAM."""
    if not isinstance(reserve_mib, (int,float)) or isinstance(reserve_mib,bool) or not isfinite(reserve_mib) or reserve_mib <= 0:
        raise ValueError('Positive finite reserve required')
    measured = isinstance(min_free_mib, (int,float)) and not isinstance(min_free_mib,bool) and isfinite(min_free_mib)
    reasons = []
    if exclusive is not True: reasons.append('no_exclusive_reservation')
    if telemetry_complete is not True: reasons.append('incomplete_telemetry')
    if not measured or min_free_mib < reserve_mib: reasons.append('insufficient_or_unknown_margin')
    return {'passed': not reasons, 'reasons': reasons, 'min_free_mib': min_free_mib, 'reserve_mib': reserve_mib}

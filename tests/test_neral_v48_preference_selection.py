import unittest
from scripts.neral_v48_preference_selection import select_pairs, prompt_hash

SHA='a'*64

def task(i=1, family='fresh-family', split='train'):
    return dict(id=str(i),domain='math',family=family,split=split,
        prompt=[dict(role='user',content=f'Independent fixture {i}')],
        attempts=[dict(answer=x,checkpoint_sha256=SHA,finish_reason='stop')
                  for x in ('correct','wrong','correct but verbose','unknown')])

def select(rows, **kwargs):
    options=dict(verify=lambda t,a: True if a.startswith('correct') else False if a=='wrong' else None,
        count_tokens=lambda p,a:len(a.split())+5,checkpoint_sha256=SHA,
        protected_prompt_hashes={'b'*64},protected_families={'holdout-family'},
        approved_families={'fresh-family','holdout-family'},domain_token_budgets={'math':100},
        max_context_tokens=32,max_pairs_per_family=2)
    options.update(kwargs)
    return select_pairs(rows,**options)

class PreferenceTests(unittest.TestCase):
    def test_selects_verified_compact_positive_and_real_negative(self):
        pairs,report=select([task()])
        self.assertEqual(pairs[0]['chosen'][0]['content'],'correct')
        self.assertEqual(pairs[0]['rejected'][0]['content'],'wrong')
        self.assertFalse(report['training_authorized'])
        self.assertEqual(report['pair_tokens'],12)

    def test_no_pair_if_all_attempts_are_wrong_or_unknown(self):
        pairs,_=select([task()],verify=lambda t,a:False)
        self.assertEqual(pairs,[])

    def test_protected_family_and_prompt_and_split_are_rejected(self):
        t=task()
        for rows,opts in [([t],{'protected_prompt_hashes':{prompt_hash(t['prompt'])}}),
                          ([task(family='holdout-family')],{}),([task(split='dev')],{})]:
            with self.assertRaises(ValueError):
                select(rows,**opts)

    def test_truncation_and_other_checkpoint_not_used(self):
        t=task(); t['attempts'][1]['finish_reason']='length'
        self.assertEqual(select([t])[0],[])
        t=task(); t['attempts'][1]['checkpoint_sha256']='c'*64
        with self.assertRaises(ValueError): select([t])

    def test_budget_and_family_caps_are_hard(self):
        pairs,report=select([task(3),task(1),task(2)],domain_token_budgets={'math':13})
        self.assertEqual(len(pairs),1); self.assertLessEqual(report['pair_tokens'],13)
        self.assertEqual(len(select([task(1),task(2),task(3)])[0]),2)

    def test_duplicate_prompt_is_rejected(self):
        t=task(1); u=task(2); u['prompt']=t['prompt']
        with self.assertRaises(ValueError): select([t,u])

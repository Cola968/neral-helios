import unittest
from quality import parse_integer, audit_attempts, retry_plan, pair_gate, unique_pair_gate
from engine import fingerprint

class QualityTests(unittest.TestCase):
    def test_explicit_formats(self):
        for s in ['calc\n**Final answer:** 12.', 'calc\nThe answer is 12.', 'calc\n\\[\\boxed{12}\\]', 'calc\nEndergebnis: −12.', 'calc\n**Antwort: 12**']:
            with self.subTest(s=s):
                self.assertEqual(parse_integer(s,'stop').value,-12 if '−' in s else 12)
    def test_no_guessing(self):
        for s in ['we calculate 12.', 'calc\n12', 'Final: 12 or 13', 'Final: 12\nActually no', 'Final: 12\nFinal: 13', 'Final: 1.2', 'Final: 12,345', 'Final: 1**2', 'Final: 1**2**', 'Final: 1\\boxed{2}', 'Final: 12\n\\boxed{13}']:
            self.assertEqual(parse_integer(s,'stop').status,'unparseable',s)
    def test_cutoff_even_with_answer(self):
        self.assertEqual(parse_integer('Final: 12','length').status,'incomplete')
    def test_unknown_finish(self):
        self.assertEqual(parse_integer('Final: 12',None).status,'incomplete')
    def test_ambiguous_marker_not_ignored(self):
        self.assertEqual(parse_integer('Final: 12 or 13\nFinal: 12','stop').status,'unparseable')
    def test_audit_denominator(self):
        result=audit_attempts([{'task_id':'a','sample':0,'text':'Final: 2','finish_reason':'stop'}, {'task_id':'a','sample':1,'text':'Final: 3','finish_reason':'stop'}, {'task_id':'b','sample':0,'text':'Final: 4','finish_reason':'length'}, {'task_id':'b','sample':1,'text':'unsure','finish_reason':'stop'}],{'a':2,'b':4})
        self.assertEqual(result['counts'],{'correct':1,'incorrect':1,'incomplete':1,'unparseable':1,'missing_gold':0})
        self.assertEqual(result['accuracy_all'],.25)
        self.assertEqual(result['accuracy_parseable'],.5)
        self.assertEqual(result['unique_tasks_with_wrong'],1)
    def test_missing_gold_not_wrong(self):
        self.assertEqual(audit_attempts([{'task_id':'x','sample':0,'text':'2','finish_reason':'stop'}],{})['counts']['missing_gold'],1)
    def test_duplicate_attempt_is_rejected(self):
        a={'task_id':'a','sample':0,'text':'2','finish_reason':'stop'}
        with self.assertRaises(ValueError): audit_attempts([a,a],{'a':2})
    def test_retry_budget(self):
        a={'task_id':'a','sample':0,'max_new_tokens':512,'retry_count':0,'text':'2','finish_reason':'length'}
        plan=retry_plan(a,cap=1024)
        self.assertEqual(plan['max_new_tokens'],1024)
        self.assertEqual(plan['retry_count'],1)
        self.assertNotEqual(plan['generation_variant'],'original')
        self.assertIsNone(retry_plan({**a,'retry_count':1},cap=1024))
    def test_no_retry_completed(self):
        self.assertIsNone(retry_plan({'task_id':'a','sample':0,'max_new_tokens':512,'text':'2','finish_reason':'stop'}))
    def test_format_retry(self):
        a={'task_id':'a','sample':0,'max_new_tokens':512,'text':'we calculate 2','finish_reason':'stop'}
        p=retry_plan(a)
        self.assertEqual(p['max_new_tokens'],512)
        self.assertEqual(p['generation_variant'],'explicit_final_v1')
    def pair(self):
        task={'id':'a','gold':12,'prompt_hash':'p','reference_hash':'r','family':'f','split':'train','license_approved':True,'independently_verified':True,'contamination_clear':True}
        pos={'text':'3*4=12\nFinal: 12','finish_reason':'stop','prompt_hash':'p','reference_hash':'r','source':'verified_reference','solution_verified':True,'answer_mode':'worked'}
        neg={'text':'3*4=13\nFinal: 13','finish_reason':'stop','prompt_hash':'p','source':'model','checkpoint':'c','attempt_id':'n','answer_mode':'worked'}
        return task,pos,neg
    def test_pair_good(self):
        self.assertEqual(pair_gate(*self.pair(),checkpoint='c'),[])
    def test_pair_shortcut(self):
        t,p,n=self.pair(); p.update(text='12',answer_mode='answer_only')
        self.assertIn('response_mode_mismatch',pair_gate(t,p,n,checkpoint='c'))
    def test_pair_wrong_reference_proof(self):
        t,p,n=self.pair(); p['solution_verified']=False
        self.assertIn('unverified_solution',pair_gate(t,p,n,checkpoint='c'))
    def test_pair_wrong_checkpoint(self):
        t,p,n=self.pair(); n['checkpoint']='other'
        self.assertIn('rejected_provenance',pair_gate(t,p,n,checkpoint='c'))
    def test_pair_holdout(self):
        t,p,n=self.pair(); t['split']='holdout'
        self.assertIn('task_not_qualified',pair_gate(t,p,n,checkpoint='c'))
    def test_pair_missing_identity(self):
        t,p,n=self.pair(); del t['prompt_hash']; del p['prompt_hash']; del n['prompt_hash']
        self.assertIn('prompt_mismatch',pair_gate(t,p,n,checkpoint='c'))
    def test_pair_duplicate_task_count(self):
        t,p,n=self.pair(); n2={**n,'attempt_id':'n2','text':'3*4=14\nFinal: 14'}
        r=unique_pair_gate([(t,p,n),(t,p,n2)],checkpoint='c',minimum=2)
        self.assertEqual(r['eligible_pairs'],2)
        self.assertEqual(r['unique_tasks'],1)
        self.assertFalse(r['ready'])
    def test_pair_rejected_correct(self):
        t,p,n=self.pair(); n['text']='Final: 12'
        self.assertIn('rejected_not_wrong',pair_gate(t,p,n,checkpoint='c'))

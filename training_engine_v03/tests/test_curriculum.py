import unittest
from curriculum import select_curriculum


def row(i, family, domain='math', difficulty='medium', **changes):
    return dict(id=str(i), family=family, domain=domain, difficulty=difficulty,
                prompt=f'Question {i}', split='train', source_revision='rev', reference_hash='hash',
                independently_verified=True, solution_verified=True, license_approved=True,
                contamination_clear=True, **changes)


class CurriculumTests(unittest.TestCase):
    def test_many_rows_few_families_fail(self):
        rows=[row(i, 'same') for i in range(200)]
        r=select_curriculum(rows, [], {('math','medium'):20}, family_cap=5, min_families=4)
        self.assertFalse(r['ready']); self.assertEqual(len(r['selected']),5)
    def test_balanced_deterministic(self):
        rows=[row(i, f'f{i%6}') for i in range(30)]
        a=select_curriculum(rows, [], {('math','medium'):12}, family_cap=3, min_families=6)
        b=select_curriculum(list(reversed(rows)), [], {('math','medium'):12}, family_cap=3, min_families=6)
        self.assertTrue(a['ready']); self.assertEqual(a,b)
        self.assertEqual(set(a['family_counts'].values()),{2})
    def test_excludes_evaluation_family(self):
        rows=[row(1,'shared'),row(2,'other')]
        e=dict(id='x',family='shared',prompt='unrelated',domain='math')
        r=select_curriculum(rows,[e],{('math','medium'):1},min_families=1)
        self.assertEqual([x['id'] for x in r['selected']],['2'])
    def test_unverified_not_selected(self):
        bad=row(1,'a'); bad['solution_verified']=False
        r=select_curriculum([bad],[],{('math','medium'):1},min_families=1)
        self.assertFalse(r['ready']); self.assertEqual(r['rejected']['unqualified'],1)
    def test_multidomain_quota(self):
        rows=[row(1,'a'),row(2,'b'),row(3,'c','logic','hard')]
        r=select_curriculum(rows,[],{('math','medium'):2,('logic','hard'):1},min_families=3)
        self.assertTrue(r['ready']); self.assertEqual(len(r['selected']),3)
    def test_duplicate_prompt_not_counted(self):
        a=row(1,'a'); b=row(2,'b'); b['prompt']=a['prompt'].upper()
        r=select_curriculum([a,b],[],{('math','medium'):2},min_families=2)
        self.assertFalse(r['ready']); self.assertEqual(r['rejected']['duplicate'],2)
    def test_family_cap_across_domains(self):
        rows=[row(1,'a'),row(2,'a','logic')]
        r=select_curriculum(rows,[],{('math','medium'):1,('logic','medium'):1},family_cap=1,min_families=1)
        self.assertFalse(r['ready']); self.assertEqual(len(r['selected']),1)
    def test_invalid_quota(self):
        with self.assertRaises(ValueError): select_curriculum([],[],{('math','medium'):0})

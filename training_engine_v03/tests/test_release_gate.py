import unittest
from release_gate import audit_splits, compare, memory_gate

class Gates(unittest.TestCase):
    def test_family_overlap(self):
        a={'id':'a','family':'linear','domain':'math','prompt':'one'}
        b={'id':'b','family':'linear','domain':'math','prompt':'two'}
        self.assertFalse(audit_splits({'train':[a],'validation':[b]})['passed'])
    def test_duplicate_prompt(self):
        a={'id':'a','family':'linear','domain':'math','prompt':'One  TWO'}
        b={'id':'b','family':'other','domain':'math','prompt':'one two'}
        self.assertFalse(audit_splits({'train':[a],'validation':[b]})['passed'])
    def test_disjoint(self):
        a={'id':'a','family':'linear','domain':'math','prompt':'one'}
        b={'id':'b','family':'other','domain':'math','prompt':'two'}
        self.assertTrue(audit_splits({'train':[a],'validation':[b]})['passed'])
    def test_empty_split(self):
        with self.assertRaises(ValueError): audit_splits({'train':[],'validation':[]})
    def test_gate_requires_paired_gain(self):
        a={str(i):('math',i<39) for i in range(50)}
        b=dict(a); b['0']=('math',False)
        for i in range(39,43): b[str(i)]=('math',True)
        result=compare(a,b)
        self.assertEqual((result['wins'],result['losses']),(4,1))
        self.assertAlmostEqual(result['delta_pp'],6)
        self.assertFalse(result['passed'])
    def test_clear_gain(self):
        a={str(i):('math',i<50) for i in range(100)}
        b={str(i):('math',i<70) for i in range(100)}
        self.assertTrue(compare(a,b)['passed'])
    def test_mismatched_tasks(self):
        with self.assertRaises(ValueError): compare({'x':('math',True)},{'y':('math',True)})
    def test_domain_regression(self):
        a={str(i):('math',i<50) for i in range(100)}|{'x':('retention',True)}
        b={str(i):('math',i<80) for i in range(100)}|{'x':('retention',False)}
        self.assertFalse(compare(a,b)['passed'])
    def test_unknown_status(self):
        with self.assertRaises(ValueError): compare({'x':('math','unknown')},{'x':('math',True)})
    def test_vram_margin(self):
        self.assertFalse(memory_gate(67,True,True)['passed'])
        self.assertTrue(memory_gate(1024,True,True)['passed'])
        self.assertFalse(memory_gate(1024,False,True)['passed'])
        self.assertFalse(memory_gate(None,True,True)['passed'])
        self.assertFalse(memory_gate(1024,True,False)['passed'])

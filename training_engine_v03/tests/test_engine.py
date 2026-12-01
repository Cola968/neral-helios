import tempfile, unittest, time
from pathlib import Path
from engine import Store, fingerprint, classify_integer

class EngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'cache.db'; self.s=Store(self.path); self.addCleanup(self.s.close)
    def test_hash_order(self):
        self.assertEqual(fingerprint({'a':1,'b':2}),fingerprint({'b':2,'a':1}))
    def test_hash_changed(self):
        self.assertNotEqual(fingerprint({'checkpoint':'a'}),fingerprint({'checkpoint':'b'}))
    def test_cache_survives_reopen(self):
        self.s.put('verification',{'task':'x','verifier':'v1'},{'status':'pass'})
        with Store(self.path) as s: self.assertEqual(s.get('verification',{'task':'x','verifier':'v1'}),{'status':'pass'})
    def test_version_invalidates(self):
        self.s.put('verification',{'task':'x','verifier':'v1'},{'status':'pass'})
        self.assertIsNone(self.s.get('verification',{'task':'x','verifier':'v2'}))
    def test_namespace(self):
        self.s.put('answer',{'x':1}, {'text':'abc'})
        self.assertIsNone(self.s.get('verification',{'x':1}))
    def test_no_overwrite(self):
        self.s.put('answer',{'x':1}, {'text':'abc'})
        with self.assertRaises(ValueError): self.s.put('answer',{'x':1},{'text':'def'})
    def test_resume(self):
        self.s.put('answer',{'task':'a','sample':0},{'text':'a'})
        jobs=[{'task':t,'sample':i} for t in ['a','b'] for i in range(2)]
        self.assertEqual(self.s.missing('answer',jobs),jobs[1:])
    def test_final_formats(self):
        for x in ['Rechnung: 4*3=12\nFINAL: 12','\\boxed{12}','12','Antwort: $12$']:
            self.assertEqual(classify_integer(x,'stop',12),'correct',x)
    def test_not_last_number_guess(self):
        self.assertEqual(classify_integer('Next calculate 12.','stop',12),'unparseable')
    def test_cutoff(self):
        self.assertEqual(classify_integer('FINAL: 12','length',12),'incomplete')
    def test_conflicting(self):
        self.assertEqual(classify_integer('FINAL: 12\nFINAL: 13','stop',12),'unparseable')
    def test_wrong(self):
        self.assertEqual(classify_integer('FINAL: -13','stop',12),'incorrect')
    def test_unknown_finish(self):
        self.assertEqual(classify_integer('12',None,12),'incomplete')
    def test_timings(self):
        self.s.record_timing('verify',1.25,False); self.s.record_timing('verify',0.05,True)
        self.assertEqual(self.s.timings()['verify']['count'],2)
        self.assertEqual(self.s.timings()['verify']['cache_hits'],1)
    def test_baseline_key(self):
        k={'checkpoint':'a','tokenizer':'t','generation':{'seed':1},'tasks':'x','evaluator':'v1','tools':False}
        self.s.put('baseline',k,{'correct':1})
        self.assertIsNone(self.s.get('baseline',{**k,'tasks':'y'}))
    def test_missing_duplicate_jobs(self):
        self.assertEqual(self.s.missing('answer',[{'x':1},{'x':1}]),[{'x':1}])
if __name__=='__main__': unittest.main()

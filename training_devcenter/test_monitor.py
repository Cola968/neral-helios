import json, tempfile, time, unittest
from pathlib import Path
from monitor import collect, preflight, safe_export, tail_rows, atomic_json, diagnose

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
    def write(self,name,data):
        (self.root/name).write_text(data,encoding='utf-8')
    def test_partial_tail(self):
        self.write('metrics.jsonl','{"step":1,"loss":2}\n{"step":2')
        self.assertEqual(tail_rows(self.root/'metrics.jsonl'),[{'step':1,'loss':2}])
    def test_missing_is_unknown(self):
        s=collect(self.root,gpu=False)
        self.assertEqual(s['state'],'unknown')
        self.assertIsNone(s['step'])
    def test_metrics_and_hf(self):
        self.write('trainer_state.json',json.dumps({'global_step':3,'max_steps':10,'log_history':[{'step':3,'loss':1.2}]}))
        s=collect(self.root,gpu=False)
        self.assertEqual(s['step'],3)
        self.assertEqual(s['target'],10)
        self.assertEqual(s['history'][0]['loss'],1.2)
    def test_nonfinite(self):
        self.write('metrics.jsonl','{"step":2,"loss":NaN}\n')
        s=collect(self.root,gpu=False)
        self.assertIn('NONFINITE', [x['code'] for x in s['diagnostics']])
        self.assertIsNone(s['history'][0].get('loss'))
    def test_oom_and_no_secret_export(self):
        self.write('train.log','CUDA out of memory token=secretXYZ C:/private/data\n')
        s=collect(self.root,gpu=False)
        self.assertIn('CUDA_OOM',[x['code'] for x in s['diagnostics']])
        self.assertNotIn('secretXYZ',json.dumps(safe_export(s)))
        self.assertNotIn('C:/private',json.dumps(safe_export(s)))
    def test_stale_is_not_live(self):
        import os
        self.write('metrics.jsonl','{"step":1,"loss":2}\n')
        os.utime(self.root/'metrics.jsonl',(1,1))
        self.assertEqual(collect(self.root,gpu=False)['state'],'stale')
    def test_preflight_missing(self):
        r=preflight(self.root, self.root/'missing',self.root/'data',0)
        self.assertFalse(r['passed'])
    def test_preflight_valid_paths(self):
        (self.root/'cp').mkdir()
        self.write('data','{}')
        self.assertTrue(preflight(self.root,self.root/'cp',self.root/'data',0)['passed'])
    def test_gpu_unknown(self):
        self.assertNotIn('LOW_VRAM',[x['code'] for x in diagnose([],[],None)])
    def test_low_vram(self):
        self.assertIn('LOW_VRAM',[x['code'] for x in diagnose([],[],{'free_mib':67})])
    def test_atomic_export(self):
        p=self.root/'status.json'
        atomic_json(p,{'x':1})
        self.assertEqual(json.loads(p.read_text()),{'x':1})
    def test_export_whitelist(self):
        s=collect(self.root,gpu=False)
        s['history']=[{'step':1,'loss':2,'prompt':'secret'}]
        self.assertNotIn('secret',json.dumps(safe_export(s)))
    def test_no_invented_active(self):
        self.write('metrics.jsonl','{"step":1,"loss":2}\n')
        self.assertEqual(collect(self.root,gpu=False)['state'],'recent_metrics')

import hashlib, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from preflight_integrity import audit
from trainer_hooks import append_metrics

class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.file=self.root/'adapter.bin'
        self.file.write_bytes(b'known bytes')
        self.spec={'files':{'adapter.bin':hashlib.sha256(b'known bytes').hexdigest()},'packages':{}}
    def test_hash_match(self):
        self.assertTrue(audit(self.root,self.spec)['passed'])
    def test_hash_mismatch(self):
        self.file.write_bytes(b'changed')
        self.assertFalse(audit(self.root,self.spec)['passed'])
    def test_empty_manifest_fails(self):
        self.assertFalse(audit(self.root,{'files':{},'packages':{}})['passed'])
    def test_path_escape_rejected(self):
        self.spec['files']['../outside']='0'*64
        self.assertFalse(audit(self.root,self.spec)['passed'])
    def test_package_mismatch(self):
        self.spec['packages']={'torch':'9.0'}
        with patch('preflight_integrity.metadata.version',return_value='2.0'):
            self.assertFalse(audit(self.root,self.spec)['passed'])
    def test_metrics_whitelist(self):
        p=self.root/'metrics.jsonl'
        append_metrics(p,20,100,{'loss':1.2,'learning_rate':.0001,'prompt':'secret'})
        self.assertEqual(json.loads(p.read_text()),{'step':20,'max_steps':100,'loss':1.2,'learning_rate':.0001})
    def test_nonfinite_retained(self):
        p=self.root/'metrics.jsonl'
        append_metrics(p,20,100,{'loss':float('nan')})
        from monitor import collect
        self.assertIn('NONFINITE',[d['code'] for d in collect(self.root,gpu=False)['diagnostics']])

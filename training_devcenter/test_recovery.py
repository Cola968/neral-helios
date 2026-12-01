import tempfile, unittest, time, json
from pathlib import Path
from recovery import Journal, inspect_run
from monitor import collect, safe_export

class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.db=self.root/'evaluation.sqlite'
        self.config={'checkpoint':'a','dataset':'b','tokenizer':'c','prompt_template':'d','generation':'e','evaluator':'f'}
    def open(self,config=None,ids=('a','b','c')):
        return Journal(self.db,self.config if config is None else config,ids)
    def test_resume_exact_completed(self):
        with self.open() as j:j.record('a',{'correct':True,'raw':'private'})
        with self.open() as j:
            self.assertEqual(j.pending(),['b','c'])
            self.assertEqual(j.summary()['completed'],1)
            self.assertEqual(j.result('a')['raw'],'private')
    def test_changed_config_rejected(self):
        with self.open():pass
        with self.assertRaises(ValueError):self.open({**self.config,'checkpoint':'new'})
    def test_changed_tasks_rejected(self):
        with self.open():pass
        with self.assertRaises(ValueError):self.open(ids=('a','b'))
    def test_idempotent_and_immutable(self):
        with self.open() as j:
            self.assertTrue(j.record('a',{'correct':True}))
            self.assertFalse(j.record('a',{'correct':True}))
            with self.assertRaises(ValueError):j.record('a',{'correct':False})
            with self.assertRaises(ValueError):j.record('unknown',{'correct':True})
    def test_duplicates_fail(self):
        with self.assertRaises(ValueError):self.open(ids=('a','a'))
    def test_invalid_result(self):
        with self.open() as j:
            with self.assertRaises(ValueError):j.record('a',{'correct':None})
            self.assertEqual(j.pending(),['a','b','c'])
    def test_heartbeat_and_stale(self):
        with self.open() as j:
            j.heartbeat('evaluating',now=100)
        self.assertEqual(inspect_run(self.db,now=110)['state'],'heartbeat_recent')
        self.assertEqual(inspect_run(self.db,now=300)['state'],'heartbeat_stale')
    def test_finish_requires_complete(self):
        with self.open() as j:
            with self.assertRaises(ValueError):j.finish('completed')
            j.finish('paused')
        self.assertEqual(inspect_run(self.db)['state'],'paused')
    def test_completed_and_counts(self):
        with self.open() as j:
            for task in ('a','b','c'):j.record(task,{'correct':task=='a'})
            j.finish('completed')
        s=inspect_run(self.db)
        self.assertEqual((s['state'],s['completed'],s['correct']),('completed',3,1))
    def test_no_database_is_unknown(self):
        self.assertIsNone(inspect_run(self.db))
    def test_dashboard_sanitized(self):
        with self.open() as j:
            j.record('a',{'correct':True,'raw':'private secret'})
            j.heartbeat('evaluating')
        s=safe_export(collect(self.root,gpu=False))
        self.assertEqual(s['evaluation']['completed'],1)
        self.assertNotIn('private secret',json.dumps(s))
    def test_incomplete_config_rejected(self):
        with self.assertRaises(ValueError):self.open({'checkpoint':'a'})
    def test_finished_no_more_writes(self):
        with self.open() as j:
            j.finish('paused')
            with self.assertRaises(ValueError):j.record('a',{'correct':True})
        with self.open() as j:
            j.heartbeat('evaluating')
            j.record('a',{'correct':True})
    def test_error_state_no_raw_details(self):
        with self.open() as j:j.finish('failed',code='CUDA_OOM')
        self.assertEqual(inspect_run(self.db)['error_code'],'CUDA_OOM')
        with self.open() as j:
            with self.assertRaises(ValueError):j.finish('failed',code='secret path')

import hashlib, json, tempfile, unittest
from pathlib import Path
from controller import Controller, Policy, GateError

class FakeBackend:
    def __init__(self):
        self.segments=[]; self.evals=[]; self.peak=9379; self.free=11000
        self.stop_at=None; self.bad_step=None; self.bad_eval=None; self.idle=True
        self.restored=0; self.before=0; self.corrupt=False
    def preflight(self):
        self.before+=1
        return self.free
    def train(self, start, target, previous, output, on_step):
        self.segments.append((start,target)); self.idle=False
        step=start
        for step in range(start+1,target+1):
            stop=on_step(step if step!=self.bad_step else step+1, 1.0, self.peak)
            if stop: break
        p=output/f'checkpoint-{step}'; p.mkdir()
        for f in Policy.FILES: (p/f).write_text(f'{f}:{step}')
        (p/'trainer_state.json').write_text(json.dumps({'global_step':step,'max_steps':500}))
        if self.corrupt: (p/'sampler_state.json').unlink()
        self.idle=True
        return p
    def assert_idle(self):
        if not self.idle: raise RuntimeError('GPU worker still running')
    def evaluate(self, suite, checkpoint):
        self.evals.append((suite,checkpoint.name))
        return {str(i):not (self.bad_eval==suite and i==0) for i in range(suite)}, self.peak
    def restore_stable(self):
        self.restored+=1
        return True

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name); self.data=self.root/'train.jsonl'
        self.data.write_text('synthetic fixture\n'); self.backend=FakeBackend()
        self.policy=Policy(hashlib.sha256(self.data.read_bytes()).hexdigest(), 'test-run')
        self.baselines={25:{str(i):True for i in range(25)},75:{str(i):True for i in range(75)}}
        self.paused=False
    def controller(self):
        return Controller(self.data,self.root/'run',self.policy,self.backend,self.baselines, lambda:self.paused)
    def test_full_schedule(self):
        result=self.controller().run()
        self.assertEqual(result['status'],'completed'); self.assertEqual(result['step'],500)
        self.assertEqual(self.backend.segments,[(i,i+25) for i in range(0,500,25)])
        self.assertEqual(self.backend.evals,[(25,f'checkpoint-{i}') for i in range(100,501,100)])
        self.assertEqual(self.backend.restored,1)
    def test_hash_failure_before_backend(self):
        self.data.write_text('changed')
        with self.assertRaises(GateError): self.controller().run()
        self.assertEqual(self.backend.before,0)
    def test_insufficient_vram(self):
        self.backend.free=3257
        with self.assertRaises(GateError): self.controller().run()
        self.assertEqual(self.backend.segments,[]); self.assertEqual(self.backend.restored,1)
    def test_peak_margin(self):
        self.backend.peak=10524
        with self.assertRaises(GateError): self.controller().run()
        self.assertEqual(self.backend.restored,1)
    def test_nonconsecutive_step(self):
        self.backend.bad_step=4
        with self.assertRaises(GateError): self.controller().run()
    def test_missing_sampler(self):
        self.backend.corrupt=True
        with self.assertRaises(GateError): self.controller().run()
    def test_pause_resume(self):
        calls=[0]
        def pause():
            calls[0]+=1
            return calls[0]>=8
        c=self.controller(); c.pause_requested=pause
        res=c.run(); self.assertEqual(res['status'],'paused'); self.assertLess(res['step'],25)
        step=res['step']; res=self.controller().run(resume=True)
        self.assertEqual(res['step'],500); self.assertEqual(self.backend.segments[1][0],step)
    def test_tampered_checkpoint(self):
        c=self.controller(); c.pause_requested=lambda:True
        r=c.run(); (self.root/'run'/f"checkpoint-{r['step']}"/'optimizer.pt').write_text('changed')
        with self.assertRaises(GateError): self.controller().run(resume=True)
    def test_dev25_anomaly_escalates(self):
        self.backend.bad_eval=25
        r=self.controller().run(); self.assertEqual(r['status'],'completed')
        self.assertIn((75,'checkpoint-100'),self.backend.evals)
    def test_confirmed_regression(self):
        self.backend.evaluate=lambda suite,ckpt:({str(i):i!=0 for i in range(suite)},9379)
        with self.assertRaises(GateError): self.controller().run()
        self.assertEqual(self.backend.segments[-1],(75,100))
    def test_invalid_eval(self):
        self.backend.evaluate=lambda *a:({'wrong':True},9379)
        with self.assertRaises(GateError): self.controller().run()
    def test_no_implicit_resume(self):
        c=self.controller(); c.pause_requested=lambda:True; c.run()
        with self.assertRaises(GateError): self.controller().run()
    def test_restore_failure(self):
        self.backend.restore_stable=lambda:False
        with self.assertRaises(GateError): self.controller().run()
    def test_inference_not_idle(self):
        self.backend.assert_idle=lambda:(_ for _ in ()).throw(RuntimeError('not idle'))
        with self.assertRaises(GateError): self.controller().run()
    def test_owned_worker_crash_is_recorded_and_stable_restored(self):
        def crash(*args, **kwargs):
            self.backend.idle=True
            raise OSError('synthetic worker crash')
        self.backend.train=crash
        with self.assertRaises(GateError):
            self.controller().run()
        state=json.loads((self.root/'run'/'controller_state.json').read_text())
        self.assertEqual(state['status'],'failed')
        self.assertTrue(state['stable_restored'])
        self.assertEqual(self.backend.restored,1)

    def test_evaluation_failure_preserves_latest_verified_checkpoint(self):
        def fail(*args):
            raise OSError("synthetic evaluation failure")
        self.backend.evaluate=fail
        with self.assertRaises(GateError):
            self.controller().run()
        state=json.loads((self.root/'run'/'controller_state.json').read_text())
        self.assertEqual(state['step'],100)
        self.assertEqual(state['pending_evaluation_step'],100)
        self.assertEqual(state['checkpoint_hashes'],self.controller().hashes(self.root/'run'/'checkpoint-100',100))
        self.assertEqual(state['status'],'failed')

    def test_restore_failure_preserves_completed_training_status(self):
        self.backend.restore_stable=lambda:False
        with self.assertRaises(GateError):
            self.controller().run()
        state=json.loads((self.root/'run'/'controller_state.json').read_text())
        self.assertEqual(state['step'],500)
        self.assertEqual(state['training_status'],'completed')
        self.assertFalse(state['stable_restored'])
        self.assertEqual(state['status'],'failed')

    def test_long_worker_interval_keeps_evaluation_boundaries(self):
        c=Controller(self.data,self.root/'run',self.policy,self.backend,self.baselines,
                     worker_interval=100)
        r=c.run()
        self.assertEqual(self.backend.segments,[(i,i+100) for i in range(0,500,100)])
        self.assertEqual(self.backend.evals,[(25,f'checkpoint-{i}') for i in range(100,501,100)])
        self.assertEqual(r['identity']['worker_interval'],100)
        self.assertEqual(r['step'],500)

    def test_unsafe_worker_interval_is_rejected(self):
        with self.assertRaises(GateError):
            Controller(self.data,self.root/'run',self.policy,self.backend,self.baselines,
                       worker_interval=75)

if __name__=='__main__': unittest.main()

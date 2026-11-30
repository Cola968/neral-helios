"""Real CPU optimizer integration test, synthetic fixture, not NERAL/Qwen."""
import hashlib, json, tempfile, unittest
from pathlib import Path
import torch
from safetensors.torch import save_file, load_file
from controller import Controller, Policy

class TinyBackend:
    def __init__(self):
        self.evals=[]
    def preflight(self): return 11000  # synthetic telemetry, not a GPU measurement
    def assert_idle(self): pass  # CPU-only fixture
    def restore_stable(self): return True  # CPU fixture, no server calls
    def evaluate(self,n,checkpoint):
        self.evals.append(n)
        return {str(i):True for i in range(n)},9379  # synthetic quality/VRAM values
    @staticmethod
    def setup(previous=None):
        torch.manual_seed(7103)
        model=torch.nn.Sequential(torch.nn.Linear(3,4),torch.nn.Dropout(.25),torch.nn.Linear(4,1))
        optimizer=torch.optim.AdamW(model.parameters(),lr=.003)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=500)
        if previous is not None:
            model.load_state_dict(load_file(str(previous/'adapter_model.safetensors')))
            optimizer.load_state_dict(torch.load(previous/'optimizer.pt',weights_only=True))
            scheduler.load_state_dict(torch.load(previous/'scheduler.pt',weights_only=True))
            torch.set_rng_state(torch.load(previous/'rng_state.pth',weights_only=True))
        return model,optimizer,scheduler
    @staticmethod
    def step(model,optimizer,scheduler,step):
        # Deterministic, position-indexed synthetic sample and stochastic dropout.
        x=torch.tensor([step%13/13.,step%7/7.,step%17/17.]); y=torch.tensor([x.sum().item()*.3])
        optimizer.zero_grad(set_to_none=True)
        loss=(model(x)-y).square().mean(); loss.backward(); optimizer.step(); scheduler.step()
        return float(loss.detach())
    def train(self,start,target,previous,output,on_step):
        if previous is not None:
            assert json.loads((previous/'sampler_state.json').read_text())['next']==start+1
        model,optimizer,scheduler=self.setup(previous)
        for step in range(start+1,target+1):
            loss=self.step(model,optimizer,scheduler,step)
            if on_step(step,loss,9379): break
        p=output/f'checkpoint-{step}'; p.mkdir()
        save_file(model.state_dict(),str(p/'adapter_model.safetensors'))
        torch.save(optimizer.state_dict(),p/'optimizer.pt')
        torch.save(scheduler.state_dict(),p/'scheduler.pt')
        torch.save(torch.get_rng_state(),p/'rng_state.pth')
        (p/'adapter_config.json').write_text('{}')
        (p/'sampler_state.json').write_text(json.dumps({'next':step+1}))
        (p/'trainer_state.json').write_text(json.dumps({'global_step':step,'max_steps':500}))
        return p

class Integration(unittest.TestCase):
    def test_real_cpu_500_segmented_and_pause_resume_matches_uninterrupted(self):
        torch.set_num_threads(1)
        backend=TinyBackend(); model,opt,sched=backend.setup()
        for i in range(1,501): backend.step(model,opt,sched,i)
        expected={k:v.detach().clone() for k,v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as t:
            root=Path(t); data=root/'fixture'; data.write_text('synthetic')
            pol=Policy(hashlib.sha256(data.read_bytes()).hexdigest(),'tiny-cpu')
            b={n:{str(i):True for i in range(n)} for n in (25,75)}
            count=[0]
            def pause():
                count[0]+=1
                return count[0]==137
            c=Controller(data,root/'run',pol,backend,b,pause)
            self.assertEqual(c.run()['step'],137)
            c.pause_requested=lambda:False
            self.assertEqual(c.run(resume=True)['status'],'completed')
            got=load_file(str(root/'run/checkpoint-500/adapter_model.safetensors'))
            for k,v in expected.items(): self.assertTrue(torch.equal(v,got[k]),k)
            self.assertEqual(backend.evals,[25]*5)

if __name__=='__main__': unittest.main()

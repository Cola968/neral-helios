"""V4.7 schedule controller. No GPU backend, no automatic launch, no Stable mutation.
Local integration MUST bind the already-qualified worker and real safety hooks.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib, json, math, os, re, time
from pathlib import Path

PINNED_SHA256='17d312cd96771e8a4537c27f73a0d75348ffdcb4a3a3796ccf629155ce65add8'
class GateError(RuntimeError): pass

def digest(path):
    if not path.is_file() or path.is_symlink(): raise GateError(f'Not a regular file: {path.name}')
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def write_json(path, value):
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('x',encoding='utf-8') as f:
        json.dump(value,f,sort_keys=True,allow_nan=False); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)

def read_json(path):
    def unique(pairs):
        result={}
        for k,v in pairs:
            if k in result: raise GateError('Duplicate JSON key')
            result[k]=v
        return result
    if not path.is_file() or path.is_symlink(): raise GateError('Invalid state file')
    return json.loads(path.read_text(encoding='utf-8'),object_pairs_hook=unique)

@dataclass(frozen=True)
class Policy:
    dataset_sha256:str
    run_id:str
    FILES=('adapter_model.safetensors','adapter_config.json','optimizer.pt','scheduler.pt','rng_state.pth','sampler_state.json','trainer_state.json')
    STEPS=500; CHECKPOINT=25; EVAL=100; MIN_FREE=10240; MAX_PEAK=10502
    def __post_init__(self):
        if not re.fullmatch('[0-9a-f]{64}',self.dataset_sha256) or not self.run_id.strip(): raise GateError('Invalid run identity')

class Controller:
    def __init__(self,data,root,policy,backend,baselines,pause_requested=lambda:False, *, worker_interval=25):
        self.data=Path(data); self.root=Path(root); self.policy=policy; self.backend=backend
        self.baselines={k:dict(v) for k,v in baselines.items()}; self.pause_requested=pause_requested
        if type(worker_interval) is not int or worker_interval not in (25,50,100): raise GateError('Worker interval must divide the evaluation cadence and preserve 25-step saves')
        self.worker_interval=worker_interval
        for n in (25,75):
            b=self.baselines.get(n,{})
            if len(b)!=n or any(type(k) is not str or type(v) is not bool for k,v in b.items()): raise GateError('Invalid development baseline')
        self.identity={'run_id':policy.run_id,'dataset_sha256':policy.dataset_sha256,
                       'baseline_sha256':hashlib.sha256(json.dumps(self.baselines,sort_keys=True).encode()).hexdigest(),
                       'steps':500,'checkpoint_interval':25,'dev_interval':100,'peak_limit_mib':10502}
        if worker_interval!=25: self.identity['worker_interval']=worker_interval
    def check_data(self):
        if digest(self.data)!=self.policy.dataset_sha256: raise GateError('Dataset hash mismatch')
    def preflight(self):
        self.check_data(); self.backend.assert_idle()
        free=self.backend.preflight()
        if type(free) is not int or free<self.policy.MIN_FREE: raise GateError('Insufficient or unknown free VRAM')
    def peak(self, value):
        if type(value) is not int or not 0<value<=self.policy.MAX_PEAK: raise GateError('GPU peak exceeds policy or missing telemetry')
    def hashes(self,path,step):
        expected=self.root/f'checkpoint-{step}'
        if path!=expected or path.is_symlink() or not path.is_dir(): raise GateError('Unexpected checkpoint location')
        state=read_json(path/'trainer_state.json')
        if type(state.get('global_step')) is not int or state['global_step']!=step or state.get('max_steps')!=500: raise GateError('Checkpoint schedule mismatch')
        result={}
        for name in self.policy.FILES:
            p=path/name
            result[name]=digest(p)
            if not p.stat().st_size: raise GateError('Empty checkpoint file')
        return result
    def evaluate(self,step,checkpoint):
        results={}
        for n in (25,75):
            self.preflight()
            out,peak=self.backend.evaluate(n,checkpoint)
            self.backend.assert_idle(); self.peak(peak)
            baseline=self.baselines[n]
            if not isinstance(out,dict) or out.keys()!=baseline.keys() or any(type(v) is not bool for v in out.values()): raise GateError('Incomplete or invalid paired development results')
            gains=sum(not baseline[k] and out[k] for k in baseline)
            losses=sum(baseline[k] and not out[k] for k in baseline)
            results[str(n)]={'gains':gains,'losses':losses,'passed':sum(out.values()),'peak_mib':peak}
            if losses==0: break
            if n==75: raise GateError('Confirmed Dev-75 regression (conservative any paired loss policy)')
        return results
    def run(self,resume=False):
        self.check_data()
        if self.root.is_symlink(): raise GateError('Symlink run directory')
        self.root.mkdir(exist_ok=True)
        lock=self.root/'controller.lock'
        try: fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        except FileExistsError as e: raise GateError('Controller already active or stale lock; review locally') from e
        os.close(fd); statefile=self.root/'controller_state.json'; active=False; restore_attempted=False
        try:
            if resume:
                state=read_json(statefile)
                if state.get('identity')!=self.identity or state.get('status')!='paused': raise GateError('Only an explicitly paused identical run can resume')
                step=state.get('step')
                if type(step) is not int or not 0<step<500: raise GateError('Invalid resume step')
                previous=self.root/f'checkpoint-{step}'
                if self.hashes(previous,step)!=state.get('checkpoint_hashes'): raise GateError('Checkpoint contents changed')
                if set(state.get('evaluations',{}))!={str(i) for i in range(100,step+1,100)}: raise GateError('Missing development decisions')
            else:
                if statefile.exists() or any(p!=lock for p in self.root.iterdir()): raise GateError('Nonempty run directory; refuse overwrite')
                step=0; previous=None; state={'identity':self.identity,'step':0,'status':'ready','evaluations':{}}
            active=True
            state['status']='running'; write_json(statefile,state)
            while step<500:
                started=time.monotonic(); self.preflight(); preflight_seconds=time.monotonic()-started
                target=min(500,(step//self.worker_interval+1)*self.worker_interval,(step//100+1)*100); last=step; paused=False
                def on_step(actual, loss, peak):
                    nonlocal last,paused
                    if paused or type(actual) is not int or actual!=last+1 or actual>target: raise GateError('Nonconsecutive or extra optimizer step')
                    if type(loss) not in (int,float) or not math.isfinite(loss): raise GateError('Invalid training loss')
                    self.peak(peak); last=actual
                    paused=bool(self.pause_requested()); return paused
                started=time.monotonic(); checkpoint=Path(self.backend.train(step,target,previous,self.root,on_step)); train_seconds=time.monotonic()-started
                started=time.monotonic(); self.backend.assert_idle(); idle_seconds=time.monotonic()-started
                if last<=step or (last!=target and not paused): raise GateError('Worker exited before required step')
                started=time.monotonic(); hashes=self.hashes(checkpoint,last); self.check_data()
                checkpoint_seconds=time.monotonic()-started
                step=last; previous=checkpoint
                # Publish the verified optimizer boundary BEFORE any fallible evaluation.
                # A failed decision is never an implicit authorization to continue.
                state.update(step=step,checkpoint_hashes=hashes,status='running',
                             pending_evaluation_step=step if step%100==0 else None)
                timing=dict(step=step,preflight_seconds=preflight_seconds,
                            train_seconds=train_seconds,idle_seconds=idle_seconds,
                            checkpoint_seconds=checkpoint_seconds)
                state.setdefault('phase_timings',[]).append(timing)
                write_json(statefile,state)
                report_checkpoint=getattr(self.backend,'report_checkpoint',None)
                if report_checkpoint is not None: report_checkpoint(step)
                if step%100==0:
                    started=time.monotonic()
                    state['evaluations'][str(step)]=self.evaluate(step,checkpoint)
                    if self.hashes(checkpoint,step)!=hashes: raise GateError('Checkpoint changed during evaluation')
                    timing['evaluation_seconds']=time.monotonic()-started
                    state['pending_evaluation_step']=None
                    write_json(statefile,state)
                if paused and step<500: break
            state['training_status']='completed' if step==500 else 'paused'
            state['status']='recovering_stable'; write_json(statefile,state)
            # A successful return additionally requires Stable recovery below.
            restore_attempted=True
            state['stable_restored']=self.backend.restore_stable() is True
            if not state['stable_restored']: raise GateError('Stable recovery failed')
            state['status']=state['training_status']
            active=False; write_json(statefile,state); return state
        except Exception as e:
            if active:
                try:
                    restored=(state.get('stable_restored') is True if restore_attempted else self.backend.restore_stable() is True)
                except Exception: restored=False
                write_json(statefile,dict(state,status='failed',stable_restored=restored,error_type=type(e).__name__))
                if not restored: raise GateError('Training failed and Stable recovery not confirmed') from e
            if isinstance(e,GateError): raise
            raise GateError(f'Controller failed: {type(e).__name__}') from e
        finally:
            lock.unlink()

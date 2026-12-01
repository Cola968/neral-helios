"""Optional Hugging Face callback. Importing this module never imports torch or transformers."""
import json, math, sys
from pathlib import Path
from monitor import FIELDS

def append_metrics(path,step,target,logs):
    if type(step) is not int or step<0: raise ValueError('invalid step')
    row={'step':step}
    if type(target) is int and target>0:row['max_steps']=target
    nonfinite=[]
    for k,v in logs.items():
        if k not in FIELDS or k in ('step','global_step') or type(v) not in (int,float): continue
        if not math.isfinite(v):
            row[k]=None; nonfinite.append(k)
        else:row[k]=v
    if nonfinite:row['nonfinite_fields']=sorted(nonfinite)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    # One writer: only attach callback on global rank zero. Close flushes each record.
    with path.open('a',encoding='utf-8') as f:f.write(json.dumps(row,allow_nan=False)+'\n')

def create_callback(run_dir):
    from transformers import TrainerCallback
    path=Path(run_dir)/'metrics.jsonl'
    class NeralTelemetryCallback(TrainerCallback):
        warned=False
        def on_log(self,args,state,control,logs=None,**kwargs):
            if getattr(state,'is_world_process_zero',False) and logs:
                try: append_metrics(path,state.global_step,state.max_steps,logs)
                except (OSError,ValueError,TypeError):
                    if not self.warned:
                        print('NERAL telemetry write failed; check local monitor directory',file=sys.stderr,flush=True)
                        self.warned=True
            return control
    return NeralTelemetryCallback()

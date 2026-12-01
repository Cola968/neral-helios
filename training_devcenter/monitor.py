"""Read-only local training monitor. No torch, no GPU allocation, no process control."""
import argparse, json, math, os, re, shutil, subprocess, tempfile, time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
from recovery import inspect_run

FIELDS={'step','global_step','loss','train_loss','eval_loss','learning_rate','grad_norm','tokens_per_second','steps_per_second','train_steps_per_second','epoch','accuracy'}
def number(v):
    return v if type(v) in (float,int) and math.isfinite(v) else None

def tail(path, limit=262144):
    try:
        with path.open('rb') as f:
            f.seek(0,2); size=f.tell(); start=max(0,size-limit); f.seek(start)
            data=f.read(limit)
        if start: data=data.split(b'\n',1)[-1] if b'\n' in data else b''
        return data.decode('utf-8','replace')
    except OSError: return ''

def tail_rows(path):
    raw=tail(path)
    lines=raw.split('\n')[:-1]  # never accept a partially written final record
    rows=[]
    for line in lines[-500:]:
        try:
            row=json.loads(line)
            if isinstance(row,dict): rows.append(row)
        except (ValueError,TypeError): continue
    return rows

def read_state(path):
    try:
        with path.open('rb') as f: data=f.read(4*1024*1024+1)
        if len(data)>4*1024*1024: return {}
        value=json.loads(data)
        return value if isinstance(value,dict) else {}
    except (OSError,ValueError): return {}

def gpu_snapshot():
    try:
        p=subprocess.run(['nvidia-smi','--query-gpu=index,memory.free,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=3,check=True)
        rows=p.stdout.strip().splitlines()
        if len(rows)!=1: return None  # do not silently select wrong GPU
        keys=['index','free_mib','used_mib','total_mib','utilization_pct','temperature_c','power_w']
        values=rows[0].split(',')
        if len(values)!=len(keys): return None
        result={}
        for k,v in zip(keys,values):
            try: result[k]=number(float(v.strip()))
            except ValueError: result[k]=None
        return result
    except (OSError,subprocess.SubprocessError): return None

RULES=[
 ('CUDA_OOM','critical',r'cuda out of memory|outofmemoryerror','GPU-Speicher belegt. Letzten validen Checkpoint sichern; Belegung, Batch und Kontext prüfen.'),
 ('CUDA_KERNEL','error',r'no kernel image|illegal memory access|device-side assert','CUDA-Kernel oder Eingabedaten prüfen; isolierten Smoke-Test durchführen.'),
 ('DISK_FULL','critical',r'no space left|not enough space|disk full','Freien Speicher und Checkpoint-Pfad prüfen; keine Checkpoints automatisch löschen.'),
 ('DEPENDENCY','error',r'modulenotfounderror|importerror|dll load failed','Gepinnte Umgebung prüfen; keine unkontrollierten Paketupdates.'),
 ('CHECKPOINT','error',r'size mismatch|safetensorerror|checkpoint.*(?:corrupt|not found)','Checkpoint, Modellkonfiguration und Adapter-Kompatibilität prüfen.'),
 ('NONFINITE','critical',r'loss[ :=]+(?:nan|inf)\b|non-finite','Loss und Gradienten prüfen; Daten, Maskierung und Lernrate kontrollieren.'),
]
def diagnose(rows, lines, gpu):
    out=[]
    for code,level,pattern,action in RULES:
        if any(re.search(pattern,line,re.I) for line in lines):
            out.append({'code':code,'level':level,'action':action,'source':'log_tail'})
    if (any(type(r.get(k)) in (int,float) and number(r[k]) is None for r in rows for k in FIELDS)
        or any(isinstance(r.get('nonfinite_fields'),list) and any(isinstance(k,str) and k in FIELDS for k in r['nonfinite_fields']) for r in rows)):
        if not any(x['code']=='NONFINITE' for x in out):
            out.append({'code':'NONFINITE','level':'critical','action':'Nichtendliche Metrik; Loss, Gradienten und Daten prüfen.','source':'metrics'})
    if gpu and number(gpu.get('free_mib')) is not None and gpu['free_mib']<1024:
        out.append({'code':'LOW_VRAM','level':'warning','action':'Weniger als 1024 MiB frei; GPU-Reserve prüfen.','source':'gpu'})
    return out

def collect(root, *, gpu=True, stale_after=120, log_name='train.log'):
    root=Path(root)
    path=root/'metrics.jsonl'; hf=root/'trainer_state.json'
    rows=tail_rows(path); state=read_state(hf)
    candidates=[]
    if rows: candidates.append((path,rows))
    hist=state.get('log_history')
    if isinstance(hist,list) and any(isinstance(x,dict) for x in hist):
        candidates.append((hf,[x for x in hist[-500:] if isinstance(x,dict)]))
    def mtime(p):
        try:return p.stat().st_mtime
        except OSError:return 0
    source,rows=max(candidates,key=lambda x:mtime(x[0])) if candidates else (None,[])
    age=max(0,time.time()-mtime(source)) if source else None
    status='unknown' if source is None else 'stale' if age>stale_after else 'recent_metrics'
    latest=rows[-1] if rows else {}
    step=number(latest.get('step',latest.get('global_step')))
    if source==hf and number(state.get('global_step')) is not None: step=number(state['global_step'])
    target=number(state.get('max_steps')) if source==hf else number(latest.get('max_steps'))
    lines=tail(root/log_name,65536).splitlines()[-100:]
    hardware=gpu_snapshot() if gpu else None
    return {'schema':1,'observed_at':time.time(),'state':status,'metric_age_seconds':age,
            'metric_source':source.name if source else None,'step':step,'target':target,
            'history':[{k:number(v) for k,v in r.items() if k in FIELDS} for r in rows[-100:]],
            'gpu':hardware,'diagnostics':diagnose(rows,lines,hardware),'local_log_tail':lines,
            'evaluation':inspect_run(root/'evaluation.sqlite',stale_after=stale_after)}

def safe_export(s):
    # Numeric metric allowlist and fixed diagnostic codes only; never export raw logs, paths or prompts.
    result={k:s.get(k) for k in ('schema','observed_at','state','metric_age_seconds','metric_source','step','target')}
    result['history']=[{k:number(v) for k,v in r.items() if k in FIELDS} for r in s.get('history',[])]
    result['gpu']={k:number(v) for k,v in s['gpu'].items() if k in {'index','free_mib','used_mib','total_mib','utilization_pct','temperature_c','power_w'}} if s.get('gpu') else None
    result['diagnostics']=[{k:d[k] for k in ('code','level','action','source')} for d in s.get('diagnostics',[])]
    ev=s.get('evaluation')
    result['evaluation']={k:ev.get(k) for k in ('state','heartbeat_age_seconds','total','completed','correct','error_code')} if ev else None
    return result

def atomic_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    name=None
    try:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,delete=False) as f:
            name=f.name; json.dump(value,f,ensure_ascii=False,allow_nan=False); f.flush(); os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        if name and os.path.exists(name): os.unlink(name)

def preflight(root,checkpoint,dataset,min_free_gib=10):
    root,checkpoint,dataset=map(Path,(root,checkpoint,dataset))
    if number(min_free_gib) is None or min_free_gib<0: raise ValueError('invalid disk limit')
    checks={'run_directory':root.is_dir(),'checkpoint_exists':checkpoint.is_dir() or checkpoint.is_file(),
            'dataset_exists':dataset.is_file() and dataset.stat().st_size>0}
    try: checks['disk_free']=shutil.disk_usage(root).free>=min_free_gib*1024**3
    except OSError: checks['disk_free']=False
    return {'passed':all(checks.values()),'checks':checks,'scope':'filesystem_only','not_checked':['checkpoint integrity','dataset quality','GPU ownership','CUDA compatibility','training smoke']}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run-dir',required=True,type=Path)
    p.add_argument('--log-name',default='train.log')
    p.add_argument('--no-gpu',action='store_true')
    p.add_argument('--port',type=int,default=8790)
    p.add_argument('--export',type=Path)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--dataset',type=Path)
    p.add_argument('--min-free-gib',type=float,default=10)
    p.add_argument('--stale-after',type=float,default=120)
    a=p.parse_args()
    if not a.run_dir.is_dir(): p.error('run directory missing')
    if Path(a.log_name).name!=a.log_name or '/' in a.log_name or '\\' in a.log_name: p.error('log-name must be a basename')
    if a.stale_after<=0 or not math.isfinite(a.stale_after): p.error('invalid stale interval')
    if a.checkpoint or a.dataset:
        if not (a.checkpoint and a.dataset): p.error('both checkpoint and dataset required')
        report=preflight(a.run_dir,a.checkpoint,a.dataset,a.min_free_gib)
        print(json.dumps(report,indent=2)); return 0 if report['passed'] else 2
    def status(): return collect(a.run_dir,gpu=not a.no_gpu,stale_after=a.stale_after,log_name=a.log_name)
    if a.export:
        atomic_json(a.export,safe_export(status())); return 0
    page=Path(__file__).with_name('dashboard.html').read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.headers.get('Host') not in (f'127.0.0.1:{a.port}',f'localhost:{a.port}'):
                self.send_error(403); return
            path=urlsplit(self.path).path
            if path=='/': data=page; kind='text/html; charset=utf-8'
            elif path=='/api/status':
                data=json.dumps(status(),ensure_ascii=False,allow_nan=False).encode(); kind='application/json; charset=utf-8'
            elif path=='/api/export':
                data=json.dumps(safe_export(status()),ensure_ascii=False,allow_nan=False).encode(); kind='application/json; charset=utf-8'
            else: self.send_error(404); return
            self.send_response(200); self.send_header('Content-Type',kind)
            self.send_header('Cache-Control','no-store'); self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Cross-Origin-Resource-Policy','same-origin')
            self.send_header('Content-Security-Policy',"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            if path=='/api/export': self.send_header('Content-Disposition','attachment; filename="neral-diagnostics.json"')
            self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
        def log_message(self,*args): pass
    print(f'NERAL Entwicklungszentrale: http://127.0.0.1:{a.port}',flush=True)
    with ThreadingHTTPServer(('127.0.0.1',a.port),Handler) as server: server.serve_forever()
if __name__=='__main__': raise SystemExit(main())

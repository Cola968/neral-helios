from __future__ import annotations
import argparse,datetime as dt,json,math,os,pathlib,subprocess,tempfile,threading,time,tkinter as tk,uuid
from tkinter import ttk

def now_iso():
    return dt.datetime.now().astimezone().isoformat(timespec="milliseconds")
def number(v):
    try: x=float(v)
    except (TypeError,ValueError): return None
    return x if math.isfinite(x) else None
def parse_gpu_csv(text):
    keys=("vram_used_mib","vram_total_mib","gpu_utilization_pct","temperature_c","power_w")
    fields=[x.strip() for x in text.strip().split(",")]
    return {k:number(v) for k,v in zip(keys,fields)} if len(fields)>=5 else {k:None for k in keys}
def sample_gpu():
    try:
        flags=getattr(subprocess,"CREATE_NO_WINDOW",0) if os.name=="nt" else 0
        r=subprocess.run(["nvidia-smi","--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw","--format=csv,noheader,nounits"],capture_output=True,text=True,encoding="utf-8",timeout=2,check=True,creationflags=flags)
    except (OSError,subprocess.SubprocessError): return parse_gpu_csv("")
    lines=r.stdout.splitlines()
    return parse_gpu_csv(lines[0] if lines else "")
class GpuTelemetrySampler:
    """Poll GPU telemetry off the Tk thread, preferring NVML when installed."""
    def __init__(self,interval=1.0):
        self.interval=max(.1,float(interval)); self._stop=threading.Event(); self._lock=threading.Lock()
        self._value=parse_gpu_csv(""); self._thread=None
    def start(self):
        if self._thread and self._thread.is_alive(): return
        self._thread=threading.Thread(target=self._run,name="neral-gpu-telemetry",daemon=True); self._thread.start()
    def snapshot(self):
        with self._lock: return dict(self._value)
    def close(self,timeout=3.0):
        self._stop.set()
        if self._thread and self._thread is not threading.current_thread(): self._thread.join(timeout=max(0,float(timeout)))
        return not (self._thread and self._thread.is_alive())
    @staticmethod
    def _nvml_start():
        pynvml=None; initialized=False
        try:
            import pynvml
            pynvml.nvmlInit()
            initialized=True
            return pynvml,pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            if initialized:
                try: pynvml.nvmlShutdown()
                except Exception: pass
            return None,None
    @staticmethod
    def _nvml_sample(nvml,handle):
        def attempt(fn):
            try: return fn()
            except Exception: return None
        mem=attempt(lambda:nvml.nvmlDeviceGetMemoryInfo(handle))
        util=attempt(lambda:nvml.nvmlDeviceGetUtilizationRates(handle))
        temp=attempt(lambda:nvml.nvmlDeviceGetTemperature(handle,nvml.NVML_TEMPERATURE_GPU))
        power=attempt(lambda:nvml.nvmlDeviceGetPowerUsage(handle))
        return {"vram_used_mib":number(mem.used/1048576) if mem else None,
                "vram_total_mib":number(mem.total/1048576) if mem else None,
                "gpu_utilization_pct":number(util.gpu) if util else None,
                "temperature_c":number(temp),"power_w":number(power/1000) if power is not None else None}
    def _run(self):
        nvml,handle=self._nvml_start()
        try:
            while not self._stop.is_set():
                sample=self._nvml_sample(nvml,handle) if nvml and handle else sample_gpu()
                if nvml and all(v is None for v in sample.values()): sample=sample_gpu()
                with self._lock: self._value=sample
                self._stop.wait(self.interval)
        finally:
            if nvml:
                try: nvml.nvmlShutdown()
                except Exception: pass
def write_control(path,command):
    if command not in ("pause","resume","game"): raise ValueError("Unknown Training Center command")
    path=pathlib.Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix="control-",suffix=".tmp",dir=str(path.parent))
    try:
        with os.fdopen(fd,"w",encoding="utf-8",newline="\n") as f:
            json.dump({"command":command,"updated_at":now_iso()},f); f.write("\n"); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    except BaseException:
        try: os.unlink(tmp)
        except OSError: pass
        raise
class TrainingCenterSession:
    def __init__(self,out,*,total_examples,pause_resume_enabled,managed_pause=False,clock=time.monotonic):
        self.out=pathlib.Path(out); self.out.mkdir(parents=True,exist_ok=True)
        self.events=self.out/"training_events.jsonl"; self.logs=self.out/"training.log"
        self.control=self.out/"control.json"; self.ready=self.out/"training_center.ready"; self.error=self.out/"training_center_ui_error.txt"
        self.total_examples=total_examples; self.pause_resume_enabled=pause_resume_enabled
        self.managed_pause=managed_pause
        self.ready=self.out/f"training_center.ready.{uuid.uuid4().hex}"
        self.error=self.out/f"training_center_ui_error.{uuid.uuid4().hex}.txt"
        self.clock=clock; self.started=None; self.start_step=0; self.start_tokens=0; self.elapsed_offset=0.0; self.examples=0; self.tokens=0; self.lock=threading.Lock(); self.pause_pending=False
        self._recover_progress()
    def _recover_progress(self):
        if not self.events.is_file():return
        try: rows=[json.loads(line) for line in self.events.read_text(encoding="utf-8").splitlines() if line.strip()]
        except (OSError,json.JSONDecodeError):return
        for e in rows:
            if e.get("kind")=="batch_progress":
                self.examples=max(self.examples,int(e.get("examples_processed",0)))
                self.tokens=max(self.tokens,int(e.get("tokens_processed",0)))
            self.elapsed_offset=max(self.elapsed_offset,number(e.get("elapsed_seconds")) or 0.0)
    def elapsed(self):
        return self.elapsed_offset+(max(0,self.clock()-self.started) if self.started is not None else 0.0)
    def emit(self,kind,**values):
        e={"timestamp":now_iso(),"kind":kind,**values}; line=json.dumps(e,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n"
        with self.lock:
            with self.events.open("a",encoding="utf-8",newline="\n") as f:
                f.write(line); f.flush(); os.fsync(f.fileno())
            if kind=="log":
                with self.logs.open("a",encoding="utf-8",newline="\n") as f:
                    f.write(f"{e['timestamp']} [{e.get('level','INFO')}] {e.get('message','')}\n"); f.flush(); os.fsync(f.fileno())
        return e
    def log(self,message,level="INFO",**fields): return self.emit("log",level=level,message=message,**fields)
    def record_benchmark(self,name,correct,total,*,suite_sha256,model_id,details=None):
        if not isinstance(name,str) or not name.strip() or type(correct) is not int or type(total) is not int or total<1 or not 0<=correct<=total:
            raise ValueError("Benchmark result requires a name and bounded integer score")
        if not isinstance(suite_sha256,str) or len(suite_sha256)!=64 or not isinstance(model_id,str) or not model_id.strip():
            raise ValueError("Benchmark suite hash and actual model ID are required")
        return self.emit("benchmark",name=name,correct=correct,total=total,
                         accuracy=correct/total,suite_sha256=suite_sha256,
                         model_id=model_id,details=details or {})
    def begin(self,steps,epochs,*,start_step=0,model_id=None):
        if self.started is not None:
            self.elapsed_offset=self.elapsed()
        self.started=self.clock()
        self.start_step=start_step
        self.start_tokens=self.tokens
        cp="Waiting for first checkpoint" if self.pause_resume_enabled else "Disabled: no checkpoint policy for this run"
        if start_step and self.pause_resume_enabled:
            cp=f"Verified resume boundary: step {start_step}"
        self.emit("status",status="training",global_step=start_step,total_steps=steps,total_examples=self.total_examples,epochs=epochs,
                  pause_resume_enabled=self.pause_resume_enabled,checkpoint_status=cp,managed_pause=self.managed_pause,model_id=model_id)
        self.log("Optimizer training started.")
    def suspend_clock(self):
        self.elapsed_offset=self.elapsed()
        self.started=None
    def active_seconds(self):
        return max(0,self.clock()-self.started) if self.started is not None else None
    def measured_token_rate(self):
        active=self.active_seconds()
        return (self.tokens-self.start_tokens)/active if active and self.tokens>self.start_tokens else None
    def record_batch(self,n_examples,n_tokens):
        if n_examples<0 or n_tokens<0: raise ValueError("Negative batch count")
        self.examples+=n_examples; self.tokens+=n_tokens
        elapsed=self.elapsed()
        self.emit("batch_progress",examples_processed=self.examples,total_examples=self.total_examples,
                  tokens_processed=self.tokens,tokens_per_second=self.measured_token_rate(),elapsed_seconds=elapsed)
    def metrics(self,step,total,epoch,logs=None):
        from scripts.neral_training_progress import estimate_remaining
        elapsed=self.elapsed() if self.started is not None else (self.elapsed_offset or None)
        progress=min(100,max(0,100*step/total)) if total and total>0 else None
        eta=estimate_remaining(step,total,self.start_step,self.active_seconds())
        d=logs or {}
        return {"progress_percent":progress,"epoch":number(epoch),"global_step":step,"total_steps":total,
            "examples_processed":self.examples,"total_examples":self.total_examples,"tokens_processed":self.tokens,
            "tokens_per_second":self.measured_token_rate(),"elapsed_seconds":elapsed,"eta_seconds":eta,
            "loss":number(d.get("loss")),"learning_rate":number(d.get("learning_rate")),
            "gradient_norm":number(d.get("grad_norm",d.get("gradient_norm"))),
            "eval_loss":number(d.get("eval_loss")),"gpu":sample_gpu()}
    def start_window(self,repo_root,python_executable,*,cpu_only=False):
        if os.name!="nt": raise RuntimeError("Training Center requires Windows")
        pythonw=pathlib.Path(python_executable).with_name("pythonw.exe")
        if not pythonw.is_file(): raise FileNotFoundError("pythonw.exe is required")
        if self.ready.exists(): raise FileExistsError("Training Center ready marker exists")
        argv=[str(pythonw),"-B","-m","scripts.neral_training_center","--events",str(self.events),"--control",str(self.control),"--ready",str(self.ready),"--error",str(self.error)]
        if cpu_only: argv.append("--cpu-only")
        flags=getattr(subprocess,"DETACHED_PROCESS",0)|getattr(subprocess,"CREATE_NEW_PROCESS_GROUP",0)
        self.ui=subprocess.Popen(argv,cwd=str(repo_root),stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,close_fds=True,creationflags=flags)
        deadline=self.clock()+15
        while self.clock()<deadline:
            if self.ready.is_file(): self.log("Separate Training Center window is ready."); return
            if self.ui.poll() is not None:
                detail=self.error.read_text(encoding="utf-8") if self.error.exists() else ""
                raise RuntimeError("Training Center startup failed: "+detail)
            time.sleep(.1)
        self.ui.terminate(); raise TimeoutError("Training Center did not become ready")
    def command(self):
        try: v=json.loads(self.control.read_text(encoding="utf-8")).get("command")
        except (OSError,json.JSONDecodeError): return None
        return v if v in ("pause","resume","game") else None
    def pause_after_save(self):
        self.emit("status",status="paused",pause_resume_enabled=True,checkpoint_status="Resumable checkpoint saved")
        self.log("Paused at checkpoint boundary.")
        while self.command()=="pause": time.sleep(.25)
        self.pause_pending=False
        self.emit("status",status="training",pause_resume_enabled=True,checkpoint_status="Resumed after checkpoint")
        self.log("Training resumed after checkpoint.")
def build_trainer_callback(base,session,*,resume_identity=None):
    class Callback(base):
        def on_train_begin(self,args,state,control,**kw):
            session.begin(getattr(state,"max_steps",None),number(getattr(state,"num_train_epochs",None))); return control
        def on_log(self,args,state,control,logs=None,**kw):
            m=session.metrics(int(getattr(state,"global_step",0)),getattr(state,"max_steps",None),getattr(state,"epoch",None),logs)
            session.emit("metrics",**m)
            session.log(f"step {m['global_step']}/{m['total_steps']} loss={m['loss']} grad_norm={m['gradient_norm']} lr={m['learning_rate']}",metrics=m); return control
        def on_step_end(self,args,state,control,**kw):
            if session.command()!="pause": return control
            if not session.pause_resume_enabled:
                session.log("Pause unavailable: this run has no resumable checkpoint policy.",level="WARNING"); return control
            control.should_save=True; session.pause_pending=True
            session.emit("status",status="pause_requested",pause_resume_enabled=True,checkpoint_status="Saving checkpoint at step boundary")
            session.log("Pause requested; saving after this optimizer step."); return control
        def on_save(self,args,state,control,**kw):
            output=pathlib.Path(getattr(args,"output_dir",".")); saved=sorted(output.glob("checkpoint-*"),key=lambda p:p.stat().st_mtime if p.exists() else 0)
            latest=str(saved[-1]) if saved else None
            if latest and resume_identity:
                from scripts.neral_training_checkpoint_policy import write_resume_manifest
                write_resume_manifest(latest,**resume_identity,
                    global_step=int(getattr(state,"global_step",0)))
            session.emit("checkpoint",checkpoint_path=latest,checkpoint_status="Checkpoint saved" if latest else "Save event had no checkpoint directory")
            if session.pause_pending: session.pause_after_save()
            return control
        def on_train_end(self,args,state,control,**kw):
            session.emit("status",status="training_loop_complete",global_step=int(getattr(state,"global_step",0)),total_steps=getattr(state,"max_steps",None))
            session.log("Optimizer loop ended."); return control
    return Callback()
def fmt(v,d=0):
    n=number(v); return "--" if n is None else f"{n:.{d}f}"
def duration(v):
    n=number(v)
    if n is None: return "--"
    h,r=divmod(max(0,int(n)),3600); m,s=divmod(r,60); return f"{h:02d}:{m:02d}:{s:02d}"
def merge_metrics(previous,event):
    """Keep last measured values when trailing Trainer events contain None."""
    merged=dict(previous)
    for key,value in event.items():
        if key=="gpu" and isinstance(value,dict):
            gpu=dict(merged.get("gpu",{})); gpu.update({k:v for k,v in value.items() if v is not None}); merged[key]=gpu
        elif value is not None: merged[key]=value
    return merged
class Graph(tk.Canvas):
    def __init__(self,parent,title,color):
        super().__init__(parent,height=105,background="#111827",highlightthickness=1,highlightbackground="#334155")
        self.title=title; self.color=color; self.values=[]
    def add(self,v):
        n=number(v)
        if n is not None: self.values=(self.values+[n])[-120:]; self.draw()
    def draw(self):
        self.delete("all"); w=max(240,self.winfo_width()); h=max(95,self.winfo_height())
        self.create_text(12,7,anchor="nw",text=self.title,fill="#e5e7eb",font=("Segoe UI",10,"bold"))
        if not self.values: self.create_text(w/2,h/2,text="Waiting for measured values",fill="#94a3b8"); return
        lo,hi=min(self.values),max(self.values)
        if math.isclose(lo,hi): pad=max(abs(lo)*.05,.001); lo-=pad; hi+=pad
        l,r,t,b=48,w-12,30,h-16; pts=[]; den=max(1,len(self.values)-1)
        self.create_text(l-4,t,anchor="e",text=f"{hi:.4g}",fill="#94a3b8"); self.create_text(l-4,b,anchor="e",text=f"{lo:.4g}",fill="#94a3b8")
        self.create_line(l,b,r,b,fill="#475569")
        for i,v in enumerate(self.values): pts.extend((l+(r-l)*i/den,b-(v-lo)*(b-t)/(hi-lo)))
        if len(pts)>=4: self.create_line(*pts,fill=self.color,width=2)
        else: self.create_oval(pts[0]-3,pts[1]-3,pts[0]+3,pts[1]+3,fill=self.color)
class App:
    def __init__(self,events,control,ready,error,*,cpu_only=False):
        self.events=events; self.control=control; self.ready=ready; self.error=error; self.offset=0; self.pending=b""; self.data={}
        self.telemetry=GpuTelemetrySampler()
        self.root=tk.Tk(); self.root.title("NERAL Training Center"); self.root.geometry("1180x900"); self.root.minsize(980,720); self.root.configure(bg="#0b1120")
        self.build(); self.root.protocol("WM_DELETE_WINDOW",self.close)
        if not cpu_only: self.telemetry.start()
        self.root.after(100,self.refresh)
    def close(self):
        self.telemetry.close(); self.root.destroy()
    def build(self):
        s=ttk.Style(self.root)
        try: s.theme_use("clam")
        except tk.TclError: pass
        s.configure("TFrame",background="#0b1120"); s.configure("Card.TFrame",background="#111827")
        s.configure("TLabel",background="#0b1120",foreground="#e5e7eb",font=("Segoe UI",9))
        s.configure("Card.TLabel",background="#111827",foreground="#e5e7eb")
        s.configure("Value.TLabel",background="#111827",foreground="#7dd3fc",font=("Segoe UI Semibold",12))
        s.configure("Title.TLabel",background="#0b1120",foreground="#e5e7eb",font=("Segoe UI Semibold",19))
        s.configure("Horizontal.TProgressbar",troughcolor="#1f2937",background="#38bdf8")
        box=ttk.Frame(self.root,padding=14); box.pack(fill="both",expand=True)
        head=ttk.Frame(box); head.pack(fill="x"); ttk.Label(head,text="NERAL Training Center",style="Title.TLabel").pack(side="left")
        self.status=tk.StringVar(value="Waiting for trainer events"); ttk.Label(head,textvariable=self.status).pack(side="right")
        self.pt=tk.StringVar(value="Progress: --"); ttk.Label(box,textvariable=self.pt).pack(anchor="w",pady=(10,3))
        self.bar=ttk.Progressbar(box,maximum=100); self.bar.pack(fill="x",pady=(0,8))
        specs=[("Epoch","epoch"),("Optimizer steps","steps"),("Examples","examples"),("Tokens/sec","tokens"),
               ("Elapsed","elapsed"),("Remaining","remaining"),("Loss","loss"),("Learning rate","lr"),
               ("Gradient norm","grad"),("VRAM used/total","vram"),("GPU utilization","util"),
               ("Temperature","temp"),("Power","power"),("Checkpoint","checkpoint")]
        grid=ttk.Frame(box); grid.pack(fill="x"); self.values={}
        for i,(label,key) in enumerate(specs):
            c=ttk.Frame(grid,style="Card.TFrame",padding=7); c.grid(row=i//7,column=i%7,sticky="nsew",padx=3,pady=3)
            ttk.Label(c,text=label,style="Card.TLabel").pack(anchor="w"); v=tk.StringVar(value="--"); self.values[key]=v
            ttk.Label(c,textvariable=v,style="Value.TLabel").pack(anchor="w")
        for i in range(7): grid.columnconfigure(i,weight=1)
        gf=ttk.Frame(box); gf.pack(fill="x",pady=6)
        self.graphs={"loss":Graph(gf,"Training loss","#fb7185"),"learning_rate":Graph(gf,"Learning rate","#38bdf8"),"gradient_norm":Graph(gf,"Gradient norm","#a78bfa"),"eval_loss":Graph(gf,"Validation loss","#34d399")}
        for g in self.graphs.values(): g.pack(fill="x",pady=3)
        controls=ttk.Frame(box); controls.pack(fill="x")
        self.pause=ttk.Button(controls,text="Pause after checkpoint",command=lambda:self.send("pause")); self.pause.pack(side="left")
        self.resume=ttk.Button(controls,text="Resume",command=lambda:self.send("resume")); self.resume.pack(side="left",padx=6)
        self.game=ttk.Button(controls,text="Game mode",command=lambda:self.send("game")); self.game.pack(side="left")
        self.pause.state(["disabled"]); self.resume.state(["disabled"]); self.game.state(["disabled"])
        self.note=tk.StringVar(value="Unavailable: this run has no resumable checkpoint policy."); ttk.Label(controls,textvariable=self.note).pack(side="left",padx=8)
        bench=ttk.Frame(box); bench.pack(fill="x",pady=(7,0)); ttk.Label(bench,text="Paired benchmark results").pack(anchor="w")
        self.benchmark_view=tk.Text(bench,height=4,bg="#111827",fg="#a7f3d0",insertbackground="#e5e7eb",relief="flat",wrap="word",font=("Consolas",9),state="disabled")
        self.benchmark_view.pack(fill="x")
        frame=ttk.Frame(box); frame.pack(fill="both",expand=True,pady=(7,0)); ttk.Label(frame,text="Timestamped live logs").pack(anchor="w")
        body=tk.Frame(frame,bg="#111827"); body.pack(fill="both",expand=True); scroll=ttk.Scrollbar(body,orient="vertical")
        self.log=tk.Text(body,bg="#111827",fg="#e5e7eb",insertbackground="#e5e7eb",relief="flat",wrap="word",font=("Consolas",9),yscrollcommand=scroll.set,state="disabled")
        scroll.configure(command=self.log.yview); self.log.pack(side="left",fill="both",expand=True); scroll.pack(side="right",fill="y")
    def send(self,c): write_control(self.control,c); self.status.set(c.capitalize()+" requested")
    def addlog(self,s):
        self.log.configure(state="normal"); self.log.insert("end",s+"\n"); self.log.see("end"); self.log.configure(state="disabled")
    def add_benchmark(self,e):
        self.benchmark_view.configure(state="normal")
        self.benchmark_view.insert("end",f"{e.get('timestamp','--')} | {e.get('name')} | {e.get('model_id')} | {e.get('correct')}/{e.get('total')} ({100*e.get('accuracy',0):.1f}%) | suite {e.get('suite_sha256')}\n")
        self.benchmark_view.see("end"); self.benchmark_view.configure(state="disabled")
    def apply(self,e):
        k=e.get("kind")
        if k=="log": self.addlog(f"{e.get('timestamp','--')} [{e.get('level','INFO')}] {e.get('message','')}")
        if k=="metrics":
            self.data=merge_metrics(self.data,e)
            for name,g in self.graphs.items(): g.add(e.get(name))
        elif k in ("batch_progress","status","checkpoint","run_config"): self.data.update(e)
        elif k=="benchmark":
            self.add_benchmark(e)
        if k=="status":
            self.status.set(str(e.get("status","Training")))
            if self.data.get("model_id"):
                self.root.title("NERAL Training Center | "+str(self.data["model_id"]))
            available=bool(self.data.get("pause_resume_enabled"))
            managed=bool(self.data.get("managed_pause"))
            phase=e.get("status")
            self.note.set("Pause at a checkpoint boundary." if available else "Unavailable: this run has no resumable checkpoint policy.")
            if phase=="training" and not available and not e.get("checkpoint_status"):
                self.data["checkpoint_status"]="Disabled: no checkpoint policy for this run"
            self.pause.state(["!disabled"] if available and phase=="training" else ["disabled"])
            self.game.state(["!disabled"] if managed and available and phase=="training" else ["disabled"])
            self.resume.state(["disabled"])
            if phase in ("paused","game_ready"):
                self.pause.state(["disabled"])
                self.resume.state(["!disabled"] if available else ["disabled"])
                if managed:
                    self.note.set("VRAM release confirmed." if e.get("vram_release_confirmed") else "Worker stopped. CPU mode.")
    def read(self):
        try:
            with self.events.open("rb") as f: f.seek(self.offset); data=f.read()
        except OSError: return
        if not data: return
        self.offset+=len(data); parts=(self.pending+data).split(b"\n"); self.pending=parts.pop()
        for raw in parts:
            if raw:
                try: self.apply(json.loads(raw.decode("utf-8")))
                except (UnicodeDecodeError,json.JSONDecodeError): self.addlog(now_iso()+" [WARNING] Incomplete event record.")
    def update(self):
        d=self.data; p=number(d.get("progress_percent"))
        if p is None: self.pt.set("Progress: --")
        else: self.pt.set(f"Progress: {p:.1f}%"); self.bar.configure(value=p)
        step,total=d.get("global_step"),d.get("total_steps")
        if step is not None: self.values["steps"].set(f"{step}/{total}" if total else str(step))
        self.values["epoch"].set(fmt(d.get("epoch"),2))
        ex,allx=d.get("examples_processed"),d.get("total_examples")
        counters_valid=d.get("progress_counters_valid",True)
        self.values["examples"].set((f"{ex}/{allx}" if ex is not None and allx is not None else fmt(ex)) if counters_valid else "-- (unavailable)")
        for key,source,dig in (("tokens","tokens_per_second",1),("loss","loss",5),("lr","learning_rate",7),("grad","gradient_norm",4)):
            self.values[key].set(fmt(d.get(source),dig))
        if not counters_valid: self.values["tokens"].set("--")
        self.values["elapsed"].set(duration(d.get("elapsed_seconds"))); self.values["remaining"].set(duration(d.get("eta_seconds")))
        g=self.telemetry.snapshot(); used,totalm=g.get("vram_used_mib"),g.get("vram_total_mib")
        self.values["vram"].set(f"{fmt(used)}/{fmt(totalm)} MiB" if used is not None and totalm is not None else "Unavailable")
        for key,source,suffix,dig in (("util","gpu_utilization_pct","%",0),("temp","temperature_c"," C",0),("power","power_w"," W",1)):
            val=g.get(source); self.values[key].set(fmt(val,dig)+suffix if val is not None else "Unavailable")
        self.values["checkpoint"].set(str(d.get("checkpoint_status","--")))
    def refresh(self): self.read(); self.update(); self.root.after(1000,self.refresh)
def main():
    p=argparse.ArgumentParser()
    for k in ("events","control","ready","error"): p.add_argument("--"+k,required=True,type=pathlib.Path)
    p.add_argument("--cpu-only",action="store_true")
    a=p.parse_args()
    try:
        app=App(a.events,a.control,a.ready,a.error,cpu_only=a.cpu_only); app.root.update_idletasks(); app.root.update()
        a.ready.write_text(now_iso()+"\n",encoding="utf-8"); app.root.mainloop()
    except BaseException as exc:
        a.error.write_text(f"{type(exc).__name__}: {exc}\n",encoding="utf-8"); raise
    return 0
if __name__=="__main__": raise SystemExit(main())

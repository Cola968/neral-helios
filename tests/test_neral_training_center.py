import json
import types
from scripts import neral_training_center as center

def test_gpu_parser_keeps_unavailable_values():
    assert center.parse_gpu_csv("N/A, 12282, 11, N/A, N/A")=={"vram_used_mib":None,"vram_total_mib":12282.0,"gpu_utilization_pct":11.0,"temperature_c":None,"power_w":None}
    assert center.parse_gpu_csv("bad")["vram_used_mib"] is None

def test_nvidia_smi_fallback_hides_windows_console(monkeypatch):
    seen={}
    class Result: stdout="1200, 12282, 20, 50, 80\n"
    def fake_run(*args,**kwargs): seen.update(kwargs); return Result()
    monkeypatch.setattr(center,"os",types.SimpleNamespace(name="nt"))
    monkeypatch.setattr(center.subprocess,"run",fake_run)
    assert center.sample_gpu()["vram_used_mib"]==1200
    assert seen["creationflags"]==center.subprocess.CREATE_NO_WINDOW

def test_gpu_telemetry_thread_stops_cleanly(monkeypatch):
    import threading
    sampled=threading.Event()
    def fake_sample():
        sampled.set(); return {"vram_used_mib":10.0,"vram_total_mib":100.0,"gpu_utilization_pct":1.0,"temperature_c":40.0,"power_w":5.0}
    monkeypatch.setattr(center,"sample_gpu",fake_sample)
    sampler=center.GpuTelemetrySampler(interval=.02); sampler.start()
    assert sampled.wait(1)
    assert sampler.snapshot()["vram_used_mib"]==10.0
    assert sampler.close(timeout=1)
    assert not sampler._thread.is_alive()

def test_empty_trailing_metrics_keep_last_values_and_graph_samples():
    previous={"loss":1.2,"learning_rate":.00005,"gradient_norm":.8,"gpu":{"vram_used_mib":900.0,"temperature_c":50.0}}
    merged=center.merge_metrics(previous,{"loss":None,"learning_rate":None,"gradient_norm":None,"gpu":{"vram_used_mib":None,"temperature_c":52.0}})
    assert merged["loss"]==1.2 and merged["learning_rate"]==.00005 and merged["gradient_norm"]==.8
    assert merged["gpu"]=={"vram_used_mib":900.0,"temperature_c":52.0}

def test_persistent_timestamped_events_and_logs(tmp_path):
    s=center.TrainingCenterSession(tmp_path,total_examples=300,pause_resume_enabled=False)
    e=s.log("actual trainer log",step=1)
    row=json.loads(s.events.read_text(encoding="utf-8").splitlines()[0])
    assert row["timestamp"]==e["timestamp"] and row["message"]=="actual trainer log"
    assert s.logs.read_text(encoding="utf-8").startswith(e["timestamp"])

def test_progress_examples_tokens_eta_and_real_metrics(tmp_path):
    clock=types.SimpleNamespace(value=10.0)
    s=center.TrainingCenterSession(tmp_path,total_examples=300,pause_resume_enabled=False,clock=lambda:clock.value)
    s.begin(4,1); clock.value=12; s.record_batch(2,40); clock.value=14
    m=s.metrics(2,4,.5,{"loss":1.2,"grad_norm":.8,"learning_rate":.00005})
    assert m["progress_percent"]==50 and m["examples_processed"]==2 and m["tokens_processed"]==40
    assert m["tokens_per_second"]==10 and m["eta_seconds"]==4 and m["loss"]==1.2
    assert m["gradient_norm"]==.8 and m["learning_rate"]==.00005
    assert m["eval_loss"] is None


def test_training_center_recovers_elapsed_progress_for_resumed_run(tmp_path):
    s= center.TrainingCenterSession(tmp_path,total_examples=20,pause_resume_enabled=True)
    s.emit("batch_progress",examples_processed=8,tokens_processed=800,elapsed_seconds=40)
    resumed=center.TrainingCenterSession(tmp_path,total_examples=20,pause_resume_enabled=True,clock=lambda:50.0)
    resumed.begin(10,2)
    assert resumed.examples==8 and resumed.tokens==800 and resumed.elapsed_offset==40
    metrics=resumed.metrics(5,10,1.0,{"eval_loss":.5})
    assert metrics["elapsed_seconds"]==40
    assert metrics["eval_loss"]==.5

def test_completed_step_reports_zero_eta(tmp_path):
    c=types.SimpleNamespace(value=1.0)
    s=center.TrainingCenterSession(tmp_path,total_examples=1,pause_resume_enabled=False,clock=lambda:c.value)
    s.begin(1,1); c.value=3
    assert s.metrics(1,1,1)["eta_seconds"]==0

def test_non_resumable_run_reports_checkpoint_policy_not_smoke_type(tmp_path):
    s=center.TrainingCenterSession(tmp_path,total_examples=600,pause_resume_enabled=False)
    s.begin(60,2)
    status=json.loads(s.events.read_text(encoding="utf-8").splitlines()[0])
    assert status["checkpoint_status"]=="Disabled: no checkpoint policy for this run"

def test_unknown_values_are_not_fabricated():
    assert center.fmt(None)=="--" and center.duration(None)=="--"
    assert center.parse_gpu_csv("N/A,N/A,N/A,N/A,N/A")["power_w"] is None

def test_control_commands_are_allowlisted_and_atomic(tmp_path):
    p=tmp_path/"control.json"; center.write_control(p,"pause")
    assert json.loads(p.read_text())["command"]=="pause"
    center.write_control(p,"resume"); assert json.loads(p.read_text())["command"]=="resume"
    try: center.write_control(p,"stop")
    except ValueError: pass
    else: raise AssertionError("unsupported command accepted")

def test_callback_emits_measured_training_metrics(tmp_path):
    class Base: pass
    s=center.TrainingCenterSession(tmp_path,total_examples=30,pause_resume_enabled=False)
    cb=center.build_trainer_callback(Base,s)
    state=types.SimpleNamespace(max_steps=2,num_train_epochs=1,global_step=0,epoch=0.0)
    ctl=types.SimpleNamespace(should_save=False); cb.on_train_begin(None,state,ctl); s.record_batch(3,60)
    state.global_step,state.epoch=1,.5
    cb.on_log(None,state,ctl,logs={"loss":.7,"grad_norm":1.1,"learning_rate":.00005})
    rows=[json.loads(x) for x in s.events.read_text(encoding="utf-8").splitlines()]
    m=next(x for x in rows if x["kind"]=="metrics")
    assert m["progress_percent"]==50 and m["examples_processed"]==3 and m["tokens_processed"]==60
    assert m["loss"]==.7 and m["gradient_norm"]==1.1 and m["learning_rate"]==.00005

def test_smoke_profile_cannot_pause_without_checkpointing(tmp_path):
    class Base: pass
    s=center.TrainingCenterSession(tmp_path,total_examples=10,pause_resume_enabled=False)
    center.write_control(s.control,"pause"); cb=center.build_trainer_callback(Base,s); ctl=types.SimpleNamespace(should_save=False)
    cb.on_step_end(None,None,ctl)
    assert ctl.should_save is False and "no resumable checkpoint policy" in s.logs.read_text(encoding="utf-8")

def test_checkpointed_pause_saves_and_resumes(tmp_path):
    class Base: pass
    s=center.TrainingCenterSession(tmp_path,total_examples=10,pause_resume_enabled=True)
    center.write_control(s.control,"pause"); cb=center.build_trainer_callback(Base,s); ctl=types.SimpleNamespace(should_save=False)
    cb.on_step_end(None,None,ctl); assert ctl.should_save is True and s.pause_pending
    center.write_control(s.control,"resume")
    cb.on_save(types.SimpleNamespace(output_dir=str(tmp_path)),types.SimpleNamespace(),ctl)
    assert not s.pause_pending
    rows=[json.loads(x) for x in s.events.read_text(encoding="utf-8").splitlines()]
    assert any(x.get("status")=="paused" for x in rows) and any(x.get("status")=="training" for x in rows)

def test_training_center_launches_separate_pythonw_window_and_waits_ready(tmp_path,monkeypatch):
    import pathlib
    scripts=tmp_path/"Scripts"; scripts.mkdir()
    interpreter=scripts/"python.exe"; interpreter.write_text("",encoding="utf-8")
    pythonw=scripts/"pythonw.exe"; pythonw.write_text("",encoding="utf-8")
    repo=tmp_path/"repo"; repo.mkdir()
    seen={}
    class FakeProcess:
        def __init__(self,argv,**kwargs):
            seen["argv"]=argv; seen["cwd"]=kwargs["cwd"]
            ready=pathlib.Path(argv[argv.index("--ready")+1])
            ready.write_text("ready\n",encoding="utf-8")
        def poll(self): return None
        def terminate(self): seen["terminated"]=True
    monkeypatch.setattr(center.subprocess,"Popen",FakeProcess)
    session=center.TrainingCenterSession(tmp_path/"run",total_examples=1,pause_resume_enabled=False)
    session.start_window(repo_root=repo,python_executable=str(interpreter))
    assert seen["argv"][0]==str(pythonw)
    assert "scripts.neral_training_center" in seen["argv"]
    assert seen["cwd"]==str(repo)
    assert session.ready.is_file()

"""Run the bounded V4.7 gate and restore the identified local service on exit."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

from scripts.neral_v47_gpu_probe import GATE_CANARY_SHA, GATE_DATA_SHA, gate_rows
from scripts.neral_v47_pause import PAUSED_EXIT, validate_checkpoint, write_json
from scripts.neral_v47_regression import POLICY, paired, partition_identities, read_frozen_plan
from scripts.neral_v47_sources import private_root, sha_file

WORK = Path(__file__).resolve().parents[1]
SERVE = Path("${NERAL_PRIVATE_PATH}")
STABLE_PY = Path("${NERAL_PRIVATE_PATH}")
VRAM_LIMIT = 10752
MIN_FREE = 10240
PORT = 9692
NO_WINDOW = getattr(subprocess,"CREATE_NO_WINDOW",0)
CONTROL = r"""
import ctypes,os,sys,time
kernel=ctypes.WinDLL("kernel32",use_last_error=True)
target,parent=map(int,sys.argv[1:])
kernel.FreeConsole()
if not kernel.AttachConsole(target):
    raise OSError(ctypes.get_last_error(),"AttachConsole failed")
try:
    values=(ctypes.c_uint*128)()
    length=kernel.GetConsoleProcessList(values,len(values))
    if not 1<=length<=len(values) or target not in values[:length] or set(values[:length])-{target,parent,os.getpid()}:
        raise RuntimeError(f"Stable console is shared: {list(values[:length])}")
    if not kernel.SetConsoleCtrlHandler(None,True) or not kernel.GenerateConsoleCtrlEvent(0,0):
        raise OSError(ctypes.get_last_error(),"Could not send owned console Ctrl+C")
    time.sleep(.6)
finally:
    kernel.FreeConsole()
"""


def read(path):
    return json.loads(Path(path).read_bytes())


def health():
    try:
        with urlopen(f"${NERAL_PRIVATE_PATH}",timeout=3) as response:
            return response.status
    except (OSError,URLError):
        return None


def ps(code):
    return subprocess.check_output(["pwsh","-NoProfile","-Command",code],
        text=True,encoding="utf-8",timeout=15,creationflags=NO_WINDOW).strip()


def gpu():
    output=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,memory.free",
        "--format=csv,noheader,nounits"],text=True,timeout=5,creationflags=NO_WINDOW)
    used,free=map(int,output.strip().split(","))
    return used,free


def owned_listener():
    query=ps(f"@(Get-NetTCPConnection -State Listen -LocalPort {PORT} -ErrorAction SilentlyContinue "
             "| Select-Object -ExpandProperty OwningProcess) | ConvertTo-Json -Compress")
    ids=json.loads(query) if query else []
    if isinstance(ids,int):
        ids=[ids]
    if len(set(ids))!=1:
        raise RuntimeError("Stable requires one identified listening process")
    pid=ids[0]
    row=json.loads(ps(f"Get-CimInstance Win32_Process -Filter 'ProcessId = {pid}' "
        "| Select-Object ProcessId,ParentProcessId,Name,CommandLine | ConvertTo-Json -Compress"))
    parent=json.loads(ps(f"Get-CimInstance Win32_Process -Filter 'ProcessId = {row['ParentProcessId']}' "
        "| Select-Object ProcessId,Name,ExecutablePath,CommandLine | ConvertTo-Json -Compress"))
    token=SERVE.as_posix().lower()
    if (row["Name"].lower()!="python.exe" or Path(parent["ExecutablePath"]).resolve()!=STABLE_PY.resolve()
            or any(token not in r["CommandLine"].replace("\\","/").lower()
                   or not r["CommandLine"].rstrip().endswith("--port 9692") for r in (row,parent))):
        raise RuntimeError("Listener command and owned launcher do not match Stable")
    established=ps(f"@(Get-NetTCPConnection -State Established -LocalPort {PORT} "
                   "-ErrorAction SilentlyContinue).Count")
    if int(established)!=0:
        raise RuntimeError("Stable has active connections")
    return pid,row["ParentProcessId"]


def restore(output):
    if health()==200:
        return 200
    start=subprocess.STARTUPINFO()
    start.dwFlags|=subprocess.STARTF_USESHOWWINDOW
    start.wShowWindow=0
    from scripts.neral_training_recovery import new_recovery_log_dir
    logs = new_recovery_log_dir(output)
    with (logs/"stable.stdout.log").open("xb") as stdout,(logs/"stable.stderr.log").open("xb") as stderr:
        child=subprocess.Popen([str(STABLE_PY),"-B",str(SERVE),"--port",str(PORT)],
            cwd=SERVE.parent,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,startupinfo=start,
            creationflags=subprocess.CREATE_NEW_CONSOLE|subprocess.CREATE_NEW_PROCESS_GROUP)
    deadline=time.monotonic()+120
    while time.monotonic()<deadline:
        if health()==200:
            return 200
        if child.poll() is not None:
            raise RuntimeError(f"Stable restore launcher exited: {child.returncode}")
        time.sleep(1)
    raise RuntimeError("Stable restore did not return HTTP 200 within 120 seconds")


def wait_released():
    history=[]
    for _ in range(25):
        used,free=gpu()
        history.append(dict(used=used,free=free))
        if len(history)>=2 and all(r["free"]>=MIN_FREE for r in history[-2:]):
            return history[-2:]
        time.sleep(.6)
    raise RuntimeError(f"Expected at least {MIN_FREE} MiB free, measured {history[-1]}")


def worker(label, argv, folder, *, deadline, monitor, wanted=0):
    flags=subprocess.CREATE_NEW_PROCESS_GROUP
    env=os.environ.copy()
    env.pop("CUDA_VISIBLE_DEVICES",None)
    env.pop("PYTORCH_ALLOC_CONF",None)
    env.update(PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",PYTHONUTF8="1",
               HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    with ((folder/f"{label}.stdout.log").open("xb") as stdout,
          (folder/f"{label}.stderr.log").open("xb") as stderr,
          (folder/f"{label}.vram.csv").open("x",encoding="utf-8",newline="\n") as log):
        log.write("seconds,used_mib,free_mib\n")
        start=time.monotonic()
        peak=0
        child=subprocess.Popen([sys.executable,"-B","-m",*map(str,argv)], cwd=WORK,env=env,
            stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,creationflags=flags)
        try:
            while child.poll() is None:
                used,free=gpu()
                elapsed=time.monotonic()-start
                log.write(f"{elapsed:.3f},{used},{free}\n")
                log.flush()
                peak=max(peak,used)
                monitor[label]=max(monitor.get(label,0),used)
                if used>=VRAM_LIMIT:
                    raise RuntimeError(f"{label} exceeded the GPU guard at {used} MiB")
                if time.monotonic()>deadline:
                    raise TimeoutError(f"{label} exceeded the maintenance window")
                time.sleep(.09)
        finally:
            if child.poll() is None:
                child.send_signal(signal.CTRL_BREAK_EVENT)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    subprocess.run(["taskkill","/PID",str(child.pid),"/T","/F"],
                          stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=8,creationflags=NO_WINDOW)
                    child.wait(timeout=5)
        if child.returncode!=wanted:
            raise RuntimeError(f"{label} exited {child.returncode}, expected {wanted}; see the worker logs")
    return peak


def rebound_suites(root, data, output):
    old=root/"sealed-suites-v1"
    manifest=read(old/"manifest.json")
    partitions={name:old/f"{name}.jsonl" for name in ("dev25","dev_confirm","holdout")}
    read_frozen_plan(old/"manifest.json",partitions,root/"candidate-v1/screened-partial.jsonl")
    # References were verified before freezing. Their byte identity and all
    # split intersections are checked again for the final dataset.
    if sha_file(data)!=GATE_DATA_SHA:
        raise ValueError("Pinned training data differs")
    identities=partition_identities(partitions,data,verify_reference=lambda row:True)
    if identities!=manifest["suites"]:
        raise ValueError("Sealed development or holdout identity changed")
    local=output/"suites"
    local.mkdir()
    for name,path in partitions.items():
        # Inference revalidates holdout-by-hash only and never grades it.
        shutil.copyfile(path,local/f"{name}.jsonl")
    write_json(local/"manifest.json",dict(manifest,train_sha256=GATE_DATA_SHA))
    return local,manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--confirm",required=True)
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--cpu-embeddings",action="store_true")
    parser.add_argument("--web-live",action="store_true")
    args=parser.parse_args()
    root=private_root()
    if args.confirm!="NERAL-V47-SEALED-GATE-3" or not args.out.resolve().is_relative_to(root):
        raise PermissionError("Only the bounded, private gate is authorized")
    data=root/"sealed-5000-cpu-v1/train-5000.jsonl"
    canary=root/"sealed-5000-cpu-v1/worst_case_canary.jsonl"
    plan=root/"sealed-5000-gpu-preflight-cpu.json"
    rows=gate_rows(data,canary,read(plan))
    args.out.mkdir(exist_ok=False)
    suites,seal=rebound_suites(root,data,args.out)
    if args.prepare_only:
        print(f"CPU-only preflight complete: {len(rows)} rows; final data and frozen splits bound.",flush=True)
        return
    from scripts.neral_v46_eval import image_id
    if image_id()!=seal["docker_image"] or health()!=200:
        raise RuntimeError("Stable health or sealed Docker grader unavailable")
    target=owned_listener()
    report=dict(training_sha256=GATE_DATA_SHA,canary_sha256=GATE_CANARY_SHA,full_training_started=False,
                live_dev25=False,bitwise_resume=False,stable_http_before=200,original_listener=target)
    monitored={}
    stopping=False
    deadline=time.monotonic()+780 if args.cpu_embeddings else time.monotonic()+480
    def run_phase(phase,wanted=0,resume=None):
        if sha_file(data)!=GATE_DATA_SHA:
            raise ValueError("Training bytes changed before gate phase")
        argv=["scripts.neral_v47_gpu_probe","--data",data,"--plan",plan,"--checkpoint",args.checkpoint,
              "--out",args.out/phase,"--canary",canary,"--phase",phase,"--confirm",args.confirm]
        if args.cpu_embeddings:
            argv.append("--cpu-embeddings")
        if resume:
            argv.extend(["--resume-from-checkpoint",resume])
        print(f"Starting {phase}",flush=True)
        worker(phase,argv,args.out,deadline=deadline,monitor=monitored,wanted=wanted)
        return read(args.out/phase/"metrics.json")
    try:
        stopping=True
        subprocess.run([sys.executable,"-B","-c",CONTROL,*map(str,target)],check=True,timeout=10)
        for _ in range(25):
            if health() is None:
                break
            time.sleep(.4)
        else:
            raise RuntimeError("Owned Stable listener did not release the port")
        report["idle_before_workers"]=wait_released()
        print("Stable paused; VRAM release confirmed.",flush=True)
        paused=run_phase("pause",PAUSED_EXIT)
        report["first_two_steps"]=paused["step_seconds"]
        report["canary_peak_mib"]=max(monitored["pause"],paused["sampled_peak_mib"])
        report["canary_headroom_mib"]=VRAM_LIMIT-report["canary_peak_mib"]
        report["headroom_gate_passed"]=report["canary_headroom_mib"]>=250
        mean=sum(x["seconds"] for x in report["first_two_steps"])/2
        report.update(mean_step_seconds=mean,projected_500_step_seconds=500*mean)
        checkpoint=Path(paused["checkpoint"])
        marker=read(checkpoint/"pause_manifest.json")
        ident=marker["identity"]
        if validate_checkpoint(checkpoint,ident)!=20:
            raise RuntimeError("The paused worker failed to publish optimizer, scheduler, RNG and data position")
        report["step2_checkpoint_sha256"]=sha_file(checkpoint/"pause_manifest.json")
        report["after_pause"]=wait_released()
        identity=args.out/"resume-identity.json"
        write_json(identity,ident)
        output=args.out/"dev25.json"
        if sha_file(data)!=GATE_DATA_SHA:
            raise ValueError("Training bytes changed before Dev-25")
        print("Starting independent Dev-25 worker",flush=True)
        worker("dev25",["scripts.neral_v47_dev_inference","--base",args.checkpoint,"--train",data,
            "--suites",suites,"--out",output,"--partition","dev25","--adapter",checkpoint,
            "--resume-identity",identity,"--confirm","NERAL-V47-SEALED-DEVELOPMENT-ONLY","--paired-base"],
            args.out,deadline=deadline,monitor=monitored)
        dev=read(output)
        if dev["checkpoint_sha256"]!=report["step2_checkpoint_sha256"] or dev["suite_sha256"]!=seal["suites"]["dev25"]["sha256"]:
            raise ValueError("Dev-25 results are not bound to the sealed rows and checkpoint")
        def correctness(records):
            if len(records)!=25 or any(type(record["correct"]) is not bool for record in records):
                raise ValueError("Dev-25 requires exactly 25 verified boolean grades")
            return {r["id"]:r["correct"] for r in records}
        old,new=correctness(dev["baseline"]),correctness(dev["results"])
        paired_result=paired(seal["suites"]["dev25"]["members"],old,new)
        flagged=any(r["net_loss"]>=(POLICY["canary_net_total"] if n=="__overall__" else POLICY["canary_net_domain"])
                    for n,r in paired_result.items())
        report.update(live_dev25=True,dev25_baseline=sum(old.values()),dev25_candidate=sum(new.values()),
                      dev25_paired=paired_result,dev25_alert=flagged,
                      dev25_disposition="needs_dev75_confirmation" if flagged else "no_paired_alert")
        report["after_dev25"]=wait_released()
        if validate_checkpoint(checkpoint,ident)!=20 or sha_file(checkpoint/"pause_manifest.json")!=report["step2_checkpoint_sha256"]:
            raise RuntimeError("Dev process changed the checkpoint")
        reference=run_phase("reference")
        report["after_reference"]=wait_released()
        resumed=run_phase("resume",resume=checkpoint)
        report["bitwise_resume"]=reference["final_adapter_sha256"]==resumed["final_adapter_sha256"]
        report["same_sequence_order"]=paused["consumed"]+resumed["consumed"]==reference["consumed"]
        report["reference_adapter_sha256"]=reference["final_adapter_sha256"]
        report["resumed_adapter_sha256"]=resumed["final_adapter_sha256"]
        report["headroom_gate_passed"]=all(peak<=VRAM_LIMIT-250 for peak in monitored.values())
        report["result"]="passed" if report["bitwise_resume"] and report["same_sequence_order"] and report["headroom_gate_passed"] and not flagged else "gate_not_passed"
        if args.web_live:
            report["after_resume"]=wait_released()
            web_result=args.out/"web-live.json"
            print("Starting isolated Research web-and-model API checks",flush=True)
            worker("web-live",["scripts.neral_v47_web_live","--base",args.checkpoint,"--out",web_result],
                   args.out,deadline=time.monotonic()+420,monitor=monitored)
            web=read(web_result)
            report["web_live_passed"]=web["passed"]
            report["web_live_expected"]=web["expected"]

    except BaseException as err:
        report.update(result="failed",error=f"{type(err).__name__}: {err}")
        raise
    finally:
        try:
            if stopping:
                report["stable_http_after"]=restore(args.out)
        except BaseException as err:
            report.update(stable_http_after=None,restore_error=str(err),result="failed")
            raise
        finally:
            report["per_process_peak_mib"]=monitored
            report["overall_gate_peak_mib"]=max(monitored.values(),default=None)
            write_json(args.out/"gate-report.json",report)
            print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()

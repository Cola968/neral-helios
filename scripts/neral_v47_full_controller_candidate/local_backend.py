"""Local adapter binding for the separately reviewed V4.7 schedule controller.

The controller owns the 500-step schedule. This backend binds each 25-step
segment to the qualified text-only Qwen worker and keeps all outputs private.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import signal
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from shutil import copyfileobj

from .controller import GateError, Policy
from scripts.neral_v47_data import jsonl

DATA_SHA = "17d312cd96771e8a4537c27f73a0d75348ffdcb4a3a3796ccf629155ce65add8"
MAX_PEAK_MIB = 10502
HARD_LIMIT_MIB = 10752
MIN_FREE_MIB = 10240
REFERENCE_SETTINGS = dict(do_sample=False, enable_thinking=False, max_new_tokens=384, context_limit=1536)
ROOT = Path(r"${NERAL_PRIVATE_PATH}")
DATA = ROOT / "sealed-5000-cpu-v1" / "train-5000.jsonl"
ORDER = ROOT / "full-500-order-20261129.json"
BASE = Path(r"${NERAL_PRIVATE_PATH}")
WORK = Path(__file__).resolve().parents[2]
CONFIRM = "NERAL-V47-FULL-500-ONE-TIME"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
RELEASE_SETTLE_TIMEOUT_SECONDS = 60.0
RELEASE_SETTLE_CONSECUTIVE_SAMPLES = 3
RELEASE_SETTLE_INTERVAL_SECONDS = 1.0
_NVML_DLL = None


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha_tree(root: Path) -> str:
    entries = []
    for path in sorted(Path(root).rglob("*")):
        if path.is_symlink():
            raise GateError("Reference checkpoint contains a symlink")
        if path.is_file():
            entries.append((path.relative_to(root).as_posix(), sha(path)))
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temp.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def validate_reference_receipt(receipt, *, n, checkpoint_sha256, suite_sha256,
                               baseline, expected_settings=REFERENCE_SETTINGS):
    """Validate the standalone evaluator's output against the frozen contract."""
    if not isinstance(receipt, dict):
        raise GateError("Reference evaluator receipt is not an object")
    if receipt.get("checkpoint_sha256") != checkpoint_sha256:
        raise GateError("Reference evaluator used a different checkpoint")
    if receipt.get("suite_sha256") != suite_sha256:
        raise GateError("Reference evaluator used a different sealed suite")
    if receipt.get("settings") != expected_settings:
        raise GateError("Reference evaluator settings differ from the frozen protocol")
    expected_ids = set(baseline)
    if len(expected_ids) != n or any(type(v) is not bool for v in baseline.values()):
        raise GateError("Frozen baseline is incomplete or invalid")
    maps = {}
    for arm in ("baseline", "results"):
        rows = receipt.get(arm)
        if not isinstance(rows, list) or len(rows) != n:
            raise GateError(f"Reference evaluator {arm} arm is incomplete")
        mapped = {}
        for row in rows:
            if (not isinstance(row, dict) or type(row.get("id")) is not str
                    or type(row.get("correct")) is not bool or row["id"] in mapped
                    or type(row.get("truncated")) is not bool
                    or type(row.get("output_tokens")) is not int
                    or row["output_tokens"] < 0
                    or type(row.get("vram_mib")) not in (int, float)
                    or not math.isfinite(row["vram_mib"])
                    or row["vram_mib"] > HARD_LIMIT_MIB):
                raise GateError(f"Reference evaluator {arm} arm contains an invalid row")
            mapped[row["id"]] = row["correct"]
        if set(mapped) != expected_ids:
            raise GateError(f"Reference evaluator {arm} IDs differ from the frozen suite")
        maps[arm] = mapped
    if maps["baseline"] != baseline:
        raise GateError("Live raw-base results differ from the frozen launch baseline")
    return maps["results"]


def reference_baseline_file_hash(reference_contract, n):
    """Read the baseline hash from either supported serialized key form."""
    filenames = {25: "baseline-dev25.json", 75: "baseline-dev75.json"}
    if type(n) is not int or n not in filenames:
        raise GateError("Unsupported development baseline size")
    hashes = reference_contract.get("baseline_file_sha256")
    if not isinstance(hashes, dict):
        raise GateError("Reference contract has no baseline file hashes")
    value = hashes.get(str(n), hashes.get(filenames[n]))
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise GateError(f"Reference contract is missing a valid Dev-{n} baseline hash")
    return value


def nvidia_sample():
    text = subprocess.check_output([
        "nvidia-smi", "--query-gpu=uuid,name,memory.used,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ], text=True, encoding="utf-8", timeout=5, creationflags=NO_WINDOW).strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) != 1:
        raise GateError("Expected one NVIDIA GPU")
    device, name, used, free, total = (item.strip() for item in lines[0].split(","))
    return dict(uuid=device, name=name, used_mib=int(used), free_mib=int(free), total_mib=int(total),
                timestamp_utc=datetime.now(timezone.utc).isoformat())


def nvml_sample(expected_uuid=None):
    """Read NVML directly without initializing a CUDA context."""
    import ctypes
    global _NVML_DLL
    if _NVML_DLL is None:
        dll = ctypes.WinDLL(os.path.join(os.environ.get("WINDIR", r"${NERAL_PRIVATE_PATH}"),
                                         "System32", "nvml.dll"))
        init = getattr(dll, "nvmlInit_v2")
        init.restype = ctypes.c_int
        rc = init()
        if rc:
            raise GateError(f"NVML initialization failed: {rc}")
        _NVML_DLL = dll
    dll = _NVML_DLL
    class Memory(ctypes.Structure):
        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong),
                    ("used", ctypes.c_ulonglong)]
    get_handle = getattr(dll, "nvmlDeviceGetHandleByUUID_v2", None)
    if get_handle is None:
        get_handle = getattr(dll, "nvmlDeviceGetHandleByUUID")
    get_handle.argtypes = (ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p))
    get_handle.restype = ctypes.c_int
    uuid_value = (expected_uuid or nvidia_sample()["uuid"]).encode("ascii")
    handle = ctypes.c_void_p()
    rc = get_handle(uuid_value, ctypes.byref(handle))
    if rc:
        raise GateError(f"NVML could not bind the pinned GPU UUID: {rc}")
    get_memory = getattr(dll, "nvmlDeviceGetMemoryInfo")
    get_memory.argtypes = (ctypes.c_void_p, ctypes.POINTER(Memory))
    get_memory.restype = ctypes.c_int
    memory = Memory()
    rc = get_memory(handle, ctypes.byref(memory))
    if rc:
        raise GateError(f"NVML memory query failed: {rc}")
    return dict(uuid=expected_uuid or nvidia_sample()["uuid"],
                total_mib=memory.total // 1048576, free_mib=memory.free // 1048576,
                used_mib=memory.used // 1048576,
                timestamp_utc=datetime.now(timezone.utc).isoformat())


def paired_sample(include_processes=True):
    """Read NVIDIA and CUDA memory on one identified adapter."""
    import torch
    before = nvidia_sample()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise GateError("Exactly one local CUDA GPU is required")
    nvml = nvml_sample(before["uuid"])
    name = torch.cuda.get_device_name(0)
    free, total = torch.cuda.mem_get_info(0)
    cuda_sampled_at = datetime.now(timezone.utc).isoformat()
    after = nvidia_sample()
    if (before["uuid"] != after["uuid"] or before["total_mib"] != after["total_mib"]
            or before["name"] != after["name"] or before["name"] != name):
        raise GateError("GPU identity changed during paired VRAM sample")
    cuda = dict(uuid=after["uuid"], free_mib=free // 1048576, total_mib=total // 1048576,
                used_mib=(total-free) // 1048576, timestamp_utc=cuda_sampled_at)
    sources = (before, nvml, cuda, after)
    free_values = [row["free_mib"] for row in sources]
    delta = max(free_values) - min(free_values)
    process_rows = []
    if include_processes:
        proc = subprocess.run(["nvidia-smi","pmon","-c","1"],capture_output=True,text=True,
            encoding="utf-8",timeout=5,creationflags=NO_WINDOW,check=True).stdout.splitlines()
        process_rows = [line.split()[:3] + line.split()[-1:] for line in proc
                        if line.strip() and line.strip()[0].isdigit()]
    # Use the more conservative implied device usage from the available probes.
    cuda_used = cuda["total_mib"] - cuda["free_mib"]
    peak_mib = max(after["used_mib"], nvml["used_mib"], cuda_used)
    conservative_free_mib = min(free_values)
    return dict(uuid=after["uuid"], name=name, nvidia=after, nvidia_smi=after,
                nvml=nvml, cuda=cuda, free_delta_mib=delta,
                conservative_free_mib=conservative_free_mib,
                peak_mib=peak_mib, process_rows=process_rows, sampled_at=time.time())


def external_paired_sample(timeout=45.0):
    """Measure CUDA and SMI in a disposable probe; the controller stays CPU-only."""
    env=os.environ.copy()
    env.update(PYTHONUTF8="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
    result=subprocess.run([sys.executable,"-B","-m",
        "scripts.neral_v47_full_controller_candidate.vram_probe"],cwd=WORK,env=env,
        capture_output=True,text=True,encoding="utf-8",timeout=timeout,
        creationflags=NO_WINDOW,check=False)
    if result.returncode:
        raise GateError(f"Disposable CUDA probe exited {result.returncode}: {result.stderr[-1000:]}")
    try:
        sample=json.loads(result.stdout.strip().splitlines()[-1])
    except (IndexError,json.JSONDecodeError) as exc:
        raise GateError("Disposable CUDA probe returned no valid measurement") from exc
    # The probe has exited before this system-wide reading is taken.
    after=nvidia_sample()
    if after["uuid"]!=sample["uuid"] or after["total_mib"]!=sample["nvidia"]["total_mib"]:
        raise GateError("GPU identity changed across disposable CUDA probe")
    after_nvml=nvml_sample(after["uuid"])
    sample["after_probe_nvidia"]=after
    sample["after_probe_nvml"]=after_nvml
    sample["conservative_free_mib"]=min(sample["conservative_free_mib"],after["free_mib"],
                                          after_nvml["free_mib"])
    free_values=[sample["nvidia"]["free_mib"],sample["nvml"]["free_mib"],
                 sample["cuda"]["free_mib"],after["free_mib"],after_nvml["free_mib"]]
    sample["free_delta_mib"]=max(sample["free_delta_mib"],
        max(free_values)-min(free_values))
    return sample


def external_wddm_sample(adapter_luid, sequence, timeout=45.0):
    """Capture synchronized physical-memory and per-PID WDDM evidence."""
    sample = external_paired_sample(timeout=timeout)
    from .wddm_windows import snapshot
    sample["nvidia_smi"] = sample["after_probe_nvidia"]
    sample["nvml"] = sample["after_probe_nvml"]
    sample["sampled_at_utc"] = datetime.now(timezone.utc).isoformat()
    sample["sequence"] = int(sequence)
    sample["wddm"] = snapshot(sample["uuid"], adapter_luid)
    return sample


def collect_wddm_start_gate(adapter_luid, *, worker_identities=(), timeout_seconds=60):
    """Require three synchronized, identity-bound WDDM/physical samples."""
    from .wddm_idle_alternative import assess_directional_sample, assess_start
    samples=[]
    deadline=time.monotonic()+timeout_seconds
    last_error=None
    sequence=0
    consecutive=0
    while time.monotonic() < deadline and consecutive < RELEASE_SETTLE_CONSECUTIVE_SAMPLES:
        sequence+=1
        remaining=deadline-time.monotonic()
        if remaining <= 0:
            raise GateError("WDDM start gate timed out before three samples")
        try:
            sample=external_wddm_sample(adapter_luid, sequence, timeout=min(45.0,remaining))
            memory = assess_directional_sample(sample)
            sample["directional_memory"] = memory.__dict__
            sample["conservative_free_mib"] = memory.conservative_free_mib
            if sample["conservative_free_mib"] < MIN_FREE_MIB:
                raise GateError("Conservative free VRAM is below 10,240 MiB")
            samples.append(sample)
            consecutive+=1
        except Exception as exc:
            last_error=exc
            samples.clear()
            consecutive=0
        if consecutive < RELEASE_SETTLE_CONSECUTIVE_SAMPLES:
            time.sleep(min(RELEASE_SETTLE_INTERVAL_SECONDS,max(0,deadline-time.monotonic())))
    if len(samples) < RELEASE_SETTLE_CONSECUTIVE_SAMPLES:
        raise GateError(f"WDDM start gate did not produce three consecutive samples: {last_error}")
    assessment=assess_start(samples, expected_gpu_uuid=samples[-1]["uuid"],
                            worker_identities=worker_identities, owner_approval=True)
    if not assessment.ready:
        raise GateError("WDDM start gate failed: "+"; ".join(assessment.reasons))
    return {"assessment":assessment.__dict__,"samples":samples}


def controlled_wddm_negative_test(adapter_luid, *, allocation_mib=64):
    """Prove a real live CUDA allocation is attributed to its exact WDDM PID.

    The test refuses to allocate unless the existing start floor is met, holds
    only a small tensor, then releases it normally and verifies clean samples.
    """
    import tempfile
    from .wddm_idle_alternative import assess_directional_sample, assess_start
    from .wddm_windows import process_tree_identities
    if type(allocation_mib) is not int or not 16 <= allocation_mib <= 64:
        raise GateError("Controlled WDDM test allocation must be 16..64 MiB")
    before=external_paired_sample()
    before_memory=assess_directional_sample(before)
    before["directional_memory"]=before_memory.__dict__
    if before_memory.conservative_free_mib < MIN_FREE_MIB:
        raise GateError("Controlled WDDM test refused: the real VRAM start gate is not met")
    with tempfile.TemporaryDirectory(prefix="neral-v47-wddm-negative-") as temp:
        ready=Path(temp)/"ready"
        release=Path(temp)/"release"
        child_code=(
            "import pathlib,time,torch,sys; "
            f"x=torch.empty(({allocation_mib}*1024*1024,),dtype=torch.uint8,device='cuda'); "
            "x.fill_(1); "
            "torch.cuda.synchronize(); pathlib.Path(sys.argv[1]).write_text('ready',encoding='utf-8'); "
            "deadline=time.monotonic()+45; "
            "exec('while not pathlib.Path(sys.argv[2]).exists() and time.monotonic()<deadline: time.sleep(0.05)'); "
            "del x; torch.cuda.synchronize()"
        )
        env={**os.environ,"PYTHONUTF8":"1"}
        if env.get("CUDA_VISIBLE_DEVICES"):
            raise GateError("Controlled WDDM test requires the existing unmasked single GPU")
        env.pop("CUDA_VISIBLE_DEVICES",None)
        proc=subprocess.Popen([sys.executable,"-B","-c",child_code,str(ready),str(release)],
            cwd=WORK,env=env,
            stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,
            creationflags=NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
        try:
            ready_deadline=time.monotonic()+30
            while not ready.exists() and proc.poll() is None and time.monotonic()<ready_deadline:
                time.sleep(.1)
            if not ready.exists():
                stderr=proc.communicate(timeout=2)[1].decode("utf-8","replace")[-500:]
                raise GateError("Controlled CUDA allocation did not initialize: "+stderr)
            identities=process_tree_identities(proc.pid)
            owned_pids={item["pid"] for item in identities}
            live_samples=[]
            allocation_pid=None
            for sequence in range(1,4):
                row=external_wddm_sample(adapter_luid,sequence,timeout=30)
                usage=[item for item in row["wddm"]["gpu_process_memory"]
                       if item["pid"] in owned_pids]
                if not usage or max(float(item.get("dedicated_mib",0))+float(item.get("shared_mib",0))
                                    for item in usage) <= 0:
                    raise GateError("WDDM did not report the live controlled CUDA allocation: "
                        f"owned_pids={sorted(owned_pids)}, process_identities={identities}, gpu_uuid={row['uuid']}, "
                        f"adapter_luid={row['wddm'].get('adapter_luid')}, complete={row['wddm'].get('complete')}, "
                        f"pid_row={usage}, rows={row['wddm']['gpu_process_memory']}")
                allocation_pid=max(usage,key=lambda item:float(item.get("dedicated_mib",0))+
                                   float(item.get("shared_mib",0)))["pid"]
                live_samples.append(row)
                if sequence<3: time.sleep(.2)
            negative=assess_start(live_samples,expected_gpu_uuid=live_samples[-1]["uuid"],
                worker_identities=identities,owner_approval=True)
            if negative.ready or allocation_pid not in negative.worker_residual_pids:
                raise GateError("Negative WDDM test did not reject the live owned allocation")
            release.write_text("release",encoding="utf-8")
            exit_code=proc.wait(timeout=30)
            if exit_code!=0:
                stderr=proc.stderr.read().decode("utf-8","replace")[-500:]
                raise GateError(f"Controlled allocation process failed to release cleanly: {stderr}")
            # Three post-exit snapshots must contain neither the process nor an
            # allocation attributed to it; desktop allocations are reported
            # but never credited toward physical free memory.
            post=collect_wddm_start_gate(adapter_luid,worker_identities=identities)
            return {"passed":True,"allocation_mib":allocation_mib,"launcher_pid":proc.pid,
                    "allocation_pid":allocation_pid,"owned_process_identities":identities,
                    "negative_detected_live_wddm_allocation":True,
                    "post_exit_release_gate":post["assessment"],
                    "post_exit_min_free_mib":post["assessment"]["conservative_free_mib"]}
        finally:
            if proc.poll() is None:
                release.write_text("release",encoding="utf-8")
                try: proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.terminate(); proc.wait(timeout=5)


class StepLossGate:
    """Pair each optimizer boundary with its following real Trainer log event."""
    def __init__(self, on_step, target, on_metrics=None):
        self.on_step = on_step
        self.target = target
        self.on_metrics = on_metrics
        self.pending = None
        self.pause_requested = False

    def optimizer_step_end(self, step, peak_mib, control):
        if self.pending is not None:
            raise GateError("Missing loss log for the preceding optimizer step")
        self.pending = (step, peak_mib)
        return control

    def logged(self, step, logs, control):
        if not logs or "loss" not in logs:
            return control
        if self.pending is None or self.pending[0] != step:
            raise GateError("Loss log does not match a completed optimizer step")
        loss = logs["loss"]
        if isinstance(loss, bool) or not isinstance(loss, (int, float)) or not math.isfinite(loss):
            raise GateError("Invalid measured optimizer loss")
        if self.on_metrics is not None:
            self.on_metrics(step, dict(logs))
        _, peak_mib = self.pending
        self.pending = None
        pause = self.on_step(step, float(loss), peak_mib)
        self.pause_requested = bool(pause)
        if pause or step >= self.target:
            control.should_save = True
            control.should_training_stop = True
        return control

    def ensure_drained(self):
        if self.pending is not None:
            raise GateError("Training ended before the optimizer loss was logged")


def training_has_started(backend):
    """Distinguish a passed launch gate from an observed optimizer step."""
    return bool(backend is not None and getattr(backend, "optimizer_steps_completed", 0) > 0)


def validate_continuous_segment_end(global_step, target_step, quality_stopped_at=None,
                                   pause_requested=False):
    """Allow an exact canary/segment target while rejecting silent early exit."""
    if type(global_step) is not int or type(target_step) is not int:
        raise GateError("Continuous segment step values must be integers")
    if global_step > target_step:
        raise GateError("Continuous worker crossed its requested segment boundary")
    if global_step < target_step and quality_stopped_at != global_step and not pause_requested:
        raise GateError("Continuous Trainer stopped before its requested segment boundary")
    return True


def split_compute_loss_result(result, return_outputs):
    """Respect Trainer.compute_loss's scalar default and optional tuple form."""
    if return_outputs:
        if not isinstance(result, tuple) or len(result) != 2:
            raise GateError("Trainer did not return (loss, outputs) when requested")
        return result[0], result[1]
    if isinstance(result, tuple):
        raise GateError("Trainer returned outputs although return_outputs was false")
    return result, None


def teardown_trainer_resources(trainer):
    """Detach GPU-owning Trainer references after its complete checkpoint is saved."""
    steps = int(trainer.state.global_step)
    for name in ("model_wrapped", "model", "optimizer", "lr_scheduler", "accelerator"):
        if hasattr(trainer, name):
            setattr(trainer, name, None)
    return steps


class LocalBackend:
    def __init__(self, output: Path, suites: Path, expected, pause_identity, baselines,
                 session=None, *, process_peak=None, continuous=False, wddm_luid=None):
        self.output = Path(output)
        self.suites = Path(suites)
        self.expected = expected
        self.pause_identity = pause_identity
        self.baselines = baselines
        self.session = session
        self.process_peak = process_peak
        self.continuous = bool(continuous)
        self.integrated_evaluations = []
        self.quality_stopped_at = None
        self.idle_used = None
        self.last_worker_identity = None
        self.last_wddm_worker_identity = None
        self.last_wddm_worker_identities = []
        self.wddm_luid = wddm_luid
        self.last_worker_exit_code = None
        self.require_release_settle = False
        self._active = False
        self._watch_stop = threading.Event()
        self._watch_error = None
        self._watch_peak = 0
        self._abort_event = threading.Event()
        self.optimizer_steps_completed = 0
        self.last_valid_checkpoint = None
        self.last_worker_error = None
        self.reference_contract = None
        self.reference_evaluation_bindings = []
        self.stable_restore_attempted = False
        self.stable_restore_error = None

    def preflight(self):
        sample = external_paired_sample()
        from .wddm_idle_alternative import assess_directional_sample
        memory = assess_directional_sample(sample)
        sample["directional_memory"] = memory.__dict__
        sample["conservative_free_mib"] = memory.conservative_free_mib
        if memory.conservative_free_mib < MIN_FREE_MIB:
            raise GateError("Conservative free VRAM is below 10,240 MiB")
        if self.wddm_luid is None:
            from .wddm_windows import resolve_adapter_luid
            self.wddm_luid = resolve_adapter_luid(sample["uuid"])
        if self.session:
            self.session.emit("gpu_preflight", **sample, wddm_adapter_luid=self.wddm_luid)
        return sample["conservative_free_mib"]

    def assert_idle(self, *, allow_nonzero_worker_exit=False):
        if self._active:
            raise GateError("Training/evaluation worker is still active")
        gc.collect()
        def validate(candidate):
            from .wddm_idle_alternative import assess_directional_sample
            memory = assess_directional_sample(candidate)
            candidate["directional_memory"] = memory.__dict__
            after = candidate["after_probe_nvidia"]
            if after.get("uuid") != candidate.get("uuid"):
                raise GateError("Post-worker sample changed GPU identity")
            if after["free_mib"] < MIN_FREE_MIB:
                raise GateError("Free VRAM after disposable probe is below 10,240 MiB")
            if memory.conservative_free_mib < MIN_FREE_MIB:
                raise GateError("Conservative free VRAM is below 10,240 MiB")

        stable_samples = 0
        wddm_samples = []
        waited_seconds = 0.0
        settle_required = self.last_worker_identity is not None or self.require_release_settle
        if not settle_required:
            # Cached evaluations and preflight checks still require a stable
            # device-wide WDDM/physical-memory window, not a single lucky read.
            started = time.monotonic()
            if self.wddm_luid is None:
                from .wddm_windows import resolve_adapter_luid
                self.wddm_luid = resolve_adapter_luid(nvidia_sample()["uuid"])
            report = collect_wddm_start_gate(self.wddm_luid)
            wddm_samples = report["samples"][-RELEASE_SETTLE_CONSECUTIVE_SAMPLES:]
            if (report.get("assessment", {}).get("ready") is not True
                    or len(wddm_samples) != RELEASE_SETTLE_CONSECUTIVE_SAMPLES):
                raise GateError("Idle GPU check did not establish three consecutive WDDM passes")
            for candidate in wddm_samples:
                validate(candidate)
            sample = wddm_samples[-1]
            stable_samples = len(wddm_samples)
            consecutive = stable_samples
            waited_seconds = round(time.monotonic()-started, 3)
        else:
            # Process exit is necessary, but not the release proof. Require
            # three consecutive synchronized device-wide passes against the
            # original idle baseline, with a hard 60-second total deadline.
            started = time.monotonic()
            deadline = started + RELEASE_SETTLE_TIMEOUT_SECONDS
            consecutive = 0
            stable_samples = 0
            best_consecutive = 0
            attempts = 0
            last_error = None
            sample = None
            while time.monotonic() < deadline:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                attempts += 1
                try:
                    if self.wddm_luid is None:
                        raise GateError("WDDM adapter LUID was not qualified before worker launch")
                    candidate = external_wddm_sample(self.wddm_luid, attempts,
                                                     timeout=min(45.0, remaining))
                    validate(candidate)
                    consecutive += 1
                    stable_samples += 1
                    best_consecutive = max(best_consecutive, consecutive)
                    sample = candidate
                    wddm_samples.append(candidate)
                    wddm_samples = wddm_samples[-RELEASE_SETTLE_CONSECUTIVE_SAMPLES:]
                    if consecutive >= RELEASE_SETTLE_CONSECUTIVE_SAMPLES:
                        from .wddm_idle_alternative import assess_start
                        from .wddm_release import same_process_instance_running
                        if self.last_worker_identity is not None:
                            if self.last_worker_exit_code != 0 and not allow_nonzero_worker_exit:
                                raise GateError("Identified GPU worker did not exit cleanly")
                            if same_process_instance_running(self.last_worker_identity):
                                raise GateError("Identified GPU worker process is still running")
                        from .wddm_windows import same_process_identity_running
                        identities = list(self.last_wddm_worker_identities or
                            ([self.last_wddm_worker_identity] if self.last_wddm_worker_identity else []))
                        live_identities=[item for item in identities if same_process_identity_running(item)]
                        if live_identities:
                            raise GateError("An exact PID/start-time identity from the GPU worker tree is still live")
                        assessment = assess_start(
                            wddm_samples, expected_gpu_uuid=candidate["uuid"],
                            worker_identities=identities, owner_approval=True)
                        if not assessment.ready:
                            raise GateError("WDDM worker-allocation release failed: " +
                                            "; ".join(assessment.reasons))
                        candidate["wddm_gate"] = assessment.__dict__
                        last_error = None
                        break
                except Exception as exc:
                    consecutive = 0
                    wddm_samples.clear()
                    last_error = exc if isinstance(exc, GateError) else GateError(
                        f"memory sample failed: {type(exc).__name__}: {exc}")
                remaining = deadline - time.monotonic()
                if remaining > 0 and consecutive < RELEASE_SETTLE_CONSECUTIVE_SAMPLES:
                    time.sleep(min(RELEASE_SETTLE_INTERVAL_SECONDS, remaining))
            waited_seconds = round(min(RELEASE_SETTLE_TIMEOUT_SECONDS,
                max(0.0, time.monotonic() - started)), 3)
            if consecutive < RELEASE_SETTLE_CONSECUTIVE_SAMPLES:
                detail = f"; last failed sample: {last_error}" if last_error else ""
                raise GateError(
                    "GPU memory did not settle within 60 seconds; "
                    f"required {RELEASE_SETTLE_CONSECUTIVE_SAMPLES} consecutive passes, "
                    f"best consecutive run was {best_consecutive} of {stable_samples} passing samples{detail}"
                )
        if self.session:
            self.session.emit("gpu_idle", **sample,
                release_settle=dict(waited_seconds=waited_seconds,
                    consecutive_required=RELEASE_SETTLE_CONSECUTIVE_SAMPLES,
                    consecutive_passes=(consecutive if settle_required else stable_samples),
                    wddm_adapter_luid=self.wddm_luid,
                    worker_identity=self.last_wddm_worker_identity))

    def _check_abort(self):
        if self._abort_event.is_set():
            raise GateError(self._watch_error or "GPU emergency abort requested")

    def _record_peak(self, peak_mib):
        if type(peak_mib) is not int or peak_mib < 0:
            self._watch_error = "GPU peak telemetry is invalid"
            self._abort_event.set()
            return
        self._watch_peak = max(self._watch_peak, peak_mib)
        if peak_mib > HARD_LIMIT_MIB:
            self._watch_error = f"Absolute GPU limit exceeded: {peak_mib} MiB"
        elif peak_mib > MAX_PEAK_MIB:
            self._watch_error = f"GPU qualification target exceeded: {peak_mib} MiB"
        if self._watch_error:
            self._abort_event.set()
        if self.process_peak is not None:
            self.process_peak(self._watch_peak)
        return self._watch_peak

    def _watch(self):
        while not self._watch_stop.wait(.2):
            try:
                sample = paired_sample(include_processes=False)
                self._record_peak(sample["peak_mib"])
                if self._abort_event.is_set():
                    return
            except BaseException as exc:
                self._watch_error = f"GPU telemetry failed: {type(exc).__name__}: {exc}"
                self._abort_event.set()
                return

    @staticmethod
    def _copy_checkpoint(source: Path, target: Path, step: int, expected):
        from scripts.neral_v47_pause import STATE_FILES, validate_checkpoint
        source, target = Path(source), Path(target)
        if target.exists() or target.is_symlink():
            raise GateError("Refusing to overwrite a published checkpoint")
        staging_root = target.parent / (".staging-" + uuid.uuid4().hex)
        staging_root.mkdir()
        temp = staging_root / target.name
        temp.mkdir()
        try:
            hashes = {}
            for name in STATE_FILES:
                src = source / name
                if src.is_symlink() or not src.is_file() or src.stat().st_size == 0:
                    raise GateError(f"Trainer checkpoint missing {name}")
                dst = temp / name
                with src.open("rb") as reader, dst.open("xb") as writer:
                    copyfileobj(reader, writer)
                    writer.flush()
                    os.fsync(writer.fileno())
                hashes[name] = sha(dst)
            cursor = min(step * 10, len(expected["order"]))
            order = dict(ids=expected["order"], cursor=cursor)
            atomic_json(temp / "data_order.json", order)
            pause_files = dict(hashes)
            pause_files["data_order.json"] = sha(temp / "data_order.json")
            atomic_json(temp / "pause_manifest.json",
                        dict(identity=expected, step=step, files=pause_files))
            atomic_json(temp / "sampler_state.json",
                        dict(cursor=cursor, order_sha256=hashlib.sha256(
                            json.dumps(expected["order"], separators=(",", ":")).encode()).hexdigest()))
            state = read_json(temp / "trainer_state.json")
            if state.get("global_step") != step or state.get("max_steps") != 500:
                raise GateError("Trainer checkpoint cursor/schedule differs")
            validate_checkpoint(temp, expected)
            os.rename(temp, target)
        except BaseException:
            shutil.rmtree(staging_root, ignore_errors=True)
            raise
        staging_root.rmdir()
        return target

    def train(self, start, target, previous, output, on_step, pending_evaluation_state=None):
        """Run one segment in an isolated process and verify memory after exit."""
        output=Path(output)
        from scripts.neral_training_progress import SegmentProgress
        progress = SegmentProgress(start_step=start, accumulation=10)
        progress_valid = True
        if self.session:
            self.session.examples = start*10
            if self.session.started is None:
                self.session.begin(500,1,start_step=start,model_id="Obsidian V4.7")
            else:
                self.session.emit("status",status="training",global_step=start,
                    pause_resume_enabled=True,managed_pause=self.session.managed_pause)
        proc_dir=output/"worker-processes"/f"segment-{start:03d}-{target:03d}"
        if proc_dir.exists() or proc_dir.is_symlink():
            raise GateError("Refusing to overwrite a GPU worker process record")
        proc_dir.mkdir(parents=True)
        request_path=proc_dir/"request.json"
        token=secrets.token_hex(32)
        atomic_json(request_path,dict(start=start,target=target,previous=str(previous) if previous else None,
            output=str(output),backend_output=str(self.output),suites=str(self.suites),
            expected=self.expected,pause_identity=self.pause_identity,
            baselines=self.baselines,integrated_evaluation=self.continuous,
            pending_evaluation_state=(str(pending_evaluation_state) if pending_evaluation_state else None)))
        listener=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,0)
        listener.bind(("127.0.0.1",0)); listener.listen(1); listener.settimeout(30)
        host,port=listener.getsockname()
        stdout_path=proc_dir/"worker.stdout.log"; stderr_path=proc_dir/"worker.stderr.log"
        env=os.environ.copy()
        env.pop("CUDA_VISIBLE_DEVICES",None)
        env.update(PYTHONUTF8="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        child=None; conn=None; channel=None; completed=None; last_monitor=0.0
        self._active=True; self._abort_event.clear(); self._watch_error=None
        try:
            with stdout_path.open("xb") as stdout,stderr_path.open("xb") as stderr:
                child=subprocess.Popen([sys.executable,"-B","-m",
                    "scripts.neral_v47_full_controller_candidate.worker_process",
                    "--request",str(request_path),"--host",str(host),"--port",str(port),"--token",token],
                    cwd=WORK,env=env,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,
                    creationflags=NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
                from .wddm_release import WorkerIdentity, process_creation_time_100ns
                worker_gpu_uuid=nvidia_sample()["uuid"]
                self.last_worker_identity=WorkerIdentity(
                    pid=child.pid,
                    creation_time_100ns=process_creation_time_100ns(child.pid),
                    gpu_uuid=worker_gpu_uuid,
                    run_id=token,
                )
                from .wddm_windows import process_tree_identities
                self.last_wddm_worker_identities = process_tree_identities(child.pid)
                self.last_wddm_worker_identity = self.last_wddm_worker_identities[0]
                if self.last_wddm_worker_identity is None:
                    raise GateError("Cannot capture exact Windows worker identity for WDDM gating")
                self.last_worker_exit_code=None
                try:
                    conn,_=listener.accept()
                except socket.timeout as exc:
                    raise GateError("GPU worker did not connect to the CPU controller within 30 seconds") from exc
                conn.settimeout(30)
                rx=bytearray()
                def receive_line():
                    while b"\n" not in rx:
                        chunk=conn.recv(65536)
                        if not chunk: raise GateError("GPU worker closed IPC before sending a complete message")
                        rx.extend(chunk)
                    raw,_,rest=rx.partition(b"\n")
                    rx[:]=rest
                    return json.loads(raw.decode("utf-8"))
                hello=receive_line()
                if hello!={"type":"hello","token":token}:
                    raise GateError("GPU worker IPC authentication failed")
                # The Windows venv launcher can create a second python.exe.
                # Refresh the tracked tree after the real GPU worker connects.
                self.last_wddm_worker_identities=process_tree_identities(child.pid)
                self.last_wddm_worker_identity=self.last_wddm_worker_identities[0]
                conn.sendall(b'{"type":"start"}\n')
                conn.settimeout(.2)
                deadline=time.monotonic()+3600
                while True:
                    try: chunk=conn.recv(65536)
                    except socket.timeout: chunk=None
                    if chunk==b"": raise GateError("GPU worker IPC closed unexpectedly")
                    if chunk: rx.extend(chunk)
                    while b"\n" in rx:
                        raw,_,rest=rx.partition(b"\n"); rx[:]=rest
                        message=json.loads(raw.decode("utf-8")); kind=message.get("type")
                        if kind=="metrics":
                            if self.session:
                                logs=message.get("logs",{})
                                if progress_valid:
                                    try:
                                        examples,tokens=progress.accept(message["step"],
                                            logs.get("_segment_examples"),logs.get("_segment_tokens"))
                                    except ValueError:
                                        progress_valid=False
                                        self.session.log("Worker progress counters unavailable; no unmeasured token counts credited.",level="WARNING")
                                    else:
                                        self.session.record_batch(examples,tokens)
                                m=self.session.metrics(int(message["step"]),500,logs.get("epoch"),logs)
                                if not progress_valid:
                                    m["progress_counters_valid"]=False
                                self.session.emit("metrics",**m)
                                self.session.log(f"step {m['global_step']}/500 loss={m['loss']} grad_norm={m['gradient_norm']} lr={m['learning_rate']}",metrics=m)
                        elif kind=="dev_eval":
                            receipt=message.get("receipt")
                            confirmed=message.get("confirmed_regression")
                            if (not isinstance(receipt,dict) or type(receipt.get("step")) is not int
                                    or receipt["step"]!=self.optimizer_steps_completed
                                    or type(confirmed) is not bool):
                                raise GateError("Integrated Dev evaluation receipt is invalid")
                            self.integrated_evaluations.append(receipt)
                            if confirmed:
                                self.quality_stopped_at=receipt["step"]
                            conn.sendall(b'{"type":"ack"}\n')
                        elif kind=="step":
                            step=int(message["step"]); loss=float(message["loss"]); peak=int(message["peak_mib"])
                            self.optimizer_steps_completed=max(self.optimizer_steps_completed,step)
                            pause=bool(on_step(step,loss,peak))
                            conn.sendall(json.dumps({"type":"ack","pause":pause},separators=(",",":")).encode()+b"\n")
                        elif kind=="done":
                            completed=message
                            break
                        elif kind=="error":
                            self.last_worker_error = {
                                "error_type": str(message.get("error_type", "WorkerError")),
                                "error": str(message.get("error", "unknown worker failure")),
                            }
                            # Preserve the last fully published checkpoint even when a
                            # post-save Dev evaluation fails. The worker's step receipt
                            # arrives before on_save, so this binds to that exact boundary.
                            step = self.optimizer_steps_completed
                            candidate = output / f"checkpoint-{step}"
                            if step > 0 and candidate.is_dir():
                                from scripts.neral_v47_pause import validate_checkpoint
                                validate_checkpoint(candidate, self.expected)
                                self.last_valid_checkpoint = candidate
                            try:
                                self.last_worker_exit_code = child.wait(timeout=30)
                            except subprocess.TimeoutExpired as exc:
                                raise GateError("GPU worker did not exit after reporting its error") from exc
                            raise GateError(f"Isolated GPU worker failed: {message.get('error_type')}: {message.get('error')}")
                        else:
                            raise GateError(f"Unknown GPU worker IPC event: {kind!r}")
                    if completed is not None: break
                    if child.poll() is not None and completed is None:
                        raise GateError(f"Isolated GPU worker exited unexpectedly with {child.returncode}")
                    if time.monotonic()>deadline:
                        raise GateError("GPU worker segment exceeded the 60-minute limit")
                    if time.monotonic()-last_monitor>=.5:
                        self._record_peak(nvidia_sample()["used_mib"])
                        last_monitor=time.monotonic()
                        if self._abort_event.is_set():
                            raise GateError(self._watch_error or "Parent GPU monitor requested abort")
                code=child.wait(timeout=30)
                self.last_worker_exit_code=code
                if code!=0 or completed is None:
                    raise GateError(f"GPU worker process ended without a valid checkpoint (exit={code})")
                checkpoint=Path(completed["checkpoint"])
                if not checkpoint.is_relative_to(output) or not checkpoint.is_dir():
                    raise GateError("GPU worker returned a checkpoint outside the private segment output")
                if int(completed["optimizer_steps_completed"])!=self.optimizer_steps_completed:
                    raise GateError("GPU worker step count differs from CPU-controller receipts")
                return checkpoint
        except BaseException:
            if child is not None and child.poll() is None:
                try:
                    child.send_signal(signal.CTRL_BREAK_EVENT)
                    child.wait(timeout=15)
                except BaseException:
                    subprocess.run(["taskkill","/PID",str(child.pid),"/T","/F"],
                        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=10,
                        creationflags=NO_WINDOW,check=False)
                    try: child.wait(timeout=5)
                    except subprocess.TimeoutExpired: pass
            raise
        finally:
            self._active=False
            if conn is not None: conn.close()
            listener.close()

    def _train_in_process(self, start, target, previous, output, on_step, on_metrics=None,
                          integrated_evaluation=False, baselines=None, on_evaluation=None,
                          pending_evaluation_state=None):
        import torch
        import transformers
        from peft import get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Trainer, TrainerCallback, TrainingArguments
        from scripts.neral_qlora_train import FixedTokenDataset, TRAINING_SEED
        from scripts.neral_qlora_train_peft import (
            BASE_MODEL, adapter_fingerprint, create_config, mixed_vram_used,
            prepare_memory_bounded, verify_mixed_base,
        )
        from scripts.neral_qlora_sft_profile import encode_assistant_turns
        from scripts.neral_v47_loss import AssistantTokenWindowMixin, chunked_qwen_answer_loss, offload_frozen_input_embedding
        from scripts.neral_v47_preflight import eligible_text_projections, text_lora_config, assert_only_text_trainable
        from scripts.neral_training_center import TrainingCenterSession, build_trainer_callback

        if sha(DATA) != DATA_SHA:
            raise GateError("Sealed training data hash changed")
        base_before = verify_mixed_base(BASE)
        samples = [paired_sample()["peak_mib"]]
        if samples[-1] > MAX_PEAK_MIB:
            raise GateError("GPU already exceeds the 10,502 MiB qualification target")
        torch.cuda.set_per_process_memory_fraction(
            max(0.01, min(.95, (MAX_PEAK_MIB - samples[-1]) * 1048576 /
                          torch.cuda.get_device_properties(0).total_memory)), 0)
        transformers.set_seed(TRAINING_SEED)
        rows = list(jsonl(DATA))
        schedule = read_json(ORDER)
        order = schedule.get("order")
        if len(rows) != 5000 or len(order or []) != 5000 or sha(ORDER) != self.expected["order_sha256"]:
            raise GateError("Fixed 5,000-row sampler order changed")
        by_id = {row["id"]: row for row in rows}
        if len(by_id) != 5000 or set(by_id) != set(order):
            raise GateError("Training order is not a unique permutation of the sealed rows")
        rows = [by_id[row_id] for row_id in order]
        tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True, trust_remote_code=False)
        examples = encode_assistant_turns(rows, tokenizer, max_seq_length=1024)
        for row, enc in zip(rows, examples, strict=True):
            if len(enc["input_ids"]) != row["sequence_tokens"] or len(enc["input_ids"]) > 1024:
                raise GateError("Native tokenizer no longer matches the sealed token audit")
            enc["row_id"] = row["id"]
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        base = Qwen3_5ForCausalLM.from_pretrained(BASE, local_files_only=True,
            quantization_config=create_config(BASE_MODEL), dtype=dtype, device_map={"": 0},
            low_cpu_mem_usage=True)
        base.config.use_cache = False
        offload_frozen_input_embedding(base)
        base = prepare_memory_bounded(base, prepare_model_for_kbit_training)
        projections = eligible_text_projections(base)
        model = get_peft_model(base, text_lora_config(projections))
        trainable = assert_only_text_trainable(model, projections)
        if trainable != self.expected["trainable_parameters"]:
            raise GateError("Text-only trainable parameter count changed")
        samples.append(paired_sample()["peak_mib"])

        def collate(batch):
            row, = batch
            pad = tokenizer.pad_token_id
            if pad is None:
                raise GateError("Tokenizer has no pad token")
            ids = row["input_ids"]
            return {k: torch.tensor([row[k]], dtype=torch.long) for k in ("input_ids","attention_mask","labels")} | {
                "row_id": [row["row_id"]]}

        segment_dir = Path(output) / "workers" / f"segment-{start:03d}-{target:03d}"
        logs = segment_dir / "trainer"
        if segment_dir.exists():
            raise GateError("Segment folder already exists")
        logs.mkdir(parents=True)
        center = TrainingCenterSession(self.output, total_examples=5000,
            pause_resume_enabled=True, managed_pause=True)
        if self.session:
            center = self.session

        segment_examples=0
        segment_tokens=0

        def report_metrics(step, logs):
            if on_metrics is not None:
                on_metrics(step, dict(logs, _segment_examples=segment_examples,
                                      _segment_tokens=segment_tokens))

        class OrderedTrainer(AssistantTokenWindowMixin, Trainer):
            loss_implementation = staticmethod(chunked_qwen_answer_loss)
            def _get_train_sampler(self, train_dataset=None):
                from torch.utils.data import SequentialSampler
                return SequentialSampler(train_dataset if train_dataset is not None else self.train_dataset)
            def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
                nonlocal segment_examples, segment_tokens
                batch = dict(inputs); batch.pop("row_id", None)
                examples_in_batch=int(batch["attention_mask"].shape[0])
                tokens_in_batch=int(batch["attention_mask"].sum().item())
                segment_examples += examples_in_batch
                segment_tokens += tokens_in_batch
                if on_metrics is None:
                    center.record_batch(examples_in_batch,tokens_in_batch)
                result = super().compute_loss(model,batch,return_outputs,num_items_in_batch)
                loss, outputs = split_compute_loss_result(result, return_outputs)
                return (loss, outputs) if return_outputs else loss

        backend = self
        self_expected = self.expected

        def perform_evaluation(step, checkpoint_path, state_path):
            from scripts.neral_v47_continuous_eval import evaluate_checkpoint_live
            receipt, confirmed_regression = evaluate_checkpoint_live(
                model, tokenizer, step=step, suites_dir=backend.suites,
                train_path=DATA, baselines=baselines or {}, output_dir=output,
                observe_peak=lambda: backend._record_peak(paired_sample()["peak_mib"]),
                checkpoint=checkpoint_path, expected_identity=self_expected,
                evaluation_state_path=state_path)
            backend.integrated_evaluations.append(receipt)
            center.emit("dev_evaluation", **receipt)
            if on_evaluation is not None:
                on_evaluation(receipt, confirmed_regression)
            if confirmed_regression:
                backend.quality_stopped_at = step
            return confirmed_regression

        class Segment(TrainerCallback):
            checkpoint = None
            def __init__(self):
                self.loss_gate = StepLossGate(on_step, target,on_metrics=report_metrics if on_metrics is not None else None)
            def on_train_begin(self, args, state, control, **kw):
                offload_frozen_input_embedding(kw["model"].get_base_model())
                torch.cuda.empty_cache()
                sample = paired_sample()["peak_mib"]
                backend._record_peak(sample)
                backend._check_abort()
                if pending_evaluation_state is not None:
                    pending_path = Path(pending_evaluation_state)
                    pending = read_json(pending_path)
                    if pending.get("status") in ("pending", "complete"):
                        step = int(state.global_step)
                        recorded = pending.get("identity", {}).get("checkpoint")
                        if (pending.get("step") != step or step % 100 or previous is None
                                or Path(recorded or "").resolve() != Path(previous).resolve()):
                            raise GateError("Resume checkpoint does not match its pending evaluation")
                        if perform_evaluation(step, Path(previous), pending_path):
                            control.should_training_stop = True
                return control
            def on_step_end(self, args, state, control, **kw):
                sample = paired_sample()["peak_mib"]
                samples.append(sample)
                backend._record_peak(sample)
                backend._check_abort()
                return self.loss_gate.optimizer_step_end(int(state.global_step), sample, control)
            def on_log(self, args, state, control, logs=None, **kw):
                backend._check_abort()
                control = self.loss_gate.logged(int(state.global_step), logs, control)
                return control
            def on_save(self, args, state, control, **kw):
                step = int(state.global_step)
                source = Path(args.output_dir) / f"checkpoint-{step}"
                dest = Path(output) / f"checkpoint-{step}"
                if not dest.exists():
                    self.checkpoint = LocalBackend._copy_checkpoint(source,dest,step,self_expected)
                else:
                    from scripts.neral_v47_pause import validate_checkpoint
                    validate_checkpoint(dest,self_expected)
                    self.checkpoint = dest
                # Publish and validate the full global-schedule checkpoint before Dev inference.
                if integrated_evaluation and step > start and step % 100 == 0:
                    state_path = Path(output) / f"evaluation-state-step-{step}.json"
                    if perform_evaluation(step,self.checkpoint,state_path):
                        control.should_training_stop = True
                return control
            def on_train_end(self, args, state, control, **kw):
                self.loss_gate.ensure_drained()
                if self.checkpoint is None:
                    path = Path(output) / f"checkpoint-{state.global_step}"
                    if path.is_dir():
                        self.checkpoint = path
                return control

        cb = Segment()
        self._watch_error = None
        self._watch_peak = max(samples)
        self._abort_event.clear()
        self._watch_stop.clear()
        self._active = True
        monitor = threading.Thread(target=self._watch, name="v47-full-vram-watchdog", daemon=True)
        monitor.start()
        try:
            settings = TrainingArguments(output_dir=str(logs),
                per_device_train_batch_size=1, gradient_accumulation_steps=10,
                max_steps=500, num_train_epochs=1, learning_rate=2e-5,
                lr_scheduler_type="cosine", warmup_steps=0, weight_decay=.01,
                optim="paged_adamw_8bit", bf16=bool(torch.cuda.is_bf16_supported()),
                fp16=not bool(torch.cuda.is_bf16_supported()), gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant":False}, save_strategy="steps",
                save_steps=25, save_only_model=False, logging_steps=1, report_to="none",
                seed=TRAINING_SEED, remove_unused_columns=False)
            trainer = OrderedTrainer(model=model,args=settings,train_dataset=FixedTokenDataset(examples),
                data_collator=collate,callbacks=[cb])
            log_callback = build_trainer_callback(TrainerCallback,center)
            # The outer controller owns pause, save publication, and resume.
            # Keep only measured on_log metrics from the generic callback.
            log_callback.on_train_begin = lambda *a, **k: None
            log_callback.on_step_end = lambda *a, **k: None
            log_callback.on_save = lambda *a, **k: None
            log_callback.on_train_end = lambda *a, **k: None
            if on_metrics is None:
                trainer.add_callback(log_callback)
            if previous is not None:
                from scripts.neral_v47_pause import validate_checkpoint
                validate_checkpoint(previous,self.expected)
            started=time.monotonic()
            result=trainer.train(resume_from_checkpoint=str(previous) if previous else None)
            torch.cuda.synchronize()
            if cb.checkpoint is None or int(cb.checkpoint.name.split("-")[-1]) != result.global_step:
                raise GateError("No complete checkpoint at the actual optimizer boundary")
            validate_continuous_segment_end(int(result.global_step), target,
                backend.quality_stopped_at if integrated_evaluation else None,
                pause_requested=cb.loss_gate.pause_requested)
            center.emit("segment_metrics",from_step=start,to_step=result.global_step,
                loss=float(result.training_loss),duration_seconds=time.monotonic()-started,
                trainable_parameters=trainable,peak_mib=max(samples+[self._watch_peak]),
                learning_rate=float(trainer.optimizer.param_groups[0]["lr"]))
            if result.global_step == 500:
                adapter=Path(output)/"final-adapter"
                if adapter.exists(): raise GateError("Refuse to overwrite final adapter")
                model.save_pretrained(adapter,safe_serialization=True)
                tokenizer.save_pretrained(adapter)
            if integrated_evaluation:
                validate_continuous_segment_end(
                    int(result.global_step), target, backend.quality_stopped_at,
                    pause_requested=cb.loss_gate.pause_requested)
            return cb.checkpoint
        finally:
            trainer_obj = locals().get("trainer")
            if trainer_obj is not None:
                self.optimizer_steps_completed = max(
                    self.optimizer_steps_completed, teardown_trainer_resources(trainer_obj))
            self._watch_stop.set(); monitor.join(timeout=6)
            monitor_alive = monitor.is_alive()
            self._active = monitor_alive
            try:
                del trainer, model, base
            except UnboundLocalError:
                pass
            # trainer_obj is an alias used to capture the final optimizer step.
            # Keeping it alive retains Trainer -> model -> CUDA allocations.
            del trainer_obj
            gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
            if verify_mixed_base(BASE) != base_before:
                raise GateError("Base checkpoint changed during training")
            if monitor_alive:
                raise GateError("GPU telemetry monitor failed to stop; refusing idle state")

    @staticmethod
    def _pause_requested(session):
        return session.command() in ("pause", "game")

    def report_checkpoint(self, step):
        if self.session:
            try:
                self.session.emit("checkpoint",global_step=step,
                    checkpoint_status=f"Verified checkpoint: step {step}")
            except OSError as exc:
                self.last_telemetry_error=type(exc).__name__

    def evaluate(self, n, checkpoint):
        """Run genuine, separate Dev inference with a real adapter checkpoint."""
        if self.session:
            self.session.emit("status",status=f"evaluating_dev_{n}",
                pause_resume_enabled=True,managed_pause=self.session.managed_pause)
        result_dir = self.output / "evaluation"
        result_dir.mkdir(exist_ok=True)
        out = result_dir / f"dev{n}-step-{Path(checkpoint).name.split('-')[-1]}.json"
        if out.is_symlink(): raise GateError("Evaluation receipt cannot be a symlink")
        suite = "dev25" if n == 25 else "dev_confirm"
        # If a previous attempt completed inference but failed later while
        # assembling its binding, reuse only the existing receipt after the
        # exact checkpoint/suite/settings/baseline validation below.
        if out.exists():
            if not out.is_file(): raise GateError("Evaluation receipt path is not a regular file")
            from scripts.neral_v47_run_gate import read
            receipt = read(out)
        else:
            receipt = self._run_dev(suite, Path(checkpoint), out)
        if self.reference_contract is None:
            raise GateError("Standalone reference evaluator is not bound to a frozen contract")
        suite_hash = self.reference_contract["suite_sha256"][suite]
        for path, expected_hash in self.reference_contract["evaluator_code_sha256"].items():
            if sha(Path(path)) != expected_hash:
                raise GateError("Reference evaluator or grader code changed during the run")
        for path, expected_hash in self.reference_contract["tokenizer_files_sha256"].items():
            if sha(Path(path)) != expected_hash:
                raise GateError("Native tokenizer assets changed during the run")
        checkpoint_manifest_hash = sha(Path(checkpoint) / "pause_manifest.json")
        mapped = validate_reference_receipt(receipt, n=n,
            checkpoint_sha256=checkpoint_manifest_hash, suite_sha256=suite_hash,
            baseline=self.baselines[n])
        records = receipt["results"]
        peak = max((int(row["vram_mib"]) for row in records), default=0)
        binding = dict(step=int(Path(checkpoint).name.rsplit("-", 1)[-1]), suite=suite,
            checkpoint_manifest_sha256=checkpoint_manifest_hash,
            checkpoint_tree_sha256=sha_tree(Path(checkpoint)),
            dataset_sha256=self.expected["train_sha256"],
            order_sha256=self.expected["order_sha256"],
            base_shard_sha256=self.expected["base_sha256"],
            suite_sha256=suite_hash,
            grader_sha256=self.reference_contract["grader_sha256"],
            evaluator_code_sha256=self.reference_contract["evaluator_code_sha256"],
            tokenizer_files_sha256=self.reference_contract["tokenizer_files_sha256"],
            baseline_file_sha256=reference_baseline_file_hash(self.reference_contract, n),
            suite_manifest_sha256=self.reference_contract["suite_manifest_sha256"],
            settings=receipt["settings"], output_sha256=sha(out),
            raw_base_matches_frozen=True, candidate_count=len(mapped),
            candidate_correct=sum(mapped.values()), peak_vram_mib=peak)
        self.reference_evaluation_bindings.append(binding)
        if self.session:
            self.session.record_benchmark(f"Dev-{n}",sum(mapped.values()),len(mapped),
                suite_sha256=suite_hash,model_id=f"Obsidian V4.7 step {binding['step']}")
        return mapped, peak

    def _run_dev(self, suite, checkpoint, out, identity_path=None):
        from scripts.neral_v47_run_gate import read
        identity_path = Path(identity_path) if identity_path else self.output / "resume-identity.json"
        if not identity_path.exists():
            atomic_json(identity_path, self.pause_identity)
        argv = [sys.executable,"-B","-m","scripts.neral_v47_dev_inference",
            "--base",str(BASE),"--train",str(DATA),"--suites",str(self.suites),
            "--out",str(out),"--partition",suite,"--adapter",str(checkpoint),
            "--resume-identity",str(identity_path),"--confirm","NERAL-V47-SEALED-DEVELOPMENT-ONLY",
            "--paired-base"]
        env=os.environ.copy(); env.pop("CUDA_VISIBLE_DEVICES",None)
        env.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",PYTHONUTF8="1")
        p=subprocess.run(argv,cwd=WORK,env=env,timeout=2400,check=False,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        if p.returncode:
            raise GateError(f"Development inference exited with {p.returncode}")
        return read(out)

    def restore_stable(self):
        from scripts.neral_v47_run_gate import restore
        self.stable_restore_attempted = True
        self.stable_restore_error = None
        try:
            return restore(self.output) == 200
        except Exception as exc:
            self.stable_restore_error = type(exc).__name__ + ": " + str(exc)
            return False

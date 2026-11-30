"""WSL2 platform adapter for the pinned V4.7 worker; activated only by its launcher."""
from __future__ import annotations
import importlib, os, signal, subprocess, sys, time
from pathlib import Path

PRIVATE_ROOT = Path(os.environ.get("NERAL_V47_PRIVATE_ROOT", "${NERAL_PRIVATE_PATH}")).resolve()
BASE = Path(os.environ.get("NERAL_V47_BASE", "${NERAL_PRIVATE_PATH}")).resolve()
WORK = Path(os.environ.get("NERAL_V47_WORKTREE", "${NERAL_PRIVATE_PATH}")).resolve()
DATA = PRIVATE_ROOT / "sealed-5000-cpu-v1" / "train-5000.jsonl"
ORDER = PRIVATE_ROOT / "full-500-order-20261129.json"
EXPECTED_GPU_NAME = "NVIDIA GeForce RTX 4070"
PINNED_IDLE_USED_MIB, MAX_RESIDUAL_DELTA_MIB = 614, 128
MIN_FREE_MIB, MAX_PEAK_MIB, HARD_LIMIT_MIB, MAX_PROBE_DELTA_MIB = 10240, 10502, 10752, 256

def _require_wsl():
    if os.name != "posix" or os.environ.get("NERAL_V47_PLATFORM") != "wsl":
        raise RuntimeError("WSL adapter requires NERAL_V47_PLATFORM=wsl on Linux")
    if not Path("/dev/dxg").exists():
        raise RuntimeError("WSL GPU device /dev/dxg is unavailable")

def nvidia_sample():
    _require_wsl()
    text = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name,memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
        text=True, encoding="utf-8", errors="strict", timeout=5).strip()
    rows = [line.strip() for line in text.splitlines() if line.strip()]
    if len(rows) != 1:
        raise RuntimeError("Expected exactly one visible NVIDIA GPU in WSL")
    gpu_uuid, name, used, free, total = (part.strip() for part in rows[0].split(","))
    sample = dict(uuid=gpu_uuid, name=name, used_mib=int(used), free_mib=int(free), total_mib=int(total))
    if name != EXPECTED_GPU_NAME:
        raise RuntimeError(f"Unexpected GPU identity: {name}")
    if os.environ.get("NERAL_V47_GPU_UUID") not in (None, gpu_uuid):
        raise RuntimeError("WSL GPU UUID changed after the preflight pin")
    return sample

def paired_sample(include_processes=True):
    import torch
    before = nvidia_sample()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one CUDA device must be visible inside WSL")
    name = torch.cuda.get_device_name(0)
    free, total = torch.cuda.mem_get_info(0)
    after = nvidia_sample()
    if before["uuid"] != after["uuid"] or before["total_mib"] != after["total_mib"] or name != after["name"]:
        raise RuntimeError("GPU identity changed during the paired WSL sample")
    cuda = dict(free_mib=free // 1048576, total_mib=total // 1048576)
    delta = abs(after["free_mib"] - cuda["free_mib"])
    process_rows, process_query_supported = [], False
    if include_processes:
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5, check=True)
            process_rows = [line.strip() for line in result.stdout.splitlines() if line.strip()]
            process_query_supported = True
        except (OSError, subprocess.SubprocessError):
            # WSL NVML can omit process rows; the device-wide probes remain mandatory.
            process_rows = []
    cuda_used = cuda["total_mib"] - cuda["free_mib"]
    return dict(uuid=after["uuid"], name=name, nvidia=after, cuda=cuda,
                free_delta_mib=delta, conservative_free_mib=min(after["free_mib"], cuda["free_mib"]),
                peak_mib=max(after["used_mib"], cuda_used), process_rows=process_rows,
                process_query_supported=process_query_supported, sampled_at=time.time())

def _patch_process_groups():
    if not hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
        subprocess.CREATE_NEW_PROCESS_GROUP = 0
    if not hasattr(signal, "CTRL_BREAK_EVENT"):
        signal.CTRL_BREAK_EVENT = signal.SIGTERM
    if getattr(subprocess.Popen, "_neral_wsl_wrapped", False):
        return
    original_popen, original_run = subprocess.Popen, subprocess.run
    class WslPopen(original_popen):
        def __init__(self, *args, **kwargs):
            command = args[0] if args else kwargs.get("args")
            flat = command if isinstance(command, (list, tuple)) else [command]
            is_worker = any(str(x) == "scripts.neral_v47_full_controller_candidate.worker_process" for x in flat)
            if is_worker:
                kwargs.pop("creationflags", None)
                kwargs["start_new_session"] = True
            elif "creationflags" in kwargs:
                kwargs["creationflags"] = 0
            super().__init__(*args, **kwargs)
    WslPopen._neral_wsl_wrapped = True
    def linux_run(args, *positional, **kwargs):
        command = args if isinstance(args, (list, tuple)) else [args]
        if command and str(command[0]).lower() == "taskkill":
            try:
                os.killpg(int(command[2]), signal.SIGKILL)
            except ProcessLookupError:
                pass
            return subprocess.CompletedProcess(args, 0, "", "")
        if "creationflags" in kwargs:
            kwargs["creationflags"] = 0
        return original_run(args, *positional, **kwargs)
    subprocess.Popen, subprocess.run = WslPopen, linux_run

def configure_backend():
    _require_wsl()
    from scripts.neral_v47_full_controller_candidate import local_backend
    local_backend.ROOT, local_backend.DATA, local_backend.ORDER = PRIVATE_ROOT, DATA, ORDER
    local_backend.BASE, local_backend.WORK, local_backend.NO_WINDOW = BASE, WORK, 0
    local_backend.nvidia_sample, local_backend.paired_sample = nvidia_sample, paired_sample
    release = importlib.import_module("scripts.neral_v47_full_controller_candidate.wsl_release")
    sys.modules["scripts.neral_v47_full_controller_candidate.wddm_release"] = release
    _patch_process_groups()

def validate_initial_memory(sample):
    nvidia, cuda = sample["nvidia"], sample["cuda"]
    if nvidia["free_mib"] < MIN_FREE_MIB or cuda["free_mib"] < MIN_FREE_MIB:
        raise RuntimeError("WSL start gate requires at least 10,240 MiB free in both probes")
    if sample["free_delta_mib"] > MAX_PROBE_DELTA_MIB:
        raise RuntimeError("WSL CUDA/nvidia-smi discrepancy exceeds the 256 MiB gate")
    if nvidia["used_mib"] > PINNED_IDLE_USED_MIB + MAX_RESIDUAL_DELTA_MIB:
        raise RuntimeError("Idle memory exceeds the preserved 614+128 MiB reference")

def validate_peak(used_mib):
    if type(used_mib) is not int or used_mib > MAX_PEAK_MIB:
        raise RuntimeError("V4.7 qualification peak exceeds 10,502 MiB")
    if used_mib > HARD_LIMIT_MIB:
        raise RuntimeError("V4.7 absolute 10,752 MiB VRAM limit exceeded")


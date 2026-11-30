"""WSL2 resume launcher for the authorized V4.7 run, starting from validated step 50.

It reuses the pinned Windows-prepared artifacts, verifies Linux state restoration,
runs a disposable split-resume canary, then continues the original run to step 500.
"""
from __future__ import annotations
import argparse
import base64
from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen

from scripts.neral_v47_full_controller_candidate import wsl_platform as platform

DATA_SHA = "17d312cd96771e8a4537c27f73a0d75348ffdcb4a3a3796ccf629155ce65add8"
CONFIRM = "NERAL-V47-FULL-500-ONE-TIME"
PORT = 9692
SERVE_WIN = r"${NERAL_PRIVATE_PATH}"
STABLE_PY_WIN = r"${NERAL_PRIVATE_PATH}"
PACKAGE_VERSIONS = {
    "torch": "2.8.0+cu128", "transformers": "5.22.2", "peft": "0.21.2",
    "bitsandbytes": "0.50.2", "accelerate": "1.15.0", "safetensors": "0.8.0",
    "tokenizers": "0.23.3", "numpy": "2.5.4",
}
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

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def tree_sha(root: Path) -> str:
    entries = []
    for path in sorted(Path(root).rglob("*")):
        if path.is_symlink():
            raise RuntimeError("Checkpoint contains a symlink")
        if path.is_file():
            entries.append((path.relative_to(root).as_posix(), sha(path)))
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()

def read_json(path: Path):
    if Path(path).is_symlink() or not Path(path).is_file():
        raise RuntimeError(f"Required receipt is missing or unsafe: {path.name}")
    return json.loads(Path(path).read_text(encoding="utf-8"))

def health():
    try:
        with urlopen(f"${NERAL_PRIVATE_PATH}", timeout=3) as response:
            return response.status
    except (OSError, URLError):
        return None

def _powershell(script: str, timeout=30):
    exe = shutil.which("powershell.exe") or "${NERAL_PRIVATE_PATH}"
    if not Path(exe).exists() and shutil.which("powershell.exe") is None:
        raise RuntimeError("Windows PowerShell interop is unavailable in this WSL session")
    encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
    result = subprocess.run([exe, "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, check=False)
    if result.returncode:
        raise RuntimeError(f"Windows service control failed ({result.returncode}): {result.stderr[-1000:]}")
    return result.stdout.strip()

def _owned_listener():
    script = r"""
$ErrorActionPreference='Stop'
$port=9692
$expectedPy='${NERAL_PRIVATE_PATH}'
$expectedScript='${NERAL_PRIVATE_PATH}'
$c=@(Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue)
if($c.Count -ne 1){throw 'Expected exactly one Stable listener'}
$pidValue=[int]$c[0].OwningProcess
$p=Get-CimInstance Win32_Process -Filter "ProcessId = $pidValue"
if($null -eq $p){throw 'Stable listener process is missing'}
$parent=Get-CimInstance Win32_Process -Filter "ProcessId = $($p.ParentProcessId)"
if($null -eq $parent){throw 'Stable launcher process is missing'}
$cmd=($p.CommandLine -replace '\\','/').ToLowerInvariant()
$parentCmd=($parent.CommandLine -replace '\\','/').ToLowerInvariant()
if($p.Name -ne 'python.exe' -or $parent.ExecutablePath -ine $expectedPy){throw 'Stable process executable identity mismatch'}
if(!$cmd.Contains(($expectedScript -replace '\\','/').ToLowerInvariant()) -or !$parentCmd.Contains(($expectedScript -replace '\\','/').ToLowerInvariant())){throw 'Stable process script identity mismatch'}
if(!$cmd.TrimEnd().EndsWith('--port 9692') -or !$parentCmd.TrimEnd().EndsWith('--port 9692')){throw 'Stable port command identity mismatch'}
$active=@(Get-NetTCPConnection -State Established -LocalPort $port -ErrorAction SilentlyContinue)
if($active.Count -ne 0){throw 'Stable has active requests'}
[ordered]@{pid=$pidValue;parent_pid=[int]$p.ParentProcessId}|ConvertTo-Json -Compress
"""
    lines = [line.strip() for line in _powershell(script).splitlines() if line.strip()]
    try:
        record = json.loads(lines[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise RuntimeError("Stable identity check returned invalid JSON") from exc
    return int(record["pid"]), int(record["parent_pid"])

def stop_stable():
    if health() != 200:
        raise RuntimeError("Stable must be healthy before controlled maintenance")
    pid, parent = _owned_listener()
    script = "$code = @'\n" + CONTROL.strip("\n") + "\n'@\n"
    script += f"& '{STABLE_PY_WIN}' -B -c $code {pid} {parent}\nif($LASTEXITCODE -ne 0){{exit $LASTEXITCODE}}\n"
    _powershell(script, timeout=20)
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if health() is None:
            check = f"$p=Get-CimInstance Win32_Process -Filter 'ProcessId = {pid}'; if($null -ne $p){{exit 2}}; 'gone'"
            _powershell(check, timeout=10)
            return dict(pid=pid, parent_pid=parent, stopped=True)
        time.sleep(.25)
    raise RuntimeError("Stable did not stop cleanly after its owned-console interrupt")

def _wsl_to_windows(path: Path) -> str:
    return subprocess.check_output(["wslpath", "-w", str(path.resolve())], text=True,
                                   encoding="utf-8", timeout=5).strip()

def restore_stable(output: Path) -> int:
    if health() == 200:
        return 200
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    stdout = _wsl_to_windows(output / "stable.stdout.log")
    stderr = _wsl_to_windows(output / "stable.stderr.log")
    work = r"${NERAL_PRIVATE_PATH}"
    script = (
        "$ErrorActionPreference='Stop'\n"
        f"$py='{STABLE_PY_WIN}'\n"
        f"$serve='{SERVE_WIN}'\n"
        f"$out='{stdout}'\n$err='{stderr}'\n"
        f"Start-Process -FilePath $py -ArgumentList @('-B',$serve,'--port','{PORT}') "
        f"-WorkingDirectory '{work}' -RedirectStandardOutput $out "
        "-RedirectStandardError $err -WindowStyle Hidden\n"
    )
    _powershell(script, timeout=20)
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if health() == 200:
            return 200
        time.sleep(1)
    raise RuntimeError("Stable recovery did not return HTTP 200 within 120 seconds")

def verify_packages():
    actual = {}
    for name, expected in PACKAGE_VERSIONS.items():
        actual[name] = importlib.metadata.version(name)
        if actual[name] != expected:
            raise RuntimeError(f"Package pin mismatch for {name}: {actual[name]} != {expected}")
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Use the approved isolated Python 3.12 environment")
    import torch
    if torch.version.cuda != "12.8":
        raise RuntimeError(f"PyTorch CUDA build changed: {torch.version.cuda}")
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU controller unexpectedly initialized a CUDA context")
    return actual

def verify_checkpoint_cpu(checkpoint: Path, expected: dict):
    import torch
    from scripts.neral_v47_pause import validate_checkpoint
    cursor = validate_checkpoint(checkpoint, expected)
    if cursor != 500:
        raise RuntimeError("Step-50 sampler cursor must be exactly 500")
    state = read_json(checkpoint / "trainer_state.json")
    if state.get("global_step") != 50 or state.get("max_steps") != 500:
        raise RuntimeError("Resume checkpoint is not global step 50 of the 500-step plan")
    optimizer = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=False)
    scheduler = torch.load(checkpoint / "scheduler.pt", map_location="cpu", weights_only=False)
    rng = torch.load(checkpoint / "rng_state.pth", map_location="cpu", weights_only=False)
    if not isinstance(optimizer, dict) or not optimizer.get("state") or not optimizer.get("param_groups"):
        raise RuntimeError("Optimizer state is absent or empty")
    if not isinstance(scheduler, dict) or "last_epoch" not in scheduler or "_step_count" not in scheduler:
        raise RuntimeError("Scheduler state is incomplete")
    if not isinstance(rng, dict) or not {"python", "numpy", "cpu", "cuda"}.issubset(rng):
        raise RuntimeError("RNG state is incomplete")
    sampler = read_json(checkpoint / "sampler_state.json")
    if sampler.get("cursor") != 500:
        raise RuntimeError("Sampler cursor is not aligned with global step 50")
    return dict(step=50, sampler_cursor=cursor, optimizer_tensors=sum(
        1 for slot in optimizer["state"].values() for value in slot.values()
        if isinstance(value, torch.Tensor)), scheduler_last_epoch=scheduler["last_epoch"],
        scheduler_step_count=scheduler["_step_count"], rng_keys=sorted(rng))

def bind_resume_identity(expected: dict, order_path: Path, checkpoint: Path) -> dict:
    """Upgrade only the in-memory identity using its pinned order/checkpoint evidence."""
    if not isinstance(expected, dict):
        raise RuntimeError("Step-50 resume identity is malformed")
    bound = dict(expected)
    order_file_sha = sha(order_path)
    if "order_sha256" in bound and bound["order_sha256"] != order_file_sha:
        raise RuntimeError("Resume identity order-file SHA-256 differs from the sealed order")
    marker = read_json(Path(checkpoint) / "pause_manifest.json")
    checkpoint_identity = marker.get("identity")
    if not isinstance(checkpoint_identity, dict):
        raise RuntimeError("Step-50 checkpoint identity is malformed")
    if checkpoint_identity.get("order_sha256") != order_file_sha:
        raise RuntimeError("Checkpoint order-file SHA-256 differs from the pinned preparation")
    bound["order_sha256"] = order_file_sha
    if checkpoint_identity != bound:
        differing = sorted(key for key in set(checkpoint_identity) | set(bound)
                           if checkpoint_identity.get(key) != bound.get(key))
        raise RuntimeError("Step-50 identity fields differ: " + ", ".join(differing))
    return bound


def validate_resume_order(expected: dict, order_path: Path, checkpoint: Path,
                         expected_count: int = 5000) -> dict:
    """Bind the step-50 sampler to the separately sealed full order.

    Older, valid resume_identity.json files do not carry the later-added raw
    order-file hash. The preparation manifest already pins that file; here we
    require exact list equality and the checkpoint's own canonical sampler hash.
    """
    sealed = read_json(order_path).get("order")
    identity_order = expected.get("order")
    if (not isinstance(sealed, list) or not isinstance(identity_order, list)
            or len(sealed) != expected_count or len(identity_order) != expected_count
            or any(not isinstance(item, str) or not item for item in sealed)
            or len(set(sealed)) != expected_count or identity_order != sealed):
        raise RuntimeError("Step-50 fixed sampler order differs from the sealed 5K order")
    if "order_sha256" in expected and expected["order_sha256"] != sha(order_path):
        raise RuntimeError("Resume identity order-file SHA-256 differs from the sealed order")
    sampler = read_json(Path(checkpoint) / "sampler_state.json")
    canonical = json.dumps(identity_order, separators=(",", ":")).encode("utf-8")
    ids_sha = hashlib.sha256(canonical).hexdigest()
    if sampler.get("order_sha256") != ids_sha or sampler.get("cursor") != 500:
        raise RuntimeError("Step-50 sampler checkpoint is not bound to the sealed order/cursor")
    return dict(order_file_sha256=sha(order_path), order_ids_sha256=ids_sha,
                count=len(sealed), sampler_cursor=sampler["cursor"])


def load_saved_baselines(root: Path):
    from scripts.neral_v47_dev_inference import SETTINGS
    source = root / "full-run-subprocess-20261129-v1" / "baseline"
    suites = root / "sealed-suites-v1"
    manifest = read_json(suites / "manifest.json")
    result = {}
    for n, filename, partition in ((25, "baseline-dev25.json", "dev25"),
                                   (75, "baseline-dev75.json", "dev_confirm")):
        receipt = read_json(source / filename)
        if receipt.get("settings") != SETTINGS:
            raise RuntimeError(f"Saved Dev-{n} baseline settings differ")
        if receipt.get("suite_sha256") != manifest["suites"][partition]["sha256"]:
            raise RuntimeError(f"Saved Dev-{n} baseline is for a different suite")
        rows = receipt.get("baseline")
        mapped = {row["id"]: row["correct"] for row in rows or []}
        if len(mapped) != n or any(type(value) is not bool for value in mapped.values()):
            raise RuntimeError(f"Saved Dev-{n} baseline is incomplete")
        result[n] = mapped
    return result, {str(n): sha(source / filename) for n, filename in
                    ((25, "baseline-dev25.json"), (75, "baseline-dev75.json"))}

def _canonical(value):
    import numpy as np
    import torch
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        return {"tensor": str(tensor.dtype), "shape": list(tensor.shape),
                "sha256": hashlib.sha256(tensor.numpy().tobytes()).hexdigest()}
    if isinstance(value, np.ndarray):
        return {"ndarray": str(value.dtype), "shape": list(value.shape),
                "sha256": hashlib.sha256(value.tobytes()).hexdigest()}
    if isinstance(value, dict):
        return {str(key): _canonical(value[key]) for key in sorted(value, key=lambda x: str(x))}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, np.generic):
        return value.item()
    return {"type": type(value).__qualname__, "repr": repr(value)}

def checkpoint_semantic_hashes(path: Path):
    import torch
    result = {}
    for name in ("optimizer.pt", "scheduler.pt", "rng_state.pth"):
        value = torch.load(path / name, map_location="cpu", weights_only=False)
        canonical = json.dumps(_canonical(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
        result[name] = hashlib.sha256(canonical.encode()).hexdigest()
    result["sampler_state.json"] = sha(path / "sampler_state.json")
    return result

class WSLBackend:
    """Only the Linux-specific evaluation and Stable restore differ from LocalBackend."""
    def __new__(cls, *args, **kwargs):
        from scripts.neral_v47_full_controller_candidate.local_backend import LocalBackend
        class Backend(LocalBackend):
            def __init__(self, *a, resume_identity_path=None, **kw):
                super().__init__(*a, **kw)
                self.resume_identity_path = resume_identity_path
                self.idle_used = platform.PINNED_IDLE_USED_MIB
                self.require_release_settle = True
            def _run_dev(self, suite, checkpoint, out, identity_path=None):
                from scripts.neral_v47_run_gate import read
                identity_file = Path(identity_path or self.resume_identity_path)
                if not identity_file or not identity_file.is_file():
                    raise RuntimeError("Missing resume identity for Dev inference")
                argv = [sys.executable, "-B", "-m", "scripts.neral_v47_dev_inference",
                    "--base", str(platform.BASE), "--train", str(platform.DATA),
                    "--suites", str(self.suites), "--out", str(out), "--partition", suite,
                    "--adapter", str(checkpoint), "--resume-identity", str(identity_file),
                    "--confirm", "NERAL-V47-SEALED-DEVELOPMENT-ONLY"]
                env = os.environ.copy()
                env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUTF8="1",
                           NERAL_V47_PLATFORM="wsl")
                p = subprocess.run(argv, cwd=platform.WORK, env=env, timeout=2400, check=False,
                                   creationflags=0)
                if p.returncode:
                    raise RuntimeError(f"Development inference exited with {p.returncode}")
                return read(out)
            def evaluate(self, n, checkpoint):
                from .controller import GateError
                suite = "dev25" if n == 25 else "dev_confirm"
                outdir = self.output / "evaluation"
                outdir.mkdir(exist_ok=True)
                out = outdir / f"dev{n}-step-{Path(checkpoint).name.split('-')[-1]}.json"
                if out.exists():
                    raise GateError("Refusing to overwrite a Dev inference receipt")
                receipt = self._run_dev(suite, Path(checkpoint), out)
                rows = receipt.get("results", [])
                mapped = {row["id"]: row["correct"] for row in rows}
                if len(mapped) != n or set(mapped) != set(self.baselines[n]) or any(
                        type(value) is not bool for value in mapped.values()):
                    raise GateError("Incomplete or mismatched WSL Dev inference")
                if receipt.get("baseline") not in ([], None):
                    raise GateError("WSL Dev inference unexpectedly recomputed a baseline")
                return mapped, max((row["vram_mib"] for row in rows), default=0)
            def restore_stable(self):
                try:
                    return restore_stable(self.output) == 200
                except BaseException:
                    return False
        return Backend(*args, **kwargs)

def load_state_for_resume(backend, checkpoint, target, start, output):
    from scripts.neral_v47_pause import validate_checkpoint
    events = []
    def on_step(step, loss, peak):
        if type(step) is not int or step != start + len(events) + 1:
            raise RuntimeError("Resume canary produced a nonconsecutive step")
        if not math.isfinite(float(loss)):
            raise RuntimeError("Resume canary produced a nonfinite loss")
        platform.validate_peak(int(peak))
        events.append(dict(step=step, loss=float(loss), peak_mib=int(peak)))
        return False
    backend.assert_idle()
    backend.preflight()
    result = backend.train(start, target, checkpoint, output, on_step)
    backend.assert_idle()
    expected_steps = list(range(start + 1, target + 1))
    if [row["step"] for row in events] != expected_steps:
        raise RuntimeError("Resume canary did not execute the exact requested step range")
    validate_checkpoint(result, backend.expected)
    return Path(result), events

def run(args):
    if args.confirm != CONFIRM:
        raise PermissionError("V4.7 full-run authorization value mismatch")
    if os.name != "posix" or os.environ.get("NERAL_V47_PLATFORM") != "wsl":
        raise RuntimeError("Run this entrypoint only from the approved WSL venv")
    verify_packages()
    platform._require_wsl()
    root = platform.PRIVATE_ROOT
    base = platform.BASE
    work = platform.WORK
    if not root.is_dir() or not base.is_dir() or not work.is_dir():
        raise RuntimeError("Private root, base checkpoint, or worktree is unavailable")
    out = Path(args.out).resolve()
    if not out.is_relative_to(root) or out.exists() or out.is_symlink():
        raise RuntimeError("Use a fresh output directory inside the private V4.7 root")

    # Rebind only runtime paths. Pinned worker source files remain byte-identical.
    from scripts.neral_v47_full_controller_candidate import run_full
    run_full.ROOT = root
    run_full.DATA = platform.DATA
    run_full.ORDER = platform.ORDER
    run_full.BASE = base
    run_full.WORK = work
    run_full.PREPARATION = root / "full-500-preparation-20261129-v2.json"
    run_full.GATE = root / "gpu-gate-cpu-embedding-20261129-v3"

    packages = verify_packages()
    prep, gate_report, plan, base_hashes, worker_plan = run_full.validate_static(base)
    if sha(platform.DATA) != DATA_SHA:
        raise RuntimeError("Sealed V4.7 training data hash mismatch")
    source_run = root / "full-run-subprocess-20261129-v1"
    source_checkpoint = source_run / "controller-recovery-step50" / "checkpoint-50"
    identity_path = source_run / "resume-identity.json"
    expected = bind_resume_identity(read_json(identity_path), platform.ORDER, source_checkpoint)
    if expected.get("train_sha256") != DATA_SHA or expected.get("base_sha256") != base_hashes:
        raise RuntimeError("Step-50 resume identity differs from the approved data/base")
    order_binding = validate_resume_order(expected, platform.ORDER, source_checkpoint)
    if expected.get("accumulation") != 10 or expected.get("memory_profile") != "frozen_cpu_input_embedding_bf16_v1":
        raise RuntimeError("Step-50 training profile changed")
    from scripts.neral_v47_pause import validate_checkpoint
    source_cursor = validate_checkpoint(source_checkpoint, expected)
    cpu_state = verify_checkpoint_cpu(source_checkpoint, expected)
    if source_cursor != 500:
        raise RuntimeError("Expected step-50 sampler cursor 500")
    source_checkpoint_sha = tree_sha(source_checkpoint)
    baselines, baseline_hashes = load_saved_baselines(root)

    out.mkdir(parents=True)
    manifest_path = out / "wsl-run-manifest.json"
    files_to_hash = [
        Path(__file__), Path(__file__).with_name("wsl_platform.py"),
        Path(__file__).with_name("wsl_release.py"),
        Path(work / "scripts/neral_v47_full_controller_candidate/worker_process.py"),
        Path(work / "scripts/neral_v47_full_controller_candidate/vram_probe.py"),
    ]
    adapter_hashes = {str(p.relative_to(work)) if p.is_relative_to(work) else p.name: sha(p)
                      for p in files_to_hash}
    manifest = dict(status="cpu_preflight_passed", can_launch=False, dataset_sha256=DATA_SHA,
        source_step=50, source_checkpoint_sha256=source_checkpoint_sha,
        source_identity_sha256=sha(identity_path), base_hashes=base_hashes,
        order_sha256=sha(platform.ORDER), order_binding=order_binding,
        saved_baseline_sha256=baseline_hashes,
        package_versions=packages, wsl_adapter_sha256=adapter_hashes,
        cpu_checkpoint_state=cpu_state, gpu_gate=None, resume_acceptance=None,
        training_started=False, optimizer_steps_completed=0)
    from scripts.neral_v47_full_controller_candidate.local_backend import atomic_json
    atomic_json(manifest_path, manifest)

    pause_attempted = False
    try:
        pause_attempted = True
        stopped = stop_stable()
        platform.configure_backend()
        import scripts.neral_v47_full_controller_candidate.local_backend as local_backend
        initial_uuid = platform.nvidia_sample()["uuid"]
        os.environ["NERAL_V47_GPU_UUID"] = initial_uuid
        sample = local_backend.external_paired_sample(timeout=45.0)
        platform.validate_initial_memory(sample)
        manifest["gpu_gate"] = dict(passed=True, stable_stop=stopped, uuid=initial_uuid,
                                     sample=sample, min_free_mib=10240,
                                     qualified_peak_mib=10502, hard_limit_mib=10752,
                                     residual_delta_mib=128, pinned_idle_used_mib=614)
        atomic_json(manifest_path, manifest)

        suites = root / "sealed-suites-v1"
        test_root = out / "resume-acceptance"
        ref_root = test_root / "uninterrupted"
        split_root = test_root / "pause-resume"
        ref_root.mkdir(parents=True)
        split_root.mkdir(parents=True)
        ref_backend = WSLBackend(ref_root, suites, expected, expected, baselines, None)
        ref_checkpoint, ref_events = load_state_for_resume(
            ref_backend, source_checkpoint, 52, 50, ref_root)
        split_backend = WSLBackend(split_root, suites, expected, expected, baselines, None)
        step51, first_events = load_state_for_resume(
            split_backend, source_checkpoint, 51, 50, split_root)
        step52, second_events = load_state_for_resume(
            split_backend, step51, 52, 51, split_root)
        if sha(ref_checkpoint / "adapter_model.safetensors") != sha(step52 / "adapter_model.safetensors"):
            raise RuntimeError("WSL pause/resume adapter is not bit-identical to uninterrupted reference")
        ref_semantics = checkpoint_semantic_hashes(ref_checkpoint)
        resumed_semantics = checkpoint_semantic_hashes(step52)
        if ref_semantics != resumed_semantics:
            raise RuntimeError("WSL optimizer/scheduler/RNG/sampler resume differs from uninterrupted reference")
        if tree_sha(source_checkpoint) != source_checkpoint_sha:
            raise RuntimeError("Original step-50 checkpoint changed during WSL acceptance")
        manifest["resume_acceptance"] = dict(passed=True, reference_steps=[51, 52],
            split_steps=[51, 52], adapter_bitwise_equal=True,
            optimizer_scheduler_rng_sampler_equal=True,
            reference_events=ref_events, pause_events=first_events, resumed_events=second_events,
            ref_state_sha256=ref_semantics)
        atomic_json(manifest_path, manifest)

        controller_root = out / "controller"
        controller_root.mkdir()
        shutil.copytree(source_checkpoint, controller_root / "checkpoint-50")
        if tree_sha(source_checkpoint) != source_checkpoint_sha or tree_sha(controller_root / "checkpoint-50") != source_checkpoint_sha:
            raise RuntimeError("Step-50 checkpoint copy failed exact tree-hash verification")
        controller_identity = expected
        identity_copy = controller_root / "resume-identity.json"
        atomic_json(identity_copy, controller_identity)
        from scripts.neral_v47_full_controller_candidate.controller import Controller, Policy
        run_id = out.name
        backend = WSLBackend(controller_root, suites, expected, expected, baselines, None,
                             resume_identity_path=identity_copy)
        controller = Controller(platform.DATA, controller_root, Policy(DATA_SHA, run_id), backend,
                                baselines, pause_requested=lambda: False)
        checkpoint_hashes = controller.hashes(controller_root / "checkpoint-50", 50)
        state = dict(identity=controller.identity, step=50, status="paused",
                     checkpoint_hashes=checkpoint_hashes, evaluations={})
        atomic_json(controller_root / "controller_state.json", state)
        manifest["can_launch"] = True
        atomic_json(manifest_path, manifest)
        result = controller.run(resume=True)
        if result.get("status") != "completed" or result.get("step") != 500:
            raise RuntimeError("V4.7 did not complete exactly through step 500")
        manifest["status"] = "completed"
        manifest["training_started"] = True
        manifest["optimizer_steps_completed"] = 500
        manifest["controller_state"] = result
        atomic_json(manifest_path, manifest)
        return result
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["error_type"] = type(exc).__name__
        manifest["error"] = str(exc)
        try:
            atomic_json(manifest_path, manifest)
        except BaseException:
            pass
        raise
    finally:
        if pause_attempted:
            status = restore_stable(out)
            if status != 200:
                raise RuntimeError("Stable restore did not return HTTP 200")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--confirm", required=True)
    result = run(parser.parse_args())
    print(json.dumps(result, sort_keys=True), flush=True)

if __name__ == "__main__":
    main()


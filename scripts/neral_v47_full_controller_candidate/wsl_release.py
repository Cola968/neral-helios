"""PID/start-time-bound WSL worker teardown verification; mirrors wddm_release thresholds."""
from __future__ import annotations
from dataclasses import dataclass
import os

MAX_RESIDUAL_DELTA_MIB = 128

class ReleaseEvidenceError(ValueError):
    pass

class ProcessNotFound(ReleaseEvidenceError):
    pass

@dataclass(frozen=True)
class WorkerIdentity:
    pid: int
    creation_time_100ns: int
    gpu_uuid: str
    run_id: str

def _start_ticks(pid: int) -> int:
    if type(pid) is not int or pid <= 0:
        raise ReleaseEvidenceError("invalid Linux process ID")
    try:
        raw = open(f"/proc/{pid}/stat", "r", encoding="ascii").read()
    except FileNotFoundError as exc:
        raise ProcessNotFound("worker PID is no longer present") from exc
    end = raw.rfind(")")
    if end < 0:
        raise ReleaseEvidenceError("invalid /proc process identity record")
    fields = raw[end + 1:].split()
    try:
        ticks = int(fields[19])  # field 22, starttime; tail begins with field 3
    except (IndexError, ValueError) as exc:
        raise ReleaseEvidenceError("cannot read Linux worker start time") from exc
    hz = os.sysconf("SC_CLK_TCK")
    return ticks * 10_000_000 // hz

def process_creation_time_100ns(pid: int) -> int:
    return _start_ticks(pid)

def same_process_instance_running(identity: WorkerIdentity) -> bool:
    try:
        return process_creation_time_100ns(identity.pid) == identity.creation_time_100ns
    except ProcessNotFound:
        return False

def evaluate_release(identity: WorkerIdentity, *, observed_gpu_uuid: str,
                     worker_exit_code: int | None, same_process_running: bool,
                     idle_used_mib: int, post_used_mib: int,
                     max_delta_mib: int = MAX_RESIDUAL_DELTA_MIB) -> dict:
    if not isinstance(identity, WorkerIdentity):
        raise ReleaseEvidenceError("worker process identity is required")
    if identity.pid <= 0 or identity.creation_time_100ns <= 0 or not identity.run_id:
        raise ReleaseEvidenceError("worker identity is incomplete")
    if not identity.gpu_uuid or observed_gpu_uuid != identity.gpu_uuid:
        raise ReleaseEvidenceError("post-worker sample is not from the worker's pinned GPU")
    if type(worker_exit_code) is not int or worker_exit_code != 0:
        raise ReleaseEvidenceError("the identified worker did not exit successfully")
    if same_process_running:
        raise ReleaseEvidenceError("the same PID/start-time worker instance is still running")
    for value in (idle_used_mib, post_used_mib, max_delta_mib):
        if type(value) is not int or value < 0:
            raise ReleaseEvidenceError("invalid device-wide used-memory evidence")
    delta = post_used_mib - idle_used_mib
    if delta > max_delta_mib:
        raise ReleaseEvidenceError(f"residual GPU allocation exceeds {max_delta_mib} MiB: delta={delta} MiB")
    return dict(passed=True, pid=identity.pid, process_creation_time_100ns=identity.creation_time_100ns,
                gpu_uuid=identity.gpu_uuid, run_id=identity.run_id,
                idle_used_mib=idle_used_mib, post_used_mib=post_used_mib,
                residual_delta_mib=delta, limit_mib=max_delta_mib)


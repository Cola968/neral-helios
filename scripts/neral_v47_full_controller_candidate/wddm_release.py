"""Process-identity-bound post-worker WDDM release gate.

Process exit is necessary but not sufficient: after the exact worker instance
has exited, a synchronized device-wide measurement is still compared with the
original idle reference.  WDDM/NVML per-process byte counts are not treated as
available evidence.
"""
from __future__ import annotations

from dataclasses import dataclass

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


def evaluate_release(identity: WorkerIdentity, *, observed_gpu_uuid: str,
                     worker_exit_code: int | None, same_process_running: bool,
                     idle_used_mib: int, post_used_mib: int,
                     max_delta_mib: int = MAX_RESIDUAL_DELTA_MIB) -> dict:
    """Fail closed unless identity, exit, GPU, and measured residual all pass."""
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
        raise ReleaseEvidenceError(
            f"residual GPU allocation exceeds {max_delta_mib} MiB: delta={delta} MiB"
        )
    return {"passed": True, "pid": identity.pid,
            "process_creation_time_100ns": identity.creation_time_100ns,
            "gpu_uuid": identity.gpu_uuid, "run_id": identity.run_id,
            "idle_used_mib": idle_used_mib, "post_used_mib": post_used_mib,
            "residual_delta_mib": delta, "limit_mib": max_delta_mib}


def _filetime_value(value) -> int:
    return (int(value.dwHighDateTime) << 32) | int(value.dwLowDateTime)


def process_creation_time_100ns(pid: int) -> int:
    """Read exact Windows process creation time; no PID-only identity fallback."""
    import ctypes
    from ctypes import wintypes

    if type(pid) is not int or pid <= 0:
        raise ReleaseEvidenceError("invalid Windows process ID")
    if not hasattr(ctypes, "WinDLL"):
        raise ReleaseEvidenceError("Windows process identity API is unavailable")
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.GetProcessTimes.argtypes = (wintypes.HANDLE,
        ctypes.POINTER(wintypes.FILETIME), ctypes.POINTER(wintypes.FILETIME),
        ctypes.POINTER(wintypes.FILETIME), ctypes.POINTER(wintypes.FILETIME))
    kernel32.GetProcessTimes.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        error = ctypes.get_last_error()
        if error == 87:  # ERROR_INVALID_PARAMETER: PID does not identify a live process
            raise ProcessNotFound("worker PID is no longer present")
        raise ReleaseEvidenceError(f"cannot query worker process identity (WinError {error})")
    try:
        created, exited, kernel, user = (wintypes.FILETIME() for _ in range(4))
        if not kernel32.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exited),
                                        ctypes.byref(kernel), ctypes.byref(user)):
            raise ReleaseEvidenceError("cannot read worker creation identity")
        return _filetime_value(created)
    finally:
        kernel32.CloseHandle(handle)


def same_process_instance_running(identity: WorkerIdentity) -> bool:
    """Detect PID reuse by comparing creation time, not merely PID existence."""
    try:
        current = process_creation_time_100ns(identity.pid)
    except ProcessNotFound:
        return False
    return current == identity.creation_time_100ns

"""Read-only Windows WDDM process-memory snapshots for the V4.7 gate.

WDDM counters attribute allocations to PID and adapter LUID. They are never
added to physical free VRAM. The NVIDIA UUID is bound to one LUID by a live
PID reported by both NVIDIA-SMI and the WDDM counter set; ambiguous binding
fails closed.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import re
import subprocess
import time
from pathlib import PureWindowsPath

from .controller import GateError

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
COUNTERS = {
    "dedicated_mib": "Dedicated Usage",
    "shared_mib": "Shared Usage",
    "nonlocal_mib": "Non Local Usage",
    "local_mib": "Local Usage",
    "total_committed_mib": "Total Committed",
}
INSTANCE = re.compile(r"^pid_(\d+)_luid_(0x[0-9a-f]+)_(0x[0-9a-f]+)_phys_(\d+)(?:#\d+)?$", re.I)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def _nvidia_pids():
    try:
        text = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True, encoding="utf-8", timeout=5, creationflags=NO_WINDOW)
    except Exception as exc:
        raise GateError(f"Cannot bind WDDM adapter to NVIDIA GPU: {exc}") from exc
    result=set()
    for line in text.splitlines():
        fields=[part.strip() for part in line.split(",")]
        if fields and fields[0].isdigit():
            # nvidia-smi reports N/A for per-process bytes under WDDM; the
            # process list still supplies the device-UUID side of the join.
            result.add(int(fields[0]))
    return result


def _pid_is_running(pid: int) -> bool:
    """Treat access-denied or uncertain PID lookups as live; only prove gone PIDs stale."""
    import psutil
    try:
        return psutil.Process(pid).is_running()
    except psutil.NoSuchProcess:
        return False
    except (psutil.AccessDenied, OSError):
        return True


def _counter_rows(_stale_retry=0):
    if os.name != "nt":
        raise GateError("Windows WDDM counters are unavailable on this platform")
    paths = ",".join("'\\GPU Process Memory(*)\\" + name + "'" for name in COUNTERS.values())
    command = (
        "$ErrorActionPreference='Continue'; $Error.Clear(); "
        "$paths=@(" + paths + "); "
        # Stop-on-first-invalid sample discards the entire batch and omits the
        # counter path/PID that failed. Preserve the samples and Status values,
        # then validate completeness and status in Python before the gate can
        # consume any measurements.
        "$sets=Get-Counter -Counter $paths -ErrorAction SilentlyContinue; "
        "$rows=@($sets | "
        "ForEach-Object { $_.CounterSamples | ForEach-Object { "
        # Preserve PerformanceCounterStatus as emitted (typically UInt32).
        # Casting to Int32 overflows on HRESULT-like invalid sample codes and
        # replaces the useful path/PID evidence with InvalidCastIConvertible.
        "[pscustomobject]@{InstanceName=$_.InstanceName;Path=$_.Path;CookedValue=$_.CookedValue;Status=$_.Status} } }); "
        "$errors=@($Error | ForEach-Object { [pscustomobject]@{Id=$_.FullyQualifiedErrorId;Message=$_.Exception.Message;Target=[string]$_.TargetObject;Position=$_.InvocationInfo.PositionMessage} }); "
        "[pscustomobject]@{Rows=$rows;Errors=$errors} | ConvertTo-Json -Compress -Depth 4"
    )
    exe = os.environ.get("NERAL_POWERSHELL_EXE", "powershell.exe")
    try:
        result = subprocess.run(
            [exe, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", command],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
            creationflags=NO_WINDOW, check=False)
    except Exception as exc:
        raise GateError(f"WDDM GPU Process Memory query failed: {exc}") from exc
    if result.returncode != 0 or not result.stdout.strip():
        detail = (result.stderr or "")[-500:]
        raise GateError("WDDM GPU Process Memory query returned incomplete evidence: " + detail)
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise GateError("WDDM performance-counter output was not valid JSON") from exc
    if not isinstance(payload, dict):
        raise GateError("WDDM performance-counter payload is missing its sample rows")
    rows = payload.get("Rows")
    if isinstance(rows, dict):
        rows = [rows]
    if not isinstance(rows, list) or not rows:
        raise GateError("WDDM performance-counter inventory is empty")
    query_errors = payload.get("Errors", [])
    if isinstance(query_errors, dict):
        query_errors = [query_errors]
    if query_errors:
        transient_invalid_batch = all(
            isinstance(item, dict)
            and str(item.get("Id", "")).startswith(
                "CounterApiError,Microsoft.PowerShell.Commands.GetCounterCommand")
            and not item.get("Target")
            and "status" in str(item.get("Message", "")).casefold()
            and ("sample" in str(item.get("Message", "")).casefold()
                 or "stichproben" in str(item.get("Message", "")).casefold())
            for item in query_errors
        )
        if transient_invalid_batch and _stale_retry < 2:
            # Get-Counter can reject one whole sample batch without identifying
            # its process instance. Discard every value from that batch and
            # retry only for this explicit PDH invalid-sample diagnostic.
            # The fresh batch still must pass all identity and completeness
            # checks; repeated or different errors fail closed below.
            time.sleep(0.15)
            return _counter_rows(_stale_retry + 1)
        # SilentlyContinue is used only to preserve partial rows and the
        # originating ErrorRecord for diagnosis. Any error means the batch is
        # not a qualified memory snapshot, even if the remaining rows happen
        # to have valid statuses and complete per-PID coverage.
        detail = "; ".join(
            "id={id}, target={target!r}, message={message}".format(
                id=str(item.get("Id", "unknown")),
                target=item.get("Target", "unknown"),
                message=str(item.get("Message", ""))[:240],
            )
            for item in query_errors if isinstance(item, dict)
        )
        raise GateError("WDDM counter batch reported an invalid sample; snapshot rejected: " +
                        (detail or "PowerShell returned an unstructured counter error"))
    invalid = [row for row in rows if type(row.get("Status")) is not int
               or row.get("Status") not in (0, 1)]
    stale_instances = []
    for row in invalid:
        match = INSTANCE.match(str(row.get("InstanceName", "")))
        if (row.get("Status") != 3221228486 or match is None
                or _pid_is_running(int(match.group(1)))):
            stale_instances = []
            break
        stale_instances.append(match.group(1))
    if invalid and len(stale_instances) == len(invalid) and _stale_retry < 2:
        # PDH_INVALID_DATA can accompany a just-exited process instance. Discard
        # that entire sample; never consume its memory value. Retry the full
        # five-counter snapshot, and fail closed if another fresh sample is bad.
        time.sleep(0.15)
        return _counter_rows(_stale_retry + 1)
    _validate_counter_snapshot(rows)
    return rows


def _validate_counter_snapshot(rows):
    """Fail closed on invalid samples or incomplete per-PID counter coverage."""
    from math import isfinite

    coverage = {key: set() for key in COUNTERS}
    union = set()
    for row in rows:
        if not isinstance(row, dict):
            raise GateError("WDDM counter row is not an object")
        instance = str(row.get("InstanceName", ""))
        match = INSTANCE.match(instance)
        path_suffix = str(row.get("Path", "")).rsplit("\\", 1)[-1].casefold()
        metric = next((key for key, name in COUNTERS.items() if name.casefold() == path_suffix), None)
        status = row.get("Status")
        if type(status) is not int or status not in (0, 1):
            label = COUNTERS[metric] if metric else (path_suffix or "unknown counter")
            raise GateError(f"Invalid WDDM sample status for {label} / {instance}: {status!r}")
        if metric is None:
            raise GateError(f"Unknown WDDM GPU Process Memory counter path: {row.get('Path')!r}")
        if not match:
            # The wildcard can include a non-process aggregate. It is not
            # suitable for identity-bound accounting and is rejected.
            raise GateError(f"Unbound WDDM counter instance for {path_suffix}: {instance!r}")
        pid, high, low, physical = match.groups()
        key = (int(pid), high.casefold(), low.casefold(), int(physical))
        try:
            value = float(row.get("CookedValue"))
        except (TypeError, ValueError) as exc:
            raise GateError(f"Non-numeric WDDM sample for {path_suffix} / {instance}") from exc
        if not isfinite(value) or value < 0:
            raise GateError(f"Invalid WDDM value for {path_suffix} / {instance}: {value!r}")
        coverage[metric].add(key)
        union.add(key)
    if not union:
        raise GateError("No process-bound WDDM counter instances were returned")
    for metric, instances in coverage.items():
        missing = union - instances
        if missing:
            pid, high, low, physical = sorted(missing)[0]
            raise GateError(f"Incomplete WDDM sample for {COUNTERS[metric]}: missing PID {pid} / "
                            f"LUID {high}_{low}_phys_{physical}")


def _parse_rows(rows):
    parsed = {}
    for row in rows:
        match = INSTANCE.match(str(row.get("InstanceName", "")))
        if not match:
            continue
        pid, hi, lo, phys = match.groups()
        luid = f"{hi.lower()}_{lo.lower()}_phys_{int(phys)}"
        suffix = str(row.get("Path", "")).rsplit("\\", 1)[-1].casefold()
        metric = next((key for key, name in COUNTERS.items() if name.casefold() == suffix), None)
        if metric is None:
            continue
        try:
            value = float(row.get("CookedValue"))
        except (TypeError, ValueError) as exc:
            raise GateError("WDDM counter contained a non-numeric value") from exc
        if value < 0:
            raise GateError("WDDM counter contained a negative allocation")
        target = parsed.setdefault(luid, {}).setdefault(int(pid), {})
        target[metric] = max(target.get(metric, 0.0), value / (1024 * 1024))
    if not parsed:
        raise GateError("No parseable WDDM GPU Process Memory instances were returned")
    return parsed


def resolve_adapter_luid(expected_gpu_uuid: str) -> str:
    """Empirically bind the sole CUDA adapter to its WDDM LUID using PIDs."""
    if not expected_gpu_uuid:
        raise GateError("Pinned NVIDIA GPU UUID is required for WDDM binding")
    nvidia_pids = _nvidia_pids()
    if not nvidia_pids:
        raise GateError("No live NVIDIA-SMI process is available to bind the WDDM LUID")
    counters = _parse_rows(_counter_rows())
    # Bind via a shared process inventory. Under WDDM NVIDIA-SMI lists PIDs
    # but reports N/A for their individual bytes. Sum only WDDM dedicated
    # bytes for those exact PIDs. The CUDA adapter must be represented by one
    # dominant LUID, with no material runner-up (such as an iGPU LUID).
    per_luid={luid: sum(metrics.get("dedicated_mib",0.0)
                        for pid,metrics in processes.items() if pid in nvidia_pids)
              for luid,processes in counters.items()}
    ordered=sorted(per_luid.items(),key=lambda item:item[1],reverse=True)
    if not ordered or ordered[0][1] < 256 or (len(ordered)>1 and ordered[1][1] > min(64,ordered[0][1]*.05)):
        raise GateError(f"WDDM LUID is not uniquely bound by NVIDIA-SMI/WDDM PID overlap: {per_luid}")
    return ordered[0][0]


def process_identity(pid: int):
    import psutil
    try:
        process = psutil.Process(pid)
        created = datetime.fromtimestamp(process.create_time(), timezone.utc).isoformat()
        image = str(PureWindowsPath(process.exe()))
        return {"pid": pid, "created_utc": created, "image_path": image}
    except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
        return None


def process_tree_identities(root_pid: int):
    """Capture exact PID/start-time/image identities for the launcher chain."""
    import psutil
    try:
        root=psutil.Process(root_pid)
        members=[root,*root.children(recursive=True)]
    except (psutil.NoSuchProcess,psutil.AccessDenied) as exc:
        raise GateError(f"Cannot enumerate owned GPU worker process tree: {exc}") from exc
    identities=[]
    for member in members:
        record=process_identity(member.pid)
        if record is None:
            raise GateError(f"Cannot capture exact identity for owned worker PID {member.pid}")
        identities.append(record)
    return identities


def same_process_identity_running(identity):
    """Check PID plus creation timestamp, protecting against PID reuse."""
    current=process_identity(identity["pid"])
    return current == identity


def snapshot(gpu_uuid: str, adapter_luid: str):
    """Return complete per-PID counters for the empirically pinned adapter."""
    if not gpu_uuid or not adapter_luid:
        raise GateError("Both NVIDIA UUID and WDDM adapter LUID are required")
    raw_rows = _counter_rows()
    query_errors = raw_rows[0].get("_query_errors", []) if raw_rows else []
    counters = _parse_rows(raw_rows)
    timestamp = utc_now()
    if adapter_luid not in counters:
        raise GateError("Pinned WDDM adapter LUID is absent from the counter snapshot")
    pids = counters[adapter_luid]
    identities = []
    complete = True
    for pid, metrics in sorted(pids.items()):
        if max(metrics.values(), default=0.0) <= 0:
            continue
        identity = process_identity(pid)
        if identity is None:
            complete = False
        else:
            identities.append(identity)
    rows = []
    for pid, metrics in sorted(pids.items()):
        if max(metrics.values(), default=0.0) <= 0:
            continue
        rows.append({"pid": pid, **{name: float(metrics.get(name, 0.0)) for name in COUNTERS}})
    return {"gpu_uuid": gpu_uuid, "adapter_luid": adapter_luid,
            "timestamp_utc": timestamp, "complete": complete,
            "processes": identities, "gpu_process_memory": rows,
            "counter_query_warnings": query_errors,
            "source": "Win32 GPU Process Memory performance counters"}

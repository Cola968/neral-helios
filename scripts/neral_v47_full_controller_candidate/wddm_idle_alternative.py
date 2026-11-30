"""Identity-bound WDDM worker release plus physical free VRAM gate.

This module is deliberately not imported by the V4.7 trainer/controller. It
replaces the historical absolute-idle-usage comparison only as a review
candidate. WDDM process counters attribute allocations; they are never added
to physical free memory and never treated as a process budget for capacity.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from math import ceil, floor, isfinite
from pathlib import PureWindowsPath
from typing import Mapping, Sequence

MIN_START_FREE_MIB = 10_240
QUALIFICATION_PEAK_MIB = 10_502
ABSOLUTE_USED_LIMIT_MIB = 10_752
MAX_TELEMETRY_SPREAD_MIB = 256
MAX_OPTIMISTIC_CUDA_SPREAD_MIB = MAX_TELEMETRY_SPREAD_MIB
# CUDA's WDDM free-memory view can lag the physical NVML/SMI view downward.
# Keep a bounded allowance based on the measured 234–395 MiB gap. The CUDA
# value remains the conservative minimum and is never increased by this rule.
MAX_CONSERVATIVE_CUDA_LAG_MIB = 512
MAX_SOURCE_SKEW_SECONDS = 3.0
REQUIRED_QUIET_SAMPLES = 3
RELEASE_TIMEOUT_SECONDS = 60.0


class EvidenceError(ValueError):
    """Evidence is missing, stale, incomplete, or not bound to the GPU/worker."""


@dataclass(frozen=True)
class StartAssessment:
    gpu_uuid: str
    conservative_free_mib: int
    observed_used_mib: int
    background_wddm_mib: int
    samples: int
    telemetry_spread_mib: float
    worker_residual_pids: tuple[int, ...]
    technical_pass: bool
    approval_recorded: bool
    ready: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class RuntimeAssessment:
    gpu_uuid: str
    conservative_free_mib: int
    current_used_mib: int
    peak_used_mib: int
    qualification_pass: bool
    hard_limit_pass: bool
    continue_training: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class DirectionalMemoryAssessment:
    """Bounded assessment of paired physical and CUDA readings."""
    conservative_free_mib: int
    physical_spread_mib: float
    cuda_lag_mib: float
    cuda_optimistic_spread_mib: float
    source_skew_seconds: float


def assess_directional_sample(sample: Mapping) -> DirectionalMemoryAssessment:
    """Accept only a bounded downward CUDA lag; never credit it as headroom.

    The controller records inner SMI/NVML reads and post-CUDA-process SMI/NVML
    reads. All available physical readings are checked against each other;
    CUDA must be no higher than the lowest physical reading and may lag those
    readings by at most 512 MiB. The returned capacity remains the minimum of
    every reading.
    """
    if not isinstance(sample, Mapping) or not isinstance(sample.get("cuda"), Mapping):
        raise EvidenceError("paired memory sample is missing CUDA telemetry")
    physical_names = ("nvidia", "nvml", "after_probe_nvidia", "after_probe_nvml")
    physical = []
    timestamps = []
    totals = []
    uuids = []
    for name in physical_names:
        row = sample.get(name)
        if row is None:
            continue
        if not isinstance(row, Mapping):
            raise EvidenceError(f"{name} physical-memory reading is malformed")
        free = _number(row.get("free_mib"), f"{name} free memory")
        total = _number(row.get("total_mib"), f"{name} total memory")
        if free < 0 or total <= 0 or free > total:
            raise EvidenceError(f"{name} memory range is invalid")
        physical.append(free)
        totals.append(total)
        uuids.append(row.get("uuid"))
        timestamps.append(_time(row.get("timestamp_utc")))
    cuda = sample["cuda"]
    cuda_free = _number(cuda.get("free_mib"), "CUDA free memory")
    cuda_total = _number(cuda.get("total_mib"), "CUDA total memory")
    if cuda_free < 0 or cuda_total <= 0 or cuda_free > cuda_total:
        raise EvidenceError("CUDA memory range is invalid")
    uuids.append(cuda.get("uuid"))
    totals.append(cuda_total)
    timestamps.append(_time(cuda.get("timestamp_utc")))
    expected_uuid = sample.get("uuid")
    if not expected_uuid or any(value != expected_uuid for value in uuids):
        raise EvidenceError("paired memory readings are not bound to one GPU UUID")
    if max(totals) - min(totals) > MAX_TELEMETRY_SPREAD_MIB:
        raise EvidenceError("reported GPU capacity is inconsistent")
    skew = (max(timestamps) - min(timestamps)).total_seconds()
    if skew > MAX_SOURCE_SKEW_SECONDS:
        raise EvidenceError("paired GPU readings exceed the 3-second synchronization window")
    physical_spread = max(physical) - min(physical)
    if physical_spread > MAX_TELEMETRY_SPREAD_MIB:
        raise EvidenceError("NVML/NVIDIA-SMI physical-memory disagreement exceeds 256 MiB")
    cuda_optimistic_spread = max(0.0, cuda_free - min(physical))
    if cuda_optimistic_spread > MAX_OPTIMISTIC_CUDA_SPREAD_MIB:
        raise EvidenceError("CUDA free-memory reading exceeds the lowest physical reading by more than 256 MiB")
    cuda_lag = max(0.0, max(physical) - cuda_free)
    if cuda_lag > MAX_CONSERVATIVE_CUDA_LAG_MIB:
        raise EvidenceError("conservative CUDA reading lags physical readings by more than 512 MiB")
    return DirectionalMemoryAssessment(
        conservative_free_mib=floor(min([cuda_free, *physical])),
        physical_spread_mib=physical_spread,
        cuda_lag_mib=cuda_lag,
        cuda_optimistic_spread_mib=cuda_optimistic_spread,
        source_skew_seconds=skew,
    )


def _time(value: object) -> datetime:
    if not isinstance(value, str):
        raise EvidenceError("timestamp is missing")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise EvidenceError("timestamp is invalid") from exc
    if parsed.tzinfo is None:
        raise EvidenceError("timestamp must include a timezone")
    return parsed


def _number(value: object, label: str) -> float:
    if isinstance(value, bool):
        raise EvidenceError(f"{label} is not numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise EvidenceError(f"{label} is not numeric") from exc
    if not isfinite(result):
        raise EvidenceError(f"{label} is not finite")
    return result


def _gpu_reading(sample: Mapping, expected_uuid: str) -> tuple[int, int, float, list[datetime]]:
    required = ("nvidia_smi", "nvml", "cuda")
    if not isinstance(sample, Mapping) or any(k not in sample for k in required):
        raise EvidenceError("sample must include nvidia-smi, NVML, and CUDA")
    free: list[float] = []
    physical_free: list[float] = []
    used: list[float] = []
    times: list[datetime] = []
    totals: list[float] = []
    for name in required:
        row = sample[name]
        if not isinstance(row, Mapping) or row.get("uuid") != expected_uuid:
            raise EvidenceError(f"{name} is not bound to the pinned GPU UUID")
        f = _number(row.get("free_mib"), f"{name} free memory")
        total = _number(row.get("total_mib"), f"{name} total memory")
        if f < 0 or total <= 0 or f > total:
            raise EvidenceError(f"{name} memory range is invalid")
        free.append(f)
        if name in ("nvidia_smi", "nvml"):
            physical_free.append(f)
        totals.append(total)
        used.append(total - f)
        times.append(_time(row.get("timestamp_utc")))
    skew = (max(times) - min(times)).total_seconds()
    if skew > MAX_SOURCE_SKEW_SECONDS:
        raise EvidenceError("GPU readings are outside the 3-second synchronization window")
    # SMI and NVML are two views of physical device memory; their disagreement
    # remains capped at 256 MiB. CUDA's WDDM view can be lower because it
    # includes allocator/context reservations, so evaluate that difference in
    # one direction only. A CUDA value above either physical reading is never
    # accepted as extra capacity, and a downward lag beyond 512 MiB fails.
    physical_spread = max(physical_free) - min(physical_free)
    if physical_spread > MAX_TELEMETRY_SPREAD_MIB:
        raise EvidenceError("NVML/NVIDIA-SMI physical-memory disagreement exceeds 256 MiB")
    cuda_free = free[2]
    physical_floor = min(physical_free)
    cuda_optimistic_spread = max(0.0, cuda_free - physical_floor)
    if cuda_optimistic_spread > MAX_OPTIMISTIC_CUDA_SPREAD_MIB:
        raise EvidenceError("CUDA free-memory reading exceeds the lowest physical reading by more than 256 MiB")
    cuda_lag = max(0.0, max(physical_free) - cuda_free)
    if cuda_lag > MAX_CONSERVATIVE_CUDA_LAG_MIB:
        raise EvidenceError("conservative CUDA reading lags physical readings by more than 512 MiB")
    if max(totals) - min(totals) > MAX_TELEMETRY_SPREAD_MIB:
        raise EvidenceError("reported GPU capacity is inconsistent")
    # Always use the lowest free reading; a bounded optimistic CUDA estimate
    # never credits extra capacity.
    conservative_free = floor(min(free))
    used_upper = ceil(max(used))
    return conservative_free, used_upper, max(physical_spread, cuda_lag, cuda_optimistic_spread), times


def _pid(value: object) -> int:
    if type(value) is not int or value <= 0:
        raise EvidenceError("process PID must be a positive integer")
    return value


def _identity_key(row: Mapping) -> tuple[int, str, str]:
    if not isinstance(row, Mapping):
        raise EvidenceError("process identity is malformed")
    pid = _pid(row.get("pid"))
    created = _time(row.get("created_utc")).isoformat()
    image = row.get("image_path")
    if not isinstance(image, str) or not image.strip():
        raise EvidenceError("process image path is required for identity binding")
    return pid, created, str(PureWindowsPath(image)).casefold()


def _wddm_row(sample: Mapping, expected_uuid: str, source_times: Sequence[datetime],
              known_worker_pids: set[int]):
    wddm = sample.get("wddm")
    if not isinstance(wddm, Mapping) or wddm.get("complete") is not True:
        raise EvidenceError("complete WDDM process and allocation snapshots are required")
    if wddm.get("gpu_uuid") != expected_uuid:
        raise EvidenceError("WDDM snapshot is not bound to the pinned GPU UUID")
    stamp = _time(wddm.get("timestamp_utc"))
    if max(abs((stamp - t).total_seconds()) for t in source_times) > MAX_SOURCE_SKEW_SECONDS:
        raise EvidenceError("WDDM process snapshot is stale or unsynchronized")
    process_rows = wddm.get("processes")
    gpu_rows = wddm.get("gpu_process_memory")
    if not isinstance(process_rows, list) or not isinstance(gpu_rows, list):
        raise EvidenceError("WDDM process inventory or allocation rows are missing")
    processes: dict[int, tuple[int, str, str]] = {}
    for row in process_rows:
        key = _identity_key(row)
        if key[0] in processes:
            raise EvidenceError("duplicate PID in complete WDDM process inventory")
        processes[key[0]] = key
    allocations: dict[int, float] = {}
    for row in gpu_rows:
        if not isinstance(row, Mapping):
            raise EvidenceError("WDDM GPU process-memory row is malformed")
        pid = _pid(row.get("pid"))
        dedicated = _number(row.get("dedicated_mib", 0), "WDDM dedicated usage")
        shared = _number(row.get("shared_mib", 0), "WDDM shared usage")
        local = _number(row.get("local_mib", dedicated), "WDDM local usage")
        nonlocal_mib = _number(row.get("nonlocal_mib", shared), "WDDM non-local usage")
        if min(dedicated, shared, local, nonlocal_mib) < 0:
            raise EvidenceError("WDDM usage cannot be negative")
        # Rows can repeat by engine. Use the largest same-adapter counter per
        # PID; do not sum duplicate views of the same allocation.
        allocations[pid] = max(allocations.get(pid, 0.0), dedicated, shared, local, nonlocal_mib)
        if pid not in processes and pid not in known_worker_pids and allocations[pid] > 0:
            raise EvidenceError("GPU allocation has no matching live process identity")
    background = sum(value for pid, value in allocations.items()
                     if pid in processes and pid not in known_worker_pids)
    return processes, allocations, int(ceil(background))


def assess_start(samples: Sequence[Mapping], *, expected_gpu_uuid: str,
                 worker_identities: Sequence[Mapping] = (),
                 owner_approval: bool = False) -> StartAssessment:
    """Review-only start gate; desktop usage is attributed but never credited.

    Caller supplies the last three consecutive snapshots taken within the
    60-second worker-release window. Worker identities include the GPU worker
    and every child, each bound to PID, creation time, and executable path.
    """
    if not expected_gpu_uuid or not isinstance(expected_gpu_uuid, str):
        raise EvidenceError("pinned GPU UUID is required")
    if len(samples) < REQUIRED_QUIET_SAMPLES:
        raise EvidenceError("three consecutive quiet samples are required")
    sequence = [s.get("sequence") for s in samples]
    if any(type(n) is not int for n in sequence) or any(b != a + 1 for a, b in zip(sequence, sequence[1:])):
        raise EvidenceError("samples are not consecutive")
    sample_times = [_time(s.get("sampled_at_utc")) for s in samples]
    if any(b <= a for a, b in zip(sample_times, sample_times[1:])):
        raise EvidenceError("sample times must be strictly increasing")
    if (sample_times[-1] - sample_times[0]).total_seconds() > RELEASE_TIMEOUT_SECONDS:
        raise EvidenceError("worker-release samples exceed the 60-second wait window")

    worker_keys = {_identity_key(row) for row in worker_identities}
    worker_pids = {row[0] for row in worker_keys}
    reasons: list[str] = []
    residual: set[int] = set()
    free_values: list[int] = []
    used_values: list[int] = []
    spreads: list[float] = []
    background_values: list[int] = []
    for sample in samples:
        free, used, spread, times = _gpu_reading(sample, expected_gpu_uuid)
        sampled_at = _time(sample.get("sampled_at_utc"))
        if max(abs((sampled_at - t).total_seconds()) for t in times) > MAX_SOURCE_SKEW_SECONDS:
            raise EvidenceError("sample timestamp is stale relative to GPU telemetry")
        processes, allocations, background = _wddm_row(sample, expected_gpu_uuid, times, worker_pids)
        free_values.append(free); used_values.append(used); spreads.append(spread)
        background_values.append(background)
        for worker in worker_keys:
            live = processes.get(worker[0])
            # An exact identity is still alive, or a PID has been reused while
            # WDDM still reports memory: either case fails closed.
            if live == worker or allocations.get(worker[0], 0.0) > 0:
                residual.add(worker[0])
        for pid in worker_pids:
            if pid in processes and processes[pid] not in worker_keys:
                if allocations.get(pid, 0.0) > 0:
                    residual.add(pid)
    min_free = min(free_values)
    if min_free < MIN_START_FREE_MIB:
        reasons.append("conservative free VRAM is below 10,240 MiB")
    if residual:
        reasons.append("tracked GPU worker process or WDDM allocation remains")
    technical = not reasons
    if not owner_approval:
        reasons.append("owner has not approved activation of this review-only gate")
    return StartAssessment(
        gpu_uuid=expected_gpu_uuid,
        conservative_free_mib=min_free,
        observed_used_mib=max(used_values),
        background_wddm_mib=max(background_values),
        samples=len(samples),
        telemetry_spread_mib=max(spreads),
        worker_residual_pids=tuple(sorted(residual)),
        technical_pass=technical,
        approval_recorded=owner_approval is True,
        ready=technical and owner_approval is True,
        reasons=tuple(reasons),
    )


def assess_runtime(sample: Mapping, *, expected_gpu_uuid: str,
                   previous_peak_mib: int = 0) -> RuntimeAssessment:
    """Continuous check: >10,502 fails qualification; >10,752 is hard-stop."""
    free, used, _, _ = _gpu_reading(sample, expected_gpu_uuid)
    if type(previous_peak_mib) is not int or previous_peak_mib < 0:
        raise EvidenceError("previous peak must be a nonnegative integer")
    peak = max(previous_peak_mib, used)
    hard_pass = peak <= ABSOLUTE_USED_LIMIT_MIB
    qualification_pass = peak <= QUALIFICATION_PEAK_MIB
    reasons: list[str] = []
    if not qualification_pass:
        reasons.append("peak exceeded the 10,502 MiB qualification target")
    if not hard_pass:
        reasons.append("absolute 10,752 MiB GPU limit exceeded")
    return RuntimeAssessment(
        gpu_uuid=expected_gpu_uuid,
        conservative_free_mib=free,
        current_used_mib=used,
        peak_used_mib=peak,
        qualification_pass=qualification_pass,
        hard_limit_pass=hard_pass,
        continue_training=qualification_pass and hard_pass,
        reasons=tuple(reasons),
    )

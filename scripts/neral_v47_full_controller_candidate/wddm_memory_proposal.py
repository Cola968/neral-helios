"""Review-only WDDM/NVML/CUDA memory assessment proposal.

This is not connected to the training launch path. It refuses anonymous or
stale process-budget numbers and never credits reserved memory as free.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from math import floor, isfinite
from typing import Mapping, Sequence

MIN_START_FREE_MIB = 10_240
PEAK_TARGET_MIB = 10_502
HARD_LIMIT_MIB = 10_752
MAX_SAMPLE_SKEW_SECONDS = 3.0
MAX_SOURCE_SPREAD_MIB = 256

class MemoryEvidenceError(ValueError):
    """Measurements are incomplete, stale, or bound to another device/process."""

@dataclass(frozen=True)
class MemoryAssessment:
    gpu_uuid: str
    process_id: int
    conservative_free_mib: int
    sources: Mapping[str, float]
    source_spread_mib: float
    nvml_reserved_mib: float | None
    wddm_budget_free_mib: float | None
    minimum_start_pass: bool
    peak_limit_mib: int
    hard_limit_mib: int
    legacy_delta_gate_pass: bool
    worker_acceptance_pass: bool
    security_review_approved: bool
    ready: bool
    reasons: tuple[str, ...]

def _utc(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (AttributeError, ValueError) as exc:
        raise MemoryEvidenceError("invalid/missing source timestamp") from exc
    if parsed.tzinfo is None:
        raise MemoryEvidenceError("source timestamp must include timezone")
    return parsed

def assess_memory(readings: Sequence[Mapping], *, expected_gpu_uuid: str,
                  expected_process_id: int, wddm_process_budget: Mapping | None,
                  worker_acceptance: bool = False,
                  security_review_approved: bool = False) -> MemoryAssessment:
    """Assess fresh samples for one pinned GPU and the actual worker PID.

    NVIDIA-SMI and NVML are recorded as observations, not independent sources.
    WDDM process budget evidence must carry its own GPU UUID, PID, timestamp,
    budget and current usage. Omitting it leaves readiness closed.
    """
    if not readings:
        raise MemoryEvidenceError("at least one synchronized reading is required")
    if not isinstance(expected_gpu_uuid, str) or not expected_gpu_uuid.strip():
        raise MemoryEvidenceError("pinned GPU UUID is required")
    if type(expected_process_id) is not int or expected_process_id <= 0:
        raise MemoryEvidenceError("actual worker process ID is required")
    required = {"nvidia_smi", "nvml", "cuda"}
    if any(not required.issubset(r) for r in readings):
        raise MemoryEvidenceError("each reading must include SMI, NVML and CUDA")
    for r in readings:
        for source in required:
            if str(r[source].get("uuid", "")) != expected_gpu_uuid:
                raise MemoryEvidenceError("GPU UUID differs from the pinned adapter")
    source_times = [_utc(r[s]["timestamp_utc"]) for r in readings for s in required]
    if (max(source_times) - min(source_times)).total_seconds() > MAX_SAMPLE_SKEW_SECONDS:
        raise MemoryEvidenceError("source samples exceed synchronization window")

    free_by_source = {
        "nvidia_smi": min(float(r["nvidia_smi"]["free_mib"]) for r in readings),
        "nvml": min(float(r["nvml"]["free_mib"]) for r in readings),
        "cuda": min(float(r["cuda"]["free_mib"]) for r in readings),
    }
    budget_free = None
    budget_time = None
    if wddm_process_budget is not None:
        required_budget = {"gpu_uuid", "process_id", "timestamp_utc", "budget_mib", "current_usage_mib"}
        if not required_budget.issubset(wddm_process_budget):
            raise MemoryEvidenceError("WDDM budget record lacks identity or accounting fields")
        if wddm_process_budget["gpu_uuid"] != expected_gpu_uuid:
            raise MemoryEvidenceError("WDDM budget GPU UUID mismatch")
        if type(wddm_process_budget["process_id"]) is not int or wddm_process_budget["process_id"] != expected_process_id:
            raise MemoryEvidenceError("WDDM budget is not bound to the actual worker PID")
        budget_time = _utc(wddm_process_budget["timestamp_utc"])
        if max(abs((budget_time-t).total_seconds()) for t in source_times) > MAX_SAMPLE_SKEW_SECONDS:
            raise MemoryEvidenceError("WDDM process-budget sample is stale or unsynchronized")
        budget = float(wddm_process_budget["budget_mib"])
        usage = float(wddm_process_budget["current_usage_mib"])
        if not isfinite(budget) or not isfinite(usage) or budget < 0 or usage < 0 or usage > budget:
            raise MemoryEvidenceError("invalid WDDM process-budget accounting")
        budget_free = budget - usage
        free_by_source["wddm_process_budget"] = budget_free

    for name, value in free_by_source.items():
        if not isfinite(value) or value < 0:
            raise MemoryEvidenceError(f"invalid free-memory value from {name}")
    spread = max(free_by_source.values()) - min(free_by_source.values())
    conservative = floor(min(free_by_source.values()))
    reserved_values = [float(r["nvml"].get("reserved_mib", 0.0)) for r in readings]
    if any(not isfinite(v) or v < 0 for v in reserved_values):
        raise MemoryEvidenceError("invalid NVML reserved-memory value")
    reserved = max(reserved_values) if reserved_values else None
    min_pass = conservative >= MIN_START_FREE_MIB
    legacy_pass = spread <= MAX_SOURCE_SPREAD_MIB
    reasons = []
    if not min_pass: reasons.append("conservative free VRAM is below 10,240 MiB")
    if not legacy_pass: reasons.append("existing 256 MiB telemetry-discrepancy gate remains failed")
    if wddm_process_budget is None: reasons.append("identity-bound WDDM process-budget evidence is missing")
    if not worker_acceptance: reasons.append("real GPU acceptance of the bound full worker is missing")
    if not security_review_approved: reasons.append("memory-assessment proposal has not passed safety review")
    ready = (min_pass and legacy_pass and wddm_process_budget is not None
             and worker_acceptance is True and security_review_approved is True)
    return MemoryAssessment(
        gpu_uuid=expected_gpu_uuid, process_id=expected_process_id,
        conservative_free_mib=conservative, sources=free_by_source,
        source_spread_mib=spread, nvml_reserved_mib=reserved,
        wddm_budget_free_mib=budget_free, minimum_start_pass=min_pass,
        peak_limit_mib=PEAK_TARGET_MIB, hard_limit_mib=HARD_LIMIT_MIB,
        legacy_delta_gate_pass=legacy_pass, worker_acceptance_pass=worker_acceptance is True,
        security_review_approved=security_review_approved is True,
        ready=ready, reasons=tuple(reasons))

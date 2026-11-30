import unittest
from datetime import datetime, timedelta, timezone

from wddm_idle_alternative import (
    ABSOLUTE_USED_LIMIT_MIB, MAX_TELEMETRY_SPREAD_MIB,
    MAX_CONSERVATIVE_CUDA_LAG_MIB, MAX_OPTIMISTIC_CUDA_SPREAD_MIB, MIN_START_FREE_MIB, QUALIFICATION_PEAK_MIB, EvidenceError,
    assess_runtime, assess_start,
)

T0 = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)
UUID = "GPU-635fc325-db9a-a014-0c4a-3c5956a19cf3"
WORKER = {"pid": 4242, "created_utc": T0.isoformat(), "image_path": r"${NERAL_PRIVATE_PATH}"}


def sample(sequence, free=10_800, used_other=900, worker_live=False,
           worker_usage=0, spread=0, cuda_lag=0, offset=None):
    seconds = sequence * 2 if offset is None else offset
    stamp = T0 + timedelta(seconds=seconds)
    text = stamp.isoformat()
    src_free = {"nvidia_smi": free, "nvml": free, "cuda": free}
    src_free["nvml"] = free + spread
    src_free["cuda"] = free - cuda_lag
    processes = [{"pid": 900, "created_utc": T0.isoformat(), "image_path": r"${NERAL_PRIVATE_PATH}"},
                 {"pid": 901, "created_utc": T0.isoformat(), "image_path": r"${NERAL_PRIVATE_PATH}"}]
    gpu_rows = [{"pid": 900, "dedicated_mib": 560, "shared_mib": 3},
                {"pid": 901, "dedicated_mib": 175, "shared_mib": 5}]
    if worker_live:
        processes.append(WORKER)
    if worker_usage:
        gpu_rows.append({"pid": WORKER["pid"], "dedicated_mib": worker_usage, "shared_mib": 0})
    return {
        "sequence": sequence, "sampled_at_utc": text,
        "nvidia_smi": {"uuid": UUID, "total_mib": 12_282, "free_mib": src_free["nvidia_smi"], "timestamp_utc": text},
        "nvml": {"uuid": UUID, "total_mib": 12_282, "free_mib": src_free["nvml"], "timestamp_utc": text},
        "cuda": {"uuid": UUID, "total_mib": 12_281, "free_mib": src_free["cuda"], "timestamp_utc": text},
        "wddm": {"gpu_uuid": UUID, "timestamp_utc": text, "complete": True,
                 "processes": processes, "gpu_process_memory": gpu_rows},
    }


def start(samples, **kwargs):
    return assess_start(samples, expected_gpu_uuid=UUID,
                        worker_identities=[WORKER], **kwargs)


class IdleAlternativeTests(unittest.TestCase):
    def test_desktop_usage_is_reported_but_not_added_to_free(self):
        result = start([sample(i, free=10_800) for i in (1, 2, 3)])
        self.assertEqual(result.background_wddm_mib, 735)
        self.assertEqual(result.conservative_free_mib, 10_800)
        self.assertTrue(result.technical_pass)
        self.assertFalse(result.ready)  # proposal is not activated without owner approval

    def test_normal_desktop_baseline_above_legacy_742_does_not_block_if_free_gate_passes(self):
        result = start([sample(i, free=10_800) for i in (1, 2, 3)], owner_approval=True)
        self.assertGreater(result.observed_used_mib, 742)
        self.assertTrue(result.ready)

    def test_desktop_memory_is_never_credited_when_physical_free_is_low(self):
        result = start([sample(i, free=10_200) for i in (1, 2, 3)], owner_approval=True)
        self.assertFalse(result.technical_pass)
        self.assertFalse(result.ready)
        self.assertIn("below 10,240 MiB", " ".join(result.reasons))

    def test_worker_still_alive_fails_even_if_free_vram_is_high(self):
        result = start([sample(i, worker_live=True) for i in (1, 2, 3)], owner_approval=True)
        self.assertFalse(result.ready)
        self.assertEqual(result.worker_residual_pids, (WORKER["pid"],))

    def test_worker_wddm_allocation_fails_after_process_exit(self):
        result = start([sample(i, worker_usage=64) for i in (1, 2, 3)], owner_approval=True)
        self.assertFalse(result.ready)
        self.assertIn(WORKER["pid"], result.worker_residual_pids)
        self.assertEqual(result.background_wddm_mib, 735)

    def test_incomplete_wddm_enumeration_fails_closed(self):
        rows = [sample(i) for i in (1, 2, 3)]
        rows[1]["wddm"]["complete"] = False
        with self.assertRaises(EvidenceError):
            start(rows, owner_approval=True)

    def test_unowned_gpu_row_fails_closed(self):
        rows = [sample(i) for i in (1, 2, 3)]
        rows[0]["wddm"]["gpu_process_memory"].append(
            {"pid": 999, "dedicated_mib": 12, "shared_mib": 0})
        with self.assertRaises(EvidenceError):
            start(rows, owner_approval=True)

    def test_telemetry_delta_over_256_fails(self):
        with self.assertRaises(EvidenceError):
            start([sample(i, spread=MAX_TELEMETRY_SPREAD_MIB + 1) for i in (1, 2, 3)], owner_approval=True)

    def test_measured_downward_cuda_lag_is_accepted_but_minimum_is_preserved(self):
        rows = [sample(i, free=10_800, cuda_lag=395) for i in (1, 2, 3)]
        result = start(rows, owner_approval=True)
        self.assertTrue(result.ready)
        self.assertEqual(result.conservative_free_mib, 10_405)

    def test_downward_cuda_lag_above_512_mib_fails_closed(self):
        with self.assertRaisesRegex(EvidenceError, "lags physical readings by more than 512"):
            start([sample(i, cuda_lag=MAX_CONSERVATIVE_CUDA_LAG_MIB + 1)
                   for i in (1, 2, 3)], owner_approval=True)

    def test_small_optimistic_cuda_reading_is_accepted_without_crediting_headroom(self):
        rows = [sample(i, free=10_800, cuda_lag=-MAX_OPTIMISTIC_CUDA_SPREAD_MIB)
                for i in (1, 2, 3)]
        result = start(rows, owner_approval=True)
        self.assertTrue(result.ready)
        self.assertEqual(result.conservative_free_mib, 10_800)

    def test_cuda_optimism_above_256_mib_fails_closed(self):
        with self.assertRaisesRegex(EvidenceError, "exceeds the lowest physical reading by more than 256"):
            start([sample(i, cuda_lag=-(MAX_OPTIMISTIC_CUDA_SPREAD_MIB + 1))
                   for i in (1, 2, 3)], owner_approval=True)

    def test_stable_sized_cuda_physical_mismatch_fails_closed(self):
        with self.assertRaisesRegex(EvidenceError, "exceeds the lowest physical reading by more than 256"):
            start([sample(i, free=3_600, cuda_lag=-7_500) for i in (1, 2, 3)], owner_approval=True)

    def test_physical_sources_may_differ_by_256_but_not_257_mib(self):
        self.assertTrue(start([sample(i, spread=256) for i in (1, 2, 3)],
                              owner_approval=True).ready)
        with self.assertRaisesRegex(EvidenceError, "physical-memory disagreement exceeds 256"):
            start([sample(i, spread=257) for i in (1, 2, 3)], owner_approval=True)

    def test_directional_cuda_allowance_does_not_change_start_floor(self):
        rows = [sample(i, free=10_500, cuda_lag=395) for i in (1, 2, 3)]
        result = start(rows, owner_approval=True)
        self.assertFalse(result.ready)
        self.assertEqual(result.conservative_free_mib, 10_105)
        self.assertIn("below 10,240 MiB", " ".join(result.reasons))

    def test_gpu_uuid_mismatch_fails(self):
        rows = [sample(i) for i in (1, 2, 3)]
        rows[2]["nvml"]["uuid"] = "GPU-other"
        with self.assertRaises(EvidenceError):
            start(rows, owner_approval=True)

    def test_three_samples_must_be_consecutive_and_within_60_seconds(self):
        rows = [sample(1), sample(3), sample(4)]
        with self.assertRaises(EvidenceError):
            start(rows, owner_approval=True)
        rows = [sample(1, offset=0), sample(2, offset=30), sample(3, offset=61)]
        with self.assertRaises(EvidenceError):
            start(rows, owner_approval=True)

    def test_sample_timestamp_must_match_device_readings(self):
        rows = [sample(i) for i in (1, 2, 3)]
        rows[1]["sampled_at_utc"] = (T0 + timedelta(seconds=80)).isoformat()
        with self.assertRaises(EvidenceError):
            start(rows, owner_approval=True)

    def test_runtime_never_credits_bounded_optimistic_cuda_free_memory(self):
        row = sample(1, free=1_900, cuda_lag=-128)
        result = assess_runtime(row, expected_gpu_uuid=UUID)
        self.assertEqual(result.conservative_free_mib, 1_900)
        self.assertEqual(result.current_used_mib, 10_382)
        self.assertTrue(result.continue_training)

    def test_runtime_target_passes_and_keeps_start_floor_separate(self):
        row = sample(1, free=1_900)
        result = assess_runtime(row, expected_gpu_uuid=UUID)
        self.assertEqual(result.current_used_mib, 10_382)
        self.assertTrue(result.qualification_pass)
        self.assertTrue(result.hard_limit_pass)
        self.assertTrue(result.continue_training)

    def test_runtime_above_qualification_target_stops_before_absolute_limit(self):
        row = sample(1, free=12_282 - (QUALIFICATION_PEAK_MIB + 1))
        result = assess_runtime(row, expected_gpu_uuid=UUID)
        self.assertFalse(result.qualification_pass)
        self.assertTrue(result.hard_limit_pass)
        self.assertFalse(result.continue_training)

    def test_runtime_absolute_limit_is_an_independent_hard_stop(self):
        row = sample(1, free=12_282 - (ABSOLUTE_USED_LIMIT_MIB + 1))
        result = assess_runtime(row, expected_gpu_uuid=UUID)
        self.assertFalse(result.hard_limit_pass)
        self.assertFalse(result.continue_training)

    def test_safety_constants_are_unchanged(self):
        self.assertEqual(MIN_START_FREE_MIB, 10_240)
        self.assertEqual(QUALIFICATION_PEAK_MIB, 10_502)
        self.assertEqual(ABSOLUTE_USED_LIMIT_MIB, 10_752)
        self.assertEqual(MAX_TELEMETRY_SPREAD_MIB, 256)
        self.assertEqual(MAX_OPTIMISTIC_CUDA_SPREAD_MIB, 256)
        self.assertEqual(MAX_CONSERVATIVE_CUDA_LAG_MIB, 512)


if __name__ == "__main__":
    unittest.main(verbosity=2)

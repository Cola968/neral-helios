import unittest
from datetime import datetime, timedelta, timezone
from wddm_memory_proposal import (
    HARD_LIMIT_MIB, MAX_SOURCE_SPREAD_MIB, MIN_START_FREE_MIB,
    PEAK_TARGET_MIB, MemoryEvidenceError, assess_memory,
)
T0 = datetime(2026, 11, 29, 12, 29, 42, tzinfo=timezone.utc)
UUID = "GPU-635fc325-db9a-a014-0c4a-3c5956a19cf3"
PID = 4242

def reading(smi_free, nvml_free, cuda_free, offset_s=0, reserved=271.0):
    t = (T0 + timedelta(seconds=offset_s)).isoformat()
    return {
        "nvidia_smi": {"uuid": UUID, "free_mib": smi_free, "timestamp_utc": t},
        "nvml": {"uuid": UUID, "free_mib": nvml_free, "reserved_mib": reserved, "timestamp_utc": t},
        "cuda": {"uuid": UUID, "free_mib": cuda_free, "timestamp_utc": t},
    }
def budget(pid=PID, uuid=UUID, offset_s=0, budget=11000, usage=1000):
    return {"gpu_uuid":uuid,"process_id":pid,
            "timestamp_utc":(T0+timedelta(seconds=offset_s)).isoformat(),
            "budget_mib":budget,"current_usage_mib":usage}
def assess(readings, **kwargs):
    kwargs.setdefault("expected_gpu_uuid", UUID)
    kwargs.setdefault("expected_process_id", PID)
    kwargs.setdefault("wddm_process_budget", budget())
    return assess_memory(readings, **kwargs)

class ConservativeWddmAssessmentTests(unittest.TestCase):
    def test_uses_lowest_reported_free_memory(self):
        result=assess([reading(10702,10701.9,11107)])
        self.assertEqual(result.conservative_free_mib,10000)
        self.assertEqual(result.sources["cuda"],11107)
        self.assertFalse(result.ready)
    def test_reserved_memory_is_never_added_to_free(self):
        a=assess([reading(10500,10500,10500,reserved=0)])
        b=assess([reading(10500,10500,10500,reserved=271)])
        self.assertEqual(a.conservative_free_mib,b.conservative_free_mib)
        self.assertEqual(a.conservative_free_mib,10000)
    def test_old_source_spread_stays_fail_closed(self):
        r=reading(10702,10701.9,11107)
        result=assess([r],wddm_process_budget=None)
        self.assertAlmostEqual(result.source_spread_mib,405.1,places=6)
        self.assertFalse(result.legacy_delta_gate_pass)
        self.assertFalse(result.ready)
    def test_process_budget_is_identity_and_time_bound(self):
        result=assess([reading(10800,10800,10800)],wddm_process_budget=budget(usage=500))
        self.assertEqual(result.conservative_free_mib,10500)
        self.assertEqual(result.process_id,PID)
        with self.assertRaises(MemoryEvidenceError):
            assess([reading(10800,10800,10800)],wddm_process_budget=budget(pid=PID+1))
        with self.assertRaises(MemoryEvidenceError):
            assess([reading(10800,10800,10800)],wddm_process_budget=budget(uuid="GPU-other"))
        with self.assertRaises(MemoryEvidenceError):
            assess([reading(10800,10800,10800)],wddm_process_budget=budget(offset_s=4))
    def test_missing_wddm_evidence_cannot_make_ready(self):
        result=assess([reading(10800,10800,10800)],wddm_process_budget=None,
                      worker_acceptance=True,security_review_approved=True)
        self.assertFalse(result.ready)
        self.assertIn("identity-bound WDDM process-budget evidence is missing",result.reasons)
    def test_limits_are_unchanged(self):
        self.assertEqual(MIN_START_FREE_MIB,10240)
        self.assertEqual(PEAK_TARGET_MIB,10502)
        self.assertEqual(HARD_LIMIT_MIB,10752)
        self.assertEqual(HARD_LIMIT_MIB-PEAK_TARGET_MIB,250)
    def test_requires_pinned_gpu_and_synchronized_telemetry(self):
        r=reading(10800,10800,10800); r["cuda"]["uuid"]="GPU-other"
        with self.assertRaises(MemoryEvidenceError): assess([r])
        r=reading(10800,10800,10800); r["cuda"]["timestamp_utc"]=(T0+timedelta(seconds=4)).isoformat()
        with self.assertRaises(MemoryEvidenceError): assess([r])
    def test_ready_requires_all_gates_and_bound_evidence(self):
        samples=[reading(10800,10800,10800)]
        self.assertFalse(assess(samples,worker_acceptance=True).ready)
        self.assertFalse(assess(samples,security_review_approved=True).ready)
        self.assertTrue(assess(samples,worker_acceptance=True,security_review_approved=True,
                          wddm_process_budget=budget(budget=10800,usage=0)).ready)

if __name__=="__main__": unittest.main(verbosity=2)

import unittest
import os

from scripts.neral_v47_full_controller_candidate.wddm_release import (
    MAX_RESIDUAL_DELTA_MIB, ReleaseEvidenceError, WorkerIdentity, evaluate_release,
    process_creation_time_100ns, same_process_instance_running,
)


GPU = "GPU-635fc325-db9a-a014-0c4a-3c5956a19cf3"
WORKER = WorkerIdentity(pid=4242, creation_time_100ns=638999999000000000,
                        gpu_uuid=GPU, run_id="segment-token")


class IdentityBoundReleaseTests(unittest.TestCase):
    def check(self, **changes):
        values = dict(observed_gpu_uuid=GPU, worker_exit_code=0,
                      same_process_running=False, idle_used_mib=614,
                      post_used_mib=614)
        values.update(changes)
        return evaluate_release(WORKER, **values)

    def test_clean_exit_and_gpu_release_passes(self):
        result = self.check(post_used_mib=742)
        self.assertTrue(result["passed"])
        self.assertEqual(result["residual_delta_mib"], 128)
        self.assertEqual(result["pid"], WORKER.pid)
        self.assertEqual(result["gpu_uuid"], GPU)

    def test_worker_exit_does_not_hide_retained_gpu_allocation(self):
        # PID is gone, but the global WDDM/SMI accounting still shows residual use.
        with self.assertRaisesRegex(ReleaseEvidenceError, "residual GPU allocation"):
            self.check(post_used_mib=778)  # 164 MiB above the original 614 MiB idle value

    def test_same_pid_and_creation_identity_still_running_fails(self):
        with self.assertRaisesRegex(ReleaseEvidenceError, "still running"):
            self.check(same_process_running=True)

    def test_nonzero_exit_fails(self):
        with self.assertRaisesRegex(ReleaseEvidenceError, "did not exit successfully"):
            self.check(worker_exit_code=1)

    def test_gpu_uuid_mismatch_fails(self):
        with self.assertRaisesRegex(ReleaseEvidenceError, "pinned GPU"):
            self.check(observed_gpu_uuid="GPU-other")

    def test_missing_exit_receipt_fails_closed(self):
        with self.assertRaisesRegex(ReleaseEvidenceError, "did not exit successfully"):
            self.check(worker_exit_code=None)

    def test_negative_or_noninteger_memory_evidence_fails(self):
        with self.assertRaisesRegex(ReleaseEvidenceError, "invalid device-wide"):
            self.check(post_used_mib=True)

    def test_threshold_remains_128_mib(self):
        self.assertEqual(MAX_RESIDUAL_DELTA_MIB, 128)

    def test_windows_pid_identity_includes_creation_time(self):
        creation = process_creation_time_100ns(os.getpid())
        current = WorkerIdentity(os.getpid(), creation, GPU, "identity-test")
        reused_pid = WorkerIdentity(os.getpid(), creation + 1, GPU, "reused-pid-test")
        self.assertTrue(same_process_instance_running(current))
        self.assertFalse(same_process_instance_running(reused_pid))


if __name__ == "__main__":
    unittest.main(verbosity=2)

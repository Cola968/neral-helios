import itertools
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.neral_v47_full_controller_candidate.controller import GateError
from scripts.neral_v47_full_controller_candidate.local_backend import LocalBackend
from test_wddm_idle_alternative import sample, T0, UUID


class ActiveWddmGateIntegrationTests(unittest.TestCase):
    @staticmethod
    def candidate(sequence, *, worker_live=False, worker_usage=0):
        row=sample(sequence,free=10_800,cuda_lag=395,
                   worker_live=worker_live,worker_usage=worker_usage)
        row.update(uuid=UUID,conservative_free_mib=10_800,free_delta_mib=395,
                   nvidia={"uuid":UUID,"total_mib":12_282,"free_mib":10_800,"used_mib":1_482,
                           "timestamp_utc":row["sampled_at_utc"]},
                   nvidia_smi={"uuid":UUID,"total_mib":12_282,"free_mib":10_800,"used_mib":1_482,
                               "timestamp_utc":row["sampled_at_utc"]},
                   nvml={"uuid":UUID,"total_mib":12_282,"free_mib":10_800,"used_mib":1_482,
                         "timestamp_utc":row["sampled_at_utc"]},
                   after_probe_nvidia={"uuid":UUID,"total_mib":12_282,"free_mib":10_800,"used_mib":1_482,
                                       "timestamp_utc":row["sampled_at_utc"]},
                   after_probe_nvml={"uuid":UUID,"total_mib":12_282,"free_mib":10_800,"used_mib":1_482,
                                     "timestamp_utc":row["sampled_at_utc"]})
        return row

    def backend(self):
        backend=object.__new__(LocalBackend)
        backend._active=False
        backend.idle_used=614  # Historical fixed idle reference is deliberately ignored.
        backend.last_worker_identity=None
        backend.last_wddm_worker_identity=None
        backend.last_wddm_worker_identities=[]
        backend.last_worker_exit_code=None
        backend.require_release_settle=True
        backend.session=None
        backend.wddm_luid="0x00000000_0x00016568_phys_0"
        return backend

    def test_active_gate_accepts_desktop_usage_above_legacy_idle_cap(self):
        backend=self.backend()
        rows=[self.candidate(i) for i in (1,2,3)]
        ticks=itertools.count()
        with patch("scripts.neral_v47_full_controller_candidate.local_backend.external_wddm_sample",
                   side_effect=rows), patch(
            "scripts.neral_v47_full_controller_candidate.local_backend.time.monotonic",
            side_effect=lambda:next(ticks)*.1), patch(
            "scripts.neral_v47_full_controller_candidate.local_backend.time.sleep"):
            backend.assert_idle()
        self.assertGreater(rows[-1]["nvidia_smi"].get("used_mib",0),742)
        self.assertEqual(rows[-1]["wddm_gate"]["conservative_free_mib"],10_405)
        self.assertEqual(rows[-1]["directional_memory"]["cuda_lag_mib"],395)

    def test_active_gate_rejects_a_realistically_shaped_live_worker_identity(self):
        from test_wddm_idle_alternative import WORKER
        backend=self.backend()
        backend.last_wddm_worker_identity=WORKER
        rows=[self.candidate(i,worker_live=True,worker_usage=64) for i in (1,2,3)]
        ticks=itertools.count()
        with patch("scripts.neral_v47_full_controller_candidate.local_backend.external_wddm_sample",
                   side_effect=rows), patch(
            "scripts.neral_v47_full_controller_candidate.local_backend.time.monotonic",
            side_effect=lambda:next(ticks)*20.0), patch(
            "scripts.neral_v47_full_controller_candidate.local_backend.time.sleep"):
            with self.assertRaisesRegex(GateError,"did not settle"):
                backend.assert_idle()


if __name__=="__main__":
    unittest.main(verbosity=2)

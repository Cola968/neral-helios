import unittest
from unittest.mock import patch

from scripts.neral_v47_full_controller_candidate.controller import GateError
from scripts.neral_v47_full_controller_candidate.wddm_windows import (
    _parse_rows, _validate_counter_snapshot, resolve_adapter_luid,
)


class WddmAdapterBindingTests(unittest.TestCase):
    def rows(self, strong_luid="0x00000000_0x00016568_phys_0", strong=8192,
             weak_luid="0x00000000_0x00019003_phys_0", weak=0):
        out=[]
        metrics=("Dedicated Usage","Shared Usage","Non Local Usage","Local Usage","Total Committed")
        for luid,value in ((strong_luid,strong),(weak_luid,weak)):
            for metric in metrics:
                out.append({"InstanceName":f"pid_42_luid_{luid}",
                            "Path":f"\\\\host\\GPU Process Memory(pid_42_luid_{luid})\\{metric}",
                            "CookedValue":value*1024*1024,"Status":0})
        return out

    def test_counter_subprocess_rejects_invalid_batch_and_reports_counter_error(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import patch
        from scripts.neral_v47_full_controller_candidate.wddm_windows import _counter_rows
        invalid_path="\\\\host\\GPU Process Memory(pid_42_luid_0x00000000_0x00016568_phys_0)\\Dedicated Usage"
        payload=json.dumps({"Rows":self.rows(),"Errors":[{"Id":"CounterApiError","Target":invalid_path,"Message":"A transient Get-Counter enumeration error"}]})
        with patch("scripts.neral_v47_full_controller_candidate.wddm_windows.subprocess.run",
                   return_value=SimpleNamespace(returncode=0,stdout=payload,stderr="�")) as run:
            with self.assertRaisesRegex(GateError, "invalid sample.*CounterApiError.*Dedicated Usage"):
                _counter_rows()
        self.assertEqual(run.call_args.kwargs["errors"],"replace")

    def test_counter_api_invalid_sample_error_discards_batch_and_retries(self):
        import json
        from types import SimpleNamespace
        from scripts.neral_v47_full_controller_candidate.wddm_windows import _counter_rows
        transient=json.dumps({"Rows":self.rows(),"Errors":[{"Id":"CounterApiError,Microsoft.PowerShell.Commands.GetCounterCommand",
            "Target":"","Message":"Data in one of the performance counter samples is invalid; inspect PerformanceCounterSample Status."}]})
        fresh=json.dumps({"Rows":self.rows(),"Errors":[]})
        with patch("scripts.neral_v47_full_controller_candidate.wddm_windows.subprocess.run",
                   side_effect=[SimpleNamespace(returncode=0,stdout=transient,stderr=""),
                                SimpleNamespace(returncode=0,stdout=fresh,stderr="")]) as run:
            rows=_counter_rows()
        self.assertEqual(len(rows),10)
        self.assertEqual(run.call_count,2)

    def test_repeated_counter_api_invalid_sample_still_fails_closed(self):
        import json
        from types import SimpleNamespace
        from scripts.neral_v47_full_controller_candidate.wddm_windows import _counter_rows
        payload=json.dumps({"Rows":self.rows(),"Errors":[{"Id":"CounterApiError,Microsoft.PowerShell.Commands.GetCounterCommand",
            "Target":"","Message":"Data in one of the performance counter samples is invalid; inspect PerformanceCounterSample Status."}]})
        with patch("scripts.neral_v47_full_controller_candidate.wddm_windows.subprocess.run",
                   return_value=SimpleNamespace(returncode=0,stdout=payload,stderr="")) as run:
            with self.assertRaisesRegex(GateError,"WDDM counter batch reported an invalid sample"):
                _counter_rows()
        self.assertEqual(run.call_count,3)

    def test_clean_counter_batch_is_accepted(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import patch
        from scripts.neral_v47_full_controller_candidate.wddm_windows import _counter_rows
        payload=json.dumps({"Rows":self.rows(),"Errors":[]})
        with patch("scripts.neral_v47_full_controller_candidate.wddm_windows.subprocess.run",
                   return_value=SimpleNamespace(returncode=0,stdout=payload,stderr="")):
            rows=_counter_rows()
        self.assertEqual(len(rows),10)

    def test_invalid_counter_sample_status_fails_with_path_and_pid(self):
        rows=self.rows(weak=0)
        rows[0]["Status"]=2
        with self.assertRaisesRegex(GateError,"Invalid WDDM sample status.*Dedicated Usage.*pid_42"):
            _validate_counter_snapshot(rows)

    def test_unsigned_invalid_status_preserves_counter_identity(self):
        rows=self.rows(weak=0)
        rows[0]["Status"]=3221228486
        with self.assertRaisesRegex(GateError,"Invalid WDDM sample status.*Dedicated Usage.*pid_42.*3221228486"):
            _validate_counter_snapshot(rows)

    def test_stale_invalid_pid_discards_whole_sample_then_accepts_fresh_complete_sample(self):
        import json
        from types import SimpleNamespace
        from scripts.neral_v47_full_controller_candidate import wddm_windows
        stale=self.rows(weak=0)
        stale[0]["Status"]=3221228486
        payloads=[json.dumps({"Rows":stale,"Errors":[]}),
                  json.dumps({"Rows":self.rows(weak=0),"Errors":[]})]
        with patch.object(wddm_windows,"_pid_is_running",return_value=False), patch(
            "scripts.neral_v47_full_controller_candidate.wddm_windows.subprocess.run",
            side_effect=[SimpleNamespace(returncode=0,stdout=p,stderr="") for p in payloads]) as run:
            rows=wddm_windows._counter_rows()
        self.assertEqual(len(rows),10)
        self.assertEqual(run.call_count,2)

    def test_live_invalid_pid_remains_fail_closed_without_retry(self):
        import json
        from types import SimpleNamespace
        from scripts.neral_v47_full_controller_candidate import wddm_windows
        stale=self.rows(weak=0)
        stale[0]["Status"]=3221228486
        payload=json.dumps({"Rows":stale,"Errors":[]})
        with patch.object(wddm_windows,"_pid_is_running",return_value=True), patch(
            "scripts.neral_v47_full_controller_candidate.wddm_windows.subprocess.run",
            return_value=SimpleNamespace(returncode=0,stdout=payload,stderr="")) as run:
            with self.assertRaisesRegex(GateError,"Invalid WDDM sample status.*pid_42"):
                wddm_windows._counter_rows()
        self.assertEqual(run.call_count,1)

    def test_missing_metric_for_instance_fails_closed(self):
        rows=self.rows(weak=0)
        rows=[row for row in rows if not (row["InstanceName"].endswith("phys_0") and row["Path"].endswith("Local Usage"))]
        with self.assertRaisesRegex(GateError,"Incomplete WDDM sample"):
            _validate_counter_snapshot(rows)

    def test_nonfinite_counter_value_fails_closed(self):
        rows=self.rows(weak=0)
        rows[0]["CookedValue"]=float("nan")
        with self.assertRaisesRegex(GateError,"Invalid WDDM value"):
            _validate_counter_snapshot(rows)

    def test_counter_bytes_are_normalized_to_mib(self):
        parsed=_parse_rows(self.rows())
        self.assertEqual(parsed["0x00000000_0x00016568_phys_0"][42]["dedicated_mib"],8192)

    def test_unique_dominant_common_process_binds_gpu_luid(self):
        with patch("scripts.neral_v47_full_controller_candidate.wddm_windows._nvidia_pids",
                   return_value={42}), patch(
            "scripts.neral_v47_full_controller_candidate.wddm_windows._counter_rows",
            return_value=self.rows()):
            self.assertEqual(resolve_adapter_luid("GPU-test"),"0x00000000_0x00016568_phys_0")

    def test_material_second_luid_fails_closed(self):
        rows=self.rows(weak=500)
        with patch("scripts.neral_v47_full_controller_candidate.wddm_windows._nvidia_pids",
                   return_value={42}), patch(
            "scripts.neral_v47_full_controller_candidate.wddm_windows._counter_rows",
            return_value=rows):
            with self.assertRaisesRegex(GateError,"not uniquely bound"):
                resolve_adapter_luid("GPU-test")


if __name__=="__main__":
    unittest.main(verbosity=2)

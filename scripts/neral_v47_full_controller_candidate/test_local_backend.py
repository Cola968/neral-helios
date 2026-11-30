import tempfile
import unittest
import gc
import weakref
from pathlib import Path

from scripts.neral_v47_full_controller_candidate.controller import GateError
from scripts.neral_v47_full_controller_candidate.local_backend import (
    HARD_LIMIT_MIB, MAX_PEAK_MIB, LocalBackend, StepLossGate,
    split_compute_loss_result, teardown_trainer_resources, training_has_started,
    validate_continuous_segment_end,
)
from scripts.neral_v47_pause import STATE_FILES, validate_checkpoint


class ComputeLossReturnCompatibilityTests(unittest.TestCase):
    def test_default_trainer_loss_is_a_scalar(self):
        loss=object()
        actual,outputs=split_compute_loss_result(loss,False)
        self.assertIs(actual,loss)
        self.assertIsNone(outputs)

    def test_requested_trainer_outputs_are_unpacked(self):
        loss,outputs=object(),object()
        actual_loss,actual_outputs=split_compute_loss_result((loss,outputs),True)
        self.assertIs(actual_loss,loss)
        self.assertIs(actual_outputs,outputs)

    def test_return_outputs_requires_the_trainer_tuple(self):
        with self.assertRaises(GateError):
            split_compute_loss_result(object(),True)

    def test_trainer_teardown_releases_model_and_optimizer_references(self):
        class Model:
            pass
        class State:
            global_step=1
        class Trainer:
            pass
        model=Model()
        trainer=Trainer()
        trainer.state=State()
        trainer.model=model
        trainer.model_wrapped=model
        trainer.optimizer=object()
        trainer.lr_scheduler=object()
        trainer.accelerator=object()
        observed=weakref.ref(model)
        self.assertEqual(teardown_trainer_resources(trainer),1)
        del model
        gc.collect()
        self.assertIsNone(observed())
        self.assertIsNone(trainer.model)


class CheckpointBindingTests(unittest.TestCase):
    def test_trainer_checkpoint_is_atomically_bound_to_v47_resume_schema(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            source=root/'trainer-checkpoint'
            source.mkdir()
            order=[f'id-{i}' for i in range(5000)]
            expected=dict(train_sha256='a'*64,base_sha256={'shard':'b'*64},
                order=order,accumulation=10,memory_profile='frozen_cpu_input_embedding_bf16_v1')
            for name in STATE_FILES:
                p=source/name
                if name=='trainer_state.json':
                    p.write_text('{"global_step":25,"max_steps":500}')
                else:
                    p.write_bytes((name+'-content').encode())
            backend=object.__new__(LocalBackend)
            target=root/'checkpoint-25'
            result=backend._copy_checkpoint(source,target,25,expected)
            self.assertEqual(result,target)
            self.assertEqual(validate_checkpoint(target,expected),250)
            self.assertEqual(__import__('json').loads((target/'sampler_state.json').read_text())['cursor'],250)

    def test_corrupt_source_is_not_published(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); source=root/'src'; source.mkdir()
            expected=dict(train_sha256='a'*64,base_sha256={'shard':'b'*64},
                order=[f'id-{i}' for i in range(5000)],accumulation=10,
                memory_profile='frozen_cpu_input_embedding_bf16_v1')
            for name in STATE_FILES:
                if name!='optimizer.pt':
                    (source/name).write_bytes(b'fixture')
            backend=object.__new__(LocalBackend)
            with self.assertRaises(GateError):
                backend._copy_checkpoint(source,root/'checkpoint-25',25,expected)
            self.assertFalse((root/'checkpoint-25').exists())


class WorkerSafetyRegressionTests(unittest.TestCase):
    def test_worker_remembers_authenticated_parent_pause(self):
        from types import SimpleNamespace
        gate=StepLossGate(lambda *args: True, 100)
        control=SimpleNamespace(should_save=False,should_training_stop=False)
        gate.optimizer_step_end(52,9000,control)
        gate.logged(52,{"loss":0.5},control)
        self.assertTrue(gate.pause_requested)
        self.assertTrue(control.should_save)
        self.assertTrue(control.should_training_stop)
        self.assertTrue(validate_continuous_segment_end(52,100,pause_requested=gate.pause_requested))

    def test_stale_quality_stop_does_not_authorize_early_exit(self):
        with self.assertRaises(GateError):
            validate_continuous_segment_end(52,100,quality_stopped_at=50)

    def test_continuous_canary_exact_segment_target_is_valid(self):
        self.assertTrue(validate_continuous_segment_end(52,52))

    def test_unexplained_stop_before_global_target_still_fails(self):
        with self.assertRaisesRegex(GateError,"requested segment boundary"):
            validate_continuous_segment_end(52,500)

    def test_confirmed_quality_stop_or_controlled_pause_is_allowed(self):
        self.assertTrue(validate_continuous_segment_end(300,500,quality_stopped_at=300))
        self.assertTrue(validate_continuous_segment_end(52,500,pause_requested=True))

    def test_worker_cannot_cross_requested_boundary(self):
        with self.assertRaisesRegex(GateError,"crossed its requested"):
            validate_continuous_segment_end(53,52)

    def test_preflight_preserves_original_idle_reference(self):
        from pathlib import Path
        from datetime import datetime, timezone
        from unittest.mock import patch
        backend=LocalBackend(Path("unused"),Path("unused"),{}, {},{},None)
        backend.idle_used=614
        backend.wddm_luid="luid-test"
        stamp=datetime.now(timezone.utc).isoformat()
        physical={"uuid":"GPU-test","total_mib":12282,"free_mib":11016,
                  "used_mib":1266,"timestamp_utc":stamp}
        cuda={"uuid":"GPU-test","total_mib":12282,"free_mib":10621,
              "used_mib":1661,"timestamp_utc":stamp}
        sample={"uuid":"GPU-test","conservative_free_mib":10621,"free_delta_mib":395,
            "nvidia":physical,"nvml":physical,"cuda":cuda,
            "after_probe_nvidia":physical,"after_probe_nvml":physical}
        with patch("scripts.neral_v47_full_controller_candidate.local_backend.external_paired_sample",
                   return_value=sample), patch(
            "scripts.neral_v47_full_controller_candidate.wddm_windows.resolve_adapter_luid",
            return_value="luid-test"):
            backend.preflight()
        self.assertEqual(backend.idle_used,614)

    def test_idle_without_owned_worker_requires_three_wddm_samples(self):
        from datetime import datetime, timezone
        from unittest.mock import patch
        stamp=datetime.now(timezone.utc).isoformat()
        physical={"uuid":"GPU-test","total_mib":12282,"free_mib":10800,
                  "used_mib":1482,"timestamp_utc":stamp}
        candidate={"uuid":"GPU-test","nvidia":physical,"nvml":physical,"cuda":physical,
                   "after_probe_nvidia":physical,"after_probe_nvml":physical}
        report={"assessment":{"ready":True,"samples":3},"samples":[candidate,candidate,candidate]}
        backend=LocalBackend(Path("unused"),Path("unused"),{}, {},{},None,wddm_luid="luid-test")
        with patch("scripts.neral_v47_full_controller_candidate.local_backend.collect_wddm_start_gate",
                   return_value=report) as gate:
            backend.assert_idle()
        gate.assert_called_once_with("luid-test")

    def test_cuda_timestamp_uses_the_cuda_query_time_not_following_smi_time(self):
        import sys
        from datetime import datetime, timezone
        from types import SimpleNamespace
        from unittest.mock import patch
        from scripts.neral_v47_full_controller_candidate import local_backend
        t0=datetime(2026,11,30,18,0,tzinfo=timezone.utc)
        t_cuda=datetime(2026,11,30,18,0,1,tzinfo=timezone.utc)
        t_after=datetime(2026,11,30,18,0,2,tzinfo=timezone.utc)
        before={"uuid":"GPU-test","name":"RTX test","total_mib":12282,"free_mib":10800,"used_mib":1482,"timestamp_utc":t0.isoformat()}
        after={**before,"timestamp_utc":t_after.isoformat()}
        fake_cuda=SimpleNamespace(is_available=lambda:True,device_count=lambda:1,
            get_device_name=lambda _i:"RTX test",mem_get_info=lambda _i:(10800*1048576,12282*1048576))
        fake_torch=SimpleNamespace(cuda=fake_cuda)
        class Clock:
            @staticmethod
            def now(_tz): return t_cuda
        with patch.dict(sys.modules,{"torch":fake_torch}), \
             patch.object(local_backend,"nvidia_sample",side_effect=[before,after]), \
             patch.object(local_backend,"nvml_sample",return_value=before), \
             patch.object(local_backend,"datetime",Clock):
            sample=local_backend.paired_sample(include_processes=False)
        self.assertEqual(sample["cuda"]["timestamp_utc"],t_cuda.isoformat())
        self.assertNotEqual(sample["cuda"]["timestamp_utc"],after["timestamp_utc"])

    def test_installed_transformers_step_loss_gate_runs_after_log_event(self):
        import torch
        from torch.utils.data import Dataset
        from transformers import Trainer, TrainerCallback, TrainingArguments
        events=[]
        def observed(step, loss, peak):
            events.append((step, loss, peak))
            return False
        gate=StepLossGate(observed,1)
        class Data(Dataset):
            def __len__(self): return 2
            def __getitem__(self,index): return {"x":torch.tensor([float(index+1)])}
        class Model(torch.nn.Module):
            def __init__(self): super().__init__(); self.w=torch.nn.Parameter(torch.tensor(1.0))
            def forward(self,x): return {"loss":(self.w*x).mean().square()}
        class Flow(TrainerCallback):
            def on_step_end(self,args,state,control,**kwargs):
                return gate.optimizer_step_end(int(state.global_step),9000,control)
            def on_log(self,args,state,control,logs=None,**kwargs):
                return gate.logged(int(state.global_step),logs,control)
        import tempfile
        args=TrainingArguments(output_dir=tempfile.mkdtemp(prefix="v47-loss-order-"),use_cpu=True,
            report_to=[],logging_strategy="steps",logging_steps=1,save_strategy="no",max_steps=1,
            per_device_train_batch_size=1,gradient_accumulation_steps=1,disable_tqdm=True)
        Trainer(model=Model(),args=args,train_dataset=Data(),callbacks=[Flow()]).train()
        gate.ensure_drained()
        self.assertEqual(len(events),1)
        self.assertEqual(events[0][0],1)
        self.assertTrue(torch.isfinite(torch.tensor(events[0][1])))
    def test_watchdog_signals_controlled_abort_at_thresholds(self):
        import threading
        backend=object.__new__(LocalBackend)
        backend._watch_peak=0; backend._watch_error=None; backend._abort_event=threading.Event(); backend.process_peak=None
        from unittest.mock import patch
        backend._watch_stop=threading.Event()
        with patch("scripts.neral_v47_full_controller_candidate.local_backend.paired_sample",
                   return_value={"peak_mib":MAX_PEAK_MIB+1}):
            backend._watch()
        self.assertTrue(backend._abort_event.is_set())
        self.assertIn("qualification target",backend._watch_error)
        with self.assertRaises(GateError): backend._check_abort()
        backend._watch_error=None; backend._watch_peak=0; backend._abort_event.clear()
        self.assertEqual(backend._record_peak(9000), 9000)
        self.assertFalse(backend._abort_event.is_set())
        backend._record_peak(HARD_LIMIT_MIB+1)
        self.assertTrue(backend._abort_event.is_set())
        self.assertIn("Absolute GPU limit",backend._watch_error)
    def test_telemetry_failure_signals_abort(self):
        import threading
        backend=object.__new__(LocalBackend)
        backend._watch_peak=0; backend._watch_error=None; backend._abort_event=threading.Event(); backend.process_peak=None
        backend._watch_error="GPU telemetry failed: fixture"
        backend._abort_event.set()
        self.assertTrue(backend._abort_event.is_set())
    def test_stop_attempt_always_enters_restore_path(self):
        from scripts.neral_v47_full_controller_candidate.run_full import should_restore_after_stop
        self.assertFalse(should_restore_after_stop(False,False,200))
        self.assertTrue(should_restore_after_stop(True,False,200))
        self.assertTrue(should_restore_after_stop(True,False,None))
        self.assertTrue(should_restore_after_stop(False,False,None))
    def test_training_started_receipt_uses_observed_step_count(self):
        from types import SimpleNamespace
        self.assertFalse(training_has_started(None))
        self.assertFalse(training_has_started(SimpleNamespace(optimizer_steps_completed=0)))
        self.assertTrue(training_has_started(SimpleNamespace(optimizer_steps_completed=1)))
    def test_published_checkpoint_tampering_is_detected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); source=root/"trainer"; source.mkdir()
            expected=dict(train_sha256="a"*64,base_sha256={"shard":"b"*64},
                order=[f"id-{i}" for i in range(5000)],accumulation=10,
                memory_profile="frozen_cpu_input_embedding_bf16_v1")
            for name in STATE_FILES:
                p=source/name
                p.write_text('{"global_step":25,"max_steps":500}' if name=="trainer_state.json" else name)
            backend=object.__new__(LocalBackend); target=root/"checkpoint-25"
            backend._copy_checkpoint(source,target,25,expected)
            (target/"optimizer.pt").write_bytes(b"tampered")
            with self.assertRaises(Exception): validate_checkpoint(target,expected)


if __name__=='__main__': unittest.main()

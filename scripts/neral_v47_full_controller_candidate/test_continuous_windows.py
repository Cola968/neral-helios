"""CPU contracts for continuous Windows resume and integrated Dev decisions."""
from pathlib import Path
import unittest

from scripts.neral_v47_continuous_eval import (
    confirm_dev75_after_dev25, paired_counts, stop_on_confirmed_dev75,
    normalize_dev_baselines, evaluate_checkpoint_live, generation_inputs,
    temporary_cuda_norms, activate_generation_cuda, resolve_bnb_stream_device,
)
from scripts.neral_v47_full_controller_candidate.resume_continuous_windows import (
    bind_resume_identity, run_single_continuous,
)
import json
import tempfile


class ContinuousWindowsTests(unittest.TestCase):
    def test_resume_canary_is_two_steps_not_a_full_training_reference(self):
        class Backend:
            def __init__(self): self.calls = []
            def train(self, *args, **kwargs):
                self.calls.append((args, kwargs))
                return Path(f"checkpoint-{args[1]}")
        backend = Backend()
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "checkpoint-50"
            checkpoint.mkdir()
            (checkpoint / "trainer_state.json").write_text(
                json.dumps({"global_step": 50, "max_steps": 500}), encoding="utf-8")
            output = Path(temp) / "run"
            callback = lambda *_: False
            result = run_single_continuous(backend, checkpoint, output, callback, target=52)
        self.assertEqual(result, Path("checkpoint-52"))
        self.assertEqual(len(backend.calls), 1)
        (start, target, previous, dest, actual_callback), kwargs = backend.calls[0]
        self.assertIsNone(kwargs["pending_evaluation_state"])
        self.assertEqual((start, target), (50, 52))
        self.assertEqual(previous, checkpoint)
        self.assertEqual(dest, output)
        self.assertIs(actual_callback, callback)

    def test_continuous_full_resume_default_keeps_global_target_500(self):
        class Backend:
            def __init__(self): self.args = None
            def train(self, *args, **kwargs): self.args = (args, kwargs); return Path("checkpoint-500")
        backend = Backend()
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "checkpoint-50"
            checkpoint.mkdir()
            (checkpoint / "trainer_state.json").write_text(
                json.dumps({"global_step": 50, "max_steps": 500}), encoding="utf-8")
            run_single_continuous(backend, checkpoint, Path(temp) / "run", lambda *_: False)
        self.assertEqual(backend.args[0][:2], (50, 500))


    def test_baseline_json_string_keys_and_native_integer_keys_are_supported(self):
        expected = {25: {f"d25-{i}": bool(i % 2) for i in range(25)},
                    75: {f"d75-{i}": bool(i % 2) for i in range(75)}}
        self.assertEqual(normalize_dev_baselines(expected), expected)
        serialized = {str(k): v for k, v in expected.items()}
        self.assertEqual(normalize_dev_baselines(serialized), expected)

    def test_baseline_key_collisions_and_incomplete_or_invalid_maps_are_rejected(self):
        sample = {25: {f"a{i}": True for i in range(25)},
                  75: {f"b{i}": False for i in range(75)}}
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            normalize_dev_baselines({**sample, "25": sample[25]})
        with self.assertRaisesRegex(ValueError, "Both"):
            normalize_dev_baselines({"25": sample[25]})
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            normalize_dev_baselines({"050": sample[25], "75": sample[75]})
        invalid = {"25": dict(sample[25]), "75": dict(sample[75])}
        invalid["25"]["a0"] = 1
        with self.assertRaisesRegex(ValueError, "boolean"):
            normalize_dev_baselines(invalid)

    def test_dev_generation_keeps_prompts_on_the_cpu_embedding_dispatch_path(self):
        import torch
        class FakeBase:
            def __init__(self):
                self.embedding = torch.nn.Embedding(8, 3)
                self.embedding.weight.requires_grad_(False)
                self._neral_cpu_input_embedding = True
            def get_input_embeddings(self): return self.embedding
        class FakePeft:
            def __init__(self): self.base = FakeBase()
            def get_base_model(self): return self.base
        model=FakePeft()
        inputs={"input_ids":torch.tensor([[1,2,3]]),
                "attention_mask":torch.tensor([[1,1,1]])}
        prepared=generation_inputs(model,inputs)
        self.assertIn("input_ids",prepared)
        self.assertTrue(torch.equal(prepared["input_ids"],inputs["input_ids"]))
        self.assertNotIn("inputs_embeds",prepared)
        self.assertEqual(prepared["input_ids"].device.type,"cpu")
        self.assertEqual(prepared["attention_mask"].device.type,"cpu")
        self.assertEqual(model.base.embedding.weight.device.type,"cpu")
        self.assertEqual(tuple(inputs["input_ids"].shape),(1,3))

    def test_dev_generation_moves_only_cpu_norms_and_restores_them(self):
        import torch
        class FakeBase(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(8, 3)
                self.embedding.weight.requires_grad_(False)
                self.model = torch.nn.Identity()
                self.norm = torch.nn.LayerNorm(3)
                self._neral_cpu_input_embedding = True
            def get_input_embeddings(self): return self.embedding
        base=FakeBase()
        before=base.norm.weight.device
        with temporary_cuda_norms(base, "cpu"):
            self.assertEqual(base.norm.weight.device.type,"cpu")
        self.assertEqual(base.norm.weight.device,before)
        self.assertEqual(base.embedding.weight.device.type,"cpu")

    def test_dev_generation_fails_closed_on_unexpected_cpu_parameter(self):
        import torch
        class FakeBase(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding=torch.nn.Embedding(8,3)
                self.norm=torch.nn.LayerNorm(3)
                self.unexpected=torch.nn.Linear(3,3)
            def get_input_embeddings(self): return self.embedding
        with self.assertRaisesRegex(RuntimeError,"Unexpected CPU-resident"):
            with temporary_cuda_norms(FakeBase(),"cpu"):
                self.fail("must not enter generation with unexpected CPU weights")

    def test_generation_cuda_activation_rejects_cpu_device(self):
        with self.assertRaisesRegex(RuntimeError, "pinned CUDA device"):
            activate_generation_cuda("cpu")

    def test_bnb_raw_stream_resolves_unindexed_cuda_only_to_the_pinned_device(self):
        self.assertEqual(resolve_bnb_stream_device(None, expected_index=0, current_index=0), 0)
        self.assertEqual(resolve_bnb_stream_device(0, expected_index=0, current_index=0), 0)
        with self.assertRaisesRegex(RuntimeError, "Active CUDA device"):
            resolve_bnb_stream_device(None, expected_index=0, current_index=1)
        with self.assertRaisesRegex(RuntimeError, "different CUDA device"):
            resolve_bnb_stream_device(1, expected_index=0, current_index=0)

    def test_bnb_raw_stream_adapter_is_scoped_and_restored(self):
        import sys
        import types
        import torch
        from unittest.mock import patch
        from scripts.neral_v47_continuous_eval import explicit_bnb_stream_device
        original = lambda index: ("stream", index)
        ops = types.ModuleType("bitsandbytes.backends.cuda.ops")
        ops._get_raw_stream = original
        modules = {
            "bitsandbytes": types.ModuleType("bitsandbytes"),
            "bitsandbytes.backends": types.ModuleType("bitsandbytes.backends"),
            "bitsandbytes.backends.cuda": types.ModuleType("bitsandbytes.backends.cuda"),
            "bitsandbytes.backends.cuda.ops": ops,
        }
        with patch.dict(sys.modules, modules), patch.object(torch.cuda, "current_device", return_value=0):
            with explicit_bnb_stream_device("cuda:0"):
                self.assertEqual(ops._get_raw_stream(None), ("stream", 0))
                self.assertEqual(ops._get_raw_stream(0), ("stream", 0))
            self.assertIs(ops._get_raw_stream, original)

    def test_checkpoint_is_validated_before_any_live_dev_inference(self):
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "checkpoint-100"
            checkpoint.mkdir()
            (checkpoint / "pause_manifest.json").write_text("{}", encoding="utf-8")
            train = root / "train.jsonl"
            train.write_text("train-fixture", encoding="utf-8")
            order = {25: {f"d25-{i}": bool(i % 2) for i in range(25)},
                     75: {f"d75-{i}": bool(i % 2) for i in range(75)}}
            events = []
            def validate(path, identity):
                self.assertEqual(path, checkpoint.resolve())
                events.append("checkpoint-validated")
                return 1000
            def evaluate(*args, **kwargs):
                self.assertEqual(events[0], "checkpoint-validated")
                suite = kwargs["suite"]
                events.append(suite)
                return {"suite": suite, "losses": 0, "passed": 1}
            with patch("scripts.neral_v47_pause.validate_checkpoint", side_effect=validate), \
                 patch("scripts.neral_v47_continuous_eval.evaluate_live_suite", side_effect=evaluate):
                result, stopped = evaluate_checkpoint_live(
                    object(), object(), step=100, suites_dir=root, train_path=train,
                    baselines=order, output_dir=root, observe_peak=lambda: 0,
                    checkpoint=checkpoint, expected_identity={"fixture": True})
            self.assertFalse(stopped)
            self.assertEqual(events, ["checkpoint-validated", "dev25", "dev_confirm"])
            self.assertEqual(result["step"], 100)

    def test_failed_dev_evaluation_stays_pending_and_resume_retries_without_skipping(self):
        import tempfile
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); checkpoint=root/"checkpoint-100"; checkpoint.mkdir()
            (checkpoint/"pause_manifest.json").write_text("{}",encoding="utf-8")
            train=root/"train.jsonl"; train.write_text("same-data",encoding="utf-8")
            state_path=root/"evaluation-state-step-100.json"
            baseline={25:{f"x{i}":bool(i%2) for i in range(25)},
                      75:{f"y{i}":bool(i%2) for i in range(75)}}
            calls=[]
            def evaluation(*args, **kwargs):
                calls.append(kwargs["suite"])
                if kwargs["suite"] == "dev_confirm" and calls.count("dev_confirm") == 1:
                    raise RuntimeError("temporary evaluator failure")
                return {"suite":kwargs["suite"],"losses":0,"passed":1}
            with patch("scripts.neral_v47_pause.validate_checkpoint",return_value=1000), \
                 patch("scripts.neral_v47_continuous_eval.evaluate_live_suite",side_effect=evaluation):
                with self.assertRaisesRegex(RuntimeError,"temporary"):
                    evaluate_checkpoint_live(object(),object(),step=100,suites_dir=root,
                        train_path=train,baselines=baseline,output_dir=root,observe_peak=lambda:0,
                        checkpoint=checkpoint,expected_identity={"fixture":True},
                        evaluation_state_path=state_path)
                pending=json.loads(state_path.read_text(encoding="utf-8"))
                self.assertEqual(pending["status"],"pending")
                self.assertEqual(pending["completed_suites"],["dev25"])
                result,stopped=evaluate_checkpoint_live(object(),object(),step=100,
                    suites_dir=root,train_path=train,baselines={str(k):v for k,v in baseline.items()},
                    output_dir=root,observe_peak=lambda:0,checkpoint=checkpoint,
                    expected_identity={"fixture":True},evaluation_state_path=state_path)
            self.assertFalse(stopped)
            self.assertEqual(calls,["dev25","dev_confirm","dev25","dev_confirm"])
            self.assertEqual(json.loads(state_path.read_text(encoding="utf-8"))["status"],"complete")
            with patch("scripts.neral_v47_pause.validate_checkpoint",return_value=1000), \
                 patch("scripts.neral_v47_continuous_eval.evaluate_live_suite",side_effect=AssertionError("rerun")):
                cached,_=evaluate_checkpoint_live(object(),object(),step=100,suites_dir=root,
                    train_path=train,baselines=baseline,output_dir=root,observe_peak=lambda:0,
                    checkpoint=checkpoint,expected_identity={"fixture":True},
                    evaluation_state_path=state_path)
            self.assertEqual(cached,result)

    def test_integrated_evaluator_rng_guard_restores_python_numpy_and_torch(self):
        import random
        import numpy as np
        import torch
        from scripts.neral_v47_continuous_eval import preserve_evaluation_rng
        random.seed(901); np.random.seed(902); torch.manual_seed(903)
        py_before = random.getstate(); np_before = np.random.get_state(); torch_before = torch.random.get_rng_state().clone()
        with preserve_evaluation_rng():
            random.random(); np.random.random(); torch.rand(4)
        self.assertEqual(random.getstate(), py_before)
        self.assertTrue(np.array_equal(np.random.get_state()[1], np_before[1]))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), torch_before))

    def test_dev25_only_escalates_to_confirmation_on_a_paired_loss(self):
        self.assertEqual(paired_counts({"a": True, "b": False}, {"a": True, "b": True}), (1, 0))
        self.assertFalse(confirm_dev75_after_dev25({"losses": 0}))
        self.assertTrue(confirm_dev75_after_dev25({"losses": 1}))

    def test_only_a_dev75_loss_stops_the_continuous_run(self):
        self.assertFalse(stop_on_confirmed_dev75([{"suite": "dev25", "losses": 1}]))
        self.assertTrue(stop_on_confirmed_dev75([
            {"suite": "dev25", "losses": 1}, {"suite": "dev_confirm", "losses": 1}]))
        self.assertFalse(stop_on_confirmed_dev75([
            {"suite": "dev25", "losses": 1}, {"suite": "dev_confirm", "losses": 0}]))

    def test_paired_grade_contract_rejects_missing_or_non_boolean_rows(self):
        with self.assertRaises(ValueError):
            paired_counts({"a": True}, {})
        with self.assertRaises(ValueError):
            paired_counts({"a": True}, {"a": 1})

    def test_historical_checkpoint_identity_is_bound_to_prepared_order_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            order = root / "order.json"
            order.write_text('{"order":["a","b"]}', encoding="utf-8")
            checkpoint = root / "checkpoint-50"
            checkpoint.mkdir()
            from scripts.neral_v47_full_controller_candidate.local_backend import sha
            identity = {"train_sha256": "train", "order": ["a", "b"]}
            marker_identity = dict(identity, order_sha256=sha(order))
            (checkpoint / "pause_manifest.json").write_text(json.dumps({"identity": marker_identity}))
            self.assertEqual(bind_resume_identity(identity, order, checkpoint), marker_identity)

    def test_historical_checkpoint_order_hash_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            order = root / "order.json"
            order.write_text('{"order":["a"]}', encoding="utf-8")
            checkpoint = root / "checkpoint-50"
            checkpoint.mkdir()
            (checkpoint / "pause_manifest.json").write_text(json.dumps(
                {"identity": {"train_sha256": "train", "order": ["a"], "order_sha256": "0" * 64}}))
            with self.assertRaises(Exception):
                bind_resume_identity({"train_sha256": "train", "order": ["a"]}, order, checkpoint)

    def test_resume_canary_uses_the_supplied_global_checkpoint_not_step_50(self):
        import tempfile
        from unittest.mock import patch
        from scripts.neral_v47_full_controller_candidate import resume_continuous_windows as module
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); source=root/"checkpoint-100"; source.mkdir()
            (source/"trainer_state.json").write_text(
                json.dumps({"global_step":100,"max_steps":500}),encoding="utf-8")
            calls=[]
            class FakeBackend:
                def __init__(self, output, *args, **kwargs): self.output=Path(output)
                def assert_idle(self): pass
                def train(self, start, target, checkpoint, output, callback):
                    calls.append((start,target))
                    dest=Path(output)/f"checkpoint-{target}"; dest.mkdir(parents=True,exist_ok=True)
                    (dest/"adapter_model.safetensors").write_bytes(b"bitwise-adapter")
                    return dest
            reference_cp=root/"resume-acceptance"/"uninterrupted"/"checkpoint-102"
            def run_one(backend, checkpoint, output, callback, *, target, **kwargs):
                calls.append((100,target))
                reference_cp.mkdir(parents=True,exist_ok=True)
                (reference_cp/"adapter_model.safetensors").write_bytes(b"bitwise-adapter")
                return reference_cp
            with patch.object(module,"LocalBackend",FakeBackend), \
                 patch.object(module,"run_single_continuous",side_effect=run_one), \
                 patch("scripts.neral_v47_full_controller_candidate.resume_wsl.checkpoint_semantic_hashes",
                       return_value={"optimizer":"same","scheduler":"same","rng":"same","sampler":"same"}):
                result=module.run_resume_acceptance(source,root,root,{},{},"luid")
            self.assertEqual(calls,[(100,102),(100,101),(101,102)])
            self.assertEqual(result["source_step"],100)
            self.assertEqual(result["target_step"],102)
            self.assertTrue(result["adapter_bitwise_equal"])
            self.assertTrue(result["optimizer_scheduler_rng_sampler_equal"])


if __name__ == "__main__": unittest.main()

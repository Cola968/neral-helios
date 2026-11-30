"""CPU regression coverage for the isolated, frozen-reference quality gate."""
import unittest

from scripts.neral_v47_full_controller_candidate.controller import Controller
from scripts.neral_v47_full_controller_candidate.local_backend import (
    GateError, LocalBackend, REFERENCE_SETTINGS, reference_baseline_file_hash,
    validate_reference_receipt,
)


class ReferenceGateTests(unittest.TestCase):
    def setUp(self):
        self.baseline = {f"dev-{i}": bool(i % 2) for i in range(25)}
        self.receipt = {
            "checkpoint_sha256": "a" * 64,
            "suite_sha256": "b" * 64,
            "settings": dict(REFERENCE_SETTINGS),
            "baseline": [dict(id=key, correct=value, truncated=False,
                              output_tokens=4, vram_mib=8000.0)
                         for key, value in self.baseline.items()],
            "results": [dict(id=key, correct=value, truncated=False,
                             output_tokens=4, vram_mib=8100.0)
                        for key, value in self.baseline.items()],
        }

    def test_valid_receipt_is_bound_to_checkpoint_suite_and_frozen_baseline(self):
        current = validate_reference_receipt(self.receipt, n=25,
            checkpoint_sha256="a" * 64, suite_sha256="b" * 64,
            baseline=self.baseline)
        self.assertEqual(current, self.baseline)

    def test_checkpoint_suite_and_generation_setting_mismatches_fail_closed(self):
        for key, value in (("checkpoint_sha256", "c" * 64),
                           ("suite_sha256", "d" * 64),
                           ("settings", {**REFERENCE_SETTINGS, "do_sample": True})):
            receipt = dict(self.receipt, **{key: value})
            with self.subTest(key=key), self.assertRaises(GateError):
                validate_reference_receipt(receipt, n=25,
                    checkpoint_sha256="a" * 64, suite_sha256="b" * 64,
                    baseline=self.baseline)

    def test_raw_base_mismatch_duplicate_ids_and_missing_rows_are_rejected(self):
        wrong_base = dict(self.receipt)
        wrong_base["baseline"] = list(self.receipt["baseline"])
        wrong_base["baseline"][0] = dict(wrong_base["baseline"][0],
                                         correct=not wrong_base["baseline"][0]["correct"])
        with self.assertRaisesRegex(GateError, "raw-base"):
            validate_reference_receipt(wrong_base, n=25, checkpoint_sha256="a" * 64,
                suite_sha256="b" * 64, baseline=self.baseline)
        duplicate = dict(self.receipt)
        duplicate["results"] = list(self.receipt["results"])
        duplicate["results"][-1] = dict(duplicate["results"][-1], id="dev-0")
        with self.assertRaisesRegex(GateError, "invalid row"):
            validate_reference_receipt(duplicate, n=25, checkpoint_sha256="a" * 64,
                suite_sha256="b" * 64, baseline=self.baseline)
        missing = dict(self.receipt, results=self.receipt["results"][:-1])
        with self.assertRaisesRegex(GateError, "incomplete"):
            validate_reference_receipt(missing, n=25, checkpoint_sha256="a" * 64,
                suite_sha256="b" * 64, baseline=self.baseline)

    def test_reference_evaluator_is_never_started_while_training_worker_is_active(self):
        controller = Controller.__new__(Controller)
        controller.baselines = {25: self.baseline,
            75: {f"confirm-{i}": bool(i % 2) for i in range(75)}}
        class Backend:
            _active = True
            def assert_idle(self):
                if self._active:
                    raise GateError("Training/evaluation worker is still active")
            def evaluate(self, *_args):
                raise AssertionError("reference evaluator must not overlap the trainer")
        controller.backend = Backend()
        controller.preflight = lambda: controller.backend.assert_idle()
        controller.peak = lambda _value: None
        with self.assertRaisesRegex(GateError, "still active"):
            controller.evaluate(100, "checkpoint-100")

    def test_baseline_hash_accepts_numeric_and_filename_keys(self):
        expected="a"*64
        for mapping in ({"25":expected},{"baseline-dev25.json":expected}):
            self.assertEqual(reference_baseline_file_hash({"baseline_file_sha256":mapping},25),expected)
        with self.assertRaises(GateError):
            reference_baseline_file_hash({"baseline_file_sha256":{"75":"b"*64}},25)

    def test_existing_evaluation_receipt_is_revalidated_and_reused(self):
        import json
        import tempfile
        from pathlib import Path
        from scripts.neral_v47_full_controller_candidate.local_backend import sha
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); checkpoint=root/"checkpoint-100"; checkpoint.mkdir()
            (checkpoint/"pause_manifest.json").write_bytes(b"checkpoint-manifest")
            evaluation=root/"evaluation"; evaluation.mkdir()
            output=evaluation/"dev25-step-100.json"
            receipt=dict(self.receipt,checkpoint_sha256=sha(checkpoint/"pause_manifest.json"))
            output.write_text(json.dumps(receipt),encoding="utf-8")
            backend=object.__new__(LocalBackend)
            backend.output=root; backend.expected={"train_sha256":"c"*64,
                "order_sha256":"d"*64,"base_sha256":{"shard":"e"*64}}
            backend.baselines={25:self.baseline}
            backend.reference_contract={"suite_sha256":{"dev25":"b"*64},
                "baseline_file_sha256":{"baseline-dev25.json":"f"*64},
                "suite_manifest_sha256":"1"*64,"grader_sha256":"2"*64,
                "evaluator_code_sha256":{},"tokenizer_files_sha256":{}}
            backend.reference_evaluation_bindings=[]
            backend._run_dev=lambda *_a,**_k: (_ for _ in ()).throw(AssertionError("must reuse receipt"))
            result,peak=backend.evaluate(25,checkpoint)
            self.assertEqual(result,self.baseline)
            self.assertEqual(peak,8100)
            self.assertEqual(len(backend.reference_evaluation_bindings),1)
            self.assertEqual(backend.reference_evaluation_bindings[0]["baseline_file_sha256"],"f"*64)
            self.assertEqual(backend.reference_evaluation_bindings[0]["output_sha256"],sha(output))


if __name__ == "__main__":
    unittest.main()

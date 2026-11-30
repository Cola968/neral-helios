import unittest
from scripts.neral_training_progress import SegmentProgress, estimate_remaining


class ProgressTests(unittest.TestCase):
    def test_resume_uses_measured_segment_deltas(self):
        p = SegmentProgress(start_step=200, accumulation=10)
        self.assertEqual(p.accept(201, 10, 5100), (10, 5100))
        self.assertEqual(p.accept(202, 20, 9400), (10, 4300))
        self.assertEqual(p.committed_examples, 2020)

    def test_duplicate_or_incomplete_metrics_cannot_inflate_counts(self):
        p = SegmentProgress(start_step=100, accumulation=10)
        p.accept(101, 10, 100)
        for bad in ((101, 10, 100), (102, 30, 200), (102, 20, 90), (102, 20, None)):
            with self.assertRaises(ValueError):
                p.accept(*bad)
        self.assertEqual(p.committed_examples, 1010)
        self.assertEqual(p.accept(102, 20, 200), (10, 100))

    def test_resume_eta_is_based_on_new_work_not_historical_steps(self):
        self.assertEqual(estimate_remaining(201, 500, 200, 12), 3588)
        self.assertEqual(estimate_remaining(500, 500, 200, 0), 0)
        self.assertIsNone(estimate_remaining(200, 500, 200, 12))
        self.assertIsNone(estimate_remaining(201, 500, 200, None))

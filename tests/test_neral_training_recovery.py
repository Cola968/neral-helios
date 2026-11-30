import tempfile
import unittest
from pathlib import Path
from scripts.neral_training_recovery import new_recovery_log_dir, should_attempt_recovery


class RecoveryTests(unittest.TestCase):
    def test_existing_logs_are_preserved(self):
        with tempfile.TemporaryDirectory() as root:
            a = new_recovery_log_dir(root)
            (a / "stable.stdout.log").write_text("first attempt")
            b = new_recovery_log_dir(root)
            self.assertNotEqual(a, b)
            self.assertEqual((a / "stable.stdout.log").read_text(), "first attempt")
            self.assertFalse((b / "stable.stdout.log").exists())

    def test_missing_root_is_not_created(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                new_recovery_log_dir(Path(root) / "missing")

    def test_no_duplicate_recovery(self):
        self.assertTrue(should_attempt_recovery(None, False))
        self.assertFalse(should_attempt_recovery(None, True))
        self.assertFalse(should_attempt_recovery(200, False))
        self.assertFalse(should_attempt_recovery(200, True))
        with self.assertRaises(ValueError):
            should_attempt_recovery(None, None)

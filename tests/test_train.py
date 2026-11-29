"""arm.train must not claim a checkpoint it never wrote (audit finding 5)."""
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from arm.train import main, train


class TooFewSteps(unittest.TestCase):
    def test_train_refuses_before_doing_anything(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "reach.pt"
            with self.assertRaises(ValueError):
                train("reach", 100, 64, 16, 1, 1, 1e-3, 0, out)
            self.assertFalse(out.exists())

    def test_cli_exits_nonzero_and_does_not_print_saved(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "reach.pt"
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr), self.assertRaises(SystemExit) as cm:
                main(["reach", "--steps", "1000", "--envs", "64", "--out", str(out)])
            self.assertNotEqual(cm.exception.code, 0)
            self.assertNotIn("saved", stdout.getvalue())
            self.assertIn("no checkpoint", stderr.getvalue())
            self.assertFalse(out.exists())

    def test_one_update_writes_and_reports_the_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "reach.pt"
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                main(["reach", "--steps", "128", "--envs", "32", "--rollout", "4", "--epochs", "1",
                      "--minibatches", "2", "--out", str(out)])
            self.assertTrue(out.exists())
            self.assertIn('"saved"', stdout.getvalue())


if __name__ == "__main__":
    unittest.main()

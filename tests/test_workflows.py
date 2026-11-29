"""The hf-sync workflow must make a skipped publish visible (audit finding 3).

Runs the workflow's real "Check credentials" shell step with no HF_TOKEN / HF_USERNAME.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def creds_step():
    wf = yaml.safe_load((ROOT / ".github" / "workflows" / "hf-sync.yml").read_text(encoding="utf-8"))
    (step,) = [s for s in wf["jobs"]["sync"]["steps"] if s.get("id") == "creds"]
    return step["run"]


@unittest.skipUnless(shutil.which("bash"), "needs bash")
class HfSyncSkipIsVisible(unittest.TestCase):
    def test_missing_token_gives_warning_and_summary(self):
        with tempfile.TemporaryDirectory() as d:
            out, summary = Path(d) / "out", Path(d) / "summary.md"
            env = dict(os.environ, HF_TOKEN="", HF_USERNAME="", GITHUB_OUTPUT=str(out),
                       GITHUB_STEP_SUMMARY=str(summary))
            # the step calls `python hf/publish.py --dry-run`; make `python` this interpreter
            env["PATH"] = os.path.dirname(sys.executable) + os.pathsep + env["PATH"]
            r = subprocess.run(["bash", "-e", "-c", creds_step()], cwd=ROOT, env=env,
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("ready=false", out.read_text())
            self.assertIn("::warning title=Hugging Face publish skipped::", r.stdout)
            self.assertIn("HF_TOKEN", r.stdout)
            text = summary.read_text()
            self.assertIn("publish skipped", text)
            self.assertIn("HF_TOKEN", text)
            self.assertIn("HF_USERNAME", text)
            self.assertIn("dry run: nothing was uploaded", r.stdout)

    def test_with_credentials_publish_is_enabled(self):
        with tempfile.TemporaryDirectory() as d:
            out, summary = Path(d) / "out", Path(d) / "summary.md"
            env = dict(os.environ, HF_TOKEN="x", HF_USERNAME="someone", GITHUB_OUTPUT=str(out),
                       GITHUB_STEP_SUMMARY=str(summary))
            r = subprocess.run(["bash", "-e", "-c", creds_step()], cwd=ROOT, env=env,
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("ready=true", out.read_text())
            self.assertNotIn("::warning", r.stdout)


if __name__ == "__main__":
    unittest.main()

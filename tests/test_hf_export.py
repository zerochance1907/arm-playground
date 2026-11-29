"""Byte-stable Hub export and its drift check (audit finding 1)."""
import io
import json
import shutil
import struct
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "hf"))
import export_hub  # noqa: E402


def header(raw):
    n = struct.unpack("<Q", raw[:8])[0]
    return n, json.loads(raw[8:8 + n])


class StableSafetensors(unittest.TestCase):
    def test_same_bytes_every_time_and_loadable(self):
        tensors = {"b": torch.arange(3.0), "a": torch.ones(2, 2)}
        meta = {"task": "push", "format": "pt", "source": "web/policies/push.json", "z": "1", "m": "2"}
        with tempfile.TemporaryDirectory() as d:
            blobs = []
            for i in range(8):   # safetensors' own writer orders __metadata__ randomly
                p = Path(d) / f"{i}.safetensors"
                export_hub.save_safetensors_stable(tensors, p, meta)
                blobs.append(p.read_bytes())
            self.assertEqual(len(set(blobs)), 1)
            n, h = header(blobs[0])
            self.assertEqual(n % 8, 0)
            self.assertEqual(list(h["__metadata__"]), sorted(meta))
            loaded = load_file(str(Path(d) / "0.safetensors"))
            for k, v in tensors.items():
                self.assertTrue(torch.equal(loaded[k], v))

    def test_committed_model_files_are_canonical(self):
        for task in export_hub.TASKS:
            n, h = header((ROOT / "hf" / "model" / f"{task}.safetensors").read_bytes())
            self.assertEqual(list(h["__metadata__"]), sorted(h["__metadata__"]))
        self.assertNotIn(b"\r\n", (ROOT / "hf" / "model" / "config.json").read_bytes())


class DriftCheck(unittest.TestCase):
    def test_check_fails_on_a_tampered_copy_and_passes_on_the_committed_one(self):
        with tempfile.TemporaryDirectory() as d, redirect_stdout(io.StringIO()):
            export_hub.main(["--check"])   # committed hf/model: must pass
            copy = Path(d) / "model"
            shutil.copytree(ROOT / "hf" / "model", copy)
            p = copy / "reach.safetensors"
            raw = bytearray(p.read_bytes())
            raw[-1] ^= 1                      # one bit of one weight
            p.write_bytes(bytes(raw))
            with self.assertRaises(SystemExit) as cm:
                export_hub.main(["--check", "--out", str(copy)])
        self.assertIn("DRIFT", str(cm.exception.code))


if __name__ == "__main__":
    unittest.main()

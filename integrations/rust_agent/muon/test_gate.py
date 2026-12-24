"""Host-only checks for handoff and resume guards."""
import fcntl
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import gpu, gate


class GateChecks(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.lock = self.root / "gpu.lock"
        self.lock.touch()
        self.enterContext(patch.dict(os.environ, TNSR_GPU_QUEUE=str(self.root),
                                    TNSR_GPU_LOCK=str(self.root/"local"), CUDA_VISIBLE_DEVICES="0"))
        self.enterContext(patch.object(gpu.device, "snapshot", return_value=dict(
            uuid="GPU-X", free_mib=13500, used_mib=2500, percent=3)))
        self.active = self.enterContext(patch.object(gpu, "_compute", return_value=set()))

    def test_handoff_on_exception(self):
        with self.lock.open() as other:
            with self.assertRaisesRegex(ValueError, "concurrent"):
                with gpu.turn("test") as sample:
                    self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "GPU-X")
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.active.return_value = {42}
                    self.assertEqual(sample(42), 2500)
                    self.active.side_effect = [{42, 43}, set()]
                    sample(42)
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0")
        self.assertFalse((self.root/"tnsr.waiting").exists())

    def test_respects_existing_waiter(self):
        marker = self.root/"tnsr.waiting"
        marker.write_text("training")
        with self.assertRaises(FileExistsError), gpu.turn("test"):
            self.fail()
        self.assertEqual(marker.read_text(), "training")

    def test_resume_checks_cursor_and_loss(self):
        full, resumed = self.root/"full", self.root/"resumed"
        for folder, start in [(full, 1), (resumed, 3)]:
            (folder/"step-4").mkdir(parents=True)
            (folder/"step-4"/"state.json").write_text(json.dumps(dict(
                next_row=32, optimizer=dict(name="Muon"))))
            rows = [dict(step=i, split="train", valid_tokens=100*i, loss=2.) for i in range(start, 5)]
            rows.append(dict(step=4, split="validation", loss=2.))
            (folder/"metrics.jsonl").write_text("\n".join(map(json.dumps, rows)))
        self.assertEqual(gate.compare(full, resumed), 0.)
        for key, message in [("loss", "loss differs"), ("valid_tokens", "cursor")]:
            bad = [dict(rows[0], **{key: 5}), *rows[1:]]
            (resumed/"metrics.jsonl").write_text("\n".join(map(json.dumps, bad)))
            with self.assertRaisesRegex(ValueError, message):
                gate.compare(full, resumed)

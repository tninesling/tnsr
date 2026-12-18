import json
from pathlib import Path
import tempfile
import unittest

from .bench import forecast, summarize as probe_stats
from .study import summarize, write


class StudyTests(unittest.TestCase):
    def test_probe_discards_warmup_and_uses_all_memory_peaks(self):
        lines = ["parameters=32514560 sequence=1024", "setup_s=0.25"]
        for step, (t, high) in enumerate([(2, 19), (.1, 15), (.2, 17), (.3, 17)], 1):
            lines.append(f"step={step} seconds={t} pool_used_high_mib=14 pool_reserved_high_mib={high}")
        record = probe_stats("\n".join(lines), 1024, 1, 3)
        self.assertEqual(record["median_positions_s"], 5120)
        self.assertEqual(record["pool_reserved_mib"], 19)
        self.assertEqual(forecast([record, dict(pool_reserved_mib=25)]), 37)
        with self.assertRaises(ValueError):
            probe_stats("\n".join(lines), 1024, 2, 3)

    def test_same_checkpoint_can_cross_step_and_time_thresholds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = dict(dataset_sha256="hash", rows=dict(train=16), rows_per_update=8)
            cfg = dict(steps=[1], seconds=[2, 8])
            records = []
            for step in (0, 1, 2):
                if step:
                    checkpoint = root / f"step-{step}"
                    checkpoint.mkdir()
                    write(checkpoint / "state.json", dict(dataset_sha256="hash",
                          valid_tokens=step*11, training_seconds=step*2.5))
                    records.append(dict(split="train", step=step, seconds=2.5, valid_tokens=step*11,
                                        causal_targets=10, infill_targets=1))
                records.append(dict(split="validation", step=step, seconds=25, loss=5,
                                    causal_loss=4, infill_loss=6))
            log = root / "metrics.jsonl"
            log.write_text("".join(json.dumps(r)+"\n" for r in records))
            results = summarize(root, spec, cfg)
            self.assertEqual(results[1]["marks"], ["step-1", "seconds-2"])
            self.assertEqual(results[2]["train_s"], 5)
            self.assertEqual(results[2]["marks"], [])  # Exhaustion never counts as 8 s.
            spec["dataset_sha256"] = "unexpected"
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                summarize(root, spec, cfg)

import json
from pathlib import Path
import tempfile
import unittest

from ..evaluation.harness import summary
from .bench import forecast, summarize as probe_stats
from .results import accounting, evaluation
from .study import summarize, write


class StudyTests(unittest.TestCase):
    def test_accounting_checks_objective_mix_and_schedule_at_every_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validation = dict(split="validation", causal_targets=5, infill_targets=2, seconds=3)
            train = dict(split="train", step=1, positions=8, learning_rate=.001,
                         causal_targets=4, infill_targets=2, seconds=1)

            def save(batch, final=validation):
                (root / "metrics.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in [validation, batch, final]))

            prefixes = {}
            save(train)
            self.assertEqual(accounting(root, prefixes),
                             dict(train_positions=8, validation_s=6, validation_targets=(5, 2)))
            for changed in [dict(train, causal_targets=3, infill_targets=3),
                            dict(train, learning_rate=.002)]:
                save(changed)
                with self.assertRaisesRegex(ValueError, "training mismatch"):
                    accounting(root, prefixes)
            save(train, dict(validation, infill_targets=1))
            with self.assertRaisesRegex(ValueError, "validation targets changed"):
                accounting(root, prefixes)

    def test_cached_rust_results_require_the_frozen_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = dict(tokenizer_sha256="tok", rust_dev=dict(sha256="suite", tasks=1))
            attempt = dict(status="invalid_edit", generated_tokens=32, max_new_tokens=32,
                           prompt_tokens=20, seconds=1.)
            tasks = [dict(kind="infill", attempts=[attempt])]
            result = dict(mode="run", seed=42, model="126m", step=12, retries=2, timeout=30,
                          context=1024, suite_sha256="suite", study_sha256="study", split="dev",
                          tokenizer_sha256="tok", backend="cached", decoder_sha256="cpu",
                          summary=summary(tasks), tasks=tasks, sandbox=True)
            path = root / "rust-step-12-cached.json"
            args = (root, spec, "study", "126m", 42, 12, "rust")
            write(path, result)
            self.assertEqual(evaluation(*args), ("cpu", dict(result["summary"], at_token_limit=1)))
            attempt["status"] = "compile_failed"
            path.write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "disagree"):
                evaluation(*args)
            for changed in [dict(result, sandbox=False), dict(result, step=13),
                            dict(result, timeout=60), dict(result, suite_sha256="other")]:
                path.write_text(json.dumps(changed))
                with self.assertRaisesRegex(ValueError, "unexpected evaluation"):
                    evaluation(*args)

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

"""CPU-only coverage of the preflight, opt-in launch and result checks."""
from contextlib import contextmanager, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ..contracts import digest
from . import __main__ as study
from .report import compare, summarize


class MuonStudy(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.trainer = self.root/"trainer"
        self.trainer.write_text("test")
        self.gate = self.root/"gate.json"
        self.out = self.root/"out"
        self.args = list(map(str, (self.trainer, self.root, self.out)))
        self.quick = self.args+["--checkpoint-seconds", "2,4", "--checkpoint-steps", "1,2"]
        self.manifest = self.root/"dataset.json"
        self.manifest.write_text(json.dumps(dict(
            sequence=1024, vocab_size=16384, tokenizer_sha256="hash", rows_per_update=8,
            groups=["english", "rust"], group_rows=2,
            shards=[dict(split="validation", rows=4), dict(split="train", rows=4096, valid_tokens=51200)])))
        self.gate.write_text(json.dumps(dict(passed=True, trainer_sha256=digest(self.trainer),
                                             dataset_sha256=digest(self.manifest))))
        self.execute = self.enterContext(patch.object(
            study.subprocess, "check_output", side_effect=lambda cmd, **kw:
            "--optimizer --muon-lr-scale" if cmd[1] == "train" else "inspected"))

    def test_default_is_read_only(self):
        with redirect_stdout(StringIO()) as stream, patch.object(study, "train") as train:
            study.main(self.args)
        train.assert_not_called()
        self.assertFalse(self.out.exists())
        plan = json.loads(stream.getvalue())
        self.assertEqual(plan["inspection"], "inspected")
        self.assertEqual(plan["dataset_sha256"], digest(self.manifest))
        self.assertEqual(list(plan["commands"]), ["adamw", "muon", "muon-1.5"])
        for label, cmd in plan["commands"].items():
            for flag, value in [("--checkpoint-seconds", "300,900"), ("--checkpoint-steps", "128,512"),
                                ("--seed", "42"), ("--model", "126m"), ("--window", "512"),
                                ("--global-every", "4"), ("--schedule-targets", "51200")]:
                self.assertEqual(cmd[cmd.index(flag)+1], value)
            self.assertNotIn("--resume", cmd)
            self.assertNotIn("--init-from", cmd)
            if label == "adamw":
                self.assertEqual(cmd[-2:], ["--optimizer", "adamw"])
            else:
                self.assertEqual(cmd[-4:], ["--optimizer", "muon", "--muon-lr-scale",
                                            "1.0" if label == "muon" else "1.5"])

    def test_requires_fresh_output_and_bound_gate(self):
        with self.assertRaisesRegex(ValueError, "--gate"):
            study.main(self.args+["--run"])
        self.manifest.write_text(self.manifest.read_text()+"\n")
        with self.assertRaisesRegex(ValueError, "different dataset"):
            study.main(self.args+["--gate", str(self.gate), "--run"])
        for passed, sha in [(True, "wrong"), (False, digest(self.trainer))]:
            self.gate.write_text(json.dumps(dict(passed=passed, trainer_sha256=sha)))
            with self.assertRaisesRegex(ValueError, "smoke gate"):
                study.main(self.args+["--gate", str(self.gate), "--run"])
        self.out.mkdir()
        with self.assertRaisesRegex(ValueError, "fresh"):
            study.main(self.args)

    def fixture(self, folder, duration=1.):
        scale = study.ARMS[folder.name]
        optimizer = dict(name="Muon", muon=dict(lr_scale=scale)) if scale else dict(name="AdamW")
        records = []
        for step in range(1 + int(4/duration)):
            if step:
                records.append(dict(split="train", step=step, loss=1.2, seconds=duration,
                                    gradient_norm=1., learning_rate=0.001, causal_targets=100,
                                    infill_targets=0, valid_tokens=100*step))
            if step in [0, 1, 2, int(2/duration), int(4/duration)]:
                for i in range(2):
                    records.append(dict(split="validation", group=i, step=step, loss=i+1., seconds=3.))
                if step:
                    cp = folder/f"step-{step}"
                    for name in ["model", "optimizer"]:
                        (cp/name).mkdir(parents=True)
                        (cp/name/"weights.f32").write_bytes(bytes(4))
                        (cp/name/"manifest.json").write_text("{}")
                    study.save(cp/"state.json", dict(
                        step=step, seed=42, optimizer=optimizer, sequence=1024, rows_per_update=8,
                        next_row=8*step, schedule=dict(total=51200), valid_tokens=100*step,
                        dataset_sha256=digest(self.manifest), tokenizer_sha256="hash",
                        training_seconds=duration*step))
        (folder/"metrics.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))

    def test_run_one_arm_per_turn_and_compare(self):
        active = []

        @contextmanager
        def turn(label):
            self.assertFalse(active)
            active.append(label)
            yield lambda pid: 4321
            active.pop()

        def launch(cmd, log, sample, seconds):
            self.assertEqual(seconds, 4)
            self.assertEqual(active, [log.parent.name])
            self.fixture(log.parent, 0.5 if log.parent.name == "adamw" else 1.)
            return dict(wall_seconds=13., peak_device_mib=sample(1))

        gpu = SimpleNamespace(turn=turn)
        with patch.dict(sys.modules, {__package__+".gpu": gpu}), patch.object(study, "train", launch), \
                redirect_stdout(StringIO()):
            study.main(self.quick+["--run", "--gate", str(self.gate)])
        results = json.loads((self.out/"results.json").read_bytes())
        plan = json.loads((self.out/"plan.json").read_bytes())
        self.assertEqual(plan["gate_sha256"], digest(self.gate))
        self.assertIn("4321", (self.out/"RESULTS.md").read_text())
        self.assertEqual(results["muon"]["checkpoints"]["4s"]["targets"], 400)
        self.assertEqual(results["adamw"]["checkpoints"]["4s"]["targets"], 800)
        self.assertEqual(results["muon"]["checkpoints"]["step 2"]["loss"]["rust"], 2.)
        results["muon"]["checkpoints"]["step 2"]["targets"] += 1
        with self.assertRaisesRegex(ValueError, "unmatched targets"):
            compare(plan, results)

    def test_incomplete_and_nonfinite_metrics(self):
        plan = study.preflight(study.arguments(self.quick))
        folder = self.root/"adamw"
        self.fixture(folder)
        metrics = folder/"metrics.jsonl"
        saved = metrics.read_text().splitlines()
        metrics.write_text("\n".join(saved[:-1]))
        with self.assertRaisesRegex(ValueError, "missing validation"):
            summarize(folder, plan, "adamw")
        metrics.write_text(json.dumps(dict(json.loads(saved[0]), loss=float("nan"))))
        with self.assertRaisesRegex(ValueError, "invalid loss"):
            summarize(folder, plan, "adamw")

    def test_sampler_failure_reaps_trainer(self):
        with patch.object(study.subprocess, "Popen") as start:
            child = start.return_value
            child.poll.return_value = None
            with self.assertRaisesRegex(ValueError, "memory sample"):
                study.train(["unused"], self.root/"log", lambda pid: None, 4)
            child.kill.assert_called_once()
            child.wait.assert_called_once()

    def test_timeout_reaps_stalled_trainer(self):
        with patch.object(study.subprocess, "Popen") as start, \
                patch.object(study.time, "monotonic", side_effect=[0, 1, 605]):
            child = start.return_value
            child.poll.return_value = None
            child.wait.side_effect = [study.subprocess.TimeoutExpired("unused", 1), 0]
            with self.assertRaises(study.subprocess.TimeoutExpired):
                study.train(["unused"], self.root/"log", lambda pid: 10, 4)
            child.kill.assert_called_once()
            self.assertEqual(child.wait.call_count, 2)

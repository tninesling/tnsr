"""Exercise planning, guards, checkpoint accounting and evaluation without CUDA."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ..contracts import digest
from . import study


def models():
    return [dict(name=name, parameters=count, physical_layers=layers,
                 effective_layers=layers+4*(repeats-1),
                 layer_order=[0, 1]+[2, 3, 4, 5]*repeats+list(range(6,layers)))
            for name, (layers, repeats, count) in study.ARMS.items()]


class LoopStudy(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        data = base/"data"
        trainer = base/"rust_agent"
        trainer.write_text("test")
        self.args = argparse.Namespace(followup=data, trainer=trainer, out=base/"out", seed=42,
                                      steps=14000, workers=1, snapshot_seconds=600,
                                      smoke=False, run=False)
        for stage, steps in (("scale", 14000), ("curriculum", 374), ("paired-pack", 306)):
            pack = data/stage
            pack.mkdir(parents=True)
            (pack/"tokenizer.json").write_text("tokenizer")
            (pack/"validation.jsonl").write_text("same")
            groups = ["english", "school", "papers", "rust", "infill"]
            if stage != "scale":
                groups.insert(0, "dev")
            batch = 8 if stage == "scale" else 16
            cfg = dict(tokenizer_sha256=digest(pack/"tokenizer.json"),
                       sequence=1024 if stage == "scale" else 512,
                       rows_per_update=batch, steps=steps, groups=groups, group_rows=48,
                       shards=[dict(split="validation", rows=len(groups)*48),
                               dict(split="train", rows=steps*batch, valid_tokens=steps*64)])
            (pack/"dataset.json").write_text(json.dumps(cfg))

    def preflight(self):
        with patch.object(study.subprocess, "check_output",
                          side_effect=["--snapshot-seconds", json.dumps(models())]), \
                patch.object(study.subprocess, "run"), \
                patch.object(study, "load_tasks", return_value=range(100)), \
                patch.object(study, "verify_oracles"):
            return study.preflight(self.args)

    def test_four_arms_three_fresh_stages(self):
        plan = self.preflight()
        runs = list(study.commands(plan))
        self.assertEqual(len(runs), 12)
        self.assertEqual(len({cmd[3] for _,_,_,cmd in runs}), 12)
        for i, (name, stage, cp, cmd) in enumerate(runs):
            self.assertEqual(cmd[cmd.index("--model")+1], name)
            self.assertEqual(cmd[cmd.index("--seed")+1], "42")
            self.assertEqual(cmd[cmd.index("--steps")+1], ("14000","374","306")[i%3])
            self.assertEqual(cmd[cmd.index("--schedule-targets")+1],
                             str(plan["stages"][stage]["schedule"]))
            self.assertNotIn("--checkpoint-seconds", cmd)
            if stage == "scale":
                self.assertNotIn("--init-from", cmd)
                self.assertEqual(cmd[cmd.index("--snapshot-seconds")+1], "600")
            else:
                self.assertEqual(cmd[cmd.index("--init-from")+1], str(runs[i-1][2]))
                self.assertNotIn("--snapshot-seconds", cmd)
            self.assertEqual(cp.parent.name, f"{name}-{stage}")

    def test_preflight_writes_nothing(self):
        with patch.object(study, "preflight", return_value=self.preflight()), \
                patch.object(study, "train") as train, redirect_stdout(StringIO()):
            study.main(self.args)
            train.assert_not_called()
            self.assertFalse(self.args.out.exists())
        self.args.out.mkdir()
        with self.assertRaisesRegex(ValueError, "fresh"):
            self.preflight()

    def test_reject_different_validation_or_model(self):
        altered = models()
        altered[1]["layer_order"][5] = 1
        with self.assertRaisesRegex(ValueError, "32m-loop2"):
            study.check_models(altered)
        (self.args.followup/"paired-pack/validation.jsonl").write_text("different")
        with self.assertRaisesRegex(ValueError, "mismatched"):
            self.preflight()

    def test_busy_device_blocks_launch(self):
        with patch.object(study, "gpu_guard", side_effect=ValueError("occupied")), \
                patch.object(study.subprocess, "Popen") as proc:
            with self.assertRaisesRegex(ValueError, "occupied"):
                study.train([], self.args.out)
            proc.assert_not_called()
            self.assertFalse(self.args.out.exists())

    def test_integrated_evaluation(self):
        plan = self.preflight()
        self.args.out.mkdir()
        _, stage, cp, _ = list(study.commands(plan))[1]
        report = dict(both=7, unchanged=17, counts={"changed": {"pass": 8}})
        (self.args.out/"32m-curriculum-contrast.json").write_text(json.dumps(report))
        loss = dict(excluded_context=0, scores={"all": {"nats_per_token": 1.2}})
        (self.args.out/"32m-curriculum-loss.json").write_text(json.dumps(loss))
        outcome = {}
        with patch.object(study.contrast, "evaluate") as evaluate, patch.object(study, "score") as score:
            study.evaluate(plan,stage,cp,outcome)
            self.assertEqual(evaluate.call_args.args[1], self.args.trainer)
            self.assertEqual(score.call_args.args[3], self.args.trainer)
            self.assertTrue(score.call_args.kwargs["integrated"])
        self.assertEqual(outcome["contrast"]["both"], 7)
        self.assertEqual(outcome["apollo"], 1.2)

    def test_smoke_time_snapshot_and_wrong_loop_checkpoint(self):
        self.args.smoke = True
        self.args.snapshot_seconds = 1
        plan = self.preflight()
        model, stage, cp, argv = list(study.commands(plan))[3]
        self.assertEqual(argv[argv.index("--steps")+1], "2")
        self.assertEqual(argv[argv.index("--validation-rows")+1], "1")
        self.assertEqual(argv[argv.index("--schedule-targets")+1], str(14000*64))
        (cp/"model").mkdir(parents=True)
        config = dict(layers=8, layer_loop=dict(start=2, end=6, repeats=2))
        manifest = dict(config=config, tensors=[{"count": 32514560}])
        path = cp/"model/manifest.json"
        path.write_text(json.dumps(manifest))
        state = dict(seed=42, step=2, training_seconds=2.1, valid_tokens=128,
                     schedule=dict(total=14000*64), dataset_sha256=plan["stages"]["scale"]["sha256"])
        (cp/"state.json").write_text(json.dumps(state))
        snap = cp.parent/"step-1"
        snap.mkdir()
        (snap/"state.json").write_text(json.dumps(dict(training_seconds=1.1, valid_tokens=64)))
        with cp.parent.with_suffix(".jsonl").open("w") as stream:
            for step in range(3):
                if step:
                    print(json.dumps(dict(step=step, split="train", seconds=1.1 if step==1 else 1.,
                                          loss=4., gradient_norm=1., valid_tokens=step*64)), file=stream)
                print(json.dumps(dict(step=step, split="validation", group=0, loss=6.-step)), file=stream)
        outcome = study.results(plan, model, stage, cp)
        self.assertEqual(outcome["targets"], 128)
        self.assertEqual(outcome["snapshot"], dict(step=1, seconds=1.1, targets=64,
                                                   validation={"english":5.}))
        config["layer_loop"]["repeats"] = 3
        path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "architecture"):
            study.results(plan, model, stage, cp)

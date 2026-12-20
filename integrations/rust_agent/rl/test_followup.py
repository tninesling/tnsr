from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ..contracts import digest
from .contrast import panel
from .curriculum import TRAIN_PAIRS, variant
from .followup import horizon
from .policy_trial import collect
from .problems import tasks


class FollowupTests(unittest.TestCase):
    def test_curriculum(self):
        examples = list(islice(tasks("train"), 12))
        for task in examples:
            versions = [variant(task, i) for i in range(6)]
            self.assertEqual(len({(t["prefix"], t["prompt"]) for t in versions}), 6)
            self.assertEqual(versions[0]["answer"], task["answer"])
            for v in versions:
                self.assertIn("fn "+v["name"]+"(", v["prefix"])
                self.assertEqual(v["checks"], task["checks"])

    def test_dev_contrasts(self):
        cases = panel()
        self.assertEqual(len(cases), 3*48)
        self.assertEqual(len({t["id"] for t in cases}), len(cases))
        for original, paraphrase, changed in zip(cases[::3], cases[1::3], cases[2::3], strict=True):
            self.assertEqual(original["split"], "dev")
            self.assertEqual(original["checks"], paraphrase["checks"])
            self.assertEqual(original["prefix"], changed["prefix"])
            self.assertNotEqual(original["prompt"], paraphrase["prompt"])
            self.assertNotEqual(original["hidden"], changed["hidden"])
            self.assertEqual(changed["public"]+changed["hidden"], changed["checks"])

    def test_time_budget(self):
        self.assertEqual(horizon(10000, [.17, .34]), 14000)
        self.assertEqual(horizon(800, [.17, .34]), 1000)
        self.assertLess(horizon(10000, [.4, .8]), 14000)

    def test_reject_supervised_and_dev_actions(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"model").mkdir()
            path = root/"model/weights.f32"
            path.write_bytes(b"test")
            sha = digest(path)
            suite = list(tasks("train"))
            def write(level, key):
                out = root/f"policy-64-{level}"
                out.mkdir(exist_ok=True)
                groups = out/"groups.jsonl"
                groups.write_text(json.dumps(dict(id=key, candidates=[dict(reward=0), dict(reward=1)])))
                report = dict(split="train", level=level, offset=3*TRAIN_PAIRS,
                              model_sha256=sha, tokenizer_sha256=sha, decoder_sha256=sha,
                              eligible_updates=1, groups_sha256=digest(groups))
                (out/"report.json").write_text(json.dumps(report))
            write(1, suite[TRAIN_PAIRS*12]["id"])
            write(2, suite[TRAIN_PAIRS*12+1]["id"])
            self.assertEqual(len(collect(root, root, path, path, 64)), 2)
            for bad in (suite[0]["id"], next(tasks("dev"))["id"]):
                write(1, bad)
                with self.assertRaisesRegex(ValueError, "invalid group"):
                    collect(root, root, path, path, 64)

    def test_paired_changes_and_split(self):
        from .paired import pairs
        for t in islice(tasks("train"), 12):
            if t["level"] > 2:
                continue
            examples = list(pairs(t))
            self.assertEqual(len(examples), 8)
            self.assertEqual(len({r["prompt"] for r in examples}), 8)
            for base, changed in zip(examples[::2], examples[1::2], strict=True):
                self.assertEqual(base["answer"], t["answer"])
                self.assertNotEqual(changed["hidden"], base["hidden"])
                self.assertEqual(changed["prefix"], base["prefix"])
        with self.assertRaisesRegex(ValueError, "training scalars"):
            list(pairs(next(tasks("dev"))))

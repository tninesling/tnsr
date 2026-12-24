"""Deterministic preparation, held-out behavior and prompt controls."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import compose, instructions, long_score, long_tasks, wording


class InstructionDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = instructions.make_splits()

    def test_split_contract(self):
        report = instructions.audit(self.splits)
        self.assertEqual([len(self.splits[k]) for k in ("train", "dev", "test")],
                         [5632, 352, 384])
        self.assertEqual(self.splits, instructions.make_splits())
        self.assertEqual(report["train"]["contrast_groups"], 64)
        self.assertEqual(report["test"]["contrast_groups"], 32)
        self.assertEqual(report["train"]["families"], 240)
        self.assertEqual(report["test"]["families"], 36)
        self.assertLessEqual(report["signature_only_dev_correct"], 68)
        for domain in compose.DOMAINS:
            training = [r for r in self.splits["train"] if r["domain"] == domain]
            test = [r for r in self.splits["test"] if r["domain"] == domain]
            for key in ("condition", "action"):
                self.assertEqual(Counter(r[key] for r in training), {i: 112 for i in range(8)})
                self.assertEqual(Counter(r[key] for r in test), {i: 8 for i in range(8)})
            self.assertEqual({(r["condition"], r["action"]) for r in test}, compose.RESERVED)

    def test_original_controls(self):
        old = long_tasks.make_splits()
        self.assertEqual(instructions.signature_baseline(old["train"], old["dev"]), 128)
        for split, tasks in old.items():
            by_id = {r["id"]: r for r in self.splits[split]}
            for row in tasks:
                revised = by_id[row["id"]]
                for key in ("checks", "answer", "family", "pair"):
                    self.assertEqual(row[key], revised[key])
                if split == "dev":
                    self.assertNotEqual(row["prompt"], revised["prompt"])

    def test_bad_groups(self):
        t = self.splits["train"][0]
        with self.assertRaisesRegex(ValueError, "indistinguishable"):
            instructions.check_group([t, t], 2)
        with self.assertRaisesRegex(ValueError, "unmatched"):
            instructions.check_group([t, dict(t, checks=t["checks"][:-1])], 2)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            instructions.check_group([t], 2)

    def test_boundary_behavior(self):
        rows = {r["id"]: dict(r["checks"]) for r in self.splits["test"]}
        self.assertEqual(rows["compose-test-scalar-5-3-0-3"]["5"], "5")
        self.assertEqual(rows["compose-test-scalar-5-3-0-3"]["4"], "-1")
        self.assertEqual(rows["compose-test-optional-5-3-7-2"]["None"], "-1")
        self.assertEqual(rows["compose-test-fallible-5-3-5-0"]["Err(99)"], "-1")
        self.assertEqual(rows["compose-test-slice-5-0-0-3"]["&[]"], "-1")
        self.assertEqual(compose.reduce_values(6, [1, 0, 1, 1], bool), 2)
        self.assertEqual(compose.reduce_values(7, [1, 0, 1, 1, 1], bool), 2)

    def test_variants_change_only_test_wording(self):
        tasks = self.splits["test"]
        original = {r["id"]: r for r in tasks}
        prompts = {r["prompt"] for rows in self.splits.values() for r in rows}
        panel = wording.variants(tasks)
        self.assertEqual(len({t["prompt"] for t in panel}), 32)
        for row in panel:
            self.assertNotIn(row["prompt"], prompts)
            self.assertEqual(row, dict(original[row["id"]], prompt=row["prompt"]))
        with self.assertRaises(ValueError):
            wording.variants(self.splits["train"])
        rows = [dict(id=i, status="pass" if i >= 2 else "invalid") for i in range(5)]
        other = [dict(id=i, status="pass" if i % 2 else "compile") for i in reversed(range(4))]
        self.assertEqual(wording.comparison(rows, other),
                         dict(both=1, reworded_only=1, original_only=1, neither=1))

    def test_paired_scoring_keeps_denominators_separate(self):
        tasks = self.splits["test"]
        with TemporaryDirectory() as temp, patch.object(long_score, "Checker"), \
                patch.object(long_score, "read_tasks", return_value=tasks), \
                patch.object(long_score, "digest", return_value="digest"), \
                patch.object(long_score, "predictions") as predict, redirect_stdout(StringIO()):
            predict.side_effect = lambda day, cp, rows: ((row, "", 0) for row in rows)
            root = Path(temp)
            (root / "model").mkdir()
            (root / "model/weights.f32").write_bytes(b"fixture")
            with self.assertRaisesRegex(ValueError, "test only"):
                long_score.score(root, root, root, "dev", paired=True)
            long_score.score(root, root, root, "test", paired=True)
            report = json.loads((root / "long-test.json").read_bytes())
            self.assertEqual(report["counts"], {"invalid": 384})
            self.assertEqual(report["by_domain"]["algorithm"], {"invalid": 128})
            self.assertEqual(report["wording"]["counts"], {"neither": 32})
            self.assertEqual(len(report["wording"]["rows"]), 32)

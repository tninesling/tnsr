"""Structural and oracle checks. The full bank build also runs isolated rustc."""
from collections import Counter
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ..contracts import Tokenizer
from ..night.build import source
from . import long_tasks as bank


class LongTasksTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.splits = bank.make_splits()

    def test_reproducible_partitions(self):
        self.assertEqual(self.splits, bank.make_splits())
        groups = {}
        pairs = {}
        answers = set()
        for split, rows in self.splits.items():
            counts = Counter(t["family"] for t in rows)
            self.assertEqual(len(counts), 4 if split == "test" else 16)
            self.assertEqual(set(counts.values()), {dict(train=128, dev=8, test=32)[split]})
            groups[split] = set(counts)
            pairs[split] = {tuple(t["pair"]) for t in rows}
            for row in rows:
                self.assertEqual(row["split"], split)
                normalized = bank.key(row["answer"])
                self.assertNotIn(normalized, answers)
                answers.add(normalized)
        self.assertEqual(groups["train"], groups["dev"])
        self.assertFalse(groups["train"] & groups["test"])
        for a, b in combinations(pairs.values(), 2):
            self.assertFalse(a & b)

    def test_body_and_checks(self):
        for rows in self.splits.values():
            for task in rows:
                self.assertEqual(task["max_new_tokens"], 320)
                self.assertIn("// ", task["answer"])
                self.assertGreaterEqual(len(task["answer"].splitlines()), 8)
                self.assertGreaterEqual(len(task["checks"]), 12)
                self.assertGreaterEqual(len({x[1] for x in task["checks"]}), 2)
                self.assertNotIn("$", task["prompt"] + task["answer"])
                self.assertNotIn("assert!", task["prompt"])
                code = source(task, task["answer"])
                self.assertIn("pub const fn " + task["name"], code)
                self.assertEqual(code.count("assert!("), len(task["checks"]))

    def test_edge_cases(self):
        specs = {t.name: t.oracle for t in bank.algorithms(-1, 3)}
        self.assertEqual(specs["closest_index"]([-2, 0]), 0)
        self.assertEqual(specs["first_window"]([-2, -1, -1]), 3)
        self.assertEqual(specs["first_window"]([-2, -1, -1, -1]), 1)
        self.assertEqual(specs["count_alarms"]([2, 1, 2, -1, 2]), 2)
        self.assertEqual(specs["exact_runs"]([2]*4+[-1]+[2]*3), 1)
        self.assertEqual(specs["latest_valid"]([9]+[None]*3), 9)
        self.assertEqual(specs["latest_valid"]([9]+[None]*4), -1)
        self.assertEqual(specs["count_jumps"]([0, None, 99]), 0)
        self.assertEqual(specs["distinct_buckets"]([-1, 2, 5]), 1)
        self.assertEqual(specs["payload_bytes"]([-1, 1, 2, 3, -1, 0]), 2)
        self.assertFalse(specs["balanced_bytes"]([2, -1]))
        self.assertTrue(specs["balanced_bytes"]([-1, -1, 2, 2]))
        self.assertEqual(specs["cooldown_count"]([0]*9), 3)

    def test_reject_changed_budget_or_repeated_answer(self):
        row = self.splits["train"][0] | {"answer": "x"*320}
        with self.assertRaises(ValueError):
            bank.lengths_report(Tokenizer([]), [row])
        with TemporaryDirectory() as root, patch.object(bank, "PRIOR", ("old",)):
            Path(root, "old.jsonl").write_text('{"answer":"x + 1 // comment"}\n')
            with self.assertRaises(ValueError):
                bank.check_overlap(Path(root), {"train": [{"answer": "x+1"}]})


if __name__ == "__main__":
    unittest.main()

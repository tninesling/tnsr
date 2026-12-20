"""Run with python -m unittest integrations.rust_agent.expansion.exercises_test."""
from collections import Counter
import os
import unittest

from ..evaluation.runner import Checker
from .exercises import generate, source


class TestExercises(unittest.TestCase):
    def test_reproducible_and_disjoint(self):
        examples = list(generate(6))
        self.assertEqual(examples, list(generate(6)))
        self.assertEqual(len(examples), 20 * 6 * 3)
        for key in ("id", "answer", "prompt"):
            self.assertEqual(len({"".join(r[key].split()) for r, _ in examples}), len(examples))
        counts = Counter(r["family"] for r, _ in examples)
        self.assertEqual(len(counts), 20)
        self.assertEqual(set(counts.values()), {18})
        training_pairs = {tuple(r["id"].split("-")[-3:-1]) for r, _ in examples}
        self.assertEqual(len(training_pairs), 12)
        self.assertTrue(all(int(b) >= 68 for _, b in training_pairs))

    def test_pair_is_actually_distinguished(self):
        examples = list(generate(5))
        families = {}
        for row, probes in examples:
            self.assertGreater(len({v for _, v in probes}), 1)
            if "pair_id" in row:
                families.setdefault(row["pair_id"], []).append((row, probes))
        self.assertEqual(len(families), 100)
        for (a, ac), (b, bc) in families.values():
            self.assertEqual(a["signature"], b["signature"])
            self.assertEqual([x for x, _ in ac], [x for x, _ in bc])
            self.assertNotEqual(ac, bc)
            self.assertNotEqual(a["prompt"], b["prompt"])

    @unittest.skipUnless(os.getenv("TNSR_TEST_EXERCISES") == "1", "requires bubblewrap and rustc")
    def test_swapping_answers_fails(self):
        checker = Checker(True, 30)
        batch = list(generate(1))[:40]
        code = "".join(source(r, c) for r, c in batch)
        self.assertEqual(checker._compile(code)[0], "ok")
        for i in range(0, len(batch), 2):
            row, _ = batch[i]
            _, opposite = batch[i+1]
            status, detail = checker._compile(source(row, opposite))
            self.assertEqual(status, "error")
            self.assertIn("E0080", detail)


if __name__ == "__main__":
    unittest.main()

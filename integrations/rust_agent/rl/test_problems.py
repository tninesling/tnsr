import json
from collections import Counter
import unittest
from unittest.mock import patch

from ..contracts import Tokenizer
from ..evaluation.harness import render
from ..retention.long_score import valid_body
from .problems import SIZES, tasks
from .score import score_batch


class ProblemTests(unittest.TestCase):
    def test_splits_order_and_controls(self):
        seen_pairs = set()
        seen_answers = set()
        seen_prompts = set()
        for split, size in SIZES.items():
            rows = list(tasks(split))
            self.assertEqual(rows, list(tasks(split)))
            self.assertEqual(len(rows), 12 * size)
            self.assertEqual(Counter(t["level"] for t in rows), {i: 3*size for i in range(1, 5)})
            self.assertEqual(len({t["family"] for t in rows[:12]}), 12)
            pairs = {tuple(t["pair"]) for t in rows}
            self.assertEqual(len(pairs), size)
            self.assertTrue(pairs.isdisjoint(seen_pairs))
            seen_pairs.update(pairs)
            for task in rows:
                self.assertTrue(valid_body(task["answer"]))
                key = "".join(task["answer"].split())
                self.assertNotIn(key, seen_answers)
                self.assertNotIn(task["prompt"], seen_prompts)
                seen_answers.add(key)
                seen_prompts.add(task["prompt"])
                self.assertEqual(len(task["public"]), 3)
                self.assertEqual(task["checks"], task["public"]+task["hidden"])
                self.assertGreater(len({y for _, y in task["hidden"]}), 1)
                self.assertEqual(len(task["checks"]), len({x for x, _ in task["checks"]}))
        with self.assertRaises(ValueError):
            list(tasks("test"))

    def test_request_cannot_see_private_data(self):
        task = next(tasks("dev"))
        codec = Tokenizer([])
        exposed = render(task, codec)
        altered = dict(task, answer="SECRET", checks=[], hidden=[], public=[])
        self.assertEqual(exposed, render(altered, codec))

    def test_examples_and_boundaries(self):
        by_name = {t["family"]: t for t in list(tasks("dev"))[:12]}
        a, b = by_name["markers"]["pair"]
        for family, expected in (
            ("markers", ["true", "true", "false", "true", "true"]),
            ("neighbors", ["0", "1", "1", "2", "3"]),
            ("runs", ["0", "1", "1", "1", "1"]),
        ):
            cases = dict(by_name[family]["checks"])
            inputs = ([], [a, b], [b, b, a, a, b, a], [a, a, b, b, a, b], [a, b]*3)
            self.assertEqual([cases["&" + str(xs)] for xs in inputs], expected)
        self.assertEqual(dict(by_name["interval"]["checks"])[str(b)], "false")
        self.assertEqual(dict(by_name["optional"]["checks"])["None"], str(b))


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.task = next(tasks("dev"))

    def test_deduplicates_without_dropping_or_reordering_samples(self):
        candidates = ["missing", "0", "unsafe {}", self.task["answer"], "0", "x", "x+2"]
        outcomes = ["error", "ok", "error", "ok", "ok", "ok", "ok", "ok", "error", "timeout"]
        with patch(__package__+".score.Checker") as checker:
            checker.return_value._compile.side_effect = [(s, "PRIVATE") for s in outcomes]
            result = score_batch([(self.task, edit) for edit in candidates], workers=1)
            checker.assert_called_once_with(True, 5)
            self.assertEqual(checker.return_value._compile.call_count, len(outcomes))
            self.assertNotIn("PRIVATE", json.dumps(result))
        self.assertEqual([s["status"] for s in result],
                         ["compile", "wrong", "invalid", "pass", "wrong", "public", "timeout"])
        self.assertEqual([s["reward"] for s in result], [0., 0., 0., 1., 0., 0., 0.])
        self.assertEqual([s["shaped_reward"] for s in result], [0., .05, 0., 1., .05, .15, 0.])
        self.assertIsNot(result[1], result[4])

    def test_fail_closed_and_do_not_leak_diagnostics(self):
        with patch(__package__+".score.Checker") as checker:
            checker.return_value._compile.return_value = ("runner_error", "PRIVATE")
            with self.assertRaisesRegex(ValueError, "^Rust checker infrastructure failed$"):
                score_batch([(self.task, "x")], workers=1)
        for n in (0, 17, True):
            with self.assertRaises(ValueError):
                score_batch([], workers=n)
        with self.assertRaises(ValueError):
            score_batch([(dict(self.task, hidden=[]), "x")])
        self.assertEqual(score_batch([]), [])

    def test_rejects_invalid_edits_before_compilation(self):
        edits = ["", "fn main() {}", "}", "x; }", "unsafe { x }", "panic!()", "#[test]", "x"*1600]
        with patch(__package__+".score.Checker") as checker:
            results = score_batch([(self.task, e) for e in edits], workers=1)
            checker.return_value._compile.assert_not_called()
        self.assertTrue(all(r["status"] == "invalid" for r in results))

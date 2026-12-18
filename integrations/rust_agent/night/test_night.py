import unittest

from ..contracts import SPECIAL, Tokenizer
from .build import encode, source
from .challenge import challenges
from .extended import make_more
from .score import admissible, summarize
from .sensitivity import SUFFIX, variants
from .tasks import GROUPS, make_splits


class NightTests(unittest.TestCase):
    def test_splits_are_disjoint_and_balanced(self):
        splits = make_splits()
        self.assertEqual(len(splits["test"]), 560)
        for group in GROUPS:
            pairs = [{tuple(t["pair"]) for t in rows if t["kind"] == group}
                     for rows in splits.values()]
            self.assertEqual(len(set.union(*pairs)), sum(map(len, pairs)))
        prompts = [(t["prefix"], t["prompt"]) for rows in splits.values() for t in rows]
        self.assertEqual(len(prompts), len(set(prompts)))
        for rows in splits.values():
            for task in rows:
                self.assertTrue(admissible(task["answer"]), task)
                self.assertGreaterEqual(len(task["checks"]), 5)
                self.assertNotIn("assert!", source(task, task["answer"], False))

    def test_answer_and_stop_only(self):
        task = dict(id="x", prompt="Answer", prefix="f(){", suffix="}",
                    answer="x + 1", max_new_tokens=10)
        row, n = encode(Tokenizer([]), task)
        active = [t for t, mask in zip(row["tokens"][1:], row["loss_mask"]) if mask]
        self.assertEqual(active, [*task["answer"].encode(), SPECIAL["eos"]])
        self.assertEqual(n, len(active))
        self.assertIn(SPECIAL["user"], row["tokens"])

    def test_extended_problems_and_handwritten_probes(self):
        splits = make_more(100)
        self.assertEqual(len(splits["transfer"]), 112)
        self.assertEqual(len(challenges()), 21)
        for group in GROUPS:
            pairs = [{tuple(t["pair"]) for t in tasks if t["kind"] == group}
                     for tasks in splits.values()]
            self.assertEqual(len(set.union(*pairs)), sum(map(len, pairs)))
        for bank in [*splits.values(), challenges()]:
            for task in bank:
                self.assertTrue(admissible(task["answer"]))
                self.assertIn("assert!(" + task["name"] + "(", source(task, task["answer"]))

    def test_expression_boundary(self):
        for text in ["x + 1", "if x > 2 { x } else { 2 }", "match x { Ok(z) => z, Err(_) => 0 }"]:
            self.assertTrue(admissible(text))
        for text in ["", "#[cfg(test)]", "0 } fn other() {", "/*", "unsafe {}", "exit!()", "([)]"]:
            self.assertFalse(admissible(text))

    def test_prompt_diagnostics_leave_answers_and_checks_alone(self):
        main = make_splits(10, 1, 3)["test"]
        hand = challenges()
        cases = {t["id"]: t for t in main+hand}
        for name, rows in variants(main, hand).items():
            self.assertEqual(len(rows), 21 if name in ("append", "normalize") else 18)
            for row in rows:
                original = cases[row["id"]]
                for key in ("answer", "checks", "max_new_tokens"):
                    self.assertEqual(row[key], original[key])
                self.assertEqual(row["prompt"].endswith(SUFFIX), name != "omit")

    def test_scores_count_compilable_failures(self):
        rows = [dict(kind=GROUPS[0], status=s, stopped=True, exact=False)
                for s in ("wrong", "compile", "invalid", "pass")]
        total = summarize(rows)["all"]
        self.assertEqual((total["passed"], total["compiled"], total["n"]), (1, 2, 4))

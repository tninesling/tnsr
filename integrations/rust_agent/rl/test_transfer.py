from collections import Counter
import unittest

from ..contracts import Tokenizer
from ..evaluation.harness import render
from .problems import tasks
from .transfer import transfer_tasks, validate


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.rows = list(transfer_tasks())

    def test_isolated_reproducible_panel(self):
        validate(self.rows)
        self.assertEqual(self.rows, list(transfer_tasks()))
        levels = Counter(t["level"] for t in self.rows)
        self.assertEqual(levels, {1: 32, 2: 32, 3: 32})
        self.assertEqual(len({t["family"] for t in self.rows[:6]}), 6)
        self.assertEqual(len({tuple(t["pair"]) for t in self.rows}), 16)
        with self.assertRaises(ValueError):
            list(tasks("transfer"))

    def test_pilot_overlap_rejected(self):
        first = next(tasks("dev"))
        for field in ("family", "prompt", "id", "pair", "answer"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate([self.rows[0] | {field: first[field]}, *self.rows[1:]])

    def test_probe_inputs_omit_oracles(self):
        codec = Tokenizer([])
        for t in self.rows:
            redacted = {k: v for k, v in t.items() if k not in ("answer", "checks", "hidden", "public")}
            self.assertEqual(render(t, codec), render(redacted, codec))

    def test_fresh_algorithm_boundaries(self):
        for t in self.rows:
            family = t["family"]
            cases = dict(t["checks"])
            a, b = t["pair"]
            if family == "quadratic":
                self.assertEqual(int(cases["-1"]), 1-a+b)
            elif family == "divisible":
                self.assertEqual(cases[str(-b)], "true")
                self.assertEqual(cases["1"], "false")
            elif family == "dot":
                self.assertEqual(int(cases["[-1, 1]"]), b-a)
            elif family == "close_sum":
                self.assertEqual(int(cases[str([0, a])]), a)
                self.assertEqual(int(cases[str([a+1, 0])]), b)
            elif family == "checksum":
                self.assertEqual(int(cases["&[]"]), a)
                self.assertEqual(int(cases["&[1, 0]"]), (4*a+2) % b)
            elif family == "prefix_budget":
                self.assertEqual(int(cases["&"+str([a, b])]), 2)
                self.assertEqual(int(cases["&"+str([a]*4)]), 0)
            else:
                self.fail(f"missing independent example for {family}")

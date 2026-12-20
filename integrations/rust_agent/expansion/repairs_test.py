"""Regression tests for the training-only exercise generator."""

import unittest
from unittest.mock import patch

from . import repairs
from .repairs_tasks import SPECS, task


class ExerciseTests(unittest.TestCase):
    def test_families_have_parameters_and_nonconstant_gold(self):
        for family in SPECS:
            for p, d in ((1, 2), (125, 9)):
                prompt, body, checks = task(family, p, d)
                self.assertNotIn("$", prompt + body)
                self.assertEqual(len(checks), 8)
                self.assertGreater(len(set(y for _, y in checks)), 1)
                for fault in repairs.DEFECTS:
                    self.assertNotEqual(repairs.break_body(body, fault), body)

    def test_continuation_oracles(self):
        self.assertEqual(SPECS["subset_budget"][2]([1, 1, 4], 5, 2), 6)
        self.assertEqual(SPECS["pair_scan"][2]([1], 2, 9), 0)
        self.assertEqual(SPECS["pair_scan"][2]([1, 1], 2, 9), 9)
        self.assertEqual(SPECS["independent_sum"][2]([4, 6, 4], 1, 2), 14)
        self.assertEqual(SPECS["bracket_prefix"][2]([5, 3], 3, 2), -1)
        self.assertEqual(SPECS["jump_cycle"][2]([1, 2, 3], 2, 2), 2)
        self.assertEqual(SPECS["merge_intervals"][2]([2, 2, 3, 5], 1, 2), 5)

    @staticmethod
    def example():
        return dict(id="a", signature="fn f(a:&[i32])->i32",
                    prompt="Return zero.", broken="oops", answer="0")

    def test_missing_diagnostic_rejected(self):
        for code, message in [(0, b""), (1, b"error: aborted"),
                              (1, b"<anon>:1:1: error[E0000]: " + b"x"*4096)]:
            with self.subTest(code=code), patch.object(repairs, "bounded", return_value=(code, b"", message)):
                with self.assertRaises(ValueError):
                    repairs.diagnostics([], [self.example()])

    def test_matches_diagnostic_by_source_line(self):
        messages = b"<anon>:2:34: error[E0002]: two\n<anon>:1:27: error[E0001]: one\n"
        rows = [self.example(), self.example()]
        with patch.object(repairs, "bounded", return_value=(1, b"", messages)):
            repairs.diagnostics([], rows)
        self.assertEqual([row["error"] for row in rows], ["E0001", "E0002"])
        self.assertIn("oops\nrustc: error[E0001]: one", rows[0]["prompt"])


if __name__ == "__main__":
    unittest.main()

import unittest
from unittest.mock import Mock

from .assess import feedback, summarize
from .contrast import panel


class DevelopmentTests(unittest.TestCase):
    def setUp(self):
        self.t = panel()[0]
        self.checker = Mock()

    def test_no_retry_after_public_gate(self):
        for status in ["pass","public","timeout"]:
            self.assertIsNone(feedback(self.t, "0", status, self.checker))
        self.checker._compile.assert_not_called()

    def test_never_compile_hidden_for_feedback(self):
        self.checker._compile.return_value = ("error", "syntax error\nmore")
        hint = feedback(self.t, "x+", "compile", self.checker)
        self.assertEqual(hint, "syntax error")
        self.assertNotIn("assert!", self.checker._compile.call_args.args[0])
        self.checker._compile.reset_mock()
        t = dict(self.t, public=[("10","20")], hidden=[("333","444")])
        hint = feedback(t,"0","wrong",self.checker)
        self.assertIn("solve(10)", hint)
        self.assertIn("20", hint)
        self.assertNotIn("333", self.checker._compile.call_args.args[0])

    def test_pairing_and_denominator(self):
        rows = [dict(t, ok=t["condition"] != "changed") for t in panel()]
        rows[2]["ok"] = True
        metrics = summarize(rows, "ok")
        self.assertEqual((metrics["pairs"], metrics["both"], metrics["changed"]), (48,1,1))
        rows[2]["id"] = "other-changed"
        with self.assertRaisesRegex(ValueError, "mismatched"):
            summarize(rows,"ok")

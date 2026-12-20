"""Synthetic checks for the CPU development suite. No real test cases needed."""

from collections import Counter
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from ..contracts import Tokenizer
from ..evaluation.harness import render
from . import eval as suite
from .eval_score import controls, summary
from .eval_loss import summarize


def example():
    answer = "    if x > 4 { return x.saturating_add(1); }\n    x - 3"
    return suite.record(dict(path="lib.rs", family="crate/demo"), "function",
                        "other", "Complete the Rust function.\n", "fn f(x: i32) -> i32 {\n",
                        "\n}", answer, 42)


class TestSuite(unittest.TestCase):
    def test_parent_context_multiple_hunks(self):
        old = "α\nb\nc\ncall(a);\nd\ne\nf\nold();\ng\nh\ni\n"
        new = old.replace("call(a);", "call(b);").replace("old();", "fresh();")
        rows = list(suite.diff_spans(old, new))
        self.assertEqual(len(rows), 2)
        for start, left, previous, answer, right in rows:
            self.assertEqual(old, left + previous + "\n" + right)
            self.assertEqual(new[start:start+len(answer)], answer)
            self.assertNotIn("fresh", left+right)
            self.assertNotIn("call(b)", left+right)
        self.assertEqual(list(suite.diff_spans(old, old.replace("old();","call(a);"))), [])
        self.assertEqual(list(suite.diff_spans(old, old.replace("old();"," old( );"))), [])

    def test_dev_history_only(self):
        with patch.object(suite, "history", return_value=[]) as history:
            self.assertEqual(list(suite.router_tasks(Path("router"), Counter())), [])
        history.assert_called_once_with(Path("router"), "dev")

    def test_body_offsets_and_private_fields(self):
        text = "/// naïve\nfn parse(x: i32) -> i32 {\n    x + 1\n}\n"
        [(name, signature, start, end, close)] = list(suite.functions(text))
        self.assertEqual(name, "parse")
        self.assertEqual(signature + text[start:end] + close, text.split("\n", 1)[1].rstrip())
        t = example()
        self.assertEqual(t["byte_end"]-t["byte_start"], len(t["answer"].encode()))
        codec = Tokenizer([])
        original = render(t, codec)
        t.update(answer="hidden", checks=[["not", "public"]], target_sha256="not public")
        self.assertEqual(render(t, codec), original)

    def test_reject_prior_substrings_and_short_edits(self):
        row = example()
        existing = b"preamble"+suite.normalized(row["answer"])+b"trailer"
        counts = Counter()
        batch = [row, dict(row, answer="x+1")]
        self.assertFalse(suite.choose(batch, Tokenizer([]), existing, counts, 3, None))
        self.assertEqual(counts, {"prior_or_duplicate":1, "generic_or_unsuitable":1})
        self.assertEqual(len(suite.choose(batch, Tokenizer([]), b"", Counter(), 3, None)), 1)

    def test_isolation_guard_and_wrong_control(self):
        t = example() | dict(name="f", checks=[("4","1")])
        checker = Mock()
        checker._compile.side_effect = [("error","E0080"), ("ok","")]
        self.assertEqual(suite.check(checker, t, "0"), "wrong")
        for text in ["} fn unrelated() {", "include!(x)", "false //", "'x' }", "unsafe {}"]:
            self.assertFalse(suite.safe_edit(text))
        self.assertTrue(suite.safe_edit("match c { ',' | '[' => true, _ => false }"))

    def test_controls_and_denominators(self):
        batch = [example(), dict(example(), prompt="Another question")]
        self.assertEqual([t["prompt"] for t in controls(batch, "shuffled")],
                         [batch[1]["prompt"], batch[0]["prompt"]])
        self.assertFalse(next(controls(batch, "no_instruction"))["prompt"])
        self.assertFalse(next(controls(batch, "header"))["suffix"])
        first = example() | dict(status="unverified", exact=True, stopped=True)
        result = summary([first, dict(first, status="wrong", exact=False)])["all"]
        self.assertEqual((result["n"], result["exact"], result["executable"],
                          result["compiled"], result["passed"]), (2,1,1,1,0))
        stats = summarize([dict(nll=5, tokens=2), dict(nll=4, tokens=1)])
        self.assertEqual(stats["nats_per_token"], 3.0)


if __name__ == "__main__":
    unittest.main()

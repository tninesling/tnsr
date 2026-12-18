import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ..contracts import ROUTER_SPLIT, Tokenizer
from .fixtures import fixtures
from .harness import decode, evaluate, render, run
from .router import extract, history, load, mine, save
from .runner import Checker, bounded, valid_expression


def options(**changes):
    values = dict(mode="smoke", timeout=10, generator=None, retries=2, context=1024,
                  tokenizer=ROUTER_SPLIT.parent / "fixtures/tokenizer.json")
    return SimpleNamespace(**(values | changes))


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        self.codec = Tokenizer.load(options().tokenizer)
        self.tasks = list(fixtures(self.codec, [256]))

    def test_render(self):
        task = dict(self.tasks[0], prompt="", prefix="fn", suffix=")")
        request = render(task, self.codec)
        self.assertEqual(request, dict(version=1, id="double", prompt_ids=[257, 261, 268, 262,
                                                                         41, 263],
                                       stop_ids=[258], max_new_tokens=32))
        task.update(prompt="é", answer="SECRET", hidden=[("SECRET", 3)])
        ids = render(task, self.codec)["prompt_ids"]
        self.assertEqual(ids[:5], [257, 264, 195, 169, 261])
        self.assertNotIn(ord("S"), ids)

    def test_strict_response(self):
        request = render(self.tasks[0], self.codec)
        valid = dict(version=1, id="double", generated_ids=[268])
        self.assertEqual(decode(json.dumps(valid).encode() + b"\n", request, self.codec),
                         ("fn", 1))
        for changes in [dict(version=True), dict(version=2), dict(id="other"),
                        dict(generated_ids=[269]), dict(generated_ids=[True]),
                        dict(generated_ids=[257]), dict(generated_ids=[258]),
                        dict(generated_ids=[255]), dict(generated_ids=[0]),
                        dict(generated_ids=[65]*33), dict(generated_ids=""),
                        dict(prompt_ids=[])]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                decode(json.dumps(valid | changes).encode() + b"\n", request, self.codec)
        with self.assertRaises(ValueError):
            decode(b"{}\n{}\n", request, self.codec)

    def test_paired_context(self):
        full, truncated, retrieved = self.tasks[2:]
        self.assertGreater(len(render(full, self.codec)["prompt_ids"]),
                           len(render(retrieved, self.codec)["prompt_ids"]))
        hardcoded, feedback = Checker(False, 10).check(full, "x + 37")
        self.assertEqual(hardcoded["status"], "hidden_failed")
        self.assertFalse(feedback)
        self.assertIn("STARTING_CREDITS", full["prompt"])
        self.assertIn("STARTING_CREDITS", retrieved["prompt"])
        self.assertNotIn("STARTING_CREDITS", truncated["prompt"])
        for key in ("prefix", "suffix", "hidden", "public", "max_new_tokens", "definitions"):
            self.assertEqual(full[key], truncated[key])
            self.assertEqual(full[key], retrieved[key])

    def test_bounded_and_invalid(self):
        for edit in ["", "x; }", "x // test", "/* comment", "include!(x)", "#[test]", "x"*513]:
            self.assertFalse(valid_expression(edit))
        with self.assertRaises(TimeoutError):
            bounded([sys.executable, "-c", "import time; time.sleep(60)"], b"", 0.05)
        for result, status in [(TimeoutError(), "generator_timeout"),
                               ((1, b"", b""), "generator_error"),
                               ((0, b"{}\n", b""), "invalid_output")]:
            with self.subTest(status=status), patch(__package__ + ".harness.bounded",
                                                    side_effect=[result]):
                report = run(self.tasks[:1], self.codec, options(), None)
                self.assertEqual(report["summary"]["outcomes"], {status: 1})
                self.assertEqual(report["summary"]["first"]["hidden_pass"], 0)
        report = run(self.tasks, self.codec, options(context=2), None)
        self.assertEqual(report["summary"]["outcomes"], {"over_context": 5})

    def test_trusted_subprocess_smoke(self):
        report = run(self.tasks, self.codec, options(), Checker(False, 10))
        summary = report["summary"]
        self.assertEqual(summary["tasks"], 5)
        self.assertEqual(summary["attempts"], 9)
        self.assertEqual(summary["first"]["compiled"], 4)
        self.assertEqual(summary["first"]["hidden_pass"], 3)
        self.assertEqual(summary["after_repairs"]["compiled"], 5)
        self.assertEqual(summary["after_repairs"]["hidden_pass"], 4)
        self.assertEqual([a["status"] for a in report["tasks"][1]["attempts"]],
                         ["compile_failed", "public_failed", "passed"])
        self.assertNotIn("diagnostics", json.dumps(report))

    def test_repair_feedback_and_stop(self):
        task = self.tasks[1] | dict(hidden=[(12345, 0)])
        requests = []

        def scripted(command, data, timeout):
            request = json.loads(data)
            requests.append(self.codec.decode([i for i in request["prompt_ids"]
                                               if i in self.codec.pieces]))
            edit = ["x + n", "x + 1"][len(requests)-1]
            reply = dict(id=task["id"], version=1, generated_ids=self.codec.encode(edit.encode()))
            return 0, json.dumps(reply).encode() + b"\n", b""

        # The only edits in this test are the two trusted literals above.
        with patch(__package__ + ".harness.bounded", side_effect=scripted):
            record = evaluate(task, self.codec, options(mode="run"), Checker(False, 10))
        self.assertEqual(len(requests), 2)
        self.assertIn(b"E0425", requests[1])
        self.assertNotIn(b"12345", b"".join(requests))
        self.assertEqual(record["attempts"][-1]["status"], "hidden_failed")
        self.assertNotIn("12345", json.dumps(record))

    def test_smoke_cannot_be_redirected(self):
        output = b'{"version":1,"id":"double","generated_ids":[120]}\n'
        with patch(__package__ + ".harness.bounded", return_value=(0, output, b"")):
            with self.assertRaisesRegex(ValueError, "untrusted"):
                evaluate(self.tasks[0], self.codec, options(), object())


class HistoricalTest(unittest.TestCase):
    path = "crate/src/lib.rs"
    parent = "pub fn bits() -> u8 {\n    7\n}\n#[cfg(test)]\nmod tests { /* private */ }\n"

    def test_parent_only(self):
        task = extract(self.path, self.parent, self.parent.replace("7", "42"))
        self.assertEqual(task["answer"], "    42\n")
        self.assertEqual(task["prefix"], "pub fn bits() -> u8 {\n")
        self.assertEqual(task["suffix"], "}\n")
        self.assertNotIn("42", task["prompt"] + task["prefix"] + task["suffix"])
        for path, old, new in [("crate/src/test.rs", self.parent, self.parent.replace("7", "42")),
                               (self.path, self.parent, self.parent.replace("private", "fixed")),
                               (self.path, self.parent, self.parent.replace("7", "secret")),
                               (self.path, self.parent, self.parent)]:
            self.assertIsNone(extract(path, old, new))

    def test_pinned_history_and_split_deduplication(self):
        pins = json.loads(ROUTER_SPLIT.read_bytes())
        chain = [pins["dev_end"], *map(str, range(99)), pins["train_revision"]]
        with patch(__package__ + ".router.git", return_value="\n".join(chain).encode()):
            pairs = list(history(None, "dev"))
            self.assertEqual(len(pairs), 100)
            self.assertEqual(pairs[0][0], pins["train_revision"])
            with self.assertRaises(ValueError):
                history(None, "test")
        dev = dict(prefix="a", suffix="b", answer="z")
        with patch(__package__ + ".router.candidates", side_effect=[
            [dev], [dict(dev, prefix="b"), dict(dev, answer="y"), dict(dev, prefix="c", answer="x")]
        ]):
            self.assertEqual([t["answer"] for t in mine(None, "test", 5)], ["x"])

    def test_private_storage(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(ValueError):
                save(Path(root) / "dev.jsonl", [dict()])
            with patch(__package__ + ".router.private_path", side_effect=Path):
                path = Path(root) / "private.jsonl"
                save(path, [dict(kind="repository", split="test", version=1)])
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                with self.assertRaises(ValueError):
                    load(path, "dev")
                with self.assertRaises(FileExistsError):
                    save(path, [dict()])


if __name__ == "__main__":
    unittest.main()

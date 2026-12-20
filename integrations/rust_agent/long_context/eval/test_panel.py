import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ...contracts import MERGE_BASE, Tokenizer, digest
from . import CHOICES, BANDS, build, line
from .score import read_panel, run, score


def codec():
    # Small fixture with one token per option. No local corpus required.
    merges = []
    for field in (*CHOICES["field"], "//", "struct Entry", ": usize", "const CAP_", "fn read", "const BUFFER", "item"):
        left = ord(field[0])
        for char in field[1:]:
            pair = [left, ord(char)]
            if pair not in merges:
                merges.append(pair)
            left = MERGE_BASE + merges.index(pair)
    return Tokenizer(merges)


def fake(labels, choice):
    result = []
    for uid, label in labels.items():
        p = [-10.] * 4
        p[choice(label)] = -2.
        result.append(dict(version=1, id=uid, log_probs=p))
    return result


class PanelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name)
        cls.panel = root / "panel"
        tokenizer = root / "tokenizer.json"
        codec().save(tokenizer)
        build(tokenizer, cls.panel)
        cls.requests, cls.labels = read_panel(cls.panel, [2048, 4096, 8192])

    def test_offsets_and_counterfactuals(self):
        self.assertEqual(len(self.requests), 96)
        for i in range(0, 96, 2):
            a, b = self.requests[i:i + 2]
            changes = [j for j, (x, y) in enumerate(zip(a["prompt_ids"], b["prompt_ids"])) if x != y]
            la, lb = self.labels[a["id"]], self.labels[b["id"]]
            self.assertEqual(changes, [la["declaration_offset"]])
            self.assertNotEqual(la["target"], lb["target"])
            self.assertEqual(la["distance"] > 512, la["band"] == "far")

    def test_oracle_and_fixed_preference(self):
        for fn, expected, both in [(lambda l: l["target"], 1, 8), (lambda _: 0, .25, 0)]:
            metrics = score(self.labels, reversed(fake(self.labels, fn)))
            for result in metrics.values():
                for band in BANDS:
                    self.assertEqual(result["all"][band]["accuracy"], expected)
                    self.assertEqual(result["all"][band]["both_correct"], both)
        tied = fake(self.labels, lambda _: 0)
        for reply in tied:
            reply["log_probs"] = [-3.] * 4
        self.assertEqual(score(self.labels, tied)["2048"]["all"]["near"]["accuracy"], 0)

    def test_bad_replies(self):
        good = fake(self.labels, lambda _: 0)
        for replies in [good[:-1], good + good[:1], [dict(good[0], id="unknown")],
                        [dict(good[0], log_probs=[-1.] * 4), *good[1:]],
                        [dict(good[0], log_probs=[float("nan")] * 4), *good[1:]]]:
            with self.assertRaises(ValueError):
                score(self.labels, replies)

    def test_runner(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "model").mkdir()
            (root / "model/weights.f32").write_bytes(b"fixture")
            runner = root / "runner"
            runner.write_text('''#!/usr/bin/env python3
import json, sys
assert sys.argv[1] == "score-next"
for row in map(json.loads, sys.stdin):
    assert set(row) == {"version", "id", "prompt_ids", "candidate_ids"}
    assert len(row["prompt_ids"]) == 2047
    print(json.dumps({"version":1,"id":row["id"],"log_probs":[-2,-3,-4,-5]}))
''')
            runner.chmod(0o700)
            (root / "state.json").write_text(line(dict(
                sequence=2048, tokenizer_sha256=digest(self.panel / "tokenizer.json"))))
            dest = root / "metrics.json"
            with self.assertRaises(ValueError):
                run(self.panel, runner, root, dest, [4096])
            self.assertFalse(dest.exists())
            run(self.panel, runner, root, dest)
            metrics = json.loads(dest.read_text())["metrics"]
            self.assertEqual(list(metrics), ["2048"])
            self.assertEqual(metrics["2048"]["all"]["far"]["accuracy"], .25)
            with self.assertRaises(ValueError):
                run(self.panel, runner, root, dest)

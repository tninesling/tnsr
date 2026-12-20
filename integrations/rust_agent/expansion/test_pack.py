import unittest
from collections import Counter
from itertools import islice

from ..contracts import SPECIAL, Tokenizer
from ..evaluation.harness import render
from . import pack, reward


class PackTests(unittest.TestCase):
    def setUp(self):
        self.codec = Tokenizer([])
        self.row = dict(id="s", signature="fn f(x:i32) -> i32", family="toy",
                        answer="x + 1", prompt="Increment x.", checks=["secret"])
        self.seen = set()
        self.excluded = Counter()

    def process(self, row, forbidden=(set(), set())):
        return pack.process(row, self.codec, forbidden, self.seen, self.excluded)

    def test_only_body_and_eos_are_supervised(self):
        enc = self.process(self.row)
        target = [token for token, mask in zip(enc["tokens"][1:], enc["loss_mask"]) if mask]
        self.assertEqual(target, list(b"x + 1")+[SPECIAL["eos"]])
        self.assertNotIn("checks", pack.as_task(self.row))
        self.assertIsNone(self.process(dict(self.row, id="s2", answer="0")))
        self.assertEqual(self.excluded, {"duplicate_input": 1})

    def test_reject_overlong_retired_and_reserved(self):
        self.assertIsNone(self.process(dict(self.row, prompt="q"*513)))
        self.assertIsNone(self.process(dict(self.row, retired_family=True)))
        self.assertIsNone(self.process(self.row, (set(), {"x+1"})))
        self.assertEqual(self.excluded, {"length": 1, "retired_family": 1, "reserved_match": 1})
        with self.assertRaises(ValueError):
            self.process(dict(self.row, split="dev"))

    def test_replay_fills_partial_batches(self):
        for n in range(80000, 80016):
            sizes = pack.lengths(n, 5011173, 30)
            self.assertEqual((len(sizes)+n) % 16, 0)
            self.assertLess(max(sizes), 512)
            self.assertEqual(sum(sizes), round(5011173*3/7))

    def test_training_only_reward_requests(self):
        sample = list(islice(reward.tasks(), 20))
        self.assertEqual(len({t["family"] for t in sample}), 20)
        for task in sample:
            self.assertEqual(task["split"], "train")
            self.assertEqual(task["checks"], task["public"]+task["hidden"])
            self.assertGreater(len(set(y for _, y in task["hidden"])), 1)
            self.assertEqual(set(render(task, self.codec)), {
                "version", "id", "prompt_ids", "stop_ids", "max_new_tokens"})

    def test_bridge_uses_only_rollout_pairs(self):
        from .bridge import tasks as bridge
        pilot = list(pack.tasks("train"))
        reserved = {tuple(t["pair"]) for t in pilot[12*pack.TRAIN_PAIRS:]}
        rows = list(bridge())
        self.assertEqual(len(rows), 576)
        self.assertEqual({tuple(t["pair"]) for t in rows}, reserved)
        self.assertTrue(all(t["split"] == "train" for t in rows))
        for a,b in zip(rows[::2], rows[1::2], strict=True):
            self.assertEqual(a["prefix"], b["prefix"])
            self.assertNotEqual(a["hidden"], b["hidden"])

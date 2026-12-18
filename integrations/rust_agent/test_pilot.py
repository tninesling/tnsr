import json
import math
from pathlib import Path
import tempfile
import unittest

from . import baseline, overfit, qualify
from .contracts import ROUTER_SPLIT, Tokenizer, digest, validate_row


class PilotTests(unittest.TestCase):
    def test_counts_ignore_prompt_and_packing_boundaries(self):
        row = dict(tokens=[257, 261, 65, 262, 66, 263, 67, 258, 257, 68, 258, 256],
                   loss_mask=[0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0])
        self.assertEqual(list(baseline.observations(row)), [
            ("infill", 263, 67), ("infill", 67, 258),
            ("causal", 257, 68), ("causal", 68, 258)])

    def test_baseline_is_finite_with_unseen_context(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qualify.synthetic(root)
            scores = baseline.score(root)
            self.assertEqual(scores["train_targets"], 46)
            group = scores["validation"]["all"]
            self.assertEqual(group["targets"], 4)
            self.assertEqual(group, scores["validation"]["causal"])
            # Two unseen targets, ten occurrences of 41 and six training EOS targets.
            expected = math.log(46 + 0.1 * 512) - (2 * math.log(0.1) + math.log(10.1) + math.log(6.1)) / 4
            self.assertAlmostEqual(group["unigram"], expected)
            self.assertTrue(math.isfinite(group["bigram"]))

    def test_prefix_baselines_exclude_later_training_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qualify.synthetic(root)
            scores = baseline.score_prefixes(root, [46, 4, 4])
            self.assertEqual(list(scores), [4, 46])
            self.assertEqual(scores[46], baseline.score(root))
            # The first training example supervises 38, 41, 268 and EOS exactly once.
            expected = math.log(4 + 51.2) - (math.log(0.1) + math.log(1.1)) / 2
            self.assertAlmostEqual(scores[4]["validation"]["all"]["unigram"], expected)
            for invalid in ([], [0], [47]):
                with self.assertRaises(ValueError):
                    baseline.score_prefixes(root, invalid)

    def test_overfit_uses_one_training_answer_and_preserves_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            codec = Tokenizer([])
            codec.save(root / "tokenizer.json")
            doc = dict(source="router", sha256="example", split="train")
            row = dict(version=1, id="one", tokens=[257, 261, 65, 262, 66, 263, 67, 258],
                       loss_mask=[0, 0, 0, 0, 0, 1, 1], starts=[0], spans=[{"sha256":"example"}])
            (root / "train.jsonl").write_text(json.dumps(row)+"\n")
            (root / "provenance.jsonl").write_text(json.dumps(doc)+"\n")
            shard = dict(file="train.jsonl", split="train", sha256=digest(root / "train.jsonl"))
            manifest = dict(version=1, shards=[shard], sequence=7, vocab_size=codec.vocab_size,
                            tokenizer_sha256=digest(root / "tokenizer.json"),
                            provenance_sha256=digest(root / "provenance.jsonl"),
                            split_sha256=digest(ROUTER_SPLIT))
            (root / "dataset.json").write_text(json.dumps(manifest))
            out = root / "repeat"
            prompt, answer = overfit.prepare(root, out, "one", 3)
            self.assertEqual(prompt, row["tokens"][:6])
            self.assertEqual(answer, [67])
            rows = list(map(json.loads, (out / "train.jsonl").read_bytes().splitlines()))
            self.assertEqual(len({r["id"] for r in rows}), 3)
            self.assertEqual(sum(validate_row(r, 7, codec.vocab_size) for r in rows), 6)
            shard["split"] = "validation"
            (root / "dataset.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "training split"):
                overfit.select(root, "one")

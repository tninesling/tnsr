import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

from ..contracts import ROUTER_SPLIT, SPECIAL, Tokenizer, digest, validate_row
from .mix import BANK_ROW, BATCH, CROP, DOMAINS, SEED, SEQUENCE, prepare, replacements


class MixTests(unittest.TestCase):
    def test_token_schedule(self):
        for percent in (0, 10, 30):
            rng = Random(SEED)
            costs_rng = Random(42)
            replay = sft = error = 0
            for step in range(1, 1001):
                costs = [costs_rng.randrange(3, 36) for _ in range(BATCH)]
                chosen, error = replacements(costs, percent, error, rng)
                self.assertLess(len(chosen), BATCH)
                replay += len(chosen) * CROP
                sft += sum(n for i, n in enumerate(costs) if i not in chosen)
                self.assertEqual(error, percent * (sft + replay) - 100 * replay)
                if step in (100, 250, 500, 1000):
                    self.assertAlmostEqual(100 * replay / (sft + replay), percent, delta=1)

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.day = Path(folder.name)
        base = self.day / "sft-diverse"
        base.mkdir()
        codec = Tokenizer([])
        codec.save(base / "tokenizer.json")
        sha = digest(base / "tokenizer.json")
        shards = []
        for split, n in (("validation", 1), ("train", 100 * BATCH)):
            path = base / f"{split}.jsonl"
            with path.open("w") as f:
                for i in range(n):
                    row = dict(id=f"{split}-{i}", starts=[0], version=1,
                               tokens=[SPECIAL["bos"]] + [80] * CROP + [SPECIAL["eos"]],
                               loss_mask=[0] * 108 + [1] * 20)
                    f.write(json.dumps(row) + "\n")
            shards.append(dict(split=split, file=path.name, rows=n,
                               valid_tokens=n * 20, sha256=digest(path)))
        data = dict(version=1, sequence=SEQUENCE, rows_per_update=BATCH, shards=shards,
                    groups=["probe"], group_rows=1, vocab_size=codec.vocab_size,
                    tokenizer_sha256=sha, split_sha256=digest(ROUTER_SPLIT))
        (base / "dataset.json").write_text(json.dumps(data))
        bank = self.day / "bank"
        bank.mkdir()
        self.domains = dict.fromkeys(DOMAINS)
        for i, domain in enumerate(self.domains, 1):
            self.domains[domain] = i
            meta = dict(inputs=dict(tokenizer=sha), counts=dict(train=dict(rows=1)))
            (bank / f"{domain}.json").write_text(json.dumps(meta))
            span = [i] * 192 + [SPECIAL["pad"]] * (1020 - 192)
            (bank / f"{domain}-train.bin").write_bytes(BANK_ROW.pack(192, 1, *span))

    def test_matched_rows_and_stats(self):
        base = self.day / "sft-diverse"
        for pct in (0, 10, 30):
            out = self.day / str(pct)
            data = prepare(self.day, out, 100, pct)
            self.assertEqual(data, prepare(self.day, self.day / f"again-{pct}", 100, pct))
            self.assertEqual(data["groups"], ["probe"])
            self.assertEqual(data["group_rows"], 1)
            for name in ("tokenizer.json", "validation.jsonl"):
                self.assertEqual((out / name).read_bytes(), (base / name).read_bytes())
            actual = (out / "train.jsonl").read_bytes().splitlines()
            expected = (base / "train.jsonl").read_bytes().splitlines()
            self.assertEqual(len(actual), 100 * BATCH)
            replay = dict.fromkeys(self.domains, 0)
            total = 0
            for line, original in zip(actual, expected, strict=True):
                row = json.loads(line)
                total += validate_row(row, SEQUENCE, data["vocab_size"])
                if line != original:
                    domain = row["id"].split("-")[2]
                    self.assertEqual(row["tokens"][1:-1], [self.domains[domain]] * CROP)
                    self.assertEqual(row["loss_mask"], [1] * CROP + [0])
                    replay[domain] += CROP
            self.assertEqual(data["replay"]["domain_targets"], replay)
            self.assertEqual(total, data["shards"][1]["valid_tokens"])
            self.assertAlmostEqual(100 * sum(replay.values()) / total, pct, delta=1)
            for domain, targets in replay.items():
                share = DOMAINS.count(domain) / len(DOMAINS)
                self.assertAlmostEqual(targets, sum(replay.values()) * share, delta=CROP)

    def test_bad_bank_not_used_by_control(self):
        (self.day / "bank/english-train.bin").write_bytes(b"bad")
        prepare(self.day, self.day / "control", 10, 0)
        output = self.day / "mixed"
        with self.assertRaisesRegex(ValueError, "bad english bank"):
            prepare(self.day, output, 10, 30)
        self.assertFalse(output.exists())

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ...contracts import ROUTER_SPLIT, SPECIAL, Tokenizer, digest, validate_row
from . import dump, pack


def record(text, split="train", **metadata):
    return dict(text=text, split=split, sha256=sha256(text.encode()).hexdigest(),
                family=metadata.pop("family", split), path="src/lib.rs", **metadata)


class PackingTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.codec = Tokenizer([])
        self.tokenizer = self.root / "tokenizer.json"
        self.codec.save(self.tokenizer)
        self.source = self.root / "train.jsonl"
        self.valid = self.root / "validation.jsonl"
        self.output = self.root / "out"
        self.valid.write_text(dump(record("v" * 8191, "validation")))

    def run_pack(self, docs, lengths=(2048,), policy=None):
        self.source.write_text("".join(dump(doc) for doc in docs))
        return pack([self.source, self.valid], self.tokenizer, self.output, lengths, policy=policy)

    def test_contiguous_windows_exact_boundaries_and_reproducibility(self):
        text = "".join(chr(97 + i) * 2047 for i in range(4))
        docs = [record(text), record(text), record("v" * 8191), record("short file")]
        report, = self.run_pack(docs)
        root = self.output / "2048"
        self.assertEqual(report["tokenizer_sha256"], digest(self.tokenizer))
        self.assertEqual(report["provenance_sha256"], digest(root / "provenance.jsonl"))
        self.assertEqual(report["exclusions"]["train_duplicate_documents"], 1)
        self.assertEqual(report["exclusions"]["validation_overlap_documents"], 1)
        self.assertEqual(report["rows_per_update"], 4)
        rows = [json.loads(r) for r in (root / "train.jsonl").read_text().splitlines()]
        infos = {d["id"]: d for d in map(json.loads, (root / "provenance.jsonl").read_text().splitlines())}
        self.assertEqual(len(rows), 4)
        self.assertEqual(sum(sum(r["loss_mask"]) for r in rows), len(text) + 1)
        for row in rows:
            info = infos[row["id"]]
            validate_row(row, 2048, self.codec.vocab_size)
            self.assertEqual(row["starts"], [0])
            self.assertEqual(row["tokens"][0], SPECIAL["bos"])
            self.assertEqual(row["tokens"][-1], SPECIAL["eos"])
            self.assertEqual(row["loss_mask"][-1], int(info["token_end"] == len(text)))
            self.assertEqual(self.codec.decode(row["tokens"][1:-1]),
                             text[info["token_start"]:info["token_end"]].encode())
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.run_pack(docs)
        self.output = self.root / "repeated"
        self.assertEqual(self.run_pack(docs), [report])

    def test_tail_and_alignment_accounting_and_curated_examples(self):
        docs = [record(c * 2050) for c in "abcde"]
        report, = self.run_pack(docs)
        self.assertEqual(report["exclusions"]["train_tail_tokens"], 15)
        self.assertEqual(report["exclusions"]["train_alignment_dropped_rows"], 1)
        self.assertEqual(report["shards"][1]["valid_tokens"], 4 * 2047)
        self.output = self.root / "curated"
        report, = self.run_pack([record("x" * 7600, sequence=8192)], (8192,))
        row = json.loads((self.output / "8192" / "train.jsonl").read_text())
        self.assertEqual(report["shards"][1]["valid_tokens"], 7601)
        self.assertEqual(row["tokens"][7601:7603], [SPECIAL["eos"], SPECIAL["pad"]])
        self.assertEqual(row["loss_mask"][7600:7602], [1, 0])

    def test_validation_excerpts_are_reserved_even_for_short_sources(self):
        shared = "\n".join(f"fn long_name_{i}(a: i32) -> i32 {{ a + {i} }}" for i in range(8))
        with self.valid.open("a") as f:
            f.write(dump(record(shared, "validation")))
        leaked = record("train\n" + shared.replace(" ", "  ") + "\n" + "x" * 9000)
        with self.assertRaisesRegex(ValueError, "insufficient train"):
            self.run_pack([leaked], (8192,))
        self.assertFalse(self.output.exists())

    def test_invalid_inputs_never_publish_partial_datasets(self):
        bad_sha = record("x")
        bad_sha["sha256"] = "wrong"
        for doc, message in [
            (bad_sha, "SHA-256"),
            (record("y", "test"), "invalid split"),
            (record("y", family="Validation/"), "spans splits"),
            (record("x", day_exact_split="validation"), "earlier split"),
            (record("x", family="github.com/apollographql/router"), "pinned Router"),
            (record("x" * 2048, sequence=2048), "outside length"),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.run_pack([doc])
            self.assertFalse(self.output.exists())
        with self.assertRaisesRegex(ValueError, "insufficient train"):
            self.run_pack([record(c * 2047) for c in "abcd"], (2048, 4096))
        self.assertFalse(self.output.exists())

    def test_retired_apollo_holdout_requires_v2_policy(self):
        family = "github.com/apollographql/apollo-rs"
        doc = record("q" * 8191, family=family, day_exact_split="validation", retired_holdout=True)
        with self.assertRaisesRegex(ValueError, "earlier split"):
            self.run_pack([doc], (8192,))
        policy = self.root / "policy.json"
        policy.write_text(dump(dict(version=2, retired=[family], held=["validation", "held"],
                                    router_split=digest(ROUTER_SPLIT))))
        with self.assertRaisesRegex(ValueError, "held family"):
            self.run_pack([record("x", family="held")], policy=policy)
        report, = self.run_pack([doc], (8192,), policy)
        self.assertEqual(report["policy_sha256"], digest(policy))


if __name__ == "__main__":
    unittest.main()

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ..contracts import ROUTER_SPLIT, SPECIAL, Tokenizer, digest, validate_row
from ..evaluation.harness import render
from .pack import BATCH, MAX_NEW_TOKENS, SEQUENCE, encode, prepare


def task(split, i):
    return dict(version=1, id=f"{split}-{i}", split=split, kind="long", family="linear",
                name="solve", pair=i, checks=[["3", 3 + i]], max_new_tokens=320,
                prompt=f"Add {i} to the input. Return the complete body.",
                prefix="const fn solve(x: i32) -> i32 {\n", suffix="\n}",
                answer=f"    // Shift x by the requested amount.\n    x + {i}")


class PackTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.out = self.root / "packed"
        self.tokenizer = self.root / "codec.json"
        self.codec = Tokenizer([[32, 32]])
        self.codec.save(self.tokenizer)
        self.info = dict(version=1, sequence=512, tokenizer_sha256=digest(self.tokenizer),
                         test=dict(tasks=99, sha256="unused"))
        self.save("train", [task("train", i) for i in range(BATCH)])
        self.save("dev", [task("dev", i + BATCH) for i in range(2)])

    def save(self, split, rows):
        path = self.root / f"{split}.jsonl"
        path.write_text("".join(json.dumps(t) + "\n" for t in rows))
        self.info[split] = dict(tasks=len(rows), sha256=digest(path))
        (self.root / "verified.json").write_text(json.dumps(self.info))

    def test_train_and_dev_only(self):
        data = prepare(self.root, self.tokenizer, self.out)
        self.assertEqual(data, json.loads((self.out / "dataset.json").read_bytes()))
        self.assertEqual(data["steps"], 1)
        self.assertEqual(data["rows_per_update"], 16)
        self.assertEqual(data["groups"], ["dev"])
        self.assertEqual(data["group_rows"], 2)
        self.assertEqual(data["sequence"], 512)
        self.assertEqual(data["split_sha256"], digest(ROUTER_SPLIT))
        self.assertEqual(data["tokenizer_sha256"], digest(self.out / "tokenizer.json"))
        self.assertEqual({p.name for p in self.out.iterdir()},
                         {"dataset.json", "tokenizer.json", "train.jsonl", "validation.jsonl"})
        for split, entry in zip(("dev", "train"), data["shards"], strict=True):
            path = self.out / entry["file"]
            self.assertEqual(entry["sha256"], digest(path))
            self.assertEqual(entry["source_sha256"], self.info[split]["sha256"])
            rows = [json.loads(line) for line in path.read_bytes().splitlines()]
            tasks = [json.loads(line) for line in (self.root / f"{split}.jsonl").read_bytes().splitlines()]
            self.assertEqual(entry["rows"], len(rows))
            valid = 0
            lengths = []
            for row, source in zip(rows, tasks, strict=True):
                self.assertEqual(row["id"], source["id"])
                head = render(source, self.codec)["prompt_ids"]
                self.assertEqual(row["tokens"][:len(head)], head)
                scored = [t for t, m in zip(row["tokens"][1:], row["loss_mask"], strict=True) if m]
                self.assertEqual(scored[-1], SPECIAL["eos"])
                self.assertEqual(self.codec.decode(scored[:-1]).decode(), source["answer"])
                lengths.append(len(head) + len(scored) - 1)
                valid += validate_row(row, 512, data["vocab_size"])
            self.assertEqual(valid, entry["valid_tokens"])
            self.assertEqual(entry["targets"], {"linear": valid})
            self.assertEqual(entry["lengths"]["prompt_plus_answer"]["max"], max(lengths))

    def test_exact_budgets_and_overflow(self):
        codec = Tokenizer([])
        example = task("train", 1)
        head = len(render(example, codec)["prompt_ids"])
        example["prompt"] += "x" * (SEQUENCE - MAX_NEW_TOKENS - head)
        example["answer"] = example["answer"].ljust(MAX_NEW_TOKENS - 1)
        row, prompt, valid = encode(codec, example, "train")
        self.assertEqual((prompt, valid), (192, 320))
        self.assertEqual(row["loss_mask"], [0] * 191 + [1] * 320 + [0])
        for key in ("answer", "prompt"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "exceeds budget"):
                encode(codec, dict(example, **{key: example[key] + "x"}), "train")

    def test_bad_banks_never_publish(self):
        for pattern, rows in (
            ("complete batches", [task("train", 0)]),
            ("duplicate task ID", [task("train", 1)] * BATCH),
            ("incompatible task", [task("test", i) for i in range(BATCH)]),
        ):
            with self.subTest(pattern=pattern):
                self.save("train", rows)
                with self.assertRaisesRegex(ValueError, pattern):
                    prepare(self.root, self.tokenizer, self.out)
                self.assertFalse(self.out.exists())

    def test_changed_inputs_fail(self):
        (self.root / "dev.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "bank changed"):
            prepare(self.root, self.tokenizer, self.out)
        Tokenizer([]).save(self.tokenizer)
        with self.assertRaisesRegex(ValueError, "tokenizer mismatch"):
            prepare(self.root, self.tokenizer, self.out)
        self.assertFalse(self.out.exists())

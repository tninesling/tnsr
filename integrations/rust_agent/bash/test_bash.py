import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ..contracts import SPECIAL, Tokenizer
from .pack import command_row
from .verify import verify_pair, write_fixture


class TestBash(unittest.TestCase):
    def test_mask(self):
        sample = dict(id="case", prompt="Print the file.", answer="cat file")
        codec = Tokenizer([])
        row = command_row(sample, codec, 64)
        scored = [i for i, weight in zip(row["tokens"][1:], row["loss_mask"]) if weight]
        self.assertEqual(scored, list(b"cat file") + [SPECIAL["eos"]])
        self.assertEqual(row["tokens"][2 + len(sample["prompt"]):4 + len(sample["prompt"])],
                         [SPECIAL["assistant"], SPECIAL["tool_call"]])
        with self.assertRaises(ValueError):
            command_row(sample, codec, 8)

    def test_path_bounds(self):
        with TemporaryDirectory() as tmp:
            for name in ("../x", "/outside", "x/../y", "./bad", "foo//bar"):
                with self.assertRaises(ValueError):
                    write_fixture(Path(tmp), {name: "body"})
            write_fixture(Path(tmp), {"spaces in/name": "data"})

    @patch("integrations.rust_agent.bash.verify.execute", return_value=b"first")
    def test_fixed_output_fails(self, execute):
        row = dict(id="1", answer="echo first", stdout="first", files={"x": "first"})
        hidden = dict(id="1", stdout="second", files={"x": "second"})
        with self.assertRaises(ValueError):
            verify_pair((row, hidden))
        self.assertEqual(execute.call_count, 2)

    def test_partition(self):
        from .pack import partition
        samples = [dict(id=str(i), family="f", task="t", split="train") for i in range(96)]
        demos, rewards = partition(samples)
        self.assertEqual((len(demos), len(rewards)), (80, 16))
        self.assertFalse({x["id"] for x in demos} & set(rewards))
        self.assertEqual(partition(list(reversed(samples)))[1], rewards)
        with self.assertRaises(ValueError):
            partition([dict(r, split="dev") for r in samples])

    def test_paragraphs(self):
        from .prose import segments
        codec = Tokenizer([])
        parts = list(segments("abc\n\ndef\n\nghi", codec, 8))
        self.assertEqual([codec.decode(v) for v in parts], [b"abc\n\ndef", b"ghi"])
        with self.assertRaises(ValueError):
            list(segments("x" * 9, codec, 8))

import json
import unittest
from pathlib import Path

from .contracts import SPECIAL, Tokenizer, validate_row


class Interfaces(unittest.TestCase):
    def test_codec(self):
        codec = Tokenizer([[97, 97], [268, 97], [269, 98]])
        self.assertEqual(codec.encode(b"aaaa"), [268, 268])
        self.assertEqual(codec.encode(b"aaab"), [270])
        raw = bytes(range(256)) + b"<bos>\x00aaab"
        self.assertEqual(codec.decode(codec.encode(raw)), raw)
        for pair in [[97, 268], [SPECIAL["pad"], 2]]:
            with self.assertRaises(ValueError):
                Tokenizer([pair])

    def test_shared_fixtures(self):
        fixtures = Path(__file__).parent / "fixtures"
        codec = Tokenizer.load(fixtures / "tokenizer.json")
        self.assertEqual(codec.encode(b"fn"), [268])
        rows = (fixtures / "rows.jsonl").read_bytes().splitlines()
        for line in rows:
            self.assertEqual(validate_row(json.loads(line), 8, codec.vocab_size), 4)
        row = json.loads(rows[1])
        row["loss_mask"][2] = 1
        with self.assertRaises(ValueError):
            validate_row(row, 8, codec.vocab_size)

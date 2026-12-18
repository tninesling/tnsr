"""Optional tests for the day data pipeline, with local preprocessing dependencies."""
import importlib.util
from random import Random
import unittest

from ..contracts import MAX_VOCAB, SPECIAL, Tokenizer, validate_row


@unittest.skipUnless(all(importlib.util.find_spec(lib) for lib in ("numpy","tokenizers","pyarrow")),
                     "day preprocessing dependencies unavailable")
class DayTest(unittest.TestCase):
    def test_native(self):
        from .codec import encoder, encoded
        codec = Tokenizer([[32, 97], [268, 98], [255, 0], [97, 97]])
        data = [bytes(range(256)), b" abaaaaaa\xff\x00", "🦀".encode()]
        for i, ids in encoded(encoder(codec), enumerate(data)):
            self.assertEqual(ids, codec.encode(data[i]))
            self.assertEqual(data[i], codec.decode(ids))

    def test_mask(self):
        from .bank import spans
        from .dataset import row
        fragments = list(spans([42]*1500))
        self.assertEqual([c for _, c in fragments], [0,1])
        for ids, complete in fragments:
            causal = row("test", ids, complete, False, Random(0))
            self.assertEqual(validate_row(causal, 1024, MAX_VOCAB), len(ids)+complete)
            infill = row("test", ids, complete, True, Random(0))
            n = validate_row(infill, 1024, MAX_VOCAB)
            start = infill["tokens"].index(SPECIAL["fim_middle"])
            self.assertEqual(infill["loss_mask"].index(1), start)
            self.assertEqual(infill["tokens"][start+n], SPECIAL["eos"])

    def test_licenses(self):
        from .sources import LICENSE
        self.assertTrue(LICENSE.fullmatch("https://creativecommons.org/licenses/by/4.0/"))
        self.assertFalse(LICENSE.fullmatch("https://creativecommons.org/licenses/by-nc/4.0/"))
        self.assertFalse(LICENSE.fullmatch("http://arxiv.org/licenses/nonexclusive-distrib/1.0/"))

    def test_tree_holdouts(self):
        from .trees import generate, OLD
        groups = {s:{task["tree"] for task in rows} for s,rows in generate().items()}
        forbidden = {kind+ops for kind,ops in OLD.items()}
        for name, trees in groups.items():
            self.assertTrue(trees.isdisjoint(forbidden))
            for other in groups:
                if name!=other:
                    self.assertTrue(trees.isdisjoint(groups[other]))

    def test_number_probe_is_balanced(self):
        from .language import prompts
        rows = list(prompts())
        self.assertEqual(len({r["text"] for r in rows}), 96)
        for group in ("simple","distractor"):
            for number in (0,1):
                self.assertEqual(sum(r["number"]==number and r["group"]==group for r in rows), 24)

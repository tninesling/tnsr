import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ...contracts import Tokenizer
from . import dump, pack
from .test_packing import record


class ProgressiveTests(unittest.TestCase):
    def test_unique_sources_and_link_priority(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tokenizer, data = root / 'tokenizer.json', root / 'source.jsonl'
            Tokenizer([]).save(tokenizer)
            docs = [record('v' * 8191, 'validation')]
            docs += [record(x * 2047) for x in 'abcd']
            docs += [record(x * 4095) for x in 'ef']
            docs += [record('g' * 8191), record('h' * 8191)]
            pair = record('j' * 7200, sequence=8192, sources=[{'sha256': docs[-1]['sha256']},
                                                              {'sha256': '0' * 64}])
            data.write_text(''.join(map(dump, docs + [pair])))
            out = root / 'packs'
            manifests = pack([data], tokenizer, out, progressive=True)
            self.assertEqual([m['shards'][1]['rows'] for m in manifests], [4, 2, 2])
            ids = set()
            for n in (2048, 4096, 8192):
                meta = (out / str(n) / 'provenance.jsonl').read_text().splitlines()
                train = [row for row in map(json.loads, meta) if row['split'] == 'train']
                sources = {row['source_sha256'] for row in train}
                self.assertTrue(ids.isdisjoint(sources))
                ids.update(sources)
            self.assertNotIn(docs[-1]['sha256'], ids)
            self.assertIn(pair['sha256'], ids)
            self.assertTrue(any('sources' in row for row in train))
            data.write_text(''.join(map(dump, docs + [pair, pair])))
            with self.assertRaisesRegex(ValueError, 'reuse a file'):
                pack([data], tokenizer, root / 'bad', progressive=True)

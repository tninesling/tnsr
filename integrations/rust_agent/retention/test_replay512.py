"""Check replay quotas and deterministic 512-token interleaving without a CUDA device."""
from collections import Counter
import importlib.util
from unittest import TestCase, mock

from ..contracts import MAX_VOCAB, validate_row


@mock.patch("integrations.rust_agent.retention.replay512.cycle")
def assemble(tasks, lengths, cycle):
    from .replay512 import interleave
    def fake(*args):
        while True:
            yield [42]*1020, False
    cycle.side_effect = fake
    return list(interleave(None, tasks, lengths))


class QuotaTest(TestCase):
    def test_matched_replay_targets(self):
        if not all(importlib.util.find_spec(p) for p in ("numpy", "pyarrow", "tokenizers")):
            self.skipTest("day preprocessing dependencies unavailable")
        from .replay512 import allocation
        for pct in (10, 30):
            lengths = allocation(219495,pct)
            self.assertEqual(len(lengths)%16,0)
            self.assertLessEqual(max(lengths),511)
            self.assertAlmostEqual(sum(lengths)/(219495+sum(lengths)),pct/100,places=5)
            tasks = list(range(2048))
            rows = assemble(tasks,lengths)
            self.assertEqual([v for k,v in rows if k=="functions"], tasks)
            groups = Counter(k for k,v in rows if k!="functions")
            self.assertEqual(set(groups),{"english","school","papers","rust"})
            counts = [validate_row(v,512,MAX_VOCAB) for k,v in rows if k!="functions"]
            self.assertEqual(counts,lengths)

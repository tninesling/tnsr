"""Device-free checks for Qwen benchmark records and optional logit dumps."""
import contextlib
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

from summarize_qwen import compare, drift, scores


class LogitsTest(unittest.TestCase):
    def test_softmax_is_shift_invariant(self):
        result = drift([1000., 1001.], [-1001., -1000.])
        self.assertEqual(result["kl_nats"], 0.)
        self.assertEqual(result["max_abs"], 2001.)
        self.assertEqual(result["rmse"], 2001.)
        self.assertAlmostEqual(drift([0., 0.], [0., math.log(3)])["kl_nats"],
                               math.log(4 / 3) / 2)

    def test_compare_checks_hash_and_ignores_padded_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            logs, dumps = [], []
            for i in (0, 1):
                logs.append(Path(folder) / f"{i}.jsonl")
                dumps.append(Path(folder) / f"{i}.f32")
                raw = struct.pack("<3f", 1., 2., i * 100.)
                dumps[-1].write_bytes(raw)
                header = dict(engine="tnsr", model_sha256="model", trace_sha256="trace",
                              context=64, device="cuda", warmup_tokens=32, trials=1,
                              tokens=2, load_ms=3, vocab=2, bf16_prefill=bool(i))
                run = dict(trial=1, prompt_tokens=32, generated=[1, 0], prefill_ms=1.,
                           decode_ms=1., ttft_ms=1., total_ms=2., logits_sha256=sha256(raw).hexdigest())
                logs[-1].write_text(json.dumps(header) + "\n" + json.dumps(run) + "\n")
            output = StringIO()
            with contextlib.redirect_stdout(output):
                compare(logs, dumps)
            result = json.loads(output.getvalue().splitlines()[-1])
            self.assertTrue(result["bf16_prefill"])
            self.assertEqual(result["logits_matches"], 0)
            self.assertEqual(result["prompt_logit_drift"]["rmse"], 0.)
            with self.assertRaisesRegex(ValueError, "do not match"):
                scores(dumps[0], header, run)
            with self.assertRaisesRegex(ValueError, "one logits file"):
                compare(logs, dumps[:1])


if __name__ == "__main__":
    unittest.main()

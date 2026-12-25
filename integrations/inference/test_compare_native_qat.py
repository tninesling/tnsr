import json
from pathlib import Path
import tempfile
import unittest

from compare_native_qat import compare, sample


class ComparisonTest(unittest.TestCase):
    def test_sample_respects_masks_boundaries_and_source_documents(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for split in ("train", "validation"):
                row = dict(tokens=[1] * 33 + [2] * 33 + [3] * 33,
                           starts=[0, 33, 66],
                           spans=[dict(sha256=doc) for doc in ("masked", "shared", split)],
                           loss_mask=[0] * 33 + [1] * 65)
                (root / f"{split}.jsonl").write_text(json.dumps(row) + "\n")
            # Restrict validation to the shared document. Training must then
            # select its unique document even though the shared one is valid.
            row["loss_mask"][-1] = 0
            (root / "validation.jsonl").write_text(json.dumps(row) + "\n")
            dest = root / "windows"
            sample(root, dest, 1, 1)
            self.assertEqual(json.loads((dest / "validation.json").read_text()), [[2] * 33])
            self.assertEqual(json.loads((dest / "train.json").read_text()), [[3] * 33])
            with self.assertRaises(ValueError):
                sample(root, root / "short", 2, 1)

    def test_compare_requires_paired_scores_and_matching_policy(self):
        dense = dict(rows=2, targets=64, data_sha256="dataset", policy="mixed",
                     row_loss_nats=[3., 2.], loss_nats=2.5)
        qat = dict(dense, row_loss_nats=[2., 1.], loss_nats=1.5)
        result = compare(dense, qat)
        self.assertEqual(result["qat_lower_loss_rows"], 2)
        self.assertEqual(result["paired_bootstrap_95_nats"], [-1., -1.])
        for change in [dict(policy="dense"), dict(data_sha256="other"),
                       dict(row_loss_nats=[2.]), dict(loss_nats=5.)]:
            with self.assertRaises(ValueError):
                compare(dense, dict(qat, **change))

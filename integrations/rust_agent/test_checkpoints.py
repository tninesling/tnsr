"""No GPU or external model required for study reader verification."""
import json
from pathlib import Path
import tempfile
import unittest

from .checkpoints import model_digest, model_layout, parts
from .contracts import digest


def checkpoint(root):
    (root / "config.json").write_text('{"layers": 1}')
    (root / "state.json").write_text('{"step": 7}')
    descriptor = dict(schema="tnsr.safetensors.v1", application="rust-lm", kind="training")
    for kind, names in (("model", ["x"]), ("optimizer", ["first.x", "second.x"])):
        header = json.dumps({name: dict(dtype="F32", shape=[2], data_offsets=[8*i, 8*i+8])
                             for i, name in enumerate(names)}).encode()
        header += b" " * (-len(header) % 8)
        (root / (kind + ".safetensors")).write_bytes(
            len(header).to_bytes(8, "little") + header + bytes(8 * len(names)))
        descriptor[kind] = dict(groups=dict.fromkeys(names, "train"))
    descriptor["files"] = {p.name: dict(length=p.stat().st_size, sha256=digest(p))
                           for p in root.iterdir()}
    path = root / "checkpoint.json"
    path.write_text(json.dumps(descriptor))
    (root / "checkpoint.sha256").write_text(digest(path))


class StudyCheckpointTests(unittest.TestCase):
    def test_layout_and_model_digests(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        checkpoint(root)
        self.assertEqual(model_digest(root), digest(root / "model.safetensors"))
        self.assertEqual(model_layout(root)["config"]["layers"], 1)
        optimizer = parts(root, training=True)["optimizer"]
        self.assertEqual(optimizer["config"]["step"], 7)
        self.assertEqual([t["offset"] for t in optimizer["tensors"]], [0, 2])
        (root / "optimizer.safetensors").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checksum"):
            model_digest(root)

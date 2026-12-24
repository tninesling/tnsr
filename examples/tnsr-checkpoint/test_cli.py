"""After cargo build --locked --example tnsr-checkpoint, run this file with Python."""
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

CLI = Path(__file__).resolve().parents[2] / "target/debug/examples/tnsr-checkpoint"


def fixture(path, value):
    path.mkdir()
    manifest = dict(version=1, dtype="f32-le", data_file="weights.f32", config={},
                    tensors=[dict(name="x", shape=[1], offset=0, count=1, group="train")])
    (path / "manifest.json").write_text(json.dumps(manifest))
    (path / "weights.f32").write_bytes(struct.pack("<f", value))


class ConverterTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.root / "source"
        self.target = self.root / "nested/new"
        fixture(self.source, -0.0)

    def run_cli(self, *args, ok=True):
        p = subprocess.run([CLI, *args], capture_output=True, text=True, timeout=20)
        self.assertEqual(p.returncode == 0, ok, p.stdout + p.stderr)
        return json.loads(p.stdout) if ok else p.stderr

    def convert(self, *flags, ok=True):
        return self.run_cli("convert", "--from", self.source, "--to", self.target, *flags, ok=ok)

    def test_space_projection_and_verified_idempotence(self):
        plan = self.convert("--dry-run")
        self.assertEqual(plan["tensor_bytes"], 4)
        self.assertGreater(plan["required_bytes"], 4)
        self.assertGreaterEqual(plan["available_bytes"], plan["required_bytes"])
        self.assertFalse(self.target.parent.exists())
        result = self.convert()
        before = {p.name: p.stat().st_mtime_ns for p in self.target.iterdir()}
        plan = self.convert("--dry-run")
        self.assertEqual(plan["required_bytes"], 0)
        self.assertEqual(plan["verified_identity"], result["identity"])
        self.assertEqual(self.convert()["identity"], result["identity"])
        self.assertEqual(before, {p.name: p.stat().st_mtime_ns for p in self.target.iterdir()})
        self.source = self.root / "different"
        fixture(self.source, 0.0)
        self.assertIn("tensor mismatch", self.convert("--dry-run", ok=False))
        self.convert(ok=False)
        self.assertEqual(before, {p.name: p.stat().st_mtime_ns for p in self.target.iterdir()})

    def test_rejects_links_and_overlap(self):
        original = self.target
        self.target = self.source / "subdirectory"
        self.convert("--dry-run", ok=False)
        self.target = self.root / "dangling"
        self.target.symlink_to(original)
        self.convert("--dry-run", ok=False)
        self.target = original
        alias = self.root / "alias"
        alias.symlink_to(self.source)
        self.run_cli("convert", "--from", alias, "--to", original, ok=False)
        weights = self.source / "weights.f32"
        weights.rename(self.root / "data")
        weights.symlink_to(self.root / "data")
        self.convert(ok=False)
        self.assertFalse(original.parent.exists())

    def test_rejects_orphan_model_and_nested_native_marker(self):
        parent = self.root / "owner"
        parent.mkdir()
        (parent / "state.json").write_text("{}")
        self.source = self.source.rename(parent / "model")
        self.assertIn("whole checkpoint", self.convert("--dry-run", ok=False))
        (self.source / "checkpoint.json").write_text("{}")
        self.source = parent
        self.assertIn("mixed archive", self.convert("--dry-run", ok=False))

    def test_rejects_mixed_partial_and_duplicate_metadata(self):
        for name in ["config.json", "checkpoint.json", "state.json", "grpo.json"]:
            with self.subTest(name=name):
                path = self.source / name
                path.write_text("{}")
                self.convert("--dry-run", ok=False)
                path.unlink()
        path = self.source / "manifest.json"
        path.write_text(path.read_text().replace('"config": {}', '"config": {"x":1,"x":2}'))
        self.assertIn("duplicate key", self.convert("--dry-run", ok=False))
        self.assertFalse(self.target.parent.exists())


if __name__ == "__main__":
    unittest.main()

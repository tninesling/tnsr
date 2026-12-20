"""Offline fixtures for the long-context source collector."""
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest

from .collect import candidates, clean_path, signature


def rust_text():
    return "".join(f"pub fn select_{i}(x: usize) -> usize {{ x + {i} }}\n"
                   for i in range(180)).encode()


class SourceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bank = self.root / "runs/rust-day/rust.jsonl"
        self.bank.parent.mkdir(parents=True)
        self.bank.write_text("")
        self.archive = self.root / "apollo-deps/deps/crates/widget-1.crate"
        self.archive.parent.mkdir(parents=True)
        self.raw = rust_text()
        self.key = sha256(self.raw).hexdigest()
        self.family = "github.com/test/mock"
        self.held = set()
        self.answers = set()
        self.names = set()
        self.build()

    def build(self, license_id="MIT"):
        meta = (f'[package]\nname="widget"\nversion="1"\nlicense="{license_id}"\n'
                f'repository="https://{self.family}"\n').encode()
        with tarfile.open(self.archive, "w:gz") as archive:
            for path, data in [("Cargo.toml", meta), ("src/lib.rs", self.raw),
                               ("src/zz.rs", b"\n" + self.raw), ("benches/b.rs", self.raw),
                               ("src/secret.rs", self.raw + b'const TOKEN: &str = "ghp_012345678901234567890123";'),
                               ("src/auto.rs", b"// @generated\n" + self.raw)]:
                item = tarfile.TarInfo("widget-1/" + path)
                item.size = len(data)
                archive.addfile(item, io.BytesIO(data))
        self.package = dict(name="widget", revision="1", checksum=sha256(self.archive.read_bytes()).hexdigest(),
                            depth=1, origin="apollo", lock_repo="router", lock_revision="a" * 40,
                            lock_sha256="b" * 64, skip=None)

    def scan(self):
        stats = {k: Counter() for k in ("excluded_files", "excluded_packages", "scanned_archives")}
        previous = {self.key: {"foundation"}}
        args = ([self.package], self.held, self.names, set(), self.answers, previous, {})
        return list(candidates(self.root, args, stats)), stats

    def test_paths(self):
        for rel in ["tests/test.rs", "src/snapshots/a.rs", "src/benchmark/b.rs", "src/foo_test.rs"]:
            self.assertFalse(clean_path("widget-1/" + rel, "widget-1"))
        for path in ["widget-1/src/../x.rs", "/tmp/no.rs", "other/src/x.rs"]:
            with self.assertRaises(ValueError):
                clean_path(path, "widget-1")

    def test_provenance_and_filters(self):
        documents, stats = self.scan()
        self.assertEqual(len(documents), 1)
        row, raw = documents[0]
        self.assertEqual(row["text"].encode(), raw)
        self.assertEqual(row["sha256"], sha256(raw).hexdigest())
        self.assertEqual(row["archive_sha256"], self.package["checksum"])
        self.assertEqual(row["lock_revision"], self.package["lock_revision"])
        self.assertEqual(row["split"], "train")
        self.assertEqual(row["prior_banks"], ["foundation"])
        self.assertEqual(row["permitted_use"], "local-training")
        self.assertEqual(stats["excluded_files"], dict(duplicate=1, outside_production_src=1,
                                                      possible_secret_or_private_value=1,
                                                      generated_or_vendored=1))

    def test_held_names_families_and_dev_answers(self):
        self.held.add(self.family)
        self.assertFalse(self.scan()[0])
        self.held.clear()
        self.names.add("widget")
        self.assertFalse(self.scan()[0])
        self.names.clear()
        self.answers.add(signature(b"pub  fn select_52( x: usize)"))
        self.assertFalse(self.scan()[0])

    def test_validation_clone(self):
        self.bank.write_text(json.dumps(dict(split="validation", family="other",
                                            text=self.raw.decode())) + "\n")
        self.assertFalse(self.scan()[0])

    def test_license_and_archive_pins(self):
        self.build("UNREVIEWED")
        self.assertFalse(self.scan()[0])
        self.package["checksum"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            self.scan()

    def test_supplement_excludes_prior_baseline_and_reserved(self):
        from .supplement import supplement

        def doc(text, family="allowed", prior=False, split="train"):
            return dict(text=text, family=family, prior_banks=["focused"] if prior else [],
                        sha256=sha256(text.encode()).hexdigest(), split=split,
                        license="MIT", permitted_use="local-training", target_tokens=2048)

        def write(folder, name, docs):
            path = folder / name
            path.write_text("".join(json.dumps(d)+"\n" for d in docs))
            return sha256(path.read_bytes()).hexdigest()

        base, src = self.root / "base", self.root / "src"
        base.mkdir()
        src.mkdir()
        td = write(base, "train.jsonl", [doc("old training file")])
        vd = write(base, "validation.jsonl", [doc("held example", "eval", split="validation")])
        (base / "inventory.json").write_text(json.dumps(dict(
            files={"train.jsonl": td, "validation.jsonl": vd}, held=["eval"], retired=["retired"])))
        sd = write(src, "train.jsonl", [doc("old training  file"), doc("prior", prior=True),
                                        doc("new", "eval"), doc("x", "retired"), doc("fresh")])
        (src / "report.json").write_text(json.dumps(dict(
            sha256=sd, reserved_families=[], inputs={"runs/rust-day/tokenizer.json": "sample"})))
        supplement(base, src, src / "more")
        self.assertEqual(json.loads((src / "more/train.jsonl").read_bytes())["text"], "fresh")
        (base / "train.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "changed baseline"):
            supplement(base, src, src / "retry")

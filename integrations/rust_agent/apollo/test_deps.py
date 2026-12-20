"""Offline test fixtures. No build, Git checkout, network or real crates required."""
from collections import Counter
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from ..contracts import digest
from ..corpus.sources import REGISTRY, sha
from .deps import APOLLO_RS, Novelty, allowed, archives, collect, reject
from .deps_inventory import edges, filename, scopes


def registry(name, version="1", deps=()):
    return dict(name=name, version=version, source=REGISTRY,
                checksum="b" * 64, dependencies=list(deps))


def source(n):
    return "".join(f"pub fn function_{i}() -> usize {{ {i} }}\n" for i in range(n)).encode()


class InventoryTests(unittest.TestCase):
    def test_walk_rejects_ambiguous_edges_and_ignores_unused_lock_entries(self):
        root = dict(name="workspace", version="1", dependencies=["a 2", "b"])
        lock = dict(package=[root, registry("a"), registry("a", "2", ["c"]),
                             registry("b", deps=["c"]), registry("c"), registry("unused")])
        self.assertEqual([(p["name"], p["version"], depth)
                          for p, depth in edges(lock, ["workspace"])],
                         [("a", "2", 1), ("b", "1", 1), ("c", "1", 2)])
        for edge in ["a", "missing"]:
            root["dependencies"] = [edge]
            with self.assertRaisesRegex(ValueError, "ambiguous or absent"):
                list(edges(lock, ["workspace"]))

    def test_dev_alias_and_target_edges_retain_provenance(self):
        docs = {
            "rev:Cargo.toml": b'[workspace]\nmembers=["apollo-router"]\n'
                b'[workspace.dependencies]\nalias={package="a",version="1"}',
            "rev:apollo-router/Cargo.toml": b'[package]\nname="root"\n'
                b'[dependencies]\nalias.workspace=true\n[dev-dependencies]\nb="1"\n'
                b'[target.unix.dependencies]\nd="1"',
        }
        lock = dict(package=[dict(name="root", version="1", dependencies=["a", "b", "d"]),
                             registry("a", deps=["c"]), registry("b", deps=["c"]),
                             registry("c"), registry("d")])
        with patch("integrations.rust_agent.apollo.deps_inventory.git",
                   side_effect=lambda *args: docs[args[-1]]):
            labels = scopes(".", "rev", ["root"], lock)
        self.assertEqual(labels["a", "1"], {"normal"})
        self.assertEqual(labels["b", "1"], {"test"})
        self.assertEqual(labels["c", "1"], {"normal", "test"})
        self.assertEqual(labels["d", "1"], {"target"})


class QualityTests(unittest.TestCase):
    def test_family_gate_and_explicit_retirement(self):
        meta = dict(name="apollo-parser", repository="https://" + APOLLO_RS, license="MIT")
        for family, admit, expected in [(APOLLO_RS, False, "validation_family"),
                                        (APOLLO_RS, True, None),
                                        ("github.com/else/router", True, "router_mirror")]:
            self.assertEqual(allowed(meta, family, {APOLLO_RS}, set(), admit), expected)
        moved = dict(meta, repository="https://github.com/else/moved")
        self.assertEqual(allowed(moved, "github.com/else/moved", set(), {"apollo-parser"}, True),
                         "validation_family")
        self.assertEqual(allowed(dict(meta, license=None), APOLLO_RS, set(), set(), True),
                         "license_review")

    def test_filter_keeps_normal_tests_and_docs(self):
        raw = b"/// Example\n#[test]\n" + source(20)
        self.assertIsNone(reject("tests/check.rs", raw))
        for path in ("vendor/mod.rs", "src/bindings.rs", "src/tables.rs", "fixtures/a.rs"):
            self.assertTrue(reject(path, raw))
        for header in (b"// @generated\n", b'let secret="example0123456789";',
                       b"// /home/user/docs", b"\xff", b"0xff, " * 700, b"\x00"):
            self.assertTrue(reject("src/lib.rs", header + raw))

    def test_whitespace_and_repeated_implementations(self):
        index = Novelty()
        index.check(source(10), seed=True)
        self.assertEqual(index.check(source(10).replace(b" ", b"  ")), "duplicate")
        self.assertEqual(index.check(source(11)), "near_duplicate")
        self.assertIsNone(index.check(source(22)))

    def test_archive_identity_checksum_and_retained_span(self):
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            root = Path(tmp)
            bank = root / "old.jsonl"
            bank.write_text(json.dumps(dict(family=APOLLO_RS, split="validation",
                                             text=source(10).decode())) + "\n")
            package = dict(name="apollo-parser", revision="1.0.0", depth=2, skip=None,
                           lock_repo="router", lock_revision="a"*40, lock_sha256="a"*64,
                           scopes=["normal"])
            (root / "crates").mkdir()
            path = root / "crates" / filename(package)
            manifest = (f'[package]\nname="apollo-parser"\nversion="1.0.0"\n'
                        f'license="MIT"\nrepository="https://{APOLLO_RS}"\n').encode()
            with tarfile.open(path, "w:gz") as archive:
                for name, raw in [("Cargo.toml", manifest), ("src/lib.rs", source(30)),
                                  ("src/duplicate.rs", source(10)), ("src/gen.rs", source(50))]:
                    info = tarfile.TarInfo(f"apollo-parser-1.0.0/{name}")
                    info.size = len(raw)
                    archive.addfile(info, io.BytesIO(raw))
            package["checksum"] = digest(path)
            with patch("integrations.rust_agent.apollo.deps.caches", return_value=[path.parent]):
                collect(root, [package], bank, [], True)
            record = json.loads((root / "train.jsonl").read_text())
            self.assertEqual(record["sha256"], sha(source(30)))
            self.assertEqual(record["text"].encode(), source(30))
            self.assertEqual(record["archive_sha256"], package["checksum"])
            self.assertEqual(record["byte_span"], [0, len(source(30))])
            self.assertEqual(record["bucket"], "parser")
            path.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                list(archives([package], [path.parent], Counter()))

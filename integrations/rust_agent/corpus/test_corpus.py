import io
import json
import subprocess
import tarfile
import tempfile
import unittest
from argparse import Namespace
from collections import Counter
from itertools import pairwise
from pathlib import Path
from random import Random
from unittest.mock import patch

from ..contracts import MERGE_BASE, SPECIAL, Tokenizer, digest, validate_row
from . import __main__ as cli, sources
from .bpe import fit
from .collect import Collector
from .examples import balanced_batches, mix, pack, segments


class CorpusTests(unittest.TestCase):
    def test_fit_matches_slow_reference(self):
        rng = Random(42)
        samples = [b"aaaaaaaaa", b"ababa", b"a b", b"abc"]
        samples.extend(bytes(rng.randrange(4) for _ in range(100)) for _ in range(10))
        codec = fit(samples, MERGE_BASE + 60)
        merges = []
        for _ in range(60):
            reference = Tokenizer(merges)
            pairs = Counter(p for s in samples for p in pairwise(reference.encode(s)))
            if not pairs or max(pairs.values()) < 2:
                break
            merges.append(list(min(pairs, key=lambda p: (-pairs[p], p))))
        self.assertEqual(codec.merges, merges)
        self.assertEqual(fit([b"a", b"b"] * 10, 512).merges, [])

    def test_byte_round_trip(self):
        raw = ("macro_rules! x { ($y:expr) => { π } }\r\n".encode()
               + b" " * 9000 + bytes(range(256)) + b"<bos>")
        codec = fit([raw, raw], 16384)
        self.assertEqual(codec.decode(codec.encode(raw)), raw)
        self.assertLessEqual(max(map(len, codec.pieces.values())), 4096)

    def test_masked_fim_and_causal_packing(self):
        docs = [({"sha256": "x", "source": "router"}, b"abcdef"),
                ({"sha256": "y", "source": "english"}, b"gh")]
        stream = segments(docs, Tokenizer([]), 16, 100, 42)
        row, = pack((item for _, item in stream), "train", 16)
        self.assertEqual(row["starts"], [0, 11])
        tokens, loss = row["tokens"], row["loss_mask"]
        self.assertEqual(tokens[1], SPECIAL["fim_prefix"])
        suffix, middle = tokens.index(SPECIAL["fim_suffix"]), tokens.index(SPECIAL["fim_middle"])
        self.assertEqual(bytes(tokens[2:suffix] + tokens[middle + 1:10] +
                               tokens[suffix + 1:middle]), b"abcdef")
        self.assertEqual(loss, [0] * middle + [1] * (10 - middle) + [0, 1, 1, 1, 0, 0])
        validate_row(row, 16, 268)

    def test_chunk_and_interleave(self):
        doc = [({"sha256": "x", "source": "router"}, b"abcdefghijk")]
        parts = list(segments(doc, Tokenizer([]), 5, 0, 42))
        self.assertEqual([cost for cost, _ in parts], [4, 4, 3])
        for row in pack((item for _, item in parts), "train", 5):
            validate_row(row, 5, 268)
        streams = {"a": iter([(1, "a")] * 4), "b": iter([(1, "b")] * 2)}
        self.assertEqual("".join(mix(streams, {"a": 2, "b": 1})), "abaaba")

    def test_balance_preserves_rows_and_is_reproducible(self):
        rows = [dict(id=i, loss_mask=[1] * i) for i in range(1, 11)]
        paired = list(balanced_batches(iter(rows), 2, 42))
        self.assertEqual(paired, list(balanced_batches(rows, 2, 42)))
        self.assertEqual([a["id"] + b["id"] for a,b in zip(paired[::2],paired[1::2])],
                         [11] * 5)
        for n in [2, 3, 4, 11]:
            self.assertCountEqual(rows, list(balanced_batches(rows, n, 42)))
        with self.assertRaises(ValueError):
            list(balanced_batches(rows, 1, 42))

    def test_frozen_validation_wins_over_new_training_duplicate(self):
        old = Collector(1024, 100, 42)
        old.add("crates", "held", "held.rs", b"fn same() {}")
        new = Collector(2048, 100, 42)
        new.reserve_validation(old)
        new.add("router", sources.ROUTER, "new.rs", b"fn  same() {}")
        self.assertTrue(new.full("crates", "validation"))
        self.assertFalse(new.fits("cs", "validation", 10))
        self.assertEqual(new.excluded["router/duplicate"], 1)

    def test_reachable_and_aliases(self):
        lock = {"package": [
            dict(name="apollo-router", version="1", dependencies=["foo 2", "bar"]),
            dict(name="foo", version="2", dependencies=["bar"]),
            dict(name="foo", version="1"),
            dict(name="bar", version="1", dependencies=["foo 2"]),
        ]}
        self.assertEqual(sorted(pkg["version"] for pkg in sources.reachable(lock)),
                         ["1", "1", "2"])
        lock["package"][0]["dependencies"] = ["foo"]
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            list(sources.reachable(lock))
        names = sources.crate_families([
            dict(name="one", repository="https://github.com/old/repo.git"),
            dict(name="one", repository="https://github.com/new/repo"),
            dict(name="two", repository="https://github.com/OLD/repo/"),
        ])
        self.assertEqual(len(set(names)), 1)

    def test_filters(self):
        corpus = Collector(4096, 50, 42)
        for raw in (b'password = "a-long-password"', b"-----BEGIN RSA PRIVATE KEY-----",
                    b"// @generated", b"ghp_" + b"x" * 34, b"abc\x00"):
            corpus.add("router", sources.ROUTER, "x.rs", raw)
        corpus.add("router", sources.ROUTER, "vendor/foo.rs", b"a")
        self.assertFalse(corpus.docs)
        lines = [f"fn something_number_{i}() {{}}" for i in range(10)]
        raw = "\n".join(lines).encode()
        corpus.add("router", sources.ROUTER, "x.rs", raw)
        corpus.add("cs", "alias", "x.txt", raw.replace(b" ", b"    "))
        corpus.add("cs", "other", "y.txt", raw + b"\n// new line for this example")
        self.assertEqual(corpus.excluded["cs/duplicate"], 2)

    def test_archive_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "toy-1.crate"
            with tarfile.open(path, "w:gz") as archive:
                for filename, raw in [
                    ("Cargo.toml", b'[package]\nname="toy"\nversion="1"\nlicense="MIT"'),
                    ("src/lib.rs", b"fn f() {}"), ("../wrong.rs", b"wrong")
                ]:
                    info = tarfile.TarInfo("toy-1/" + filename)
                    info.size = len(raw)
                    archive.addfile(info, io.BytesIO(raw))
            lock = {"package": [
                dict(name="apollo-router", version="1", dependencies=["toy"]),
                dict(name="toy", version="1", source=sources.REGISTRY, checksum=digest(path))
            ]}
            collector = Collector(1000, 0, 42)
            sources.crates(lock, path.parent, collector)
            (info, raw), = collector.docs["train", "crates"]
            self.assertEqual(info["license"], "MIT")
            self.assertEqual(raw, b"fn f() {}")
            path.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "checksum"):
                sources.crates(lock, path.parent, collector)

    def test_pinned_build_and_validation_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = base / "repo"
            repo.mkdir()

            def git(*args):
                return subprocess.check_output([
                    "git", "-C", str(repo), "-c", "core.hooksPath=/dev/null",
                    "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "-c", "commit.gpgsign=false", *args
                ]).decode().strip()

            git("init", "-q")
            for name in ("apollo-router", "apollo-federation"):
                (repo / name).mkdir()
                (repo / name / "Cargo.toml").write_text('[package]\nlicense="MIT"')
                (repo / name / "LICENSE").write_text("MIT")
            lock = repo / "Cargo.lock"
            lock.write_text('[[package]]\nname="apollo-router"\nversion="1"')
            code = repo / "apollo-router" / "lib.rs"
            original = b"fn main() { main() }\n" * 10
            code.write_bytes(original)
            git("add", ".")
            git("commit", "-qm", "training")
            revision = git("rev-parse", "HEAD")
            split = base / "split.json"
            split.write_text(json.dumps(dict(version=1, repository="apollographql/router",
                                             train_revision=revision)))
            code.write_text("future code")
            git("commit", "-qam", "future")
            code.write_text("dirty tree")
            lock.write_text("invalid TOML")
            family = next(str(i) for i in range(100)
                          if Collector(1000, 50, 42).split(str(i)) == "validation")
            text = base / "held.txt"
            manifest = base / "files.json"
            args = Namespace(freeze_from=None, balance_rows=None, router=repo, cache=base, text_manifest=manifest, weight=[],
                             validation_percent=50, max_bytes=1000, fit_bytes=1000,
                             vocab_size=300, sequence=16, fim_percent=30, seed=42)

            def build(name, held):
                out = base / name
                out.mkdir()
                text.write_text(held)
                entry = dict(source="cs", family=family, license="CC0", path=text.name,
                             permitted_use="local-training", sha256=digest(text))
                manifest.write_text(json.dumps(dict(version=1, files=[entry])))
                with patch.object(sources, "ROUTER_SPLIT", split), patch.object(cli, "ROUTER_SPLIT", split):
                    data = cli.build(args, out)
                docs = [json.loads(d) for d in (out / "provenance.jsonl").read_bytes().splitlines()]
                self.assertEqual(docs[0]["sha256"], sources.sha(original))
                self.assertNotIn("fit_bytes", docs[1])
                for shard in data["shards"]:
                    self.assertEqual(shard["sha256"], digest(out / shard["file"]))
                return data

            first = build("first", "aaaaa")
            self.assertEqual(first, build("repeat", "aaaaa"))
            args.freeze_from = base / "first"
            args.max_bytes = 2000
            frozen = build("frozen", "aaaaa")
            self.assertEqual(first["tokenizer_sha256"], frozen["tokenizer_sha256"])
            self.assertEqual(first["shards"][1], frozen["shards"][1])
            with self.assertRaisesRegex(ValueError, "frozen validation"):
                build("rejected", "bbbbbbb")
            args.freeze_from = None
            args.max_bytes = 1000
            changed = build("changed", "bbbbbbb")
            self.assertEqual(first["tokenizer_sha256"], changed["tokenizer_sha256"])
            self.assertEqual(first["shards"][0], changed["shards"][0])
            self.assertNotEqual(first["shards"][1], changed["shards"][1])
            text.write_text("tampered")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                sources.local_text(manifest, repo, Collector(1000, 50, 42))

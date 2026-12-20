"""CPU fixtures with in-memory Rust source. No network calls or compiler."""
from array import array
from io import BytesIO
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest

from ..contracts import digest, Tokenizer
from ..corpus.sources import sha
from .bank import CHUNK, exclude, windows
from .review import audit_span, fixture
from .scan import file_license, scan, select_license, source_filter


class CollectionTests(unittest.TestCase):
    def test_license_intersection(self):
        self.assertEqual(select_license("MIT OR Apache-2.0", {"Apache-2.0"}, True), "Apache-2.0")
        self.assertIsNone(select_license("MIT", {"Apache-2.0"}, True))
        self.assertIsNone(select_license("Apache-2.0 WITH LLVM-exception", {"Apache-2.0"}, True))
        self.assertIsNone(select_license("MPL-2.0", {"MPL-2.0"}, False))
        self.assertEqual(select_license("MPL-2.0", {"MPL-2.0"}, True), "MPL-2.0")
        self.assertTrue(file_license("Apache-2.0", b"// SPDX-License-Identifier: Apache-2.0\n"))
        self.assertFalse(file_license("MIT", b"// SPDX-License-Identifier: Apache-2.0\n"))

    def test_regular_sources_and_workspace_inheritance(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"archives").mkdir()
            (root/"scan"/"notices").mkdir(parents=True)
            archive = root/"archives/salsa.tar.gz"
            pin = dict(revision="a"*40)
            code = b"pub fn identity(x: i32) -> i32 { x }\n"*10
            files = {
                "Cargo.toml": b'[workspace.package]\nlicense="Apache-2.0"\n',
                "child/Cargo.toml": b'[package]\nname="child"\nlicense.workspace=true\n',
                "LICENSE": b"Apache License\nVersion 2.0, January 2004",
                "child/src/lib.rs": code,
                "child/vendor/wrong.rs": code,
                "child/src/nested/LICENSE": b"terms we do not support",
                "child/src/nested/private.rs": code,
            }
            with tarfile.open(archive, "w:gz", pax_headers={"comment": pin["revision"]}) as tar:
                for name, raw in files.items():
                    member = tarfile.TarInfo("salsa-HEAD/"+name)
                    member.size = len(raw)
                    tar.addfile(member, BytesIO(raw))
                link = tarfile.TarInfo("salsa-HEAD/child/src/link.rs")
                link.type = tarfile.SYMTYPE
                link.linkname = "/dev/null"
                tar.addfile(link)
            pin["sha256"] = digest(archive)
            with self.assertRaisesRegex(ValueError, "archive mismatch"):
                scan((root, "salsa-rs/salsa", dict(pin, sha256="0"*64)))
            with self.assertRaisesRegex(ValueError, "revision mismatch"):
                scan((root, "salsa-rs/salsa", dict(pin, revision="b"*40)))
            result = scan((root, "salsa-rs/salsa", pin))
            self.assertEqual(result["accepted"], 1)
            record = json.loads((root/"scan/salsa.jsonl").read_text())
            self.assertEqual(record["path"], "child/src/lib.rs")
            self.assertEqual(record["license"], "Apache-2.0")

    def test_negative_fixtures_and_generated(self):
        self.assertTrue(fixture("testbins/src/fail.rs"))
        self.assertTrue(fixture("crate/compile_fail_tests.rs"))
        self.assertTrue(fixture("suite/rustc_fixtures/case.rs"))
        self.assertFalse(fixture("tests/integration/parse.rs"))
        self.assertTrue(source_filter("generated/lexer.rs", b"fn f() {}"*90))
        self.assertTrue(source_filter("src/lexer.rs", b"// generated from grammar\n"*12))
        self.assertTrue(source_filter("tests/source/case.rs", b"fn f() {}"*90))

    def test_holdouts_and_last_window(self):
        doc = dict(family="repo", declared_family="alias", crate="a", sha256="hash")
        for name in ["repo", "alias"]:
            self.assertEqual(exclude(doc, b"example", {name}, set(), set(), set()), "held_family")
        self.assertEqual(exclude(doc, b"example", set(), {"a"}, set(), set()), "held_family")
        self.assertEqual(exclude(doc, b"ex am\nple", set(), set(), set(), {b"example"}), "dev_overlap")
        self.assertEqual(exclude(doc, b"abc", set(), set(), {"hash"}, set()), "dev_overlap")
        self.assertIsNone(exclude(doc, b"abc", set(), set(), set(), set()))
        last, = windows(range(2, 50))
        self.assertIn(last, set(windows(range(50))))
        self.assertFalse(list(windows(range(47))))

    def test_corruption_is_detected(self):
        codec = Tokenizer([])
        data = b"X"*96
        record = array("H", [96, 1, *data, *([0]*(CHUNK-96))])
        info = dict(length=96, offset=0, target_tokens=96, span_key=sha(data))
        self.assertEqual(audit_span(record.tobytes(), info, codec), data)
        for i in (0, 1, 2, -1):
            bad = record[:]
            bad[i] += 1
            with self.assertRaises(ValueError):
                audit_span(bad.tobytes(), info, codec)


if __name__ == "__main__":
    unittest.main()

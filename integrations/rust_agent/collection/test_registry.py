"""No network calls or package execution. Fixtures use disposable archives."""
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest

from ..contracts import digest
from ..corpus.sources import REGISTRY
from .registry_inbox import inventory
from .registry_bank import read_crate


def archive(path, members):
    with tarfile.open(path, "w:gz") as out:
        for name, raw in members.items():
            member = tarfile.TarInfo(name)
            member.size = len(raw)
            out.addfile(member, BytesIO(raw))


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.folder = self.enterContext(TemporaryDirectory())
        self.root = Path(self.folder)
        (self.root / "archives").mkdir()
        self.key = "sample-0.9.1.crate"
        self.pkg = self.root / "archives" / self.key
        self.files = {
            "sample-0.9.1/Cargo.toml": b"""[package]
name="sample"
version="0.9.1"
license="MIT"
repository="https://github.com/salsa-rs/salsa"
""",
            "sample-0.9.1/LICENSE": b"Permission is hereby granted, free of charge. THE SOFTWARE IS PROVIDED",
            "sample-0.9.1/src/lib.rs": b"pub fn identity(x: i32) -> i32 { x }\n"*10,
            "sample-0.9.1/src/fixtures/negative.rs": b"pub fn fail() { panic!() }\n"*10,
        }
        archive(self.pkg, self.files)
        self.pin = dict(name="sample", version="0.9.1", sha256=digest(self.pkg))

    def docs(self, held=None):
        return list(read_crate(self.root, self.key, self.pin, held or set(), set(),
                               Counter(), self.root / "notices"))

    def test_family_and_fixture_guards(self):
        self.assertEqual(self.docs({"github.com/salsa-rs/salsa"}), [])
        docs = self.docs()
        self.assertEqual([doc["path"] for doc, _ in docs], ["src/lib.rs"])
        notice = self.root / "notices" / self.key / "LICENSE"
        self.assertEqual(notice.read_bytes(), self.files["sample-0.9.1/LICENSE"])

    def test_untrusted_archive_and_key(self):
        self.pin["sha256"] = "f"*64
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.docs()
        self.key = "../../" + self.key
        with self.assertRaisesRegex(ValueError, "pin identity"):
            self.docs()

    def test_missing_notice(self):
        del self.files["sample-0.9.1/LICENSE"]
        archive(self.pkg, self.files)
        self.pin["sha256"] = digest(self.pkg)
        self.assertEqual(self.docs(), [])

    def test_latest_stable_lockfile_pin(self):
        source = self.root / "archives" / "demo.tar.gz"
        lines = [f'''[[package]]
name="image"
version="{v}"
source="{REGISTRY}"
checksum="{'a'*64}"
''' for v in ["1.10.0", "1.9.9", "2.0.0-rc.1"]]
        archive(source, {"demo-HEAD/Cargo.lock": "".join(lines).encode()})
        (self.root / "pins.json").write_text(json.dumps({"test/demo": {"sha256":digest(source)}}))
        self.assertEqual(list(inventory(self.root, self.root)), ["image-1.10.0.crate"])

    def test_workspace_usage_and_pin_are_separate(self):
        pins = {}
        for repo, versions in (("one", ["1.0.0","2.0.0"]), ("two", ["1.0.0"])):
            path = self.root/"archives"/(repo+".tar.gz")
            lock = "".join(f'[[package]]\nname="sample"\nversion="{v}"\nsource="{REGISTRY}"\n'
                           f'checksum="{"a"*64}"\n' for v in versions)
            archive(path, {repo+"-HEAD/Cargo.lock": lock.encode()})
            pins["test/"+repo] = {"sha256": digest(path)}
        (self.root/"pins.json").write_text(json.dumps(pins))
        selected = inventory(self.root, self.root, min_locks=2)
        pin = selected["sample-2.0.0.crate"]
        self.assertEqual(pin["locks"], ["test/one"])
        self.assertEqual(pin["workspaces"], ["test/one", "test/two"])
        self.assertFalse(inventory(self.root, self.root, min_locks=3))

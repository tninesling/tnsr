"""Run offline with the rust-day Python dependencies on PYTHONPATH."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .source import Novelty, bucket, classify, sha
from .source_review import REVIEWED, reviewed
from .source_history import Repo, functions, parse_changes


class SourceTests(unittest.TestCase):
    def test_function_byte_spans_and_diff_intersection(self):
        raw = """// π
impl Source {
    /// Explain.
    #[inline]
    pub(crate) async fn parse(&self) {
        if ready() {
            start();
        }
        finish();
    }
    fn unrelated() {
        other();
    }
}
""".encode()
        found, = functions(raw, [(6, 10)])
        self.assertEqual(found.name, "parse")
        self.assertEqual(found.added, 4)
        body = raw[found.start:found.end]
        self.assertTrue(body.startswith(b"    /// Explain."))
        self.assertTrue(body.endswith(b"finish();\n    }"))
        self.assertFalse(list(functions(raw, [(1, 2), (11, 14)])))
        self.assertEqual([f.name for f in functions(raw)], ["parse", "unrelated"])

    def test_diff_coordinates(self):
        a, b, c, d = [letter * 40 for letter in "abcd"]
        patch = f"""REV {a} {b}

diff --git a/src/lib.rs b/src/lib.rs
index {c}..{d} 100644
--- a/src/lib.rs
+++ b/src/lib.rs
@@ -9,0 +10,4 @@
@@ -15,3 +19,0 @@
@@ -20 +21 @@
REV {b} {c} {d}
diff --git a/src/lib.rs b/src/lib.rs
index {c}..{d} 100644
--- a/src/lib.rs
+++ b/src/lib.rs
@@ -1 +1,4 @@
""".encode()
        change, = parse_changes(patch)
        self.assertEqual(change.path, "src/lib.rs")
        self.assertEqual((change.revision, change.parent, change.before, change.after), (a, b, c, d))
        self.assertEqual(change.additions, [(10, 14), (21, 22)])

    def test_filter_and_novelty(self):
        code = b"\n".join(f"let item_{i} = parse_{i}();".encode() for i in range(18))
        self.assertIsNone(classify(code, True))
        for bad in (b"// @generated", b"password = 'literal-value'", b"\0",
                    b"service:example:123456789abcdefgh", b"#[test]"):
            self.assertTrue(classify(bad + b"\n" + code, True))
        index = Novelty()
        self.assertIsNone(index.admit(code, False)[0])
        self.assertEqual(index.admit(code.replace(b" ", b"   "), True)[0], "duplicate")
        self.assertEqual(index.admit(code.replace(b"item_2", b"new_item"), True)[0],
                         "near_duplicate")
        self.assertIsNone(index.admit(code.replace(b"parse", b"new_parse"), True)[0])
        self.assertEqual(bucket("apollo-rs", "crates/apollo-compiler/src/lib.rs"), "compiler")
        self.assertEqual(bucket("apollo-rs", "apollo-parser/src/lib.rs"), "parser")
        self.assertEqual(bucket("router", "apollo-federation/src/lib.rs"), "router")

    def test_review_requires_both_exact_file_and_specific_matches(self):
        code = b"let token = self.pop();"
        changed = code + b"\n"
        other = b"let token = self.another_method();"
        with patch.dict(REVIEWED, {"x": sha(code), "y": sha(other)}):
            self.assertTrue(reviewed("x", code))
            self.assertFalse(reviewed("x", changed))
            self.assertFalse(reviewed("y", other))
            self.assertFalse(reviewed("unknown", code))

    def test_pinned_git_ignores_future_and_worktree(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            def git(*args):
                return subprocess.check_output([
                    "git", "-C", root, "-c", "core.hooksPath=/dev/null",
                    "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                    "-c", "commit.gpgsign=false", *args
                ]).decode().strip()

            git("init", "-q")
            (root / "LICENSE").write_text("MIT License\n")
            code = root / "lib.rs"
            code.write_text("fn first() {}\n")
            git("add", ".")
            git("commit", "-qm", "initial")
            parent = git("rev-parse", "HEAD")
            raw = b"fn second() {\n    one();\n    two();\n    three();\n}\n"
            code.write_bytes(raw)
            git("commit", "-qam", "eligible")
            revision = git("rev-parse", "HEAD")
            code.write_text("fn future() {}")
            git("commit", "-qam", "future")
            code.write_text("fn dirty() {}")
            repo = Repo(root, revision)
            change, = repo.changes()
            self.assertEqual((change.revision, change.parent), (revision, parent))
            self.assertEqual(repo.licenses()[revision]["license"], "MIT")
            with repo.blobs() as read:
                self.assertEqual(read(change.after), raw)
                self.assertEqual(read(change.before), b"fn first() {}\n")

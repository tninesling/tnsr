from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .apollo import RETIRED, exercise, question, select, validation_metadata


class SelectionTests(unittest.TestCase):
    def test_validation_boundaries(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/"metadata.jsonl"
            row = dict(split="validation", family=RETIRED, crate="apollo-parser",
                       sha256="abc", path="apollo-parser-1.2.3/src/token.rs")
            path.write_text(json.dumps(row)+"\n")
            self.assertEqual(validation_metadata(path),
                             ({RETIRED}, {"abc"}, {"crates/apollo-parser/src/token.rs"}))

    def test_coverage_gap(self):
        excluded = Counter()
        item = exercise({}, dict(attr_start=9, close=24), b"", [[0,14], [18,50]], None, excluded)
        self.assertIsNone(item)
        self.assertEqual(excluded["outside_selected_span"], 1)

    def test_docs_before_hints(self):
        t = dict(bucket="compiler", path="schema/source.rs")
        f = dict(name="resolve", owner="Schema", calls=["collect","type_lookup"],
                 docs="Resolve the named object.\n\n```rust\ncode")
        text, kind = question(t, f, "self.find(ty)")
        self.assertEqual(kind, "doc")
        self.assertTrue(text.endswith("Resolve the named object."))
        f["docs"] = ""
        text, kind = question(t, f, "self.find(ty)")
        self.assertEqual(kind, "call_hint")
        self.assertIn("Use `type_lookup` and `collect`", text)

    def test_replacements_and_duplicate_removal(self):
        def entry(name, answer, bucket):
            return dict(id=name, answer=answer, signature=name, prompt=name,
                        prompt_kind="doc", answer_tokens=40, retired_family=bucket=="parser",
                        source=dict(kind="snapshot", bucket=bucket, path=name))
        skipped = Counter()
        selected, backup = select([entry("a","1 + 2","router"), entry("p","1+2","parser"),
                                   entry("b","3","router"), entry("c","4","router")], 2, skipped)
        self.assertEqual([x["id"] for x in selected], ["p","b"])
        self.assertEqual([x["id"] for x in backup], ["c"])
        self.assertEqual(skipped["duplicate"], 1)


if __name__ == "__main__":
    unittest.main()

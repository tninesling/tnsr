"""Structural checks only. Never run model or dataset commands on the host."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from .generate import FAMILIES, SPLITS, generate, records


class BashExercises(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {s: list(records(s)) for s in SPLITS}

    def test_disjoint_prompts_and_paths(self):
        used = set()
        for rows in self.rows.values():
            for row, hidden in rows:
                for name in ("id", "answer", "prompt"):
                    self.assertNotIn(row[name], used)
                    used.add(row[name])
                    self.assertNotIn("\n", row[name])
                paths = set(row["files"]) | set(hidden["files"])
                self.assertTrue(paths)
                self.assertFalse(used & paths)
                used.update(paths)
                for path in paths:
                    self.assertRegex(path, r"^[A-Za-z0-9._/ -]+$")
                    self.assertTrue(all(p not in {"", ".", ".."} for p in path.split("/")))

    def test_counterfactuals(self):
        for rows in self.rows.values():
            for row, hidden in rows:
                self.assertEqual(set(hidden), {"id", "files", "stdout"})
                self.assertEqual(row["id"], hidden["id"])
                self.assertNotEqual(row["stdout"], hidden["stdout"])
                self.assertNotEqual(row["files"], hidden["files"])
                for case in (row, hidden):
                    self.assertTrue(case["stdout"].endswith("\n"))
                    self.assertTrue(all(v.endswith("\n") for v in case["files"].values()))

    def test_heldout_sets(self):
        for s, pairs in self.rows.items():
            counts = Counter(r["task"] for r, _ in pairs)
            indices = {"train": [], "dev": [4], "test": [5]}[s]
            shared = {task for family in FAMILIES.values() for task in family[:4]}
            heldout = {family[i] for family in FAMILIES.values() for i in indices}
            self.assertEqual(set(counts), shared | heldout)
            self.assertEqual(set(counts.values()), {SPLITS[s]})
            self.assertEqual({r["task"] for r, _ in pairs if r["variant"] == "heldout"}, heldout)

    def test_bash_syntax(self):
        # Parse the whole bank without executing anything. Runtime checks need isolation.
        source = "".join(r["answer"] + "\n" for pairs in self.rows.values() for r, _ in pairs)
        subprocess.run(["/usr/bin/bash", "--noprofile", "--norc", "-n"],
                       input=source, text=True, check=True, env={"LC_ALL": "C"})

    def test_deterministic_manifest_and_alignment(self):
        with TemporaryDirectory() as root:
            a, b = Path(root) / "a", Path(root) / "b"
            generate(a)
            generate(b)
            self.assertEqual((a / "manifest.json").read_bytes(), (b / "manifest.json").read_bytes())
            manifest = json.loads((a / "manifest.json").read_text())
            for split, data in manifest.items():
                for filename, digest in data["sha256"].items():
                    self.assertEqual(hashlib.sha256((a / filename).read_bytes()).hexdigest(), digest)
                def ids(path):
                    return [json.loads(r)["id"] for r in path.read_text().splitlines()]
                self.assertEqual(ids(a / f"{split}.jsonl"), ids(a / f"{split}.hidden.jsonl"))


if __name__ == "__main__":
    unittest.main()

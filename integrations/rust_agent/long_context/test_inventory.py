import unittest

from .audit import verify
from .inventory import eligible


class InventoryTests(unittest.TestCase):
    def test_held_repository_cannot_enter_train(self):
        row = dict(family="held", path="src/lib.rs", sha256="digest", split="train")
        approved = {("held", row["path"], row["sha256"])}
        self.assertIsNone(eligible(row, {"held"}, approved))
        row["split"] = "validation"
        self.assertEqual(eligible(row, {"held"}, approved), "validation")

    def test_recovery_requires_matching_family_path_and_digest(self):
        row = dict(family="active", path="src/lib.rs", sha256="digest", split="train")
        approved = {("active", row["path"], row["sha256"])}
        self.assertEqual(eligible(row, set(), approved), "train")
        for field in ("path", "sha256", "family"):
            self.assertIsNone(eligible(row | {field: "other"}, set(), approved))

    def test_repeated_source_can_only_produce_windows_in_one_stage(self):
        assignments = {}
        verify(["a", "b"], assignments, 2048)
        verify(["b"], assignments, 2048)
        with self.assertRaisesRegex(ValueError, "reused"):
            verify(["b"], assignments, 4096)

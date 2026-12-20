import unittest

from .build import links, module, resolve


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        file = dict(family="repo", revision="a")
        self.docs = [
            dict(file, path="pkg/src/io/mod.rs", text="pub trait Source {}"),
            dict(file, path="pkg/src/worker.rs", text="impl S for Worker {}"),
        ]
        self.facts = [
            dict(declarations=[["Source", "trait", 10]], imports=[], uses=[]),
            dict(declarations=[], imports=[[["crate", "io"], "Source", "S"]],
                 uses=[[["S"], "trait_impl", 5]]),
        ]

    def test_renamed_trait_impl(self):
        found, = links(self.docs, self.facts)
        self.assertEqual(found[:2], (0, 1))
        self.assertEqual(found[2]["qualified"], "io::Source")

    def test_boundaries(self):
        for diff in (dict(family="other"), dict(revision="b"), dict(path="pkg2/src/main2.rs")):
            with self.subTest(diff=diff):
                docs = [self.docs[0], dict(self.docs[1], **diff)]
                self.assertEqual(list(links(docs, self.facts)), [])
        self.assertIsNone(module("pkg/tests/worker.rs"))
        self.assertIsNone(resolve((), ["super", "Foo"]))
        self.assertEqual(resolve(("a", "b"), ["super", "Foo"]), ("a", "Foo"))

    def test_ambiguous_and_shadowed_imports(self):
        self.facts[1]["imports"].append([["crate", "other"], "Some", "S"])
        self.assertEqual(list(links(self.docs, self.facts)), [])
        self.facts[1]["imports"].pop()
        self.facts[1]["declarations"].append(["S", "struct", 0])
        self.assertEqual(list(links(self.docs, self.facts)), [])

    def test_rejects_wrong_kind_or_unverified_byte(self):
        for declaration in [["Source", "type", 10], ["Source", "trait", 0]]:
            self.facts[0]["declarations"] = [declaration]
            self.assertEqual(list(links(self.docs, self.facts)), [])

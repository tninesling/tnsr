"""Offline fixtures for positive example selection."""
import json
from pathlib import Path
import unittest

from .lesson_sources import SOURCES, allowed, extract, SKIP, PII


class Lessons(unittest.TestCase):
    def test_pins(self):
        pins = json.loads(Path(__file__).with_name("lesson_pins.json").read_text())
        self.assertEqual(set(SOURCES), set(pins))
        for entry in pins.values():
            self.assertRegex(entry["revision"], "^[0-9a-f]{40}$")
            self.assertRegex(entry["sha256"], "^[0-9a-f]{64}$")

    def test_positive_examples(self):
        self.assertTrue(allowed("solutions/01_variables/a.rs", "rust-lang/rustlings"))
        self.assertFalse(allowed("exercises/01_variables/a.rs", "rust-lang/rustlings"))
        self.assertTrue(allowed("src/graph/bfs.rs", "TheAlgorithms/Rust"))
        self.assertFalse(allowed("src/graph/mod.rs", "TheAlgorithms/Rust"))
        for code in ["todo!()", "unsafe {}", "panic!()", "include_str!(\"x\")"]:
            self.assertTrue(SKIP.search(code))
        self.assertTrue(PII.search(b"student@example.test"))

    def test_markdown(self):
        p = "Observe the lifetime of both variables in this example. " * 3
        raw = p + "\n```rust,compile_fail\nfn invalid() {}\n```\n```rust\nfn ok() {}\n```"
        records = list(extract("src/a.md", raw))
        self.assertEqual([t for _, _, t in records], [p.strip(), "fn ok() {}"])
        self.assertEqual(list(extract("src/a.md", p+"\n```rust\nunfinished")), [])

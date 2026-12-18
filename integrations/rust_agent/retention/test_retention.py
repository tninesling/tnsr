"""Checks for the checkpoint gates, language probes and multi-line scorer."""
import unittest

from .audit import choose, eligible
from .cloze import ITEMS
from .long_score import valid_body
from .run import config, DEFAULT


class RetentionTests(unittest.TestCase):
    def test_gates(self):
        rules = config(DEFAULT)["limits"]
        row = dict(grammar=87, passed=197, tasks=218, english_ratio=1.15, rust_ratio=1.1)
        self.assertTrue(eligible(row,rules))
        for key, value in (("grammar",86), ("passed",196), ("rust_ratio",1.151),
                           ("english_ratio",1.151)):
            self.assertFalse(eligible({**row,key:value},rules))

    def test_tie_break(self):
        a = dict(arm="A",step=250,passed=215,eligible=True,grammar=93,
                 english_ratio=1.04,rust_ratio=1.09)
        b = dict(a,arm="B",rust_ratio=1.06)
        c = dict(a,arm="C",passed=218,eligible=False)
        self.assertEqual(choose([a,b,c]),b)
        self.assertIsNone(choose([c]))

    def test_body(self):
        self.assertTrue(valid_body("    // Check a sentinel.\n    if !flag { i32::MIN } else { 0 }"))
        self.assertTrue(valid_body("    let mut x = 4;\n    x += 5;\n    x"))
        for bad in ["} // {\n", "fn foo() {}", "foo!(3)", "unsafe { x }", "/* x */ y",
                    "// blank", "include!(x)", "0 } const A: i32 = {0"]:
            self.assertFalse(valid_body(bad),bad)

    def test_choices(self):
        self.assertEqual(len(ITEMS),16)
        self.assertEqual(len({p for _,_,x,y in ITEMS for p in (x,y)}),32)
        self.assertTrue(all(a!=b for a,b,_,_ in ITEMS))

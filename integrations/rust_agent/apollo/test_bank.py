"""Split isolation, objective budgets and the 1,024-position training contract."""
from collections import Counter, defaultdict
from random import Random
import unittest

from ..contracts import MAX_VOCAB, SPECIAL, validate_row
from ..corpus.sources import sha
from .bank import chunks, normalized, reason
from .freeze import RETIRED, retained
from .pack import gap, infill
from .sampling import SEED, plan, weighted


class ApolloDataTests(unittest.TestCase):
    def test_only_apollo_rs_retires(self):
        self.assertFalse(retained(dict(family=RETIRED, split="validation")))
        self.assertTrue(retained(dict(family=RETIRED+"-other", split="validation")))
        self.assertFalse(retained(dict(family="other", split="train")))

    def test_reserved_target_and_family(self):
        raw = b"pub fn parse(input: &str) -> usize { input.len() + 1 }"
        rec = dict(family=RETIRED, text=raw.decode(), sha256=sha(raw), bucket="parser",
                   revision="v1", path="parse.rs", license="MIT", kind="snapshot")
        self.assertIsNone(reason(rec, set(), (set(), [])))
        self.assertEqual(reason(rec, {RETIRED}, (set(), [])), "reserved_family")
        self.assertEqual(reason(rec, set(), (set(), [normalized(b"input.len()\n+1")])), "dev_overlap")
        self.assertEqual(reason(rec, set(), ({sha(raw)}, [])), "dev_overlap")
        self.assertEqual(reason(dict(rec, license=""), set(), (set(), [])), "provenance")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            reason(dict(rec, text="changed"), set(), (set(), []))

    def test_spans_and_end_markers(self):
        self.assertFalse(list(chunks([1]*95)))
        self.assertEqual([(i,len(s),end) for i,s,end in chunks([1]*1116)],
                         [(0,1020,False),(1020,96,True)])
        self.assertFalse(next(chunks([1]*1021))[2])

    def test_full_source_coverage(self):
        rows = [dict(bucket=k, family=k) for k in ("parser","compiler","router","other_apollo")]*10
        rows.extend([dict(bucket="deps",family="d")]*2000)
        order = plan(rows)
        self.assertEqual(order, plan(rows))
        self.assertNotEqual(order, plan(rows, SEED+1))
        counts = Counter(k for k, *_ in order)
        self.assertEqual(counts, dict(causal=2040,infill=850,english=272,school=170,papers=68))
        selected = [i for k,i,_,_ in order if k=="causal"]
        self.assertEqual(len(selected), len(set(selected)))
        self.assertEqual(set(selected), set(range(len(rows))))
        gaps = defaultdict(set)
        for kind, i, j, n in order:
            if kind=="infill":
                self.assertIn(i, selected)
                self.assertLess(j,n)
                gaps[i].add(j)
        for i in selected:
            if rows[i]["bucket"] in ("parser","compiler"):
                self.assertEqual(len(gaps[i]), 5)
            else:
                self.assertLessEqual(len(gaps[i]), 1)

    def test_no_dropped_tail(self):
        rows = [dict(bucket="parser",family="a")]+[dict(bucket="deps",family="b")]*240
        for n in range(120, 241):
            order = plan(rows[:n])
            self.assertEqual(len(order)%8, 0)
            self.assertEqual(sorted(i for k,i,*_ in order if k=="causal"), list(range(n)))
            self.assertLessEqual(abs(.6*len(order)-n), 2.401)

    def test_weight_and_rotation(self):
        rows = [dict(bucket="deps",family=name) for name in
                ("github.com/servo/servo", "github.com/oxidecomputer/a", "other") for _ in range(400)]
        chosen = weighted(rows, range(len(rows)), 140, SEED, 0)
        groups = Counter(rows[i]["family"] for i in chosen)
        self.assertAlmostEqual(groups["github.com/servo/servo"], 80, delta=2)
        self.assertAlmostEqual(groups["github.com/oxidecomputer/a"], 40, delta=2)
        self.assertAlmostEqual(groups["other"], 20, delta=2)
        rows.extend([dict(bucket="compiler",family="apollo")]*12)
        def causal(epoch):
            schedule = plan(rows, profile="focus", focus_rows=152, epoch=epoch)
            return [i for k,i,*_ in schedule if k=="causal"]
        self.assertEqual(causal(1), causal(1))
        self.assertEqual(set(causal(0)), set(chosen).union(range(1200,1212)))
        self.assertEqual(set(causal(0)).intersection(causal(1)),set(range(1200,1212)))
        covered = set()
        for epoch in range(24):
            picked = causal(epoch)
            self.assertEqual(len(set(picked)),152)
            covered.update(picked)
        self.assertEqual(covered, set(range(len(rows))))
        with self.assertRaisesRegex(ValueError, "epoch"):
            plan(rows, epoch=-1)
        with self.assertRaisesRegex(ValueError, "increase focus"):
            plan(rows + [dict(bucket="parser",family="apollo")]*120, profile="focus", focus_rows=120)

    def test_no_repeated_targets_and_correct_masks(self):
        for size in (96, 192, 1020):
            tokens = list(range(300,300+size))
            used = set()
            for j in range(5):
                start, length = gap(tokens, j, 5, Random(SEED))
                answer = tokens[start:start+length]
                self.assertTrue(used.isdisjoint(answer))
                used.update(answer)
                out = infill("id",tokens,start,length)
                self.assertEqual(validate_row(out, 1024, MAX_VOCAB), length+1)
                selected = [v for v,m in zip(out["tokens"][1:], out["loss_mask"], strict=True) if m]
                self.assertEqual(selected, answer+[SPECIAL["eos"]])
                self.assertTrue(set(answer).isdisjoint(out["tokens"][:out["tokens"].index(SPECIAL["fim_middle"])]))

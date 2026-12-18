"""Check structural generalization with sibling trees and held-out operator triples."""
import argparse
from itertools import product
import json
from operator import add, sub, mul
from pathlib import Path
from random import Random

from ..contracts import digest, require
from ..night.build import verify
from ..night.tasks import VARS, INPUTS

OP = {"+": add, "-": sub, "*": mul}
WORD = {"+":"plus", "-":"minus", "*":"times"}
# The original two trees are completely reserved, including all operand values.
OLD = {"chain":"-*+", "branch":"*+-"}
DEV = {"chain":"+*+", "branch":"-++"}
FRESH = {"chain":"+*-", "branch":"*--"}


def task(shape, ops, x, a, b, number, split, rng):
    p, q, r = ops
    u, v, w = [WORD[c] for c in ops]
    lead = rng.choice(("Return", "Find", "Compute", "Calculate")) if split=="siblings" else "Evaluate"
    if shape == "chain":
        noun = {"-":"difference", "+":"sum", "*":"product"}[p]
        second = {"-":"reduced by", "+":"increased by", "*":"multiplied by"}[q]
        prompt = f"the {noun} of {x} and {a}, {second} {b}, {w} {a}"
        answer = f"(({x} {p} {a}) {q} {b}) {r} {a}"
        def expect(n):
            return OP[r](OP[q](OP[p](n, a), b), a)
    else:
        prompt = f"{x} {u} {a} {v} {b} if {x} is negative, otherwise {x} {w} {b}"
        answer = f"if {x} < 0 {{ {x} {p} {a} {q} {b} }} else {{ {x} {r} {b} }}"
        def expect(n):
            return OP[q](OP[p](n, a), b) if n < 0 else OP[r](n, b)
    return dict(kind="composition", id=f"{split}-{shape}-{number}", tree=shape+ops,
                prompt=f"{lead} {prompt}. Return just the missing expression.",
                prefix=f"pub const fn solve({x}: i32) -> i32 {{\n    ", suffix="\n}",
                answer=answer, checks=[(str(n),str(expect(n))) for n in INPUTS], max_new_tokens=48)


def generate():
    rng = Random(7129)
    out = {"siblings":[], "tree_dev":[], "fresh":[]}
    for shape in OLD:
        ops = ["".join(t) for t in product(OP, OP if shape=="chain" else "+-", "+-")]
        allowed = sorted(set(ops) - {OLD[shape], DEV[shape], FRESH[shape]})
        for split, count, choices in [("siblings",12000,allowed),
                                      ("tree_dev",32,[DEV[shape]]), ("fresh",128,[FRESH[shape]])]:
            used = set()
            while len(used) < count:
                a, b = rng.sample(range(2,65),2)
                x = rng.choice(VARS)
                pattern = rng.choice(choices)
                # Keep parameter pairs outside the small original benchmark.
                if max(a,b) <= 32 or (pattern,a,b,x) in used:
                    continue
                used.add((pattern,a,b,x))
                out[split].append(task(shape, pattern, x, a, b, len(used), split, rng))
    for rows in out.values():
        rng.shuffle(rows)
    return out


def prepare(root):
    manifest = {}
    for name, rows in generate().items():
        print("Checking", name, len(rows), flush=True)
        verify(rows)
        path = root/(name+".jsonl")
        with path.open("x") as stream:
            for record in rows:
                print(json.dumps(record, separators=(",",":")), file=stream)
        manifest[name] = dict(tasks=len(rows),sha256=digest(path))
    (root/"trees.json").write_text(json.dumps(manifest, indent=2))


def read(root, split):
    path = root/(split+".jsonl")
    manifest = json.loads((root/"trees.json").read_bytes())
    require(digest(path)==manifest[split]["sha256"], "tree bank changed")
    return list(map(json.loads, path.read_bytes().splitlines()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    prepare(parser.parse_args().root)

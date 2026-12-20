"""Training-only reward bank. The policy sees a rendered request, never the reference."""
import argparse
from collections import Counter
from itertools import groupby, takewhile
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from ..contracts import VERSION, Tokenizer, digest, require
from ..evaluation.harness import render
from ..retention.long_score import valid_body
from ..rl.prepare import verify_oracles
from ..rl.problems import _scan
from ..rl.score import score_batch


def scalars(a, b):
    yield 1, "replace", "i32", f"Replace {a} by {b}. Leave other integers alone.", (
        f"if x == {a} {{ {b} }} else {{ x }}"), lambda x: {a: b}.get(x, x)
    yield 1, "open", "bool", f"Is x strictly between {a} and {b}?", (
        f"x > {a} && x < {b}"), lambda x: x in range(a+1, b)
    yield 1, "remainder", "i32", f"For x >= 0 return {a} plus the remainder of x divided by {b}.", (
        f"{a} + x % {b}"), lambda x: a+divmod(x, b)[1]
    yield 1, "window", "bool", f"Does x fall outside the closed range [{a}, {b}]?", (
        f"x < {a} || x > {b}"), lambda x: x not in range(a, b+1)
    yield 1, "toggle", "i32", f"Return {a} for even x and {b} for odd x.", (
        f"if x % 2 == 0 {{ {a} }} else {{ {b} }}"), lambda x: (a, b)[x & 1]
    yield 2, "swap", "i32", f"Exchange values {a} and {b}. Keep all other inputs unchanged.", (
        f"if x == {a} {{ {b} }} else if x == {b} {{ {a} }} else {{ x }}"), (
        lambda x: {a: b, b: a}.get(x, x))
    yield 2, "sign", "i32", f"Compare x with the interval [{a}, {b}]. Return -1 below, 1 above and 0 inside.", (
        f"if x < {a} {{ -1 }} else if x > {b} {{ 1 }} else {{ 0 }}"), (
        lambda x: int(x > b)-int(x < a))
    yield 2, "steps", "i32", f"Return 1 for x < {a}, 2 from {a} through {b}, and 3 above {b}.", (
        f"if x < {a} {{ 1 }} else if x <= {b} {{ 2 }} else {{ 3 }}"), (
        lambda x: 1+sum(x >= n for n in (a, b+1)))
    yield 2, "exclusive-divisor", "bool", f"Does exactly one of {a} and {b} divide x?", (
        f"(x % {a} == 0) != (x % {b} == 0)"), lambda x: sum(x % n == 0 for n in (a, b)) == 1
    yield 2, "mask-out", "i32", f"Map x to zero for {a} <= x < {b}. Keep all other values.", (
        f"if x >= {a} && x < {b} {{ 0 }} else {{ x }}"), lambda x: 0 if x in range(a, b) else x


def arrays(a, b):
    hit = f"x == {a} || x == {b}"
    either = lambda x: x in (a, b)
    yield 3, "prefix", "usize", f"How many leading elements of xs equal {a} or {b}?", (
        _scan("", f"if x != {a} && x != {b} {{ return i; }}", "xs.len()")), (
        lambda xs: len(list(takewhile(either, xs))))
    yield 3, "last", "usize", f"Return the last index in xs containing {a} or {b}, else xs.len().", (
        _scan("let mut j = xs.len();", f"if {hit} {{ j = i; }}", "j")), (
        lambda xs: max((i for i,x in enumerate(xs) if either(x)), default=len(xs)))
    yield 3, "balance", "i32", f"Count {a} in xs and subtract the count of {b}.", (
        _scan("let mut n = 0;", f"if x == {a} {{ n += 1; }} if x == {b} {{ n -= 1; }}", "n")), (
        lambda xs: xs.count(a)-xs.count(b))
    yield 3, "all", "bool", f"Is each value of xs either {a} or {b}? Accept an empty slice.", (
        _scan("", f"if x != {a} && x != {b} {{ return false; }}", "true")), (
        lambda xs: all(map(either, xs)))
    yield 3, "suffix", "usize", f"Count trailing elements of xs in the inclusive range [{a}, {b}].", (
        _scan("let mut n = 0;", f"if x >= {a} && x <= {b} {{ n += 1; }} else {{ n = 0; }}", "n")), (
        lambda xs: len(list(takewhile(lambda x: a <= x <= b, reversed(xs)))))
    yield 4, "longest", "usize", f"Find the longest uninterrupted stretch in xs made of {a} and/or {b}. Return its length.", (
        _scan("let mut n = 0; let mut best = 0;",
              f"if {hit} {{ n += 1; if n > best {{ best = n; }} }} else {{ n = 0; }}", "best")), (
        lambda xs: max((len(list(g)) for ok,g in groupby(xs, either) if ok), default=0))
    yield 4, "subsequence", "bool", f"Does {a} appear somewhere before {b} in xs? They need not be adjacent.", (
        _scan("let mut seen = false;", f"if x == {a} {{ seen = true; }} if seen && x == {b} {{ return true; }}", "false")), (
        lambda xs: a in xs and b in xs[xs.index(a)+1:])
    yield 4, "crossings", "usize", f"Count adjacent pairs in xs that go from below {a} to above {b}.", (
        _scan("let mut n = 0;", f"if i > 0 && xs[i-1] < {a} && x > {b} {{ n += 1; }}", "n")), (
        lambda xs: sum(x < a and y > b for x,y in zip(xs, xs[1:])))
    yield 4, "more", "bool", f"Is {a} more common than {b} in xs?", (
        _scan("let mut n = 0;", f"if x == {a} {{ n += 1; }} if x == {b} {{ n -= 1; }}", "n > 0")), (
        lambda xs: xs.count(a) > xs.count(b))
    yield 4, "alternations", "usize", f"Count adjacent changes from {a} to {b} or from {b} to {a} in xs.", (
        _scan("let mut n = 0;", f"if i > 0 && ((xs[i-1] == {a} && x == {b}) || (xs[i-1] == {b} && x == {a})) {{ n += 1; }}", "n")), (
        lambda xs: sum({x,y} == {a,b} for x,y in zip(xs, xs[1:])))


def tasks():
    pairs = [(a,b) for a in range(101,126) for b in range(171,191)]
    Random(1219).shuffle(pairs)
    for a,b in pairs:
        for level, family, result, prompt, body, oracle in (*scalars(a,b), *arrays(a,b)):
            key = f"rl-train-extra-{family}-{a}-{b}"
            rng = Random(key)
            if level <= 2:
                arg = "x: i32"
                values = [1, a-1, b+1, 0, a, b, a+1, b-1, 2*a, 2*b, a*b, *rng.sample(range(500, 1000), 4)]
                if family != "remainder":
                    values += [-a, -b, -1]
                samples = [(str(x), x) for x in values]
            else:
                arg = "xs: &[i32]"
                values = [[], [a+1], [b,a], [a], [b], [0], [a,b], [a,b,a,b], [a,b,b],
                          [a-1,b+1], [a,0,b], [a,a,0,b], [0,a,b,0,a], [a+1,b-1,a-1],
                          *[rng.choices([0,-7,a-1,a,b,b+1], k=n) for n in (7,12,17)]]
                samples = [("&"+str(xs), xs) for xs in values]
            checks = [[arg_text, str(oracle(x)).lower()] for arg_text,x in samples]
            yield dict(version=VERSION, id=key, split="train", kind="rl", family=family,
                       level=level, pair=[a,b], prompt=prompt+" Return only the missing Rust body.",
                       prefix=f"pub const fn solve({arg}) -> {result} {{\n    ", suffix="\n}",
                       answer=body, checks=checks, public=checks[:3], hidden=checks[3:],
                       max_new_tokens=(80,96,160,208)[level-1])


def build(tokenizer, out):
    codec = Tokenizer.load(tokenizer)
    rows = list(tasks())
    require(len(rows) == len(set(t["prompt"] for t in rows)) == len(set(t["id"] for t in rows)) == 10000,
            "check task count")
    for t in rows:
        require(len(set(x for x,_ in t["checks"])) == len(t["checks"]) and
                len(set(y for _,y in t["hidden"])) >= 2 and valid_body(t["answer"]),
                f"invalid task {t['id']}")
        require(len(render(t, codec)["prompt_ids"])+t["max_new_tokens"] <= 512 and
                len(codec.encode(t["answer"].encode())) < t["max_new_tokens"], "context exceeded")
    verify_oracles(rows)
    controls = []
    for task in rows[:20]:
        controls += [(task, task["answer"]), (task, "false" if "bool" in task["prefix"] else "0")]
    scores = score_batch(controls, workers=2)
    require(all(r["hidden_pass"] for r in scores[::2]) and
            all(not r["hidden_pass"] and r["compiled"] for r in scores[1::2]), "reward check failed")
    with TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp)
        private = root/"train.jsonl"
        requests = root/"train-requests.jsonl"
        with private.open("x") as f, requests.open("x") as q:
            for t in rows:
                print(json.dumps(t), file=f)
                print(json.dumps(render(t, codec)), file=q)
        report = dict(training_only=True, rows=len(rows), families=Counter(t["family"] for t in rows),
                      assertions=sum(len(t["checks"]) for t in rows), negative_controls=20,
                      generator_sha256=digest(Path(__file__)), tokenizer_sha256=digest(tokenizer),
                      sha256=digest(private), requests_sha256=digest(requests))
        (root/"report.json").write_text(json.dumps(report, indent=2)+"\n")
        require(not out.exists(), "choose a fresh output path")
        root.rename(out)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.tokenizer, args.out)

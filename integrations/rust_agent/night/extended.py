"""Additional verified Rust tasks, including unseen language and a transfer probe."""
import argparse
import json
from pathlib import Path
from random import Random

from ..contracts import Tokenizer, digest, require
from ..evaluation.runner import Checker
from .build import encode, source, verify
from .tasks import GROUPS, INPUTS, VARS

NAMES = ("solve", "compute", "apply", "score", "adjust", "convert", "evaluate")
SYMBOLS = ("+", "-", "*")
WORDS = (("plus", "minus", "times"), ("increased by", "decreased by", "multiplied by"))
LEADS = ("Return", "Calculate", "Give", "Compute", "Find", "Produce", "Output", "I need")


def op(v, n, k):
    return (v+n, v-n, v*n)[k]


def example(group, a, b, variant, var, rng, stage):
    """Build Rust source and independent expected results for compile-time cases."""
    x, k = var, variant % 3
    u, w = SYMBOLS[k], rng.choice(WORDS)[k]
    typ, ret = "i32", "i32"
    inputs = [(str(i), i) for i in (*INPUTS, a-1, a, a+1, b+1)]
    desc = rng.choice(LEADS) if stage == "extra" else (
        "Please compute" if stage == "wide" else "The required output is")
    name = rng.choice(NAMES) if stage != "transfer" else "transform"
    metadata = {}
    if group == "arithmetic":
        if variant < 3:
            prompt = f"whether {x} {w} {a} is at least {b}"
            answer = f"{x} {u} {a} >= {b}"
            ret = "bool"
            oracle = lambda i: op(i, a, k) >= b
        else:
            prompt = f"{a} {w} {x}, then add {b}"
            answer = f"{a} {u} {x} + {b}"
            oracle = lambda i: op(a, i, k) + b
    elif group == "branches":
        cmp = "<" if variant < 3 else ">"
        cond = "below" if cmp == "<" else "above"
        prompt = f"{x} {w} {b} when {x} is {cond} {a}. In all other cases use {a}"
        answer = f"if {x} {cmp} {a} {{ {x} {u} {b} }} else {{ {a} }}"
        oracle = lambda i: op(i, b, k) if (i < a if cmp == "<" else i > a) else a
    elif group == "functions":
        # Standalone bodies with both inputs from the caller.
        typ = "i32, other: i32"
        inputs = [(f"{i}, {j}", (i, j)) for i, j in
                  [(-5, 7), (0, 2), (3, -9), (4, 4), (0, 0), (25, -1), (1, 0), (0, 1)]]
        if variant < 3:
            prompt = f"{x} times {a}, {w} the product of other and {b}"
            answer = f"{x} * {a} {u} (other * {b})"
            oracle = lambda z: op(z[0]*a, z[1]*b, k)
        else:
            prompt = f"the sum of {x} and other, {w} {a}, then subtract {b}"
            answer = f"({x} + other) {u} {a} - {b}"
            oracle = lambda z: op(sum(z), a, k)-b
    elif group == "slices":
        typ = "&[i32]"
        arrays = [[], [0], [-2, 2], [a, b, a+1], [-7, 13, 24, 0, 5, 21, 6],
                  [1, 3, 5], [2, 4, 6], [a-1, a, a+1, 77, 88]]
        inputs = [("&"+str(z), z) for z in arrays]
        ix = f"{x}[i]"
        if variant < 3:
            cond, pred, phrase = (("<", lambda i: i < a, "below"),
                                  (">=", lambda i: i >= a, "at least"),
                                  ("==", lambda i: i == a, "equal to"))[k]
            rule = f"{ix} {cond} {a}"
            text = f"values {phrase} {a}"
        else:
            parity = a % 2
            rule = f"{ix} % 2 == 0" if not parity else f"{ix} % 2 != 0"
            text = ("odd" if parity else "even") + " values"
            pred = lambda i: i % 2 == parity
        plus = "1" if variant in (1, 4) else ix
        action = "count" if plus == "1" else "sum"
        start = 0 if variant == 5 else b
        prompt = f"the {action} of {text} in {x}" + (f", starting at {start}" if start else "")
        answer = (f"{{ let mut i = 0; let mut s = {start}; while i < {x}.len() "
                  f"{{ if {rule} {{ s += {plus}; }} i += 1; }} s }}")
        oracle = lambda z: start + sum(1 if plus == "1" else i for i in z if pred(i))
    elif group == "variants":
        typ, some, none, fallback = ("Option<i32>", "Some", "None", "None") if variant < 3 else (
            "Result<i32, i32>", "Ok", "Err(-1)", "Err(_)")
        inputs = [(f"{some}({i})", i) for i in INPUTS] + [(none, None)]
        prompt = f"{b} on failure. On {some}, use the inner value {w} {a} then subtract {b}"
        answer = f"match {x} {{ {some}(z) => z {u} {a} - {b}, {fallback} => {b} }}"
        oracle = lambda i: b if i is None else op(i, a, k)-b
    elif group == "repair":
        answer = f"{x} {u} {a} - {b}"
        oracle = lambda i: op(i, a, k)-b
        if variant < 3:
            bad = f"bad_var {u} {a} - {b}"
            error = "E0425"
            msg = "cannot find value `bad_var` in this scope"
            hint = "Use the function parameter"
        else:
            bad = f"Some({answer})"
            error = "E0308"
            msg = "mismatched types: expected i32, found Option<i32>"
            hint = "Keep the arithmetic and fix the return type"
        prompt = f"a correction for {bad}. error[{error}]: {msg}. {hint}"
        metadata = dict(broken=bad, diagnostic=error)
    else:
        require(group == "composition", "unknown category")
        # Operator trees differ from both reserved composition templates.
        prompt = f"the result of {x} {w} {a}, squared, then subtract {b}"
        answer = f"({x} {u} {a}) * ({x} {u} {a}) - {b}"
        oracle = lambda i: op(i, a, k)**2-b
    return dict(kind=group, prompt=f"{desc} {prompt}. Return just the missing expression.",
                name=name, prefix=f"pub const fn {name}({x}: {typ}) -> {ret} {{\n    ", suffix="\n}",
                answer=answer, checks=[(s, str(oracle(v)).lower()) for s, v in inputs],
                max_new_tokens=56, **metadata)


def make_more(n=6000):
    rng = Random(18291)
    rows = dict(extra=[], wide=[], transfer=[])
    used = set()
    for group in GROUPS:
        pairs = [(a, b) for a in range(1, 65) for b in range(1, 65) if a != b and max(a,b)>32]
        rng.shuffle(pairs)
        for stage, choices, total in [("wide", pairs[:128], 10), ("transfer", pairs[128:256], 16),
                                      ("extra", pairs[256:], n)]:
            i = 0
            while i < total:
                a, b = rng.choice(choices)
                x = rng.choice((*VARS, "values", "data", "items"))
                v = rng.randrange(6)
                task = example(group, a, b, v, x, rng, stage)
                key = (group, task["prefix"], task["answer"])
                if key in used:
                    continue
                used.add(key)
                rows[stage].append(dict(task, id=f"{stage}-{group}-{i}", pair=[a,b]))
                i += 1
    for tasks in rows.values():
        rng.shuffle(tasks)
    return rows


def prepare_more(root):
    codec = Tokenizer.load(root / "tokenizer.json")
    bank = {}
    splits = make_more()
    checker = Checker(True, 10)
    # Check both diagnostic families against the real compiler.
    for code in ("E0308", "E0425"):
        task = next(t for t in splits["extra"] if t.get("diagnostic") == code)
        status, msg = checker._compile(source(task, task["broken"], False))
        require(status == "error" and code in msg, msg)
    for split, rows in splits.items():
        print(f"Checking {split} ({len(rows)})", flush=True)
        verify(rows)
        path = root / (split + ".jsonl")
        with path.open("x") as f:
            for task in rows:
                encode(codec, task)
                print(json.dumps(task, separators=(",", ":")), file=f)
        bank[split] = dict(tasks=len(rows), sha256=digest(path))
    with (root / "extended.json").open("x") as f:
        json.dump(bank, f, indent=2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    prepare_more(cli.parse_args().root)

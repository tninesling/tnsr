"""Deterministic Rust function-body tasks with independent host-language oracles."""
from itertools import groupby
from random import Random

from ..contracts import VERSION, require

# Reserve pairs across *all* families and variable names. Both splits use the
# same task grammar. This measures interpolation, not transfer to new families.
SIZES = {"train": 128, "dev": 24}
BUDGET = {1: 48, 2: 64, 3: 144, 4: 208}


def _sequences(a, b, rng):
    edge = [a-1, a, b, b+1]
    yield []
    yield [a, b]
    yield [-3, a+1, b, b+1]
    for x in edge:
        yield [x]
    yield edge
    yield edge[::-1]
    yield [b, b, a, a, b, a]
    yield [a, b, a, b, b]
    yield [a, b, a, b, a, b]
    yield [a, a, b, b, a, b]
    for n in (5, 12, 16):
        yield rng.choices([*edge, -8, 0, a+1, b-1], k=n)


def _scan(init, update, result):
    return (f"let mut i = 0; {init}\n"
            "while i < xs.len() {\n"
            "    let x = xs[i];\n"
            f"    {update}\n"
            "    i += 1;\n"
            f"}}\n{result}")


def _balanced(xs, a, b):
    deltas = [(x == a) - (x == b) for x in xs]
    return sum(deltas) == 0 and all(sum(deltas[:i]) >= 0 for i in range(len(xs)))


def _families(a, b):
    """Level, family, signature, instruction, Rust reference, independent oracle."""
    inside = f"x >= {a} && x <= {b}"
    yield (1, "affine", "i32", "i32", f"Return {a} times x plus {b}.",
           f"{a} * x + {b}", lambda x: x*a+b)
    yield (2, "clamp", "i32", "i32", f"Clamp x to the inclusive interval [{a}, {b}].",
           f"if x < {a} {{ {a} }} else if x > {b} {{ {b} }} else {{ x }}",
           lambda x: max(a, min(b, x)))
    yield (3, "count", "&[i32]", "usize", f"Count the elements of xs in [{a}, {b}] inclusive.",
           _scan("let mut n = 0;", f"if {inside} {{ n += 1; }}", "n"),
           lambda xs: sum(a <= x <= b for x in xs))
    yield (4, "runs", "&[i32]", "usize",
           f"Return the number of separate runs of values in [{a}, {b}] inclusive in xs.",
           _scan("let mut n = 0; let mut prev = false;",
                 f"let hit = {inside}; if hit && prev == false {{ n += 1; }} prev = hit;", "n"),
           lambda xs: sum(hit for hit, _ in groupby(a <= x <= b for x in xs)))

    yield (1, "interval", "i32", "bool", f"Return whether {a} <= x < {b}.",
           f"x >= {a} && x < {b}", lambda x: x in range(a, b))
    yield (2, "offset", "i32", "i32", f"Subtract {b} from x if x exceeds {a}. Otherwise add {b} to x.",
           f"if x > {a} {{ x - {b} }} else {{ x + {b} }}",
           lambda x: x + (-b if x > a else b))
    yield (3, "outside", "&[i32]", "i32",
           f"Sum values of xs strictly below {a} or strictly above {b}.",
           _scan("let mut total = 0;", f"if x < {a} || x > {b} {{ total += x; }}", "total"),
           lambda xs: sum(xs)-sum(x for x in xs if a <= x <= b))
    yield (4, "markers", "&[i32]", "bool",
           f"Treat {a} as open and {b} as close. Ignore other values. Are the markers balanced in xs?",
           _scan("let mut depth = 0;",
                 f"if x == {a} {{ depth += 1; }} else if x == {b} {{ depth -= 1; }} "
                 "if depth < 0 { return false; }", "depth == 0"),
           lambda xs: _balanced(xs, a, b))

    yield (1, "either", "i32", "bool", f"Return true when x equals {a} or {b}, false otherwise.",
           f"x == {a} || x == {b}", lambda x: x in (a, b))
    yield (2, "optional", "Option<i32>", "i32",
           f"Add {a} to the value in x if present. Return {b} if absent.",
           f"match x {{ Some(v) => v + {a}, None => {b} }}",
           lambda x: b if x is None else x+a)
    yield (3, "find", "&[i32]", "usize",
           f"Return the first index of {a} or {b} in xs, or xs.len() if missing.",
           _scan("", f"if x == {a} || x == {b} {{ return i; }}", "xs.len()"),
           lambda xs: next((i for i, x in enumerate(xs) if x in (a, b)), len(xs)))
    yield (4, "neighbors", "&[i32]", "usize",
           f"Count consecutive pairs in xs where {a} is immediately followed by {b}.",
           _scan("let mut n = 0;",
                 f"if i > 0 && xs[i-1] == {a} && x == {b} {{ n += 1; }}", "n"),
           lambda xs: list(zip(xs, xs[1:])).count((a, b)))


def _cases(arg, a, b, oracle, rng):
    if arg == "&[i32]":
        samples = (("&" + str(xs), xs) for xs in _sequences(a, b, rng))
    else:
        inputs = dict.fromkeys([-3, a, b+1, 0, 1, a-1, a+1, b-1, b, 29, 38, -53,
                                *rng.sample(range(-99, 100), 6)])
        if arg == "Option<i32>":
            samples = [("None", None), *((f"Some({x})", x) for x in inputs)]
        else:
            samples = [(str(x), x) for x in inputs]
    return [[text, str(oracle(value)).lower()] for text, value in samples]


def tasks(split):
    """Trusted evaluator records. Only the fields selected by harness.render go to the policy."""
    require(split in SIZES, "expected train or dev")
    pairs = [(a, b) for a in range(2, 21) for b in range(a+3, 28)]
    Random(4080).shuffle(pairs)
    start = 0 if split == "train" else SIZES["train"]
    for a, b in pairs[start:start+SIZES[split]]:
        for level, family, arg, result, prompt, body, oracle in _families(a, b):
            key = f"rl-{split}-{family}-{a}-{b}"
            name = "xs" if arg == "&[i32]" else "x"
            checks = _cases(arg, a, b, oracle, Random(key))
            require(len(set(k for k, _ in checks)) == len(checks), "duplicate inputs")
            yield dict(version=VERSION, id=key, split=split, kind="rl", family=family,
                       level=level, pair=[a, b], prompt=prompt + " Return only the missing Rust body.",
                       prefix=f"pub const fn solve({name}: {arg}) -> {result} {{\n    ",
                       suffix="\n}", max_new_tokens=BUDGET[level], answer=body, checks=checks,
                       public=checks[:3], hidden=checks[3:])

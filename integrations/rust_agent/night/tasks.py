"""Rust-only short function curriculum. No test answer is used in a prompt."""
from random import Random

from ..contracts import require

GROUPS = ("arithmetic", "branches", "functions", "slices", "variants", "repair", "composition")
GOALS = (95, 85, 70, 50, 40, 30, 25)
VARS = ("x", "n", "value", "arg", "num", "v", "y", "input")
INPUTS = (-37, -4, 0, 1, 3, 9, 22, 33, 73)
LEADS = {
    "train": ("Return", "Compute", "Give", "Find", "Calculate"),
    "dev": ("Please return",),
    "test": ("The result should be", "Your function should return"),
}


def problem(group, a, b, variant, var, lead, novel=False):
    x = var
    arg, ret, kind = "i32", "i32", group
    inputs = [(str(i), i) for i in (*INPUTS, a, a + 1)]
    if group == "arithmetic":
        if variant == 0:
            prompt, expr = f"{x} plus {a} minus {b}", f"{x} + {a} - {b}"
            oracle = lambda i: i + a - b
        elif variant == 1:
            prompt, expr = f"whether {x} exceeds {a} and is below {a+b}", f"{x} > {a} && {x} < {a+b}"
            ret = "bool"
            oracle = lambda i: a < i < a+b
        else:
            prompt, expr = f"whether {x} plus {a} exceeds {b}", f"{x} + {a} > {b}"
            ret = "bool"
            oracle = lambda i: i + a > b
    elif group == "branches":
        if variant == 0:
            prompt = f"{a} if {x} is negative, otherwise {b}"
            expr = f"if {x} < 0 {{ {a} }} else {{ {b} }}"
            oracle = lambda i: a if i < 0 else b
        elif variant == 1:
            prompt = f"{x} plus {b} if {x} exceeds {a}, otherwise {x}"
            expr = f"if {x} > {a} {{ {x} + {b} }} else {{ {x} }}"
            oracle = lambda i: i + b if i > a else i
        else:
            prompt = f"{x} minus {b} if {x} is below {a}, otherwise {x}"
            expr = f"if {x} < {a} {{ {x} - {b} }} else {{ {x} }}"
            oracle = lambda i: i - b if i < a else i
    elif group == "functions":
        if variant == 0:
            prompt, expr = f"{x} times {a} plus {b}", f"{x} * {a} + {b}"
            oracle = lambda i: i*a + b
        elif variant == 1:
            prompt, expr = f"{x} times {a} minus {b}", f"{x} * {a} - {b}"
            oracle = lambda i: i*a - b
        else:
            prompt, expr = f"the sum of {x} and {a}, multiplied by {b}", f"({x} + {a}) * {b}"
            oracle = lambda i: (i+a)*b
    elif group == "slices":
        arg = "&[i32]"
        arrays = [[-3, 1, 7, 2], [4, 8, -9, 5], [0, 0, 0, 0], [9, -8, -5, -3], [-1, 9, 0, 7]]
        if variant == 2:
            arrays.extend([[], [a], [a+1], [a-1, a, a+2], [55, 17, -1, 65, 3, 22]])
            prompt = f"the sum of elements of {x} above {a}, starting at {b}. Use a while loop"
            expr = (f"{{ let mut i = 0; let mut s = {b}; while i < {x}.len() "
                    f"{{ if {x}[i] > {a} {{ s += {x}[i]; }} i += 1; }} s }}")
            oracle = lambda z: sum(y for y in z if y > a) + b
        else:
            prompt = f"element {variant} of {x} times {a} plus element {variant+1} times {b} (zero based)"
            expr = f"{x}[{variant}] * {a} + {x}[{variant+1}] * {b}"
            oracle = lambda z: z[variant]*a + z[variant+1]*b
        inputs = [("&"+str(z), z) for z in arrays]
    elif group == "variants":
        arg, ok, missing, fallback = ("Option<i32>", "Some", "None", "None") if variant != 1 else (
            "Result<i32, i32>", "Ok", "Err(99)", "Err(_)")
        inputs = [(f"{ok}({i})", i) for i in INPUTS] + [(missing, None)]
        op, symbol = ("times", "*") if variant == 2 else ("plus", "+")
        prompt = f"the {ok} value {op} {a}, or {b} otherwise"
        expr = f"match {x} {{ {ok}(z) => z {symbol} {a}, {fallback} => {b} }}"
        oracle = lambda i: b if i is None else (i*a if variant == 2 else i+a)
    elif group == "repair":
        symbol = ("+", "-", "*")[variant]
        expr = f"({x} {symbol} {a}) + {b}"
        prompt = f"the fixed expression. Broken: (missing {symbol} {a}) + {b}. error[E0425]: cannot find value `missing` in this scope. Use the parameter"
        oracle = lambda i: (i+a, i-a, i*a)[variant] + b
    else:
        require(group == "composition", "unknown group")
        if novel:
            # Reserve these operator trees completely for the final benchmark.
            if variant == 0:
                prompt = f"{x} times {a} plus {b} if {x} is negative, otherwise {x} minus {b}"
                expr = f"if {x} < 0 {{ {x} * {a} + {b} }} else {{ {x} - {b} }}"
                oracle = lambda i: i*a+b if i < 0 else i-b
            else:
                prompt = f"the difference of {x} and {a}, multiplied by {b}, plus {a}"
                expr = f"({x} - {a}) * {b} + {a}"
                oracle = lambda i: (i-a)*b+a
        elif variant == 0:
            prompt = f"{x} times {a} if {x} is negative, otherwise {x} minus {b}"
            expr = f"if {x} < 0 {{ {x} * {a} }} else {{ {x} - {b} }}"
            oracle = lambda i: i*a if i < 0 else i-b
        else:
            prompt = f"the difference of {x} and {a}, multiplied by {b}"
            expr = f"({x} - {a}) * {b}"
            oracle = lambda i: (i-a)*b
    return dict(kind=kind, prompt=f"{lead} {prompt}. Return just the missing expression.",
                prefix=f"pub const fn solve({x}: {arg}) -> {ret} {{\n    ", suffix="\n}",
                answer=expr, checks=[(s, str(oracle(v)).lower()) for s, v in inputs], max_new_tokens=48)


def make_splits(train_per_group=3600, dev_per_group=12, test_per_group=80):
    out = {k: [] for k in LEADS}
    rng = Random(4080)
    for group in GROUPS:
        # A pair of operands is confined to a single split within its family,
        # independent of variable names and prompt wording.
        pairs = [(a, b) for a in range(1, 33) for b in range(1, 33) if a != b]
        rng.shuffle(pairs)
        for split, choices, n in [("dev", pairs[:64], dev_per_group),
                                  ("test", pairs[64:224], test_per_group),
                                  ("train", pairs[224:], train_per_group)]:
            require(n <= len(choices)*len(VARS), "not enough distinct cases")
            for i in range(n):
                a, b = choices[i % len(choices)]
                v = rng.randrange(2 if group == "composition" else 3)
                x = VARS[(i // len(choices) + a + b) % len(VARS)]
                task = problem(group, a, b, v, x, rng.choice(LEADS[split]), split == "test")
                out[split].append(dict(task, id=f"{split}-{group}-{i}", pair=[a, b]))
    for rows in out.values():
        rng.shuffle(rows)
    return out

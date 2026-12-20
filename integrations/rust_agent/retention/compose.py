"""Compositional Rust requests sharing the same signature and hidden inputs.

A group fixes the input type, argument name and constants. Each condition is
crossed with every action except one reserved for evaluation. The oracle uses
host operations on complete lists, independent of the emitted Rust loops.
"""

from itertools import groupby, product
from textwrap import indent

from ..contracts import VERSION
from .long_tasks import BUDGET

DOMAINS = {"scalar": "i32", "optional": "Option<i32>",
           "fallible": "Result<i32, i32>", "slice": "&[i32]"}
# Choices are fixed before any model runs. Hold out the same pair across types.
RESERVED = {(i, (i + 3) % 8) for i in range(8)}
TRAIN_LIMITS = tuple(range(5, 69, 4))


def predicates(a):
    # The final phrase in each tuple is reserved for development.
    return [
        (f"x < {a}", lambda v: v < a,
         (f"below {a}", f"less than {a}", f"under {a}", f"strictly lower than {a}")),
        (f"x <= {a}", lambda v: v <= a,
         (f"at most {a}", f"no greater than {a}", f"{a} or lower", f"up to and including {a}")),
        (f"x > {a}", lambda v: v > a,
         (f"above {a}", f"greater than {a}", f"over {a}", f"strictly higher than {a}")),
        (f"x >= {a}", lambda v: v >= a,
         (f"at least {a}", f"no less than {a}", f"{a} or higher", f"{a} and upwards")),
        (f"x >= -{a} && x <= {a}", lambda v: abs(v) <= a,
         (f"in [-{a}, {a}]", f"within {a} of zero inclusive", f"between -{a} and {a} inclusive",
          f"of magnitude no larger than {a}")),
        (f"x < -{a} || x > {a}", lambda v: abs(v) > a,
         (f"outside [-{a}, {a}]", f"more than {a} away from zero", f"below -{a} or above {a}",
          f"of magnitude strictly greater than {a}")),
        (f"x > 0 && x <= {a}", lambda v: v in range(1, a+1),
         (f"in [1, {a}]", f"positive and at most {a}", f"from 1 through {a}",
          f"above zero but no higher than {a}")),
        (f"x >= -{a} && x < 0", lambda v: v in range(-a, 0),
         (f"in [-{a}, -1]", f"negative and at least -{a}", f"from -{a} through -1",
          f"below zero but no lower than -{a}")),
    ]


def transforms(b):
    return [
        (f"x + {b}", lambda v: v+b, (f"add {b}", f"increase it by {b}", f"raise it by {b}")),
        (f"x - {b}", lambda v: v-b, (f"subtract {b}", f"decrease it by {b}", f"take {b} off")),
        (f"x * {b}", lambda v: v*b, (f"multiply it by {b}", f"scale it by {b}", f"return {b} times it")),
        (f"{b} - x", lambda v: b-v, (f"subtract it from {b}", f"return {b} minus it",
                                     f"negate it and add {b}")),
        (str(b), lambda _: b, (f"replace it with {b}", f"return {b}", f"override it with {b}")),
        (f"x * x + {b}", lambda v: v**2+b, (f"square it then add {b}", f"add {b} to its square",
                                             f"return its square plus {b}")),
        (f"(x + {b}) * 2", lambda v: 2*v+2*b, (f"add {b} then double the result",
                                               f"double the sum of it and {b}",
                                               f"increase it by {b} before doubling")),
        (f"x * x - {b}", lambda v: v**2-b, (f"square it then subtract {b}",
                                             f"subtract {b} from its square",
                                             f"return its square minus {b}")),
    ]


def numbers(a):
    return [-2**31, -a-1, -a, -a+1, -2, -1, 0, 1, 2, a-1, a, a+1, 2**31-1]


def scalar(domain, arg, a, b, condition, action, rng, dev):
    expr, accept, phrases = predicates(a)[condition]
    value, change, verbs = transforms(b)[action]
    phrase = phrases[-1] if dev else rng.choice(phrases[:-1])
    verb = verbs[-1] if dev else rng.choice(verbs[:-1])
    inputs = numbers(a)
    if domain == "scalar":
        setup = f"let x = {arg} as i64;"
        intro = ""
        checks = [(str(v), v) for v in inputs]
        extra = []
    else:
        good, bad = ("Some", "None") if domain == "optional" else ("Ok", "Err(_)")
        setup = f"let x = match {arg} {{ {good}(n) => n as i64, {bad} => return -1 }};"
        if domain == "optional":
            intro = ("Return -1 for None. For Some, " if dev else rng.choice([
                "A missing reading should give -1. Otherwise, ",
                "Default to -1 if the field is missing. For a supplied value, ",
                "Handle None by returning -1. For the inner number, ",
                "No sample means -1. If present, ",
            ]))
        else:
            intro = ("An error always gives -1. On success, " if dev else rng.choice([
                "Use -1 when parsing fails. For a parsed number, ",
                "Map Err to -1. For the Ok value, ",
                "If the read failed, return -1. Otherwise, ",
                "Ignore the error code and use -1 for any failure. On success, ",
            ]))
        checks = [(f"{good}({v})", v) for v in inputs]
        extra = [(s, "-1") for s in (["None"] if domain == "optional" else ["Err(0)", "Err(99)"])]
    if dev:
        request = f"leave the number alone unless it is {phrase}. In that case {verb}."
    else:
        request = rng.choice([
            f"if the number is {phrase}, {verb}. Otherwise keep it.",
            f"check whether the value is {phrase}. If so, {verb}. If not, pass it through.",
            f"keep values unchanged unless they are {phrase}. For matching values, {verb}.",
            f"apply this rule only to numbers {phrase}. For those, {verb}. Leave the rest alone.",
            f"preserve the original number by default. When it is {phrase}, {verb}.",
        ])
    prompt = intro + request if intro else request[0].upper() + request[1:]
    body = (f"// Widen before doing arithmetic.\n{setup}\n"
            f"if {expr} {{ {value} }} else {{ x }}")
    return prompt, body, [(s, str(change(v) if accept(v) else v)) for s, v in checks] + extra


def reduce_values(action, xs, accept):
    indices = [i for i, v in enumerate(xs) if accept(v)]
    runs = [sum(1 for _ in group) for hit, group in groupby(xs, accept) if hit]
    return (len(indices), sum(xs[i] for i in indices),
            indices[0] if indices else -1, indices[-1] if indices else -1,
            xs[indices[0]] if indices else 0, xs[indices[-1]] if indices else 0,
            max(runs, default=0), len(runs))[action]


def reductions():
    # Initial accumulator, update on match, and the request.
    return [
        (0, "out += 1;", ("Count the entries", "How many entries are", "Give the number of items")),
        (0, "out += x as i128;", ("Sum the entries", "Add up all readings", "Total the items")),
        (-1, "return i as i128;", ("Find the first index with a value", "Locate the earliest index with a reading", "Give the leftmost index with a value")),
        (-1, "out = i as i128;", ("Find the last index with a value", "Locate the latest index with a reading", "Give the rightmost index with a value")),
        (0, "return x as i128;", ("Return the first value", "Give the earliest reading", "Pick the leftmost number")),
        (0, "out = x as i128;", ("Return the last value", "Give the latest reading", "Pick the rightmost number")),
        (0, "run += 1; if run > out { out = run; }", ("Find the longest run length of entries", "Measure the longest streak of readings", "How many consecutive items at most are")),
        (0, "if run == 0 { out += 1; } run += 1;", ("Count maximal runs of entries", "Count separate streaks of readings", "How many maximal contiguous groups contain only items")),
    ]


def slices(arg, a, condition, action, rng, dev):
    expr, accept, phrases = predicates(a)[condition]
    init, update, requests = reductions()[action]
    phrase = phrases[-1] if dev else rng.choice(phrases[:-1])
    start = requests[-1] if dev else rng.choice(requests[:-1])
    prompt = f"{start} {phrase}" + ("?" if start.startswith("How") else ".")
    if action in (2, 3):
        prompt += " Index from zero and use -1 if absent."
    elif action in (4, 5):
        prompt += " Return zero if there is no match."
    elif action == 6:
        prompt += " Use zero if there are none."
    edge = numbers(a)
    cases = [[], edge, edge[::-1], [a, -a, a, -a], [0, 1, a, a+1, a, -1, -a],
             [a+1, a+1, a, a+1, 0, -a-1, -a-1], [1, 0, 1, 1, 0, 1], [-2, -1, 1, 0]]
    cases.extend([v] for v in edge)
    checks = [("&" + str(xs), str(reduce_values(action, xs, accept))) for xs in cases]
    if not dev:
        prompt = rng.choice(["", "", "", "I have a series of sensor readings. ",
                             "The samples are in chronological order. ",
                             "I'm summarizing a batch of scores. "]) + prompt
    run = "let mut run = 0_i128;\n" if action >= 6 else ""
    reset = " else { run = 0; }" if action >= 6 else ""
    # Early returns need only the default literal at the end.
    early = action in (2, 4)
    accumulator = "" if early else f"let mut out = {init}_i128;\n"
    result = str(init) if early else "out"
    body = (f"// Scan in input order.\n{run}{accumulator}"
            f"let mut i = 0;\nwhile i < {arg}.len() {{\n"
            f"    let x = {arg}[i];\n    if {expr} {{ {update} }}{reset}\n"
            f"    i += 1;\n}}\n{result}")
    return prompt, body, checks


def groups(split):
    # Same constants and input names for each group, including the test pairs.
    limits = {"train": TRAIN_LIMITS, "dev": (31,), "test": TRAIN_LIMITS[::2]}[split]
    for domain, ty in DOMAINS.items():
        for a in limits:
            # Vary the requested action constant independently of the threshold.
            if domain != "slice" and split != "dev" and a >= 37:
                continue
            args = ("items", "samples", "data", "values") if domain == "slice" else ("input", "value", "n", "reading")
            amounts = (0,) if domain == "slice" else ((7,) if split == "dev" else (3, 11))
            for b in amounts:
                yield domain, ty, args[(a // 4) % len(args)], a, b


def generate(split, rng):
    for domain, ty, arg, a, b in groups(split):
        output = "i128" if domain == "slice" else "i64"
        prefix = f"pub const fn solve({arg}: {ty}) -> {output} {{\n"
        for cond, action in product(range(8), repeat=2):
            if ((cond, action) in RESERVED) != (split == "test"):
                continue
            if domain == "slice":
                parts = slices(arg, a, cond, action, rng, split == "dev")
            else:
                parts = scalar(domain, arg, a, b, cond, action, rng, split == "dev")
            prompt, body, checks = parts
            yield dict(version=VERSION, id=f"compose-{split}-{domain}-{a}-{b}-{cond}-{action}",
                       kind="long", split=split, family=f"{domain}-{cond}-{action}",
                       domain=domain, condition=cond, action=action, pair=[a, b],
                       name="solve", prefix=prefix, suffix="\n}", prompt=prompt,
                       answer=indent(body, "    "), checks=checks, max_new_tokens=BUDGET)

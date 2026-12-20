"""Rust slice requests with independent list-comprehension oracles."""
from itertools import groupby


def scan(init, update, result):
    return (f"{init}let mut i = 0;\nwhile i < xs.len() {{\n"
            "    let x = xs[i];\n"
            f"    {update}\n    i += 1;\n}}\n{result}")


def cases(a, b, other, wording, kind):
    lo, hi = a - 1, b + 1
    mid = (a + b) // 2
    samples = [[], [a], [b], [lo], [mid], [mid, mid], [a, b, b, a], [a, mid, a, -1, b],
               [b, lo, hi, a, b, hi, b, b], [lo, a, mid, b, hi], [b, b, b, a, a]]
    arg = "xs: &[i32]"
    predicates = (
        (f"x >= {a} && x <= {b}", f"x < {a} || x > {b}",
         f"in [{a}, {b}]", f"outside [{a}, {b}]", lambda n: a <= n <= b),
        (f"x == {a} || x == {b}", f"x != {a} && x != {b}",
         f"equal to {a} or {b}", f"equal to neither {a} nor {b}", lambda n: n in (a, b)),
        (f"x > {a} && x < {b}", f"x <= {a} || x >= {b}",
         f"strictly between {a} and {b}", f"at most {a} or at least {b}", lambda n: a < n < b),
        (f"x >= {a} && x < {b}", f"x < {a} || x >= {b}",
         f"in [{a}, {b})", f"outside [{a}, {b})", lambda n: a <= n < b),
        (f"x > {a} && x <= {b}", f"x <= {a} || x > {b}",
         f"in ({a}, {b}]", f"outside ({a}, {b}]", lambda n: a < n <= b),
    )
    yes, no, inside, outside, predicate = predicates[kind]
    test, desc = (no, outside) if other else (yes, inside)

    def matches(n):
        return predicate(n) != other

    prompt = (
        f"How many values in xs are {desc}?",
        f"Count entries {desc} in xs. Include duplicates.",
        f"Filter xs to keep values {desc}. Return the length after filtering.",
        f"Report the number of elements of xs that are {desc}.",
    )[wording]
    yield ("filter_count", arg, "usize", prompt,
           scan("let mut n = 0;\n", f"if {test} {{ n += 1; }}", "n"),
           lambda xs: len(list(filter(matches, xs))), samples)

    first = not other
    order = "first" if first else "last"
    size = "smallest" if first else "largest"
    prompt = (
        f"Find the {order} index of a value {inside} in xs.",
        f"For entries {inside} in xs, return the {size} matching index.",
        f"Search xs for values {inside}. Report the {order} position.",
        f"Locate the {order} entry {inside} in xs and give its index.",
    )[wording] + " Use zero-based indexing and return xs.len() if there is no match."
    yield ("locate", arg, "usize", prompt,
           scan("" if first else "let mut found = xs.len();\n",
                f"if {yes} {{ {'return i;' if first else 'found = i;'} }}",
                "xs.len()" if first else "found"),
           lambda xs: (min if first else max)((i for i, v in enumerate(xs) if predicate(v)),
                                             default=len(xs)), samples)

    prompt = (
        f"Count maximal consecutive blocks of values {desc} in xs.",
        f"How many separate runs of elements {desc} does xs contain?",
        f"In xs, count groups of entries {desc}. Adjacent matches belong to one group.",
        f"Count the starts of runs of values {desc} in xs.",
    )[wording]
    yield ("block_count", arg, "usize", prompt,
           scan("let mut runs = 0;\nlet mut active = false;\n",
                f"let hit = {test};\n    if hit && !active {{ runs += 1; }}\n    active = hit;", "runs"),
           lambda xs: sum(hit for hit, _ in groupby(xs, matches)), samples)

    quantifier = "all" if other else "any"
    empty = "true" if other else "false"
    prompt = (
        f"Are all values of xs {inside}?" if other else f"Is any value of xs {inside}?",
        f"Check whether {'each entry' if other else 'at least one entry'} of xs is {inside}.",
        f"Return true when {quantifier} of the values in xs are {inside}.",
        f"Test if {'every' if other else 'some'} element of xs is {inside}.",
    )[wording] + f" Return {empty} for an empty slice."
    yield ("quantify", arg, "bool", prompt,
           scan("", f"if {no if other else yes} {{ return {'false' if other else 'true'}; }}", empty),
           lambda xs: (all if other else any)(map(predicate, xs)), samples)

    prompt = (
        f"How long is the longest uninterrupted run of values {desc} in xs?",
        f"Return the greatest length of a contiguous subarray of xs whose entries are {desc}.",
        f"Measure the largest block of consecutive elements {desc} in xs by element count.",
        f"Find the longest streak of entries {desc} in xs. Return its length.",
    )[wording] + " Use 0 if none qualify."
    yield ("longest_block", arg, "usize", prompt,
           scan("let mut best = 0;\nlet mut len = 0;\n",
                f"if {test} {{\n        len += 1;\n        if len > best {{ best = len; }}"
                "\n    } else {\n        len = 0;\n    }", "best"),
           lambda xs: max((len(list(g)) for hit, g in groupby(xs, matches) if hit), default=0),
           samples)

    x, y = (b, a) if other else (a, b)
    prompt = (
        f"How many occurrences of {x} are immediately followed by {y} in xs?",
        f"Scan xs and count consecutive pairs [{x}, {y}] in that order.",
        f"Report the number of times {y} comes directly after {x} in xs.",
        f"Count transitions from {x} to {y} between adjacent entries of xs.",
    )[wording]
    yield ("directed_edge", arg, "usize", prompt,
           scan("let mut n = 0;\n", f"if i > 0 && xs[i - 1] == {x} && x == {y} {{ n += 1; }}", "n"),
           lambda xs: list(zip(xs, xs[1:])).count((x, y)), samples)

    prompt = (
        f"Count {x} values before the first {y} in xs.",
        f"Stop at the first {y} in xs. How many occurrences of {x} came earlier?",
        f"Scan xs up to the first {y} and return how often {x} appears in that prefix.",
        f"Report the number of {x} entries in xs until you encounter {y}.",
    )[wording] + f" Use the entire slice if {y} is absent."
    yield ("sentinel_count", arg, "usize", prompt,
           scan("let mut count = 0;\n",
                f"if x == {y} {{ break; }}\n    if x == {x} {{ count += 1; }}", "count"),
           lambda xs: xs[:xs.index(y) if y in xs else len(xs)].count(x), samples)

    prompt = (
        f"Does {x} occur more often than {y} in xs?",
        f"Compare counts in xs. Return true only if the frequency of {x} exceeds that of {y}.",
        f"Check if xs contains strictly fewer copies of {y} than of {x}.",
        f"Have we seen {x} more times than {y} across xs? Ties return false.",
    )[wording]
    yield ("frequency_order", arg, "bool", prompt,
           scan("let mut left = 0usize;\nlet mut right = 0usize;\n",
                f"if x == {x} {{ left += 1; }}\n    if x == {y} {{ right += 1; }}",
                "left > right"),
           lambda xs: xs.count(x) > xs.count(y), samples)

    prompt = (
        f"Is there a {x} somewhere before a {y} in xs?",
        f"Test whether [{x}, {y}] is a subsequence of xs. The entries may be separated.",
        f"Find an occurrence of {x} followed later by {y} in xs. Return whether this is possible.",
        f"Does xs contain {y} with at least one {x} somewhere to its left?",
    )[wording]
    yield ("ordered_pair", arg, "bool", prompt,
           scan("let mut seen = false;\n",
                f"if x == {x} {{ seen = true; }}\n    if seen && x == {y} {{ return true; }}", "false"),
           lambda xs: x in xs and y in xs[xs.index(x)+1:], samples)

    prompt = (
        f"Return the length of the longest suffix of xs made up of values {desc}.",
        f"Starting from the right, count consecutive values {desc} in xs. Stop at the first failure.",
        f"How many trailing entries of xs are {desc}? Stop counting at the first nonmatch.",
        f"Find how many final entries of xs are {desc} without any gaps.",
    )[wording]
    yield ("trailing_count", arg, "usize", prompt,
           "let mut i = xs.len();\nwhile i > 0 {\n    let x = xs[i - 1];\n"
           f"    if {yes if other else no} {{ break; }}\n    i -= 1;\n}}\nxs.len() - i",
           lambda xs: next((i for i, v in enumerate(reversed(xs)) if not matches(v)), len(xs)), samples)

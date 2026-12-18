"""Handwritten Rust probes outside the generated prompt templates. Final only."""
import argparse
import json
from pathlib import Path

from ..contracts import Tokenizer, digest
from .build import encode, verify


def challenges():
    cases = []

    def add(kind, name, request, answer, tests, signature="x: i32", ret="i32"):
        cases.append(dict(id="challenge-"+name, name=name, kind=kind, prompt=request,
                          prefix=f"pub const fn {name}({signature}) -> {ret} {{\n    ",
                          suffix="\n}", answer=answer, max_new_tokens=64, checks=tests))

    ints = [-13, -4, -1, 0, 1, 2, 3, 9, 15, 21, 37]

    def numbers(fn):
        return [(str(n), str(fn(n)).lower()) for n in ints]

    add("arithmetic", "double", "Double the argument.", "x * 2", numbers(lambda n: n*2))
    add("arithmetic", "is_even", "Is the input even?", "x % 2 == 0", numbers(lambda n: n%2 == 0), ret="bool")
    add("arithmetic", "in_range", "Check if x lies between -4 and 9 inclusive.",
        "x >= -4 && x <= 9", numbers(lambda n: -4 <= n <= 9), ret="bool")
    add("branches", "non_negative", "Replace negative values with zero. Keep positive values.",
        "if x < 0 { 0 } else { x }", numbers(lambda n: max(0, n)))
    add("branches", "cap", "Limit the value to at most 15.",
        "if x > 15 { 15 } else { x }", numbers(lambda n: min(n, 15)))
    add("branches", "sign", "Give the sign of x as -1, 0 or 1.",
        "if x < 0 { -1 } else if x > 0 { 1 } else { 0 }", numbers(lambda n: int(n > 0)-int(n < 0)))
    add("functions", "area", "Find the area of a rectangle.", "width * height",
        [(f"{a}, {b}", str(a*b)) for a,b in [(3, 4), (0, 0), (1, 9), (5, 5), (6, 2)]], "width: i32, height: i32")
    add("functions", "square", "Square the integer.", "x * x", numbers(lambda n: n*n))
    add("functions", "next_odd", "What is the smallest odd integer strictly larger than x?",
        "if x % 2 == 0 { x + 1 } else { x + 2 }", numbers(lambda n: n+1+n%2))
    arrays = [[], [0], [1], [-4, -2, -1, 3, 9, 6], [4, 6, 8], [2, 1, 2, 0], [1, 3, 5]]
    for name, request, rule, term, f in [
        ("sum_even", "Return the sum of all even numbers.", "values[i] % 2 == 0", "values[i]",
         lambda z: sum(n for n in z if n%2 == 0)),
        ("positives", "How many elements are positive?", "values[i] > 0", "1",
         lambda z: sum(n > 0 for n in z)),
        ("sum_neg", "Add up just the negative entries.", "values[i] < 0", "values[i]",
         lambda z: sum(n for n in z if n < 0)),
    ]:
        add("slices", name, request, "{ let mut i = 0; let mut s = 0; while i < values.len() "
            f"{{ if {rule} {{ s += {term}; }} i += 1; }} s }}",
            [("&"+str(arr), str(f(arr))) for arr in arrays], "values: &[i32]")
    for name, variant, missing, alt, typ, phrase, default, term, f in [
        ("or_zero", "Some", "None", "None", "Option<i32>", "Use zero when absent.", 0, "z", lambda n: n),
        ("double_ok", "Ok", "Err(-1)", "Err(_)", "Result<i32, i32>",
         "Double a successful result. Return -1 on error.", -1, "z * 2", lambda n: n*2),
        ("square_or_one", "Some", "None", "None", "Option<i32>",
         "Square the supplied number, falling back to one.", 1, "z * z", lambda n: n*n),
    ]:
        add("variants", name, phrase, f"match x {{ {variant}(z) => {term}, {alt} => {default} }}",
            [(f"{variant}({n})", str(f(n))) for n in ints]+[(missing, str(default))], "x: "+typ)
    add("repair", "increment", "Fix x + n (undefined n). Increment x by one. Return an expression.",
        "x + 1", numbers(lambda n: n+1))
    add("repair", "decrement", "The expression Some(x - 1) gives error E0308. Fix the type.",
        "x - 1", numbers(lambda n: n-1))
    add("repair", "triple", "Repair value * 3. The compiler cannot find value in scope.",
        "x * 3", numbers(lambda n: n*3))
    add("composition", "odd_cost", "Subtract 2 from an even number, or triple an odd one.",
        "if x % 2 == 0 { x - 2 } else { x * 3 }", numbers(lambda n: n-2 if not n%2 else 3*n))
    add("composition", "square_pos", "Square positive inputs and return 0 for all others.",
        "if x > 0 { x * x } else { 0 }", numbers(lambda n: max(n, 0)**2))
    add("composition", "abs_offset", "Compute the absolute difference between x and 3.",
        "if x > 3 { x - 3 } else { 3 - x }", numbers(lambda n: abs(n-3)))
    return cases


def prepare(root):
    tasks = challenges()
    codec = Tokenizer.load(root / "tokenizer.json")
    for task in tasks:
        encode(codec, task)
    verify(tasks)
    path = root / "challenge.jsonl"
    with path.open("x") as out:
        for task in tasks:
            print(json.dumps(task), file=out)
    with (root / "challenge.json").open("x") as out:
        json.dump(dict(challenge=dict(tasks=len(tasks), sha256=digest(path))), out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    prepare(cli.parse_args().root)

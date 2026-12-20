"""Evaluation-only panel of Rust families and parameters absent from the RL pilot."""
import argparse
from collections import Counter
from itertools import accumulate
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from ..contracts import VERSION, Tokenizer, digest, require
from ..evaluation.harness import render
from ..retention.long_score import valid_body
from .prepare import verify_oracles
from .problems import SIZES, tasks
from .score import score_batch

# Every coefficient lies outside the pilot's 2..27. Vary the second coefficient
# non-monotonically. No panel construction depends on model responses.
PAIRS = tuple((28+i, 51+(7*i) % 16) for i in range(16))


def _checksum(xs, a, b):
    # Evaluate the polynomial directly instead of the Rust running recurrence.
    seq = [a, *xs]
    return sum(x * 2**i for i, x in enumerate(reversed(seq))) % b


def _cases(a, b):
    nums = list(dict.fromkeys([-3, a, b+1, 0, 1, -1, b, -b, -a, 2*a, a+1, 2*b, 99]))
    vectors = [(0, 0), (1, 2), (a, b), (-1, 1), (1, -1), (b, a), (0, 1),
               (1, 0), (-4, -4), (0, a), (0, a+1), (a+1, 0), (-a, 1), (a, a)]
    seqs = [[], [a, b], [4, 5, 6], [a], [b], [0], [a+1], [a+1, a+1],
            [b, a, b], [b-1, a, b+1], [0, a, a+1, b+1], [a, a, a, a],
            [0, 1], [1, 0], [a+1]*8, [b-1, b-1], [1, 5, 8, 2, 0]]
    # Family, signature, instruction, reference, host inputs and oracle.
    yield ("quadratic", "x: i32", "i32", f"Return x squared plus {a} times x plus {b}.",
           f"x * x + {a} * x + {b}", nums, lambda x: x*(x+a)+b)
    yield ("divisible", "x: i32", "bool", f"Is x divisible by {a} or by {b}?",
           f"x % {a} == 0 || x % {b} == 0", nums, lambda x: any(x % k == 0 for k in (a, b)))
    yield ("dot", "p: [i32; 2]", "i32", f"Return the dot product of p with [{a}, {b}].",
           f"p[0] * {a} + p[1] * {b}", vectors, lambda p: sum(x*y for x, y in zip(p, (a, b))))
    yield ("close_sum", "p: [i32; 2]", "i32",
           f"Sum the pair p if its absolute difference is at most {a}. Return {b} otherwise.",
           f"if (p[0] - p[1]).abs() <= {a} {{ p[0] + p[1] }} else {{ {b} }}",
           vectors, lambda p: sum(p) if max(p)-min(p) <= a else b)
    yield ("checksum", "xs: &[i32]", "i32",
           f"Start with {a}. For each nonnegative x in xs double the accumulator, add x, "
           f"then take the remainder modulo {b}. Return the final accumulator.",
           f"let mut h = {a}; let mut i = 0;\n"
           f"while i < xs.len() {{ h = (2 * h + xs[i]) % {b}; i += 1; }}\nh",
           seqs, lambda xs: _checksum(xs, a, b))
    yield ("prefix_budget", "xs: &[i32]", "usize",
           f"Return the shortest prefix length of xs whose elements over {a} sum to at least {b}. "
           "Return zero if no such prefix exists.",
           "let mut sum = 0; let mut i = 0;\nwhile i < xs.len() {\n"
           f"    if xs[i] > {a} {{ sum += xs[i]; }}\n    i += 1;\n"
           f"    if sum >= {b} {{ return i; }}\n}}\n0", seqs,
           lambda xs: next((i for i, n in enumerate(accumulate(x if x > a else 0 for x in xs), 1)
                            if n >= b), 0))


def transfer_tasks():
    for a, b in PAIRS:
        for i, (family, arg, result, prompt, answer, inputs, oracle) in enumerate(_cases(a, b)):
            checks = []
            for x in inputs:
                expression = str(list(x)) if isinstance(x, tuple) else str(x)
                if isinstance(x, list):
                    expression = "&" + expression
                checks.append([expression, str(oracle(x)).lower()])
            level = 1 + i//2
            yield dict(version=VERSION, split="transfer", kind="rl", level=level,
                       id=f"transfer-{family}-{a}-{b}", pair=[a, b], family=family,
                       prompt=prompt + " Return only the missing Rust body.",
                       prefix=f"pub const fn solve({arg}) -> {result} {{\n    ", suffix="\n}",
                       max_new_tokens={1: 48, 2: 64, 3: 144}[level],
                       answer=answer, checks=checks, public=checks[:3], hidden=checks[3:])


def validate(rows):
    pilot = [t for split in SIZES for t in tasks(split)]
    require(len(rows) == 6*len(PAIRS) and len({t["family"] for t in rows}) == 6, "incomplete panel")
    for field in ("id", "prompt", "family", "answer"):
        values = {"".join(t[field].split()) for t in rows}
        require(values.isdisjoint("".join(t[field].split()) for t in pilot), f"pilot {field} overlap")
        if field != "family":
            require(len(values) == len(rows), f"duplicate {field}")
    require({x for t in pilot for x in t["pair"]}.isdisjoint(x for t in rows for x in t["pair"]),
            "pilot parameter overlap")
    for t in rows:
        require(t["split"] == "transfer" and valid_body(t["answer"]), "invalid transfer task")
        require(len({v for _, v in t["hidden"]}) > 1, "constant hidden task")
        require(len({x for x, _ in t["checks"]}) == len(t["checks"]), "duplicate test input")


def controls(rows, workers):
    attempts = []
    for t in rows[:6]:
        attempts.extend([(t, t["answer"]), (t, "false" if "-> bool" in t["prefix"] else "0")])
    # All six intentionally bad bodies match the first three cases only.
    for t in rows[:6]:
        wrong = "false" if "-> bool" in t["prefix"] else "-1"
        if t["level"] == 1:
            condition = "x == 0"
        elif t["level"] == 2:
            condition = "p[0] == -1"
        else:
            condition = "xs.len() == 1"
            wrong = "0" if t["family"] == "prefix_budget" else "-1"
        attempts.append((t, f"if {condition} {{ {wrong} }} else {{ {t['answer']} }}"))
    outcomes = score_batch(attempts, workers)
    require(all(r["reward"] for r in outcomes[:12:2]), "gold answer rejected")
    require(all(r["compiled"] and not r["reward"] for r in outcomes[1:12:2]), "constant escaped")
    require(all(r["status"] == "public" and not r["reward"] for r in outcomes[12:]),
            "public-only mutant escaped")
    return Counter(r["status"] for r in outcomes)


def prepare(tokenizer, out, workers):
    require(not out.exists(), "use a fresh transfer directory")
    rows = list(transfer_tasks())
    validate(rows)
    codec = Tokenizer.load(tokenizer)
    verify_oracles(rows)
    checks = controls(rows, workers)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp)
        records, requests = path/"transfer.jsonl", path/"transfer-requests.jsonl"
        with records.open("x") as private, requests.open("x") as public:
            for task in rows:
                request = render(task, codec)
                require(len(request["prompt_ids"])+task["max_new_tokens"] <= 512
                        and len(codec.encode(task["answer"].encode())) < task["max_new_tokens"],
                        "transfer task over budget")
                print(json.dumps(task, separators=(",", ":")), file=private)
                print(json.dumps(request, separators=(",", ":")), file=public)
        info = dict(version=VERSION, split="transfer", evaluation_only=True,
                    generator_sha256=digest(Path(__file__)), tokenizer_sha256=digest(tokenizer),
                    rustc=subprocess.check_output(["rustc", "-V"], text=True).strip(),
                    tasks=len(rows), families=Counter(t["family"] for t in rows),
                    assertions=sum(len(t["checks"]) for t in rows), controls=checks,
                    sha256=digest(records), requests_sha256=digest(requests))
        (path/"manifest.json").write_text(json.dumps(info, indent=2)+"\n")
        path.rename(out)
    print(info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    prepare(**vars(parser.parse_args()))

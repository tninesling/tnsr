"""Dev-only paired probes for matching a template versus following changed instructions."""
import argparse
from collections import Counter
from itertools import islice
import json
from pathlib import Path

from ..contracts import Tokenizer, digest, require
from .checkpoint import weights
from ..evaluation.harness import render
from .overnight import read
from .prepare import verify_oracles
from .problems import tasks
from .rollouts import completion, sample
from .score import score_batch


def variations(task):
    a, b = task["pair"]
    descriptions = {
        "affine": (f"Take the product of x and {a}, then add {b}.",
                   f"Take the product of x and {a}, then subtract {b}.",
                   f"{a} * x - {b}", lambda x: x*a-b),
        "interval": (f"Is x in [{a}, {b})? Include only the lower endpoint.",
                     f"Is x in ({a}, {b}]? Include only the upper endpoint.",
                     f"x > {a} && x <= {b}", lambda x: a < x <= b),
        "either": (f"Does x match at least one of {a} and {b}?",
                   f"Does x match neither of {a} and {b}?",
                   f"x != {a} && x != {b}", lambda x: x not in (a,b)),
        "clamp": (f"Keep x within [{a}, {b}]. Replace out-of-range values with the nearest endpoint.",
                  f"Keep x within [{a}, {b}]. Replace out-of-range values with zero.",
                  f"if x < {a} || x > {b} {{ 0 }} else {{ x }}", lambda x: x if a <= x <= b else 0),
        "offset": (f"For x above {a}, subtract {b}. In all other cases add {b}.",
                   f"For x above {a}, add {b}. In all other cases subtract {b}.",
                   f"if x > {a} {{ x + {b} }} else {{ x - {b} }}", lambda x: x+b if x>a else x-b),
        "optional": (f"Use {b} for None. For Some, increase its contents by {a}.",
                     f"Use {b} for None. For Some, decrease its contents by {a}.",
                     f"match x {{ Some(v) => v - {a}, None => {b} }}",
                     lambda x: b if x is None else x-a),
    }
    def parse(arg):
        if arg == "None":
            return None
        return int(arg[5:-1] if arg.startswith("Some(") else arg)
    same, changed, solution, oracle = descriptions[task["family"]]
    suffix = " Return only the missing Rust body."
    yield dict(task, condition="original")
    yield dict(task, condition="paraphrase", id=task["id"]+"-reword", prompt=same+suffix)
    checks = [[arg, str(oracle(parse(arg))).lower()] for arg,_ in task["checks"]]
    require(checks[3:] != task["hidden"], "changed behavior is not distinguished")
    yield dict(task, condition="changed", id=task["id"]+"-changed", prompt=changed+suffix,
               answer=solution, checks=checks, public=checks[:3], hidden=checks[3:])


def panel():
    # Use different pairs from the short 12-prompt probes. Never open the final test.
    selected = islice((t for t in tasks("dev") if t["level"] <= 2), 24, 72)
    return [v for task in selected for v in variations(task)]


def evaluate(cp, decoder, tokenizer, out, workers):
    rows = panel()
    state = read(cp/"state.json")
    require(digest(tokenizer) == state["tokenizer_sha256"] and not out.exists(), "bad inputs")
    verify_oracles(rows)
    codec = Tokenizer.load(tokenizer)
    requests = [render(t, codec) for t in rows]
    require(all(len(q["prompt_ids"])+q["max_new_tokens"] <= state["sequence"] for q in requests),
            "prompt too long")
    replies = sample([decoder, "generate", cp, tokenizer, "--cached"], requests, workers)
    edits = [completion(codec, q, a) for q,a in zip(requests, replies, strict=True)]
    results = score_batch(zip(rows, edits, strict=True), workers=workers)
    cases = [dict(id=t["id"], family=t["family"], condition=t["condition"], prompt=t["prompt"],
                  generated=edit, status=status["status"])
             for t,edit,status in zip(rows, edits, results, strict=True)]
    counts = {k:Counter(r["status"] for r in cases if r["condition"] == k)
              for k in ("original", "paraphrase", "changed")}
    unchanged = sum(edits[i].strip() == edits[i+1].strip() for i in range(1,len(rows),3))
    both = sum(cases[i]["status"] == cases[i+1]["status"] == "pass" for i in range(1,len(rows),3))
    with out.open("x") as stream:
        print(json.dumps(dict(split="dev", model=digest(weights(cp)), decoder=digest(decoder),
                              generator=digest(Path(__file__)), greedy=True, counts=counts,
                              unchanged=unchanged, both=both, cases=cases), indent=2), file=stream)
    print(cp, counts, "identical outputs", unchanged, "both right", both, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("cp", "decoder", "tokenizer", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    evaluate(**vars(parser.parse_args()))

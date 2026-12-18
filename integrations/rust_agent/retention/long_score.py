"""Evaluate a 512-position checkpoint on the longer verified function bodies."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from ..contracts import digest, require
from ..evaluation.runner import Checker
from ..night.build import read_tasks, source
from ..night.score import admissible, predictions


def valid_body(body):
    if not body.isascii() or len(body)>1536 or "/*" in body or "*/" in body:
        return False
    # Restrict the code after removing line comments, but compile the original.
    # The fixed suffix starts on a new line. Ban strings, attributes and macros.
    code = re.sub(r"//[^\n]*", "", body)
    syntax = re.sub(r"\bif\s+!(?=[A-Za-z_])", "if ", code)
    syntax = re.sub(r"\bi32::MIN\b", "MIN", syntax)
    return admissible(syntax)


def score(day, bank, cp, split):
    out = cp/f"long-{split}.json"
    require(not out.exists(), "scores already present")
    checker = Checker(True, 5)
    tasks = read_tasks(bank, split)
    rows = []
    for t, body, count in predictions(day, cp, tasks):
        status = "invalid"
        if valid_body(body):
            outcome, error = checker._compile(source(t,body))
            require(outcome in ("ok","error","timeout"), "compiler unavailable")
            if outcome=="ok":
                status = "pass"
            elif outcome=="timeout":
                status = "timeout"
            else:
                status = "assertion" if "E0080" in error else "compile"
        rows.append(dict(id=t["id"],family=t["family"],status=status,tokens=count,
                         exact=body==t["answer"],generated=body))
    results = dict(counts=Counter(r["status"] for r in rows),rows=rows,
                   tasks=digest(bank/f"{split}.jsonl"),model=digest(cp/"model/weights.f32"),
                   decoder=digest(day/"eval_cpu"))
    with out.open("x") as f:
        json.dump(results,f,indent=2)
    print(results["counts"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day",type=Path)
    parser.add_argument("bank",type=Path)
    parser.add_argument("cp",type=Path)
    parser.add_argument("--split",choices=["dev","test"],default="dev")
    score(**vars(parser.parse_args()))

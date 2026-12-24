"""Evaluate a 512-position checkpoint on the longer verified function bodies."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from ..checkpoints import model_digest
from ..contracts import digest, require
from ..evaluation.runner import Checker
from ..night.build import read_tasks, source
from ..night.score import admissible, predictions
from . import wording


def valid_body(body):
    if not body.isascii() or len(body)>1536 or "/*" in body or "*/" in body:
        return False
    # Restrict the code after removing line comments, but compile the original.
    # The fixed suffix starts on a new line. Ban strings, attributes and macros.
    code = re.sub(r"//[^\n]*", "", body)
    syntax = re.sub(r"\bif\s+!(?=[A-Za-z_])", "if ", code)
    syntax = re.sub(r"\bi32::MIN\b", "MIN", syntax)
    return admissible(syntax)


def evaluate(day, cp, tasks, checker):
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
        rows.append(dict(id=t["id"],family=t["family"],domain=t.get("domain", "algorithm"),
                         status=status,tokens=count,
                         exact=body==t["answer"],generated=body))
    return rows


def score(day, bank, cp, split, paired=False):
    out = cp/f"long-{split}.json"
    require(not out.exists(), "scores already present")
    require(not paired or split == "test", "wording panel is test only")
    tasks = read_tasks(bank, split)
    panel = wording.variants(tasks) if paired else []
    checker = Checker(True, 5)
    rows = evaluate(day, cp, tasks, checker)
    results = dict(counts=Counter(r["status"] for r in rows),rows=rows,
                   tasks=digest(bank/f"{split}.jsonl"),model=model_digest(cp),
                   decoder=digest(day/"eval_cpu"))
    results["by_domain"] = {
        domain: Counter(r["status"] for r in rows if r["domain"] == domain)
        for domain in sorted({r["domain"] for r in rows})
    }
    if paired:
        revised = evaluate(day, cp, panel, checker)
        for task, row in zip(panel, revised, strict=True):
            require(row["id"] == task["id"], "reordered wording panel")
            row["prompt"] = task["prompt"]
        results["wording"] = dict(counts=wording.comparison(rows, revised), rows=revised)
        print("Wording pairs", results["wording"]["counts"])
    with out.open("x") as f:
        json.dump(results,f,indent=2)
    print(results["counts"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("day",type=Path)
    parser.add_argument("bank",type=Path)
    parser.add_argument("cp",type=Path)
    parser.add_argument("--split",choices=["dev","test"],default="dev")
    parser.add_argument("--paired", action="store_true", help="also score the 32 test paraphrases")
    score(**vars(parser.parse_args()))

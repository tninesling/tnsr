"""CPU greedy evaluation. Run once per condition. Never opens a test set."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from ..checkpoints import model_digest
from ..contracts import ROUTER_SPLIT, Tokenizer, digest, require
from ..evaluation.harness import render
from ..evaluation.runner import Checker
from ..night.score import predictions
from .eval import check

CONDITIONS = ("original", "header", "no_instruction", "shuffled")


def load_tasks(day, out):
    manifest = json.loads((out/"manifest.json").read_bytes())
    require(manifest["dev_sha256"] == digest(out/"dev.jsonl")
            and manifest["split_sha256"] == digest(ROUTER_SPLIT)
            and manifest["tokenizer_sha256"] == digest(day/"tokenizer.json"), "suite mismatch")
    rows = list(map(json.loads, (out/"dev.jsonl").read_bytes().splitlines()))
    require(len(rows) == len({r["id"] for r in rows}) == manifest["tasks"]
            and all(t["split"] == "dev" for t in rows), "invalid dev suite")
    return rows


def controls(tasks, condition):
    """Header keeps only the signature or the nearest preceding line of a hunk."""
    for i, t in enumerate(tasks):
        if condition == "original":
            yield t
        elif condition == "no_instruction":
            yield dict(t, prompt="")
        elif condition == "header":
            yield dict(t, prompt="", prefix=t["prefix"].splitlines(keepends=True)[-1], suffix="")
        elif condition == "shuffled":
            yield dict(t, prompt=tasks[(i+1) % len(tasks)]["prompt"])
        else:
            raise ValueError(condition)


def summary(rows):
    out = {}
    for key in ("all", "historical", "function", *sorted({r["domain"] for r in rows})):
        subset = [r for r in rows if key in ("all",r["kind"],r["domain"])]
        statuses = Counter(r["status"] for r in subset)
        out[key] = dict(n=len(subset), exact=sum(r["exact"] for r in subset),
                        executable=len(subset)-statuses["unverified"],
                        passed=statuses["pass"], compiled=statuses["pass"]+statuses["wrong"],
                        outcomes=statuses, stopped=sum(r["stopped"] for r in subset))
    return out


def score(day, checkpoint, out, condition, label):
    started = time.monotonic()
    tasks = load_tasks(day, out)
    codec = Tokenizer.load(day/"tokenizer.json")
    state = json.loads((checkpoint/"state.json").read_bytes())
    require(state["split_sha256"] == digest(ROUTER_SPLIT), "split mismatch")
    eligible = [t for t in controls(tasks, condition)
                if len(render(t, codec)["prompt_ids"]) + t["max_new_tokens"] <= state["sequence"]]
    require(eligible, "no tasks fit")
    checker = Checker(True, 10)
    rows = []
    target = out/f"{label}-{condition}.json"
    require(not target.exists(), "score exists")
    for t, edit, n in predictions(day, checkpoint, eligible, timeout=90):
        status = check(checker, t, edit) if t.get("checks") else "unverified"
        rows.append(dict(id=t["id"], kind=t["kind"], domain=t["domain"], status=status,
                         exact=edit == t["answer"], stopped=n<t["max_new_tokens"],
                         tokens=n, generated=edit))
        if len(rows)%20 == 0:
            print(label, condition, len(rows), round(time.monotonic()-started,1), flush=True)
    require(len(rows)==len(eligible), "incomplete evaluation")
    result = dict(version=1, split="dev", checkpoint=str(checkpoint), condition=condition,
                  model_sha256=model_digest(checkpoint),
                  state_sha256=digest(checkpoint/"state.json"), decoder_sha256=digest(day/"eval_cpu"),
                  dev_sha256=digest(out/"dev.jsonl"), tokenizer_sha256=digest(day/"tokenizer.json"),
                  seconds=time.monotonic()-started, excluded_context=len(tasks)-len(rows),
                  context=state["sequence"], scores=summary(rows), rows=rows)
    with target.open("x") as stream:
        print(json.dumps(result, indent=2), file=stream)
    print(target, result["scores"]["all"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("day", type=Path)
    cli.add_argument("checkpoint", type=Path)
    cli.add_argument("--out", type=Path, default=Path("data/eval"))
    cli.add_argument("--label", default="foundation")
    cli.add_argument("--condition", choices=CONDITIONS, default="original")
    a = cli.parse_args()
    score(a.day, a.checkpoint, a.out, a.condition, a.label)

"""Write evaluator-only task records and safe JSONL model requests to a new directory."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from ..contracts import Tokenizer, digest, require
from ..evaluation.harness import render
from ..evaluation.runner import Checker
from ..night.build import source
from ..retention.long_score import valid_body
from .problems import SIZES, tasks
from .score import score_batch


def check_splits(groups, codec):
    seen = set()
    pairs = set()
    for split, rows in groups.items():
        require(len(rows) == 12*SIZES[split], "incomplete split")
        current = {tuple(t["pair"]) for t in rows}
        require(len(current) == SIZES[split] and pairs.isdisjoint(current), "pair overlap")
        pairs.update(current)
        for t in rows:
            request = render(t, codec)
            require(t["split"] == split and len(request["prompt_ids"])+t["max_new_tokens"] <= 512,
                    "bad split or overlong prompt")
            require(len(codec.encode(t["answer"].encode())) < t["max_new_tokens"]
                    and valid_body(t["answer"]), "invalid reference body")
            require(len({v for _, v in t["hidden"]}) > 1, "constant hidden task")
            for key in (t["id"], t["prompt"], "".join(t["answer"].split())):
                require(key not in seen, "duplicate prompt, solution or identifier")
                seen.add(key)


def verify_oracles(rows):
    # Only deterministic generator references can be batched into a shared crate.
    checker = Checker(True, 15)
    for offset in range(0, len(rows), 48):
        batch = rows[offset:offset+48]
        code = "\n".join(f"mod t{i} {{ {source(t, t['answer'])} }}" for i, t in enumerate(batch))
        status, errors = checker._compile(code)
        require(status == "ok", f"oracle batch at {offset} failed: {errors}")


def controls(rows, workers):
    # One gold and a well-typed constant mutant per family. A further mutant
    # passes the visible gate, but returns the wrong value on hidden input 0.
    pairs = []
    for task in rows[:12]:
        constant = "false" if "-> bool" in task["prefix"] else "0"
        pairs.extend([(task, task["answer"]), (task, constant)])
    scalar = rows[0]
    pairs.append((scalar, "if x == 0 { -1 } else { " + scalar["answer"] + " }"))
    results = score_batch(pairs, workers)
    require(all(r["hidden_pass"] for r in results[:-1:2]), "gold rejected")
    require(all(r["compiled"] and not r["hidden_pass"] for r in results[1:-1:2]), "constant escaped")
    require(results[-1]["status"] == "public" and not results[-1]["reward"], "hidden gate escaped")
    return Counter(r["status"] for r in results)


def prepare(tokenizer, out, workers):
    require(not out.exists(), "use a fresh output directory")
    codec = Tokenizer.load(tokenizer)
    groups = {k: list(tasks(k)) for k in SIZES}
    check_splits(groups, codec)
    manifest = dict(version=1, tokenizer_sha256=digest(tokenizer),
                    rustc=subprocess.check_output(["rustc", "-V"], text=True).strip(),
                    generator_sha256=digest(Path(__file__).with_name("problems.py")),
                    score_sha256=digest(Path(__file__).with_name("score.py")))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp)
        for split, rows in groups.items():
            verify_oracles(rows)
            private = path/f"{split}.jsonl"
            public = path/f"{split}-requests.jsonl"
            with private.open("x") as records, public.open("x") as requests:
                for task in rows:
                    print(json.dumps(task, separators=(",", ":")), file=records)
                    print(json.dumps(render(task, codec), separators=(",", ":")), file=requests)
            manifest[split] = dict(tasks=len(rows), families=len({t["family"] for t in rows}),
                                   levels=Counter(t["level"] for t in rows),
                                   assertions=sum(len(t["checks"]) for t in rows),
                                   sha256=digest(private), requests_sha256=digest(public),
                                   controls=controls(rows, workers))
            print(split, manifest[split], flush=True)
        (path/"verified.json").write_text(json.dumps(manifest, indent=2)+"\n")
        path.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    prepare(**vars(parser.parse_args()))

"""Probe compiler reward density and within-prompt variation on development only."""
import argparse
from collections import Counter
import json
from pathlib import Path
import select
import subprocess

from ..checkpoints import model_digest
from ..contracts import Tokenizer, digest, require
from ..evaluation.harness import decode, render
from ..evaluation.runner import Checker
from ..night.score import judge
from .score import tasks


def trial(root, checkpoint, samples=8, temperature=.8):
    target = checkpoint/"reward-dev.json"
    require(not target.exists(), "probe already scored")
    codec = Tokenizer.load(root/"tokenizer.json")
    state = json.loads((checkpoint/"state.json").read_bytes())
    require(digest(root/"tokenizer.json")==state["tokenizer_sha256"], "tokenizer mismatch")
    checks = Checker(True, 5)
    rows = []
    cmd = [root/"sample_cpu","generate",checkpoint,root/"tokenizer.json","--cached"]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as decoder:
        try:
            for i, task in enumerate(tasks(root,"tree_dev",codec)):
                request = render(task, codec)
                statuses = {}
                answers = []
                for j in range(samples):
                    seed = 4080+i*samples+j
                    request["sampling"] = dict(seed=seed, temperature=temperature)
                    decoder.stdin.write(json.dumps(request).encode()+b"\n")
                    decoder.stdin.flush()
                    require(select.select([decoder.stdout],[],[],45)[0], "decoder timeout")
                    line = decoder.stdout.readline()
                    require(line and json.loads(line)["id"]==task["id"], "invalid response")
                    try:
                        edit, _ = decode(line, request, codec)
                    except ValueError:
                        edit = ""
                    if edit not in statuses:
                        statuses[edit] = judge(checks, task, edit)
                    answers.append(dict(seed=seed, edit=edit, status=statuses[edit]))
                n = sum(a["status"]=="pass" for a in answers)
                rows.append(dict(id=task["id"], tree=task["tree"], passed=n, answers=answers))
        finally:
            decoder.stdin.close()
            try:
                decoder.wait(timeout=5)
            except subprocess.TimeoutExpired:
                decoder.kill()
                decoder.wait()
        require(decoder.returncode==0, "decoder error")
    stats = dict(n=len(rows), samples=samples, temperature=temperature,
                 any_correct=sum(r["passed"]>0 for r in rows),
                 mixed=sum(0<r["passed"]<samples for r in rows),
                 successes=sum(r["passed"] for r in rows),
                 histogram=Counter(r["passed"] for r in rows))
    print(checkpoint, stats, flush=True)
    result = dict(stats=stats, rows=rows, weights=model_digest(checkpoint),
                  tasks=digest(root/"tree_dev.jsonl"), decoder=digest(root/"sample_cpu"))
    target.write_text(json.dumps(result, indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("checkpoint",type=Path)
    trial(**vars(parser.parse_args()))

"""Greedy pass@1 under the isolated rustc metadata-only checker."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import select
import subprocess
import time

from ..checkpoints import model_digest
from ..contracts import Tokenizer, digest, require
from ..evaluation.harness import decode, render
from ..evaluation.runner import Checker
from .build import read_tasks, source
from .tasks import GROUPS


def admissible(edit):
    # A single expression or block. Keep injected text inside the trusted function.
    if not (0 < len(edit.strip()) <= 512
            and re.fullmatch(r"[a-zA-Z0-9_ \n\t()+*/%&|^<>=.,{};\[\]-]+", edit.replace("!=", "="))
            and not re.search(r"//|/\*|\*/|\b(unsafe|extern|fn|mod|impl|static|const|use|pub)\b", edit)):
        return False
    closers = {"{": "}", "(": ")", "[": "]"}
    stack = []
    for c in edit:
        if c in closers:
            stack.append(closers[c])
        elif c in closers.values() and (not stack or stack.pop() != c):
            return False
    return not stack


def judge(checker, task, edit):
    if not admissible(edit):
        return "invalid"
    # The compiler computes constant assertions. No generated binaries are run.
    result, error = checker._compile(source(task, edit))
    if result == "ok":
        return "pass"
    if result == "error" and "E0080" in error:
        result, _ = checker._compile(source(task, edit, False))
        if result == "ok":
            return "wrong"
    require(result in ("timeout", "error"), f"compiler infrastructure failed: {error}")
    return "timeout" if result == "timeout" else "compile"


def predictions(root, checkpoint, tasks, timeout=45):
    codec = Tokenizer.load(root / "tokenizer.json")
    state = json.loads((checkpoint / "state.json").read_bytes())
    require(state["tokenizer_sha256"] == digest(root / "tokenizer.json"), "wrong tokenizer")
    cmd = [root / "eval_cpu", "generate", checkpoint, root / "tokenizer.json", "--cached"]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            for task in tasks:
                request = render(task, codec)
                require(len(request["prompt_ids"]) + task["max_new_tokens"] <= state["sequence"],
                        "prompt exceeds context")
                proc.stdin.write(json.dumps(request).encode() + b"\n")
                proc.stdin.flush()
                require(select.select([proc.stdout], [], [], timeout)[0], "decoder timeout")
                data = proc.stdout.readline()
                require(data, "decoder stopped")
                try:
                    answer, length = decode(data, request, codec)
                except ValueError:
                    output = json.loads(data)
                    require(output["id"] == request["id"], "mismatched answer")
                    length = len(output["generated_ids"])
                    answer = ""
                yield task, answer, length
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        require(proc.returncode == 0, "decoder failed")


def summarize(rows):
    result = {}
    for key in ("all", *GROUPS):
        subset = [x for x in rows if key == "all" or x["kind"] == key]
        if not subset:
            continue
        statuses = Counter(x["status"] for x in subset)
        result[key] = dict(n=len(subset), passed=statuses["pass"], outcomes=statuses,
                           compiled=statuses["pass"] + statuses["wrong"],
                           stopped=sum(x["stopped"] for x in subset),
                           exact=sum(x["exact"] for x in subset))
    return result


def score(root, checkpoint, split="dev"):
    target = checkpoint / f"{split}.json"
    require(not target.exists(), "score already exists")
    started = time.monotonic()
    checker = Checker(True, 5)
    tasks = read_tasks(root, split)
    rows = []
    for task, edit, n in predictions(root, checkpoint, tasks):
        status = judge(checker, task, edit)
        rows.append(dict(id=task["id"], kind=task["kind"], generated=edit, tokens=n,
                         stopped=n < task["max_new_tokens"], status=status,
                         exact=edit == task["answer"]))
    result = dict(checkpoint=str(checkpoint), split=split, decoder_sha256=digest(root / "eval_cpu"),
                  task_sha256=digest(root / (split+".jsonl")), state_sha256=digest(checkpoint / "state.json"),
                  model_sha256=model_digest(checkpoint), seconds=time.monotonic()-started,
                  scores=summarize(rows), rows=rows)
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(target)
    print(checkpoint, split, result["scores"]["all"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", choices=["dev", "test", "wide", "transfer", "challenge"], default="dev")
    args = parser.parse_args()
    score(args.root, args.checkpoint, args.split)

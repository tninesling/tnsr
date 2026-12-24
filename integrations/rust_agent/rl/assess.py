"""Read-only Rust policy comparison on development prompts. Never emit optimizer inputs."""
import argparse
from collections import Counter
import json
from pathlib import Path
from shutil import copyfile
import subprocess

from ..apollo.eval_loss import score
from ..contracts import SPECIAL, Tokenizer, digest, require
from .checkpoint import weights
from ..day.language import prompts
from ..evaluation.harness import render
from ..evaluation.runner import Checker
from ..night.build import source
from .contrast import panel, verify_oracles
from .rollouts import completion, sample
from .score import score_batch


def feedback(task, edit, status, checker):
    """Return only compiler feedback on the body alone or a public assertion failure."""
    if status == "invalid":
        return "Return a Rust expression or body without declarations or Markdown."
    if status == "wrong":
        for arg, wanted in task["public"]:
            outcome, _ = checker._compile(source(dict(task, checks=[(arg, wanted)]), edit))
            if outcome == "error":
                return f"Public check failed. solve({arg}) should return {wanted}."
            if outcome != "ok":
                return None
    if status == "compile":
        result, diagnostic = checker._compile(source(task, edit, checks=False))
        if result == "error" and diagnostic:
            return diagnostic.splitlines()[0][:160]
    # Stop when public checks pass, regardless of the hidden outcome.
    return None


def agreement(command, codec):
    verbs = [codec.encode(k) for k in (b" is", b" are")]
    require(all(len(x) == 1 for x in verbs), "expected single-token verbs")
    cases = list(prompts())
    requests = [dict(version=1, id=t["id"], candidate_ids=[v[0] for v in verbs],
                     prompt_ids=[SPECIAL["bos"]]+codec.encode(t["text"].encode())) for t in cases]
    data = b"".join(json.dumps(q).encode()+b"\n" for q in requests)
    replies = subprocess.check_output(command, input=data, timeout=180).splitlines()
    correct = 0
    for row, answer in zip(cases, map(json.loads, replies), strict=True):
        require(row["id"] == answer["id"], "agreement order changed")
        a, b = answer["log_probs"]
        correct += (b > a) if row["number"] else (a > b)
    return dict(correct=correct, count=len(cases))


def summarize(cases, field):
    rows = [c for c in cases if c["condition"] != "original"]
    pairs = list(zip(rows[::2], rows[1::2], strict=True))
    require(all(a["id"].removesuffix("-reword") == b["id"].removesuffix("-changed")
                for a,b in pairs), "mismatched variants")
    solved = [a["family"] for a,b in pairs if a[field] and b[field]]
    return dict(pairs=len(pairs), both=len(solved), families=Counter(solved),
                **{name: sum(c[field] for c in cases if c["condition"] == name)
                   for name in ("original", "paraphrase", "changed")})


def assess(trainer, checkpoint, tokenizer, out, workers, samples, seed, apollo):
    require(not out.exists() and 0 <= samples <= 16 and 1 <= workers <= 8 and
            0 <= seed < 2**64-4096, "bad options or existing output")
    state = json.loads((checkpoint/"state.json").read_bytes())
    require(digest(tokenizer) == state["tokenizer_sha256"], "tokenizer mismatch")
    out.mkdir(parents=True)
    codec = Tokenizer.load(tokenizer)
    tasks = panel()
    verify_oracles(tasks)
    command = [trainer, "generate", checkpoint, tokenizer, "--cached"]

    def attempts(rows, queries):
        require(all(len(q["prompt_ids"])+q["max_new_tokens"] <= state["sequence"]
                    for q in queries), "prompt too long")
        replies = sample(command, queries, workers)
        edits = [completion(codec, q, a) for q,a in zip(queries, replies, strict=True)]
        results = score_batch(zip(rows, edits, strict=True), workers=workers)
        return list(zip(edits, results, strict=True))

    cases, retry, queries = [], [], []
    checker = Checker(True, 5)
    first = attempts(tasks, [render(t, codec) for t in tasks])
    for i, (t, (edit, s)) in enumerate(zip(tasks, first, strict=True)):
        record = dict(id=t["id"], family=t["family"], condition=t["condition"],
                      first=edit, status=s["status"], greedy=s["hidden_pass"],
                      final=s["hidden_pass"], compiled=s["compiled"])
        cases.append(record)
        hint = feedback(t, edit, s["status"], checker)
        if hint is None:
            continue
        msg = f"\nPrior body:\n{edit[:512]}\n{hint}\nTry again. Return the corrected body only."
        req = render(t, codec, msg)
        if len(req["prompt_ids"])+req["max_new_tokens"] > state["sequence"]:
            record["retry_skipped"] = "context"
            continue
        retry.append(i)
        queries.append(req)
        record["feedback"] = hint
    if retry:
        second = attempts([tasks[i] for i in retry], queries)
        for i, (edit, result) in zip(retry, second, strict=True):
            cases[i].update(revision=edit, retry_status=result["status"], final=result["hidden_pass"])
    summary = dict(split="dev", checkpoint=str(checkpoint), model_sha256=digest(weights(checkpoint)),
                   decoder_sha256=digest(trainer), tokenizer_sha256=digest(tokenizer), seed=seed,
                   greedy=summarize(cases, "greedy"), after_repair=summarize(cases, "final"),
                   compiled=sum(c["compiled"] for c in cases), prompts=len(cases),
                   repairs=len(retry), recovered=sum(cases[i]["final"] for i in retry),
                   unchanged=sum(cases[i]["first"].strip() == cases[i+1]["first"].strip()
                                 for i in range(1,len(cases),3)),
                   agreement=agreement([trainer,"score-next",checkpoint,tokenizer], codec))
    print(json.dumps(summary), flush=True)
    if samples:
        # Sample only the two changed-instruction conditions, independently of greedy repairs.
        for start in range(0, len(tasks), 12):
            selected = [i for i in range(start, min(start+12,len(tasks))) if i % 3]
            rows, queries = [], []
            for i in selected:
                for j in range(samples):
                    rows.append(tasks[i])
                    queries.append(dict(render(tasks[i], codec), id=f"{tasks[i]['id']}-{j}",
                                        sampling=dict(seed=seed+i*samples+j, temperature=.8)))
            results = attempts(rows, queries)
            for j,i in enumerate(selected):
                statuses = [s["status"] for _,s in results[j*samples:(j+1)*samples]]
                cases[i].update(statuses=statuses)
        subset = [c for c in cases if "statuses" in c]
        summary["sampling"] = dict(k=samples, temperature=.8, prompts=len(subset),
                                   first=sum(c["statuses"][0]=="pass" for c in subset),
                                   any=sum("pass" in c["statuses"] for c in subset))
    if apollo:
        for name in ("dev.jsonl","manifest.json"):
            copyfile(apollo/name, out/name)
        score(apollo/"scale", checkpoint, out, trainer, "apollo", integrated=True)
        result = json.loads((out/"apollo-loss.json").read_bytes())
        require(result["excluded_context"] == 0, "incomplete Apollo panel")
        summary["apollo"] = result["scores"]["all"]
    (out/"cases.json").write_text(json.dumps(cases, indent=2)+"\n")
    (out/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("trainer","checkpoint","tokenizer","out"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1219)
    parser.add_argument("--apollo", type=Path, help="followup directory with frozen Apollo development data")
    assess(**vars(parser.parse_args()))

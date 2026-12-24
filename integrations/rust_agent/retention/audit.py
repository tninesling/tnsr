"""Audit pilot outputs. Eligibility uses only validation probes and Rust development cases."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from ..checkpoints import model_digest
from ..contracts import digest, require
from .run import DEFAULT, config, load


def eligible(row, limits):
    return (row["grammar"]/96 >= limits["agreement"] and
            row["passed"]/row["tasks"] >= limits["development"] and
            max(row["english_ratio"],row["rust_ratio"]) <= limits["loss_ratio"])


def choose(rows):
    # Resolve Rust ties with retention, then the earlier and cheaper checkpoint.
    return min((r for r in rows if r["eligible"]),
               key=lambda r: (-r["passed"],max(r["english_ratio"],r["rust_ratio"]),
                              -r["grammar"],r["step"],r["arm"]), default=None)


def read_metrics(folder):
    probes = defaultdict(dict)
    seen = 0
    with (folder/"metrics.jsonl").open() as stream:
        for record in map(json.loads, stream):
            require(math.isfinite(record["loss"]), "invalid loss")
            step = record["step"]
            if record["split"]=="train":
                seen += 1
                require(step==seen, "missing update")
            else:
                require(step==seen and record["group"] not in probes[step], "bad probe")
                probes[step][record["group"]] = record["loss"]
    return probes, seen


def audit(day, root, recipe):
    rows = []
    validation = None
    task_hashes = {}
    weights = model_digest(day/recipe["base"])
    trainer = digest(root/"trainer")
    decoder = digest(day/"eval_cpu")
    tokenizer = digest(day/"tokenizer.json")
    for arm in recipe["arms"]:
        name = arm["name"]
        pct = arm["replay_percent"]
        folder = root/name
        info = load(folder/"run.json")
        require(info["recipe"]==recipe and info["arm"]==arm and info["trainer"]==trainer
                and info["weights"]==weights, "different trainer, arm, recipe or initialization")
        data = root/f"mix-{pct}" if pct else day/"sft-diverse"
        require(digest(data/"dataset.json")==info["dataset"], "changed dataset")
        ds = load(data/"dataset.json")
        losses, n = read_metrics(folder)
        require(n==recipe["milestones"][-1], "incomplete training")
        if validation is None:
            validation = losses[0]
        require(len(validation)==len(ds["groups"]) and
                all(math.isclose(v,losses[0][g],rel_tol=1e-5) for g,v in validation.items()),
                "initial validation mismatch")
        for step in recipe["milestones"]:
            cp = folder/f"step-{step}"
            state = load(cp/"state.json")
            require(state["step"]==step and state["dataset_sha256"]==info["dataset"] and
                    state["tokenizer_sha256"]==tokenizer and
                    state["schedule"]["total"]==recipe["schedule_targets"] and
                    math.isclose(state["schedule"]["peak"],arm["peak_lr"],rel_tol=1e-6),
                    "checkpoint does not match recipe")
            sha = model_digest(cp)
            agreement = load(cp/"agreement.json")
            word = load(root/"cloze"/f"{name}-{step}.json")
            require(agreement["weights"]==word["weights"]==sha, "wrong language checkpoint")
            require(len(agreement["examples"])==96, "incomplete grammar check")
            result = dict(arm=name, step=step, model=sha, lr=arm["peak_lr"],
                          grammar=sum(r["correct"] for r in agreement["examples"]),
                          word=word["correct"], targets=state["valid_tokens"], passed=0, tasks=0)
            for split in recipe["development"]:
                score = load(cp/(split+".json"))
                require(score["model_sha256"]==sha and score["decoder_sha256"]==decoder and
                        score["tasks_sha256"]==task_hashes.setdefault(split,score["tasks_sha256"]),
                        "scoring mismatch")
                attempts = score["rows"]
                require(not any(r["status"]=="timeout" for r in attempts), "compiler timeout")
                require(len(attempts)==len({r["id"] for r in attempts}) and
                        len(attempts)=={"dev":84,"wide":70,"tree_dev":64}[split], "missing task")
                result[split] = sum(r["status"]=="pass" for r in attempts)
                result["passed"] += result[split]
                result["tasks"] += len(attempts)
            for group in ("english","school","papers","rust"):
                g = ds["groups"].index(group)
                result[group] = losses[step][g]
                result[group+"_ratio"] = losses[step][g]/validation[g]
            result["replay_pct"] = 0.
            if pct:
                replay = ds["replay"]["milestones"][str(step)]
                result["replay_pct"] = replay["percent"]
                require(abs(replay["percent"]-pct)<1 and
                        replay["replay_targets"]+replay["sft_targets"]==state["valid_tokens"],
                        "replay mismatch")
            result["eligible"] = eligible(result,recipe["limits"])
            rows.append(result)
    return dict(rows=rows, selected=choose(rows), initial=validation,
                limits=recipe["limits"], task_hashes=task_hashes)


def table(rows):
    lines = ["| Arm | Step | Replay % | Rust / 218 | Agreement / 96 | Words / 32 | English loss change | Rust loss change | Eligible |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        lines.append(f'| {r["arm"]} | {r["step"]} | {r["replay_pct"]:.2f} | {r["passed"]} | '
                     f'{r["grammar"]} | {r["word"]} | {r["english_ratio"]-1:+.1%} | '
                     f'{r["rust_ratio"]-1:+.1%} | {"Yes" if r["eligible"] else "No"} |')
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("day",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--config",type=Path,default=DEFAULT)
    args=p.parse_args()
    result=audit(args.day,args.root,config(args.config))
    (args.root/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    summary=table(result["rows"])
    (args.root/"results.md").write_text(summary)
    print(summary)
    choice=result["selected"]
    if choice:
        key=f'{choice["arm"]}/step-{choice["step"]}'
        (args.root/"SELECTED").write_text(key+"\n")
        print("Selected",key)
    else:
        print("No checkpoint met all targets")

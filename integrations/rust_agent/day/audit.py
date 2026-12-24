"""Recheck the four fixed endpoints, rank by development passes, and write a local scorecard."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from ..checkpoints import model_digest
from ..contracts import digest, require
from ..night.build import read_tasks
from . import trees
from .score import DEV, FINAL
from .watch import ARMS


def load(path):
    return json.loads(path.read_bytes())


def losses(path):
    out = defaultdict(list)
    for row in map(json.loads, (path/"metrics.jsonl").read_bytes().splitlines()):
        if row["split"]=="validation":
            group = out[row["step"]]
            require(row["group"]==len(group), "bad group order")
            group.append(row["loss"])
    return out


def check(root, arm, hashes):
    cp = root/arm/"step-17100"
    dataset = root/("sft-"+arm.split("-")[1])
    state = load(cp/"state.json")
    model = model_digest(cp)
    require(state["step"]==17100 and state["next_row"]==273600, "incomplete arm")
    require(state["dataset_sha256"]==digest(dataset/"dataset.json"), "wrong training dataset")
    require(state["tokenizer_sha256"]==digest(root/"tokenizer.json"), "tokenizer changed")
    out = {}
    for split in DEV+FINAL:
        result = load(cp/(split+".json"))
        require(result["model_sha256"]==model and result["decoder_sha256"]==digest(root/"eval_cpu"),
                "model or decoder changed")
        require(hashes.setdefault(split,result["tasks_sha256"])==result["tasks_sha256"],
                "different tasks across arms")
        rows = result["rows"]
        score = result["scores"]["all"]
        require(len({r["id"] for r in rows})==len(rows)==score["n"], "duplicate or missing answer")
        require(sum(r["status"]=="pass" for r in rows)==score["passed"], "score mismatch")
        require(not any(r["status"]=="timeout" for r in rows), "compiler timeout")
        out[split] = score["passed"]
        if split in ("bare","test"):
            out[split+"_composition"] = result["scores"]["composition"]["passed"]
            out[split+"_familiar"] = out[split]-out[split+"_composition"]
        if split=="test":
            out["groups"] = {k:v["passed"] for k,v in result["scores"].items() if k!="all"}
            out["compiled"] = score["compiled"]
    out["development"] = sum(out[k] for k in DEV)
    language = load(cp/"agreement.json")
    reward = load(cp/"reward-dev.json")
    require(model==language["weights"]==reward["weights"],"different diagnostic model")
    out["agreement"] = sum(g["correct"] for g in language["summary"].values())
    out["reward"] = reward["stats"]
    out["loss"] = losses(root/arm)
    out["model"] = model
    out["seconds"] = state["training_seconds"]
    return out


def overlap(root):
    train = read_tasks(root,"train")+read_tasks(root,"extra")+trees.read(root,"siblings")
    prompts = {(t["prompt"],t["prefix"],t["suffix"]) for t in train}
    code = {(t["prefix"],t["answer"],t["suffix"]) for t in train}
    answers = {t["answer"] for t in train}
    matches = {}
    for name in DEV+FINAL:
        if name=="bare":
            continue
        tasks = (trees.read if name in ("tree_dev","fresh") else read_tasks)(root,name)
        for t in tasks:
            require((t["prompt"],t["prefix"],t["suffix"]) not in prompts, "prompt collision")
            require((t["prefix"],t["answer"],t["suffix"]) not in code, "function collision")
        matches[name] = [t["id"] for t in tasks if t["answer"] in answers]
    return matches


def report(root):
    hashes = {}
    arms = {arm:check(root,arm,hashes) for arm in ARMS}
    winner = min(arms,key=lambda k:(-arms[k]["development"],-arms[k]["tree_dev"],k))
    base = root/"foundation"
    state = load(base/"step-96000"/"state.json")
    require(state["valid_tokens"]==583435523 and state["dataset_sha256"]==
            digest(root/"pretrain"/"dataset.json"), "unexpected base run")
    result = dict(arms=arms, selected=winner, hashes=hashes, validation=losses(base),
                  shared_answers=overlap(root))
    (root/"scorecard.json").write_text(json.dumps(result,indent=2)+"\n")
    (root/"SELECTED").write_text(winner+"/step-17100\n")
    print("Selected",winner)
    print("arm", "dev", "main", "familiar", "composition", "fresh", "transfer",
          "challenge", "bare", "agreement", "mixed")
    for arm,v in arms.items():
        print(arm,*(v[k] for k in ("development","test","test_familiar","test_composition",
                                     "fresh","transfer","challenge","bare","agreement")),v["reward"]["mixed"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    report(parser.parse_args().root)

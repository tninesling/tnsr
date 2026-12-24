"""Run one or more retention experiments, all from the frozen base weights."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time

from ..checkpoints import model_digest
from ..contracts import digest, require

DEFAULT = Path(__file__).with_name("pilot.json")


def load(path):
    return json.loads(path.read_bytes())


def config(path):
    recipe = load(path)
    points = recipe["milestones"]
    require(points and points == sorted(set(points)) and points[0]>0, "invalid milestones")
    seen = set()
    for arm in recipe["arms"]:
        key = arm["name"]
        require(re.fullmatch("[A-Za-z0-9_-]+",key) and key not in seen, "invalid arm")
        seen.add(key)
        require(0 < arm["peak_lr"] < 1 and arm["replay_percent"] in (0,10,30), "invalid arm settings")
    require(recipe["development"]==["dev","wide","tree_dev"], "use all three development splits")
    return recipe


def prepare(day, root, steps, pct):
    if not pct:
        return day/"sft-diverse"
    folder = root/f"mix-{pct}"
    if not folder.exists():
        from .mix import prepare as build
        build(day, folder, steps, pct)
    meta = load(folder/"dataset.json")
    require(meta["sft_dataset_sha256"]==digest(day/"sft-diverse"/"dataset.json") and
            meta["steps"]==steps and meta["replay"]["requested_percent"]==pct,
            "stale replay dataset; use a fresh output directory")
    return folder


def run(day, root, recipe, arm):
    marks = recipe["milestones"]
    base = day/recipe["base"]
    data = prepare(day, root, marks[-1], arm["replay_percent"])
    conf = load(data/"dataset.json")
    original = load(day/"sft-diverse"/"dataset.json")
    require(conf["groups"]==original["groups"] and conf["group_rows"]==original["group_rows"]
            and conf["sequence"]==128 and conf["rows_per_update"]==16, "pilot shape mismatch")
    def validation(source):
        return [s["sha256"] for s in source["shards"] if s["split"]=="validation"]
    require(validation(conf)==validation(original), "validation changed")
    out = root/arm["name"]
    out.mkdir()
    cmd = [root/"trainer", "train", data, out, "--model", "32m", "--init-from", base,
           "--peak-lr", str(arm["peak_lr"]), "--schedule-targets", str(recipe["schedule_targets"]),
           "--steps", str(marks[-1]), "--rows-per-update", "16",
           "--checkpoint-steps", ",".join(map(str,marks)), "--validate-initial",
           "--validation-rows", str(conf["group_rows"]*len(conf["groups"])),
           "--validation-group-rows", str(conf["group_rows"]),
           "--cooldown-percent", str(recipe["cooldown_percent"]), "--metrics",out/"metrics.jsonl"]
    run_info = dict(recipe=recipe, arm=arm, start=time.time(), argv=list(map(str,cmd)),
                    weights=model_digest(base), trainer=digest(root/"trainer"),
                    dataset=digest(data/"dataset.json"))
    (out/"run.json").write_text(json.dumps(run_info,indent=2))
    print("Starting", arm, flush=True)
    with (out/"train.log").open("x") as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)
    require((out/f"step-{marks[-1]}"/"state.json").is_file(),"incomplete training")
    print("Completed", arm["name"], time.time()-run_info["start"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("day",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--config",type=Path,default=DEFAULT)
    p.add_argument("--arms",nargs="+")
    args = p.parse_args()
    recipe = config(args.config)
    choices = {arm["name"]:arm for arm in recipe["arms"]}
    for key in args.arms or choices:
        run(args.day,args.root,recipe,choices[key])

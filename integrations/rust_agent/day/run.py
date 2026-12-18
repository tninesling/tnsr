"""Bounded training entrypoint. Only one process should own the GPU at a time."""
import argparse
import json
from pathlib import Path
import subprocess
from time import time

from ..contracts import require


def train(root, dataset, name, checkpoints, stop, init=None, resume=None, log=None):
    data = root/dataset
    conf = json.loads((data/"dataset.json").read_bytes())
    rows = sum(s["rows"] for s in conf["shards"] if s["split"]=="train")
    batch = conf["rows_per_update"]
    require(rows % batch == 0, "incomplete batch")
    total = rows // batch
    start = 0
    used = 0
    if resume:
        state = json.loads((resume/"state.json").read_bytes())
        used = state["training_seconds"]
        start = state["step"]
    budget = int((stop - time() - 240)/1.15 + used)
    require(budget > used, "insufficient time")
    out = root/name
    out.mkdir(exist_ok=bool(resume))
    metrics = out/(f"resume-{start}.jsonl" if resume else "metrics.jsonl")
    cmd = [root/"trainer", "train", data, out, "--model","32m",
           "--steps", str(total-start), "--rows-per-update", str(batch),
           "--checkpoint-steps", checkpoints, "--checkpoint-seconds", str(budget),
           "--validation-rows", str(conf["group_rows"]*len(conf["groups"])),
           "--validation-group-rows", str(conf["group_rows"]),
           "--validate-initial", "--cooldown-percent","15","--metrics",metrics]
    if init:
        cmd.extend(["--init-from",init])
    if resume:
        cmd.extend(["--resume",resume])
    print(" ".join(map(str, cmd)), flush=True)
    subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=max(1, int(stop-time())))
    last = max(int(p.name.split("-")[1]) for p in out.glob("step-*") if (p/"state.json").exists())
    require(last==total, f"stopped at step {last} of {total}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dataset")
    parser.add_argument("name")
    parser.add_argument("checkpoints")
    parser.add_argument("stop",type=int,help="Hard stop, Unix time")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--init",type=Path)
    group.add_argument("--resume",type=Path)
    train(**vars(parser.parse_args()))

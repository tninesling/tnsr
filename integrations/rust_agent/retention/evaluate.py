"""Watch completed checkpoints; evaluate on CPU without slowing GPU validation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time

from ..contracts import require
from .run import DEFAULT, config


def check(day, cp, split):
    name = "score" if split else "language"
    if (cp/((split or "agreement")+".json")).exists():
        return
    cmd = [sys.executable,"-B","-m","integrations.rust_agent.day."+name,day,cp]
    if split:
        cmd.append(split)
    subprocess.run(cmd, check=True, timeout=300,
                   env={**os.environ,"TOKENIZERS_PARALLELISM":"false"})


def watch(day, root, recipe, workers, timeout):
    require(1 <= workers <= 6, "bad worker count")
    deadline = time.monotonic()+timeout
    pending = [root/arm["name"]/f"step-{s}" for arm in recipe["arms"] for s in recipe["milestones"]]
    jobs = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while pending:
            require(time.monotonic() < deadline, f"missing checkpoints {pending}")
            for cp in pending.copy():
                if (cp/"state.json").exists():
                    pending.remove(cp)
                    for split in (None,*recipe["development"]):
                        jobs.append(pool.submit(check,day,cp,split))
            if pending:
                time.sleep(3)
        for job in jobs:
            job.result()
    print("Completed all development probes",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("day",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("--config",type=Path,default=DEFAULT)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--timeout",type=int,default=1000)
    args=p.parse_args()
    watch(args.day,args.root,config(args.config),args.workers,args.timeout)

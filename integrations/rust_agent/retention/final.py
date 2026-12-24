"""Lock the development winner before launching bounded compiler checks on held-out prompts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..checkpoints import model_digest
from ..contracts import digest, require
from .evaluate import check
from .run import load


def final(day, root):
    cp = root/(root/"SELECTED").read_text().strip()
    winner = load(root/"results.json")["selected"]
    require(str(cp.relative_to(root))==f'{winner["arm"]}/step-{winner["step"]}'
            and winner["model"]==model_digest(cp),"selection changed")
    splits = ("test","fresh","challenge","transfer")
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(check,day,cp,s) for s in splits]
        for job in jobs:
            job.result()
    for split in splits:
        scores = load(cp/(split+".json"))
        previous = load(day/"warm-diverse"/"step-17100"/(split+".json"))
        require(scores["model_sha256"]==winner["model"] and
                scores["tasks_sha256"]==previous["tasks_sha256"] and
                scores["decoder_sha256"]==previous["decoder_sha256"],"unmatched comparison")
        require(not any(r["status"]=="timeout" for r in scores["rows"]),"compiler timeout")
        counts = scores["scores"]["all"]
        print(split,counts["passed"],"/",counts["n"], "previous",previous["scores"]["all"]["passed"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("day",type=Path)
    p.add_argument("root",type=Path)
    args=p.parse_args()
    final(args.day,args.root)

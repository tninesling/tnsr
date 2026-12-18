"""Sequential workday GPU queue. A completed control can overlap CPU preparation."""
import argparse
import json
from pathlib import Path
from time import sleep, time

from ..contracts import require
from .dataset import prepare
from .run import train
from .watch import ARMS, wait

FINETUNE = "500,2000,5700,11400,17100"
PRETRAIN = "1000,8000,16000,24000,32000,42000,52000,59000,66000,71000,76000,81000,86000,91000,96000"


def run(root, stop, running_control):
    base = root/"foundation"/"step-96000"
    if not running_control:
        train(root, "sft-diverse", ARMS[0], FINETUNE, stop)
    for source in ("english","school","papers","rust"):
        wait(root/"bank"/(source+".json"), stop)
    if not (root/"pretrain"/"dataset.json").is_file():
        prepare(root)
    if running_control:
        wait(root/ARMS[0]/"step-17100"/"state.json", stop)
        # The trainer saves weights immediately before validating.
        while True:
            end = json.loads((root/ARMS[0]/"metrics.jsonl").read_bytes().splitlines()[-1])
            if end["step"]==17100 and end.get("group")==6:
                break
            require(time() < stop, "control did not finish validation")
            sleep(5)
    for name in ("foundation", *ARMS[1:]):
        print("Starting", name, time(), flush=True)
        if name=="foundation":
            args = ("pretrain", PRETRAIN, None)
        else:
            init = base if name.startswith("warm-") else None
            args = ("sft-"+name.split("-")[1], FINETUNE, init)
        dataset, steps, init = args
        with (root/(name+".log")).open("x") as log:
            train(root, dataset, name, steps, stop, init=init, log=log)
    print("Complete", time(), flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("stop",type=int)
    parser.add_argument("--running-control",action="store_true")
    run(**vars(parser.parse_args()))

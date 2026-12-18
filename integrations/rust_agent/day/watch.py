"""Wait for fixed milestones, with CPU scoring independent of the GPU queue."""
import argparse
from pathlib import Path
import time

from ..contracts import require
from .score import DEV, FINAL, score

ARMS = ("random-diverse","warm-diverse","random-repeat","warm-repeat")


def wait(path, stop):
    while not path.is_file():
        require(time.time() < stop, f"timed out waiting for {path}")
        time.sleep(10)


def evaluate(root, stop):
    for arm in ARMS:
        for step in (5700, 17100):
            checkpoint = root/arm/f"step-{step}"
            wait(checkpoint/"state.json", stop)
            for name in (DEV if step==5700 else DEV+FINAL):
                require(time.time() < stop, "evaluation budget exhausted")
                if not (checkpoint/(name+".json")).exists():
                    score(root, checkpoint, name)


def diagnostics(root, stop):
    from .language import probe
    from .reward import trial
    points = [(ARMS[0],500),(ARMS[0],17100)]
    points.extend(("foundation",step) for step in (32000,52000,66000,96000))
    points.extend((arm,17100) for arm in ARMS[1:])
    for arm,step in points:
        checkpoint = root/arm/f"step-{step}"
        wait(checkpoint/"state.json", stop)
        if not (checkpoint/"agreement.json").exists():
            probe(root, checkpoint)
        if arm!="foundation" and not (checkpoint/"reward-dev.json").exists():
            trial(root, checkpoint)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("stop",type=int)
    parser.add_argument("--diagnostics",action="store_true")
    args=parser.parse_args()
    (diagnostics if args.diagnostics else evaluate)(args.root,args.stop)

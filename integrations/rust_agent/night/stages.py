"""Choose continuations by development data alone. Score the sealed splits last."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import time

from ..contracts import digest, require
from .build import corpus
from .run import evaluate, publish, read, train
from .tasks import GROUPS


def checkpoints(folder):
    return sorted(folder.glob("step-*"), key=lambda p: int(p.name.split("-")[1]))


def metrics(path):
    import json
    return {x["step"]: x["loss"] for x in map(json.loads, path.read_bytes().splitlines())
            if x["split"] == "validation"}


def verify_run(folder, parent=None):
    run = read(folder / "run.json")
    final = read(folder / "complete.json")
    log = folder / "metrics.jsonl"
    require(digest(log) == final["metrics_sha256"], "metrics changed")
    losses = metrics(log)
    if parent:
        original = metrics(parent.parent / "metrics.jsonl")[read(parent / "state.json")["step"]]
        require(math.isclose(original, losses[0], abs_tol=1e-4), "initial checkpoint loss mismatch")
    for checkpoint in checkpoints(folder):
        state = read(checkpoint / "state.json")
        require(state["dataset_sha256"] == run["dataset_sha256"] and state["step"] in losses
                and state["next_row"] == state["step"]*16, "wrong checkpoint")
    require(final["steps"] == read(checkpoints(folder)[-1] / "state.json")["step"],
            "unexpected final step")
    print("Audited", folder, final, flush=True)


def scored(cp, split):
    data = read(cp / f"{split}.json")
    root = cp.parent.parent
    require(data["task_sha256"] == digest(root / f"{split}.jsonl")
            and data["state_sha256"] == digest(cp / "state.json")
            and data["split"] == split, "scores disagree with tasks or checkpoint")
    return data["scores"]


def best(candidates, splits):
    def key(cp):
        passed = sum(scored(cp, split)["all"]["passed"] for split in splits)
        loss = metrics(cp.parent / "metrics.jsonl")[read(cp / "state.json")["step"]]
        return passed, int(cp.parent.name.endswith("-32m")), -loss
    return max(candidates, key=key)


def ensure_score(root, cp, split):
    if not (cp / f"{split}.json").exists():
        evaluate(root, cp, split)
    return scored(cp, split)


def wait_pilots(root, deadline):
    for model in ("32m", "126m"):
        p = root / f"pilot-{model}"
        while not (p / "complete.json").exists():
            require(time.time() < deadline, "pilot deadline")
            time.sleep(20)
        verify_run(p)
        for cp in checkpoints(p):
            for _ in range(80):
                if (cp / "dev.json").is_file():
                    break
                time.sleep(3)
            ensure_score(root, cp, "dev")


def stage(root, queue, name, model, dataset, parent, seconds, marks):
    folder = root / (name + "-" + model)
    if not (folder / "complete.json").exists():
        require(not folder.exists(), f"partial run, inspect {folder} before continuing")
        print("Initializing", folder, "from", parent, flush=True)
        jobs = train(root, model, dataset, folder.name,
                     [x for x in marks if x < seconds] + [seconds], queue, init=parent,
                     splits=("dev", "wide"))
        for job in jobs:
            job.result()
    verify_run(folder, parent)
    for cp in checkpoints(folder):
        for split in ("dev", "wide"):
            ensure_score(root, cp, split)
    return checkpoints(folder)


def lock_selection(root, cp):
    path = root / "SELECTED"
    if path.exists():
        require(path.read_text().strip() == str(cp.relative_to(root)), "selection already frozen")
    else:
        with path.open("x") as f:
            print(cp.relative_to(root), file=f)
    print("Selected", cp, time.ctime(), flush=True)


def choose_weights(cp):
    data = [scored(cp, s) for s in ("dev", "wide")]
    result = []
    for group in GROUPS:
        failed = sum(r[group]["n"] - r[group]["passed"] for r in data)
        result.append(1 + min(3, math.ceil(failed/3)))
    # Maintain dedicated practice on compiler feedback and multi-step functions.
    result[GROUPS.index("repair")] = 4
    result[GROUPS.index("composition")] = max(2, result[GROUPS.index("composition")])
    return result


def run(root, deadline):
    models = ("32m", "126m")
    pilots = [root / ("pilot-" + m) for m in models]
    wait_pilots(root, deadline - 3600)
    parents = [best(checkpoints(p), ("dev",)) for p in pilots]
    # Compare both sizes again on the same more varied stream.
    broad = root / "broad"
    if not (broad / "dataset.json").exists():
        corpus(root, broad, 1_120_000, seed=6101, extended=True)
    contenders = []
    with ThreadPoolExecutor(max_workers=1) as queue:
        for model, parent in zip(models, parents):
            require(time.time() < deadline-6000, "too late for extended run")
            candidates = stage(root, queue, "broad", model, broad, parent, 5400,
                               [300, 900, 1800, 3600])
            contenders.extend(candidates)
        parent = best(contenders, ("dev", "wide"))
        model = read(parent.parent / "run.json")["model"]
        weights = choose_weights(parent)
        print("Development winner", parent, "weights", weights, flush=True)
        # Leave time for the CPU-only evaluations, audit and report.
        seconds = min(6600, int(deadline - time.time() - 600))
        if seconds >= 600 or (root / ("repair-"+model) / "complete.json").exists():
            focus = root / "focus"
            if not (focus / "dataset.json").exists():
                corpus(root, focus, 1_360_000 if model == "32m" else 480_000, weights,
                       seed=6102, extended=True)
            contenders.extend(stage(root, queue, "repair", model, focus, parent, seconds,
                                    [300, 900, 1800, 3600, 5400]))
    selected = best(contenders, ("dev", "wide"))
    lock_selection(root, selected)
    final(root)


def final(root):
    selected = root / (root / "SELECTED").read_text().strip()
    for split in ("test", "challenge", "transfer"):
        ensure_score(root, selected, split)
    publish(root / "primary.json", dict(selected=str(selected), time=time.time()))
    # These comparisons are diagnostic. Selection is already immutable.
    for model in ("32m", "126m"):
        endpoint = checkpoints(root / ("pilot-"+model))[-1]
        ensure_score(root, endpoint, "test")
        ensure_score(root, endpoint, "challenge")
    publish(root / "finished.json", dict(selected=str(selected), time=time.time()))
    print("Study finished", time.ctime(), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--deadline", type=int, required=True, help="training cutoff as Unix timestamp")
    cli.add_argument("--final-only", action="store_true")
    args = cli.parse_args()
    if args.final_only:
        final(args.root)
    else:
        run(args.root, args.deadline)

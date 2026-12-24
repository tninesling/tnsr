"""Preflight the four-arm loop study. Only --run starts training."""
import argparse
import json
import math
from pathlib import Path
import shlex
import shutil
import subprocess
import time

from ..apollo.eval_loss import score
from ..apollo.eval_score import load_tasks
from ..checkpoints import model_layout
from ..contracts import Tokenizer, digest, require
from ..evaluation.harness import render
from ..rl import contrast
from ..rl.overnight import gpu_guard, read, validation
from ..rl.prepare import verify_oracles
from ..rl.rollouts import completion, sample
from .summary import publish

# Expected physical layers, passes through layers [2,6), physical parameter count.
ARMS = {"32m": (8, 1, 32_514_560), "32m-loop2": (8, 2, 32_514_560),
        "32m-loop3": (8, 3, 32_514_560), "45m": (12, 1, 44_577_280)}
# Data directory, peak rate, checkpoint milestones.
STAGES = (("scale", "3e-4", (250, 1000, 7000)),
          ("curriculum", "2e-5", (64, 160)), ("paired-pack", "1e-5", (100,)))


def check_models(models):
    specs = {m["name"]: m for m in models}
    for name, (layers, repeats, count) in ARMS.items():
        m = specs.get(name, {})
        order = [0, 1]+[2, 3, 4, 5]*repeats+list(range(6, layers))
        require(m.get("physical_layers") == layers and m["parameters"] == count
                and m["effective_layers"] == len(order) and m["layer_order"] == order,
                f"unexpected model definition for {name}")
    return {name: specs[name] for name in ARMS}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("followup", type=Path, help="folder with scale, curriculum and paired-pack")
    parser.add_argument("out", type=Path, help="new run directory")
    parser.add_argument("--trainer", type=Path, required=True, help="loop-aware CUDA rust_agent binary")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=14000, help="cap updates per stage")
    parser.add_argument("--snapshot-seconds", type=int, default=600, help="base active-time checkpoint")
    parser.add_argument("--workers", type=int, default=3, help="CPU scoring workers")
    parser.add_argument("--smoke", action="store_true", help="at most 2 steps per stage, minimal checks")
    parser.add_argument("--run", action="store_true")
    return parser.parse_args()


def preflight(args):
    require(not args.out.exists(), "choose a fresh output directory")
    require(1 <= args.steps <= 14000 and 0 <= args.seed < 2**64
            and 0 < args.snapshot_seconds < 2**32 and 1 <= args.workers <= 8, "invalid study options")
    trainer = args.trainer.resolve()
    root = args.followup.resolve()
    help_text = subprocess.check_output([trainer, "train", "--help"], text=True)
    require("--snapshot-seconds" in help_text, "trainer lacks non-stopping time snapshots")
    models = check_models(json.loads(subprocess.check_output([trainer, "models"])))
    cap = min(args.steps, 2) if args.smoke else args.steps
    stages = {}
    for name, rate, milestones in STAGES:
        pack = root/name
        cfg = read(pack/"dataset.json")
        base = name == "scale"
        groups = ["english", "school", "papers", "rust", "infill"]
        if not base:
            groups.insert(0, "dev")
        counts = {s["split"]: s for s in cfg["shards"]}
        require(len(cfg["shards"]) == 2 and cfg["sequence"] == (1024 if base else 512)
                and cfg["groups"] == groups and cfg["rows_per_update"] == (8 if base else 16)
                and cfg["tokenizer_sha256"] == digest(root/"scale/tokenizer.json")
                and cfg["steps"] > 0 and cfg["steps"]*cfg["rows_per_update"] == counts["train"]["rows"]
                and cfg["group_rows"]*len(groups) == counts["validation"]["rows"],
                f"unexpected {name} layout")
        subprocess.run([trainer, "inspect", pack], check=True)
        stop = min(cap, cfg["steps"])
        stages[name] = dict(steps=stop, rate=rate, batch=cfg["rows_per_update"],
                            milestones=[n for n in milestones if n < stop]+[stop],
                            groups=groups[:1] if args.smoke else groups,
                            group_rows=1 if args.smoke else cfg["group_rows"],
                            schedule=counts["train"]["valid_tokens"],
                            sha256=digest(pack/"dataset.json"))
    require(digest(root/"curriculum/validation.jsonl") == digest(root/"paired-pack/validation.jsonl"),
            "mismatched supervised validation")
    panel = contrast.panel()
    if not args.smoke:
        subprocess.run([trainer, "score-targets", "--help"], check=True, stdout=subprocess.DEVNULL)
        require(len(load_tasks(root/"scale", root)) == 100, "Apollo development suite changed")
        verify_oracles(panel)
    return dict(models=models, stages=stages, smoke=args.smoke, seed=args.seed,
                workers=args.workers, snapshot_seconds=args.snapshot_seconds,
                trainer_sha256=digest(trainer), trainer=str(trainer), data=str(root),
                output=str(args.out.resolve()), contrast_sha256=digest(Path(contrast.__file__)))


def commands(plan):
    root = Path(plan["output"])
    for model in ARMS:
        previous = None
        for stage, spec in plan["stages"].items():
            label = model+"-"+stage
            argv = [plan["trainer"], "train", Path(plan["data"])/stage, root/label,
                    "--model", model, "--seed", plan["seed"], "--steps", spec["steps"],
                    "--rows-per-update", spec["batch"], "--peak-lr", spec["rate"],
                    "--schedule-targets", spec["schedule"], "--cooldown-percent", 15,
                    "--validate-initial", "--validation-rows", len(spec["groups"])*spec["group_rows"],
                    "--validation-group-rows", spec["group_rows"], "--metrics", root/(label+".jsonl"),
                    "--checkpoint-steps", ",".join(map(str, spec["milestones"]))]
            if previous is None:
                argv.extend(["--snapshot-seconds", plan["snapshot_seconds"]])
            else:
                argv.extend(["--init-from", previous])
            previous = root/label/f"step-{spec['steps']}"
            yield model, stage, previous, list(map(str, argv))


def train(argv, log):
    """Sample only this trainer's VRAM. Missing samples are distinct from zero."""
    gpu_guard()
    peak = None
    start = time.monotonic()
    with log.open("x") as stream, subprocess.Popen(argv, stdout=stream, stderr=subprocess.STDOUT) as proc:
        while True:
            try:
                code = proc.wait(timeout=2)
                break
            except subprocess.TimeoutExpired:
                pass
            try:
                output = subprocess.check_output([
                    "nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                    "--format=csv,noheader,nounits"], text=True, timeout=3)
                for line in output.splitlines():
                    pid, size = line.split(",")
                    if int(pid) == proc.pid:
                        peak = max(peak or 0, int(size))
            except (subprocess.SubprocessError, ValueError, OSError):
                continue
        if code:
            raise subprocess.CalledProcessError(code, argv)
    return time.monotonic()-start, peak


def results(plan, model, stage, checkpoint):
    spec = plan["stages"][stage]
    metrics = checkpoint.parent.with_suffix(".jsonl")
    state = read(checkpoint/"state.json")
    manifest = model_layout(checkpoint)
    layers, repeats, count = ARMS[model]
    loop = dict(start=2, end=6, repeats=repeats) if repeats != 1 else None
    require(manifest["config"]["layers"] == layers and manifest["config"].get("layer_loop") == loop
            and sum(t["count"] for t in manifest["tensors"]) == count, "checkpoint architecture mismatch")
    train_rows = []
    with metrics.open() as stream:
        for row in map(json.loads, stream):
            if row["split"] == "train":
                require(row["step"] == len(train_rows)+1 and math.isfinite(row["gradient_norm"])
                        and math.isfinite(row["seconds"]) and row["seconds"] > 0, "invalid update")
                train_rows.append(row)
    require(len(train_rows) == state["step"] == spec["steps"]
            and state["seed"] == plan["seed"] and state["dataset_sha256"] == spec["sha256"]
            and state["valid_tokens"] == train_rows[-1]["valid_tokens"]
            and state["schedule"]["total"] == spec["schedule"], "checkpoint cursor or schedule mismatch")
    groups = spec["groups"]
    baseline = validation(metrics, 0, groups)
    checks = {step: validation(metrics, step, groups) for step in spec["milestones"]}
    active = sum(r["seconds"] for r in train_rows)
    result = dict(targets=state["valid_tokens"], active_seconds=active, initial=baseline,
                  validation=checks, targets_per_second=state["valid_tokens"]/active)
    if stage == "scale":
        require(math.isclose(active, state["training_seconds"], rel_tol=1e-7), "timing mismatch")
        if active >= plan["snapshot_seconds"]:
            elapsed = 0.
            for row in train_rows:
                elapsed += row["seconds"]
                if elapsed >= plan["snapshot_seconds"]:
                    step = row["step"]
                    saved = read(checkpoint.parent/f"step-{step}"/"state.json")
                    require(math.isclose(elapsed, saved["training_seconds"], rel_tol=1e-7)
                            and row["valid_tokens"] == saved["valid_tokens"], "snapshot mismatch")
                    result["snapshot"] = dict(seconds=elapsed, step=step, targets=saved["valid_tokens"],
                                              validation=validation(metrics, step, groups))
                    break
    return result


def evaluate(plan, stage, cp, result):
    trainer = Path(plan["trainer"])
    data = Path(plan["data"])/"scale"
    root = Path(plan["output"])
    tokenizer = data/"tokenizer.json"
    label = cp.parent.name
    if plan["smoke"]:
        codec = Tokenizer.load(tokenizer)
        query = dict(render(contrast.panel()[0], codec), max_new_tokens=2)
        reply, = sample([trainer, "generate", cp, tokenizer, "--cached"], [query], 1)
        completion(codec, query, reply)
        return
    if stage != "scale":
        path = root/f"{label}-contrast.json"
        contrast.evaluate(cp, trainer, tokenizer, path, plan["workers"])
        scores = read(path)
        result["contrast"] = dict(both=scores["both"], unchanged=scores["unchanged"],
                                  **{k: v.get("pass", 0) for k,v in scores["counts"].items()})
    score(data, cp, root, trainer, label, integrated=True)
    apollo = read(root/f"{label}-loss.json")
    require(apollo["excluded_context"] == 0, "incomplete Apollo evaluation")
    result["apollo"] = apollo["scores"]["all"]["nats_per_token"]


def main(args):
    plan = preflight(args)
    for *_, argv in commands(plan):
        print(shlex.join(argv), flush=True)
    if not args.run:
        print("Preflight complete. Add --run to execute this plan.")
        return
    root = Path(plan["output"])
    root.mkdir(parents=True)
    (root/"plan.json").write_text(json.dumps(plan, indent=2)+"\n")
    if not plan["smoke"]:
        for name in ("manifest.json", "dev.jsonl"):
            shutil.copyfile(Path(plan["data"])/name, root/name)
    stages = {}
    reference = {}
    for model, stage, cp, argv in commands(plan):
        label = cp.parent.name
        require(digest(plan["trainer"]) == plan["trainer_sha256"]
                and digest(Path(plan["data"])/stage/"dataset.json") == plan["stages"][stage]["sha256"],
                "trainer or pack changed after preflight")
        print("Training", label, flush=True)
        elapsed, peak = train(argv, root/f"{label}.log")
        outcome = results(plan, model, stage, cp)
        require(reference.setdefault(stage, outcome["targets"]) == outcome["targets"],
                "unmatched training targets")
        outcome.update(wall_seconds=elapsed, sampled_peak_mib=peak)
        stages[label] = outcome
        publish(root, plan, stages)
        evaluate(plan, stage, cp, outcome)
        outcome["complete"] = True
        publish(root, plan, stages)
    print("Study complete", root, flush=True)


if __name__ == "__main__":
    main(arguments())

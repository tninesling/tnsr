"""Local dense 45M full curriculum control. Run as a module with a fresh output directory."""
import argparse
import json
import shlex
import shutil
import subprocess
from pathlib import Path

from ..checkpoints import model_layout
from ..contracts import digest, require
from ..loops.study import train, read, evaluate, check_models, load_tasks
from ..rl.overnight import validation


def prepare(store, output, trainer):
    night = store/"night-2026-12-18"
    follow = night/"followup"
    specs = [
        ("foundation", store/"runs/rust-day/pretrain", 583435523, 8, "3e-4",
         [250, 1000, 8000, 16000, 24000, 32000, 42000, 52000, 59000, 66000, 71000, 76000, 81000, 86000, 91000, 96000]),
        ("focused", night/"focused", 80183567, 8, "3e-5", [1000, 5000, 10000, 15575]),
        ("curriculum", follow/"curriculum", 358626, 16, "2e-5", [64, 160, 374]),
        ("paired", follow/"paired-pack", 148813, 16, "1e-5", [100, 306]),
    ]
    model = check_models(json.loads(subprocess.check_output([trainer, "models"])))["45m"]
    require(len(load_tasks(follow/"scale", follow)) == 100, "missing Apollo development tasks")
    plan = dict(model=model, seed=42, trainer=str(trainer), trainer_sha256=digest(trainer),
                output=str(output), data=str(follow), smoke=False, workers=3, stages={})
    previous = None
    for name, pack, targets, batch, lr, marks in specs:
        config = read(pack/"dataset.json")
        shards = [s for s in config["shards"] if s["split"] == "train"]
        require(sum(s["valid_tokens"] for s in shards) == targets and
                sum(s["rows"] for s in shards) == batch*marks[-1] and
                config["rows_per_update"] == batch and
                config["tokenizer_sha256"] == digest(follow/"scale/tokenizer.json"), "input mismatch")
        args = [trainer, "train", pack, output/name, "--model", "45m", "--seed", 42,
                "--steps", marks[-1], "--rows-per-update", batch, "--peak-lr", lr,
                "--schedule-targets", targets, "--cooldown-percent", 15, "--validate-initial",
                "--validation-rows", len(config["groups"])*config["group_rows"],
                "--validation-group-rows", config["group_rows"], "--metrics", output/(name+".jsonl"),
                "--checkpoint-steps", ",".join(map(str, marks))]
        if previous:
            args.extend(["--init-from", previous])
        previous = output/name/f"step-{marks[-1]}"
        plan["stages"][name] = dict(argv=list(map(str, args)), targets=targets, milestones=marks,
                                    groups=config["groups"], sha256=digest(pack/"dataset.json"),
                                    checkpoint=str(previous))
    return plan


def save(output, results):
    temp = output/"results.tmp"
    temp.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    temp.replace(output/"results.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("trainer", type=Path)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    plan = prepare(args.store.resolve(), out, args.trainer.resolve())
    for stage in plan["stages"].values():
        print(shlex.join(stage["argv"]), flush=True)
    if not args.run:
        return
    out.mkdir()
    (out/"plan.json").write_text(json.dumps(plan, indent=2)+"\n")
    for filename in ("manifest.json", "dev.jsonl"):
        shutil.copyfile(Path(plan["data"])/filename, out/filename)
    results = {}
    for name, stage in plan["stages"].items():
        print("Training", name, flush=True)
        argv = stage["argv"]
        require(digest(Path(argv[2])/"dataset.json") == stage["sha256"]
                and digest(Path(argv[0])) == plan["trainer_sha256"], "changed inputs")
        elapsed, peak = train(argv, out/(name+".log"))
        cp = Path(stage["checkpoint"])
        state = read(cp/"state.json")
        model = model_layout(cp)
        require(state["valid_tokens"] == stage["targets"] and state["seed"] == 42 and
                state["dataset_sha256"] == stage["sha256"] and
                state["step"] == stage["milestones"][-1] and
                sum(t["count"] for t in model["tensors"]) == plan["model"]["parameters"],
                "unexpected endpoint")
        checks = {i: validation(out/(name+".jsonl"), i, stage["groups"])
                  for i in [0, *stage["milestones"]]}
        results[name] = dict(wall_seconds=elapsed, peak_mib=peak, targets=state["valid_tokens"],
                             validation=checks)
        save(out, results)
    for name, stage in plan["stages"].items():
        print("Evaluating", name, flush=True)
        kind = "scale" if name in ("foundation", "focused") else name
        evaluate(plan, kind, Path(stage["checkpoint"]), results[name])
        results[name]["complete"] = True
        save(out, results)
    print("Dense control complete", out, flush=True)


if __name__ == "__main__":
    main()

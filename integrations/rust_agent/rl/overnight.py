"""Check matched Rust continuation inputs. Only --run starts CUDA training."""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import subprocess
from time import sleep

from ..apollo.eval_loss import score
from ..apollo.eval_score import load_tasks
from ..contracts import digest, require
from .checkpoint import native, weights
from ..evaluation.runner import Checker
from .rollouts import run as probe


def read(path):
    return json.loads(path.read_bytes())


def gpu_guard(owner_pids=()):
    # Utilization is averaged over a sampling interval. Just after a segment
    # exits it can still reflect that segment, even with all its VRAM freed.
    for attempt in range(4):
        result = subprocess.check_output([
            "nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"
        ], text=True)
        memory, busy = map(int, result.strip().split(","))
        if not owner_pids:
            require(memory < 2048, f"GPU busy ({memory} MiB, {busy}%)")
        if busy < 20 or owner_pids:
            break
        require(attempt < 3, f"GPU busy ({memory} MiB, {busy}%)")
        sleep(1)
    processes = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory",
        "--format=csv,noheader,nounits"
    ], text=True)
    owned = 0
    for line in processes.splitlines():
        pid, rest = line.split(",", 1)
        name, size = rest.rsplit(",", 1)
        if int(pid) in owner_pids:
            owned += int(size)
            continue
        require(int(size) < 256 and not any(s in name.lower() for s in
                ("forty", "train", "rust_agent", "python")), f"active GPU job {line}")
    require(memory - owned < 2048, f"GPU busy ({memory} MiB, {busy}%)")


def command(trainer, pack, dest, initial, start, end, warm=False):
    # The Rust trainer accepts additional updates but absolute checkpoint numbers.
    args = [trainer, "train", pack, dest, "--model", "32m", "--steps", end-start,
            "--rows-per-update", 16 if warm else 8, "--peak-lr", "1e-5" if warm else "3e-5",
            "--cooldown-percent", 10 if warm else 15, "--validation-rows", 448 if warm else 320,
            "--validation-group-rows", 64, "--metrics", dest.parent/f"{dest.name}-{end}.jsonl"]
    if warm:
        args.extend(["--schedule-targets", 5383677])
    if start:
        args.extend(["--resume", dest/f"step-{start}"])
    else:
        args.extend(["--init-from", initial, "--validate-initial"])
    return list(map(str, args))


def validation(path, step, groups, baseline=None):
    results = {}
    with path.open() as stream:
        for line in stream:
            entry = json.loads(line)
            require(math.isfinite(entry["loss"]), "nonfinite loss")
            if entry["split"] == "validation" and entry["step"] == step:
                index = entry["group"]
                require(0 <= index < len(groups) and groups[index] not in results, "invalid group")
                results[groups[index]] = entry["loss"]
    require(set(results) == set(groups), "incomplete validation")
    if baseline is not None:
        for key in ("english", "rust"):
            require(results[key] <= 1.15*baseline[key], f"{key} loss rose over 15% at {step}")
    return results


def check_pilot(pilot, tokenizer):
    suite = pilot/"problems"
    manifest = read(suite/"verified.json")
    require(manifest["tokenizer_sha256"] == digest(tokenizer)
            and manifest["generator_sha256"] == digest(Path(__file__).with_name("problems.py"))
            and manifest["score_sha256"] == digest(Path(__file__).with_name("score.py")),
            "pilot mismatch")
    for split in ("train", "dev"):
        require(digest(suite/f"{split}.jsonl") == manifest[split]["sha256"]
                and digest(suite/f"{split}-requests.jsonl") == manifest[split]["requests_sha256"],
                "pilot data mismatch")


def prepare(store, night, trainer, decoder, out):
    day = store/"runs/rust-day"
    foundation = day/"foundation/step-96000"
    evaluation = store/"rust-data/eval"
    tokenizer = day/"tokenizer.json"
    require(shutil.disk_usage(night).free > 10*1024**3, "less than 10 GiB free")
    require(all(os.access(p, os.X_OK) for p in
                (trainer, decoder, day/"language_cpu", evaluation/"teacher")), "missing binary")
    require(read(foundation/"state.json")["tokenizer_sha256"] == digest(tokenizer)
            and weights(foundation).is_file(), "foundation mismatch")
    check_pilot(night/"pilot", tokenizer)
    Checker(True, 5)
    print(len(load_tasks(day, evaluation)), "Apollo dev tasks", flush=True)
    steps = read(night/"exposure.json")["steps"]
    require(steps > 10000, "short pack")
    plan = []
    for label, pack in (("focused", night/"focused"), ("control", night/"control"),
                        ("warm", store/"retention/pilot/mix-10")):
        warm = label == "warm"
        config = read(pack/"dataset.json")
        ends = [100, 250, 500, 1000] if warm else [250, 1000, 5000, 10000, steps]
        expected = (["dev", "wide", "tree_dev", "english", "school", "papers", "rust"]
                    if warm else ["english", "school", "papers", "rust", "infill"])
        require(config["groups"] == expected and config["steps"] == ends[-1]
                and config["tokenizer_sha256"] == digest(tokenizer), "pack metadata mismatch")
        if not warm:
            require(config["recipe"] == "rust-night-v3-"+label
                    and digest(pack/"validation.jsonl") == digest(night/"focused/validation.jsonl"),
                    "unmatched packs")
        subprocess.run([trainer, "inspect", pack], check=True)
        parent = out/"focused"/f"step-{steps}" if warm else foundation
        commands = [command(trainer, pack, out/label, parent, start, end, warm)
                    for start, end in zip([0]+ends[:-1], ends, strict=True)]
        plan.append((label, expected, ends, commands))
    return plan


def main(store, night, trainer, decoder, out, run, resume_focused=None):
    if resume_focused is None:
        require(not out.exists(), "output exists, choose a fresh path")
    plan = prepare(store, night, trainer, decoder, out)
    evaluation = store/"rust-data/eval"
    resume_baseline = None
    if resume_focused is not None:
        _, groups, ends, commands = plan[0]
        require(resume_focused in ends and (out/"focused").is_dir()
                and not (out/"control").exists(), "invalid focused resume point")
        for name in ("manifest.json", "dev.jsonl"):
            require(digest(out/name) == digest(evaluation/name), "evaluation changed")
        resume_baseline = validation(out/f"focused-{ends[0]}.jsonl", 0, groups)
        count = ends.index(resume_focused)+1
        for end in ends[:count]:
            checkpoint = out/"focused"/f"step-{end}"
            require(read(checkpoint/"state.json")["step"] == end
                    and ((checkpoint/"optimizer.safetensors").is_file() if native(checkpoint)
                         else (checkpoint/"optimizer").is_dir()), "missing checkpoint or optimizer")
            validation(out/f"focused-{end}.jsonl", end, groups, resume_baseline)
        for end in ends[count:]:
            require(not (out/f"focused-{end}.log").exists(), "later attempt exists")
        print("Resuming validated focused checkpoint", resume_focused, flush=True)
    for label, _, ends, commands in plan:
        if label == "focused" and resume_focused is not None:
            commands = commands[ends.index(resume_focused)+1:]
        for args in commands:
            print(shlex.join(args), flush=True)
    if not run:
        return
    gpu_guard()
    if resume_focused is None:
        out.mkdir()
        for name in ("manifest.json", "dev.jsonl"):
            shutil.copyfile(evaluation/name, out/name)
    day = store/"runs/rust-day"
    for label, groups, ends, commands in plan:
        baseline = resume_baseline if label == "focused" else None
        for end, args in zip(ends, commands, strict=True):
            if label == "focused" and resume_focused is not None and end <= resume_focused:
                continue
            gpu_guard()
            with (out/f"{label}-{end}.log").open("x") as log:
                subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)
            metrics = out/f"{label}-{end}.jsonl"
            if baseline is None:
                baseline = validation(metrics, 0, groups)
            print(label, end, validation(metrics, end, groups, baseline), flush=True)
        cp = out/label/f"step-{ends[-1]}"
        score(day, cp, out, evaluation/"teacher", label)
        for level in (1, 2):
            probe(decoder, cp, day/"tokenizer.json", out/f"{label}-dev-{level}", level=level)
    print("Finished. Review development results before any RL update.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("night", type=Path)
    parser.add_argument("--trainer", type=Path, default=Path("data/night-trainer"))
    parser.add_argument("--decoder", type=Path, default=Path("data/night-cpu"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--resume-focused", type=int, metavar="STEP",
                        help="continue after a validated focused checkpoint in the existing output")
    a = parser.parse_args()
    main(a.night.parent, a.night, a.trainer.resolve(), a.decoder.resolve(), a.out or a.night/"run", a.run, a.resume_focused)

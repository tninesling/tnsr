"""Inspect a 126M optimizer comparison. Only --run acquires the GPU and trains."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

from ..contracts import digest, require
from .report import compare, summarize

ARMS = {"adamw": None, "muon": 1.0, "muon-1.5": 1.5}


def milestones(text):
    values = [int(n) for n in text.split(",")]
    if not (0 < values[0] and values == sorted(set(values)) and values[-1] < 2**32):
        raise argparse.ArgumentTypeError("expected increasing positive integers")
    return values


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trainer", "dataset", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--checkpoint-seconds", type=milestones, default="300,900",
                        help="active seconds per arm, stop at the last value")
    parser.add_argument("--checkpoint-steps", type=milestones, default="128,512",
                        help="matched update counts, all must fit the shortest arm")
    parser.add_argument("--gate", type=Path, help="passing GPU smoke report for this binary, required to run")
    parser.add_argument("--run", action="store_true", help="execute all three arms from scratch")
    return parser.parse_args(argv)


def preflight(args):
    trainer, data, out = (v.resolve() for v in (args.trainer, args.dataset, args.output))
    require(not out.exists() and not args.output.is_symlink(), "choose a fresh output directory")
    trainer_hash = digest(trainer)
    require(not args.run or args.gate is not None, "--run requires --gate FILE")
    manifest = (data/"dataset.json").read_bytes()
    gate_hash = None
    if args.gate is not None:
        payload = args.gate.read_bytes()
        gate = json.loads(payload)
        require(gate.get("passed") is True and gate.get("trainer_sha256") == trainer_hash,
                "GPU smoke gate failed or belongs to a different trainer")
        require(gate.get("dataset_sha256") == hashlib.sha256(manifest).hexdigest(),
                "GPU smoke gate belongs to a different dataset")
        gate_hash = hashlib.sha256(payload).hexdigest()
    meta = json.loads(manifest)
    train = [s for s in meta["shards"] if s["split"] == "train"]
    rows = sum(s["rows"] for s in train)
    targets = sum(s["valid_tokens"] for s in train)
    val = sum(s["rows"] for s in meta["shards"] if s["split"] == "validation")
    groups = meta["groups"]
    require(meta["sequence"] == 1024 and meta["vocab_size"] == 16384
            and meta["rows_per_update"] == 8 and targets > 0 and rows % 8 == 0
            and rows//8 >= args.checkpoint_steps[-1], "incompatible 126M training layout or step budget")
    require(groups and len(set(groups)) == len(groups) and val == meta["group_rows"]*len(groups)
            and val > 0, "expected named validation groups of equal size")
    help_text = subprocess.check_output([trainer, "train", "--help"], text=True)
    require("--optimizer" in help_text and "--muon-lr-scale" in help_text, "need a Muon-enabled trainer")
    inspected = subprocess.check_output([trainer, "inspect", data], text=True).strip()
    require(inspected and (data/"dataset.json").read_bytes() == manifest, "empty inspection or manifest changed")
    commands = {}
    for arm, scale in ARMS.items():
        cmd = [trainer, "train", data, out/arm, "--model", "126m", "--seed", 42,
               "--window", 512, "--global-every", 4, "--rows-per-update", 8,
               "--steps", rows//8, "--peak-lr", "3e-4", "--schedule-targets", targets,
               "--validation-rows", val, "--validation-group-rows", meta["group_rows"],
               "--validate-initial", "--checkpoint-seconds", ",".join(map(str, args.checkpoint_seconds)),
               "--checkpoint-steps", ",".join(map(str, args.checkpoint_steps)),
               "--metrics", out/arm/"metrics.jsonl", "--optimizer", "adamw" if scale is None else "muon"]
        if scale is not None:
            cmd.extend(["--muon-lr-scale", scale])
        commands[arm] = list(map(str, cmd))
    return dict(trainer_sha256=trainer_hash, dataset_sha256=hashlib.sha256(manifest).hexdigest(),
                gate_sha256=gate_hash,
                tokenizer_sha256=meta["tokenizer_sha256"], inspection=inspected, commands=commands,
                schedule_targets=targets, groups=groups, scales=ARMS,
                steps=args.checkpoint_steps, seconds=args.checkpoint_seconds)


def train(cmd, log, sample, seconds):
    start = time.monotonic()
    timeout = seconds + 600  # Account for startup, validation and checkpoint I/O.
    peak = 0
    with log.open("x") as stream:
        child = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT)
        try:
            while True:
                if time.monotonic()-start > timeout:
                    raise subprocess.TimeoutExpired(cmd, timeout)
                used = sample(child.pid)
                require(type(used) is int and used > 0, "missing device memory sample")
                peak = max(peak, used)
                try:
                    code = child.wait(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if child.poll() is None:
                child.kill()
            child.wait()
    if code:
        raise subprocess.CalledProcessError(code, cmd)
    return dict(wall_seconds=time.monotonic()-start, peak_device_mib=peak)


def save(path, data):
    with path.open("x") as stream:
        print(json.dumps(data, indent=2, allow_nan=False), file=stream)


def main(argv=None):
    args = arguments(argv)
    plan = preflight(args)
    if not args.run:
        print(json.dumps(plan, indent=2))
        return

    from .gpu import turn

    out = args.output.resolve()
    out.mkdir(parents=True)
    save(out/"plan.json", plan)
    results = {}
    for arm, cmd in plan["commands"].items():
        folder = out/arm
        folder.mkdir()
        with turn(arm) as sample:
            require(digest(cmd[0]) == plan["trainer_sha256"]
                    and digest(Path(cmd[2])/"dataset.json") == plan["dataset_sha256"], "changed training inputs")
            stats = train(cmd, folder/"train.log", sample, plan["seconds"][-1])
        results[arm] = dict(**stats, checkpoints=summarize(folder, plan, arm))
        save(folder/"summary.json", results[arm])
    report = compare(plan, results)
    save(out/"results.json", results)
    with (out/"RESULTS.md").open("x") as stream:
        stream.write(report)
    print(report)


if __name__ == "__main__":
    main()

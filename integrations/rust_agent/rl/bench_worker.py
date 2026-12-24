"""Replay saved GRPO batches into scratch checkpoints. Preview unless --cuda is set."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

from ..contracts import digest, require
from .worker_compare import archive, check_atol, compare, read


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for field in ("trainer", "checkpoint", "tokenizer", "out"):
        p.add_argument(field, type=Path)
    p.add_argument("groups", nargs="+", type=Path, help="eligible groups.jsonl batches in order")
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--beta", type=float, default=.01)
    p.add_argument("--clip", type=float, default=.2)
    p.add_argument("--epochs", type=int, choices=range(1, 9), default=1)
    p.add_argument("--atol", type=float, default=0., help="absolute FP32 tolerance up to 1e-6 (default exact)")
    p.add_argument("--cuda", action="store_true", help="execute both arms on a reserved GPU")
    p.add_argument("--nsys", action="store_true", help="trace the worker with Nsight Systems")
    p.add_argument("--worker-first", action="store_true", help="reverse arm order to check cache bias")
    args = p.parse_args(argv)
    for field in ("trainer", "checkpoint", "tokenizer", "out"):
        setattr(args, field, getattr(args, field).resolve())
    args.groups = [g.resolve() for g in args.groups]
    return args


def plan(args):
    check_atol(args.atol)
    require(not args.out.exists() and not args.out.is_relative_to(args.checkpoint),
            "choose a fresh output directory outside the source checkpoint")
    require(len(args.groups) >= 2, "provide at least two batches to exercise reuse")
    require(math.isfinite(args.lr) and args.lr > 0 and 0 < args.clip < 1
            and math.isfinite(args.beta) and args.beta >= 0, "invalid hyperparameters")
    state = read(args.checkpoint/"state.json")
    continuing = state["schedule"]["name"] == "grpo"
    require(state["tokenizer_sha256"] == digest(args.tokenizer), "wrong tokenizer")
    return dict(version=1, benchmark_only=True, trainer=digest(args.trainer),
                checkpoint=archive(args.checkpoint, continuing), tokenizer=state["tokenizer_sha256"],
                first_step=state["step"] if continuing else 0, groups=list(map(digest, args.groups)),
                lr=args.lr, clip=args.clip, beta=args.beta, epochs=args.epochs,
                order=["worker", "fresh"] if args.worker_first else ["fresh", "worker"],
                nsys=args.nsys, atol=args.atol)


def records(log, key, value):
    """The CLI and Nsight also print diagnostics and ordinary batch metrics."""
    for line in log.read_text(errors="replace").splitlines():
        if line.lstrip().startswith("{"):
            row = json.loads(line)
            if isinstance(row, dict) and row.get(key) == value:
                yield row


def check_timing(row, step):
    require(row["step"] == step, "wrong profile step")
    phases = row["phase_seconds"]
    require(all(math.isfinite(t) and t >= 0 for t in phases.values())
            and math.isfinite(row["wall_seconds"]) and row["wall_seconds"] > 0
            and math.isclose(sum(phases.values()), row["wall_seconds"], abs_tol=1e-8),
            "invalid profiling times")


def execute(args, folder, requests, worker, steps):
    """Feed a finite stream, allowing stdout/stderr and any traces to drain to files."""
    first = requests[0]
    cmd = [args.trainer, "grpo", first["checkpoint"], args.tokenizer, first["groups"],
           first["output"], "--cuda", "--persistent", "--lr", args.lr,
           "--beta", args.beta, "--clip", args.clip, "--epochs", args.epochs]
    payload = b""
    if worker:
        cmd.append("--worker")
        payload = b"".join((json.dumps(req)+"\n").encode() for req in requests)
        (folder/"requests.jsonl").write_bytes(payload)
        if args.nsys:
            cmd = ["nsys", "profile", "--sample=none", "--cpuctxsw=none", "--trace=cuda",
                   "--cuda-graph-trace=node", "--output", folder/"trace", *cmd]
    prefix = "worker" if worker else f"step-{steps[0]}"
    stdout, stderr = folder/f"{prefix}.stdout", folder/f"{prefix}.stderr"
    with stdout.open("xb") as out, stderr.open("xb") as err:
        started = time.monotonic()
        result = subprocess.run(list(map(str, cmd)), input=payload, stdout=out, stderr=err,
                                env=dict(os.environ, TNSR_GRPO_PROFILE="1"))
        elapsed = time.monotonic() - started
    require(result.returncode == 0, f"benchmark process exited {result.returncode}, inspect {stderr}")
    if worker:
        require([r["step"] for r in records(stdout, "worker", "ok")] == steps,
                "missing or misordered worker acknowledgements")
        if args.nsys:
            require((folder/"trace.nsys-rep").is_file(), "Nsight Systems trace missing")
    rows = list(records(stderr, "grpo_profile", 1))
    require(len(steps) == len(rows), f"missing profiling records in {stderr}")
    for row, step in zip(rows, steps, strict=True):
        check_timing(row, step)
    return elapsed, rows


def run_arm(args, inputs, mode):
    folder = args.out/mode
    folder.mkdir()
    parent = args.checkpoint
    requests, steps = [], []
    for i, groups in enumerate(args.groups, 1):
        output = folder/f"update-{i:04d}"
        requests.append(dict(checkpoint=str(parent), groups=str(groups), output=str(output)))
        parent = output
        steps.append(inputs["first_step"] + i*args.epochs)

    if mode == "worker":
        elapsed, rows = execute(args, folder, requests, True, steps)
    else:
        elapsed, rows = 0., []
        for req, step in zip(requests, steps, strict=True):
            duration, records = execute(args, folder, [req], False, [step])
            elapsed += duration
            rows.extend(records)

    # Hash off the clock, independently of the markers emitted by the trainer.
    previous = inputs["checkpoint"]["model/weights.f32"]
    phases = Counter()
    for row, req, group, step in zip(rows, requests, inputs["groups"], steps, strict=True):
        checkpoint = Path(req["output"])
        state = read(checkpoint/"state.json")
        require(state["step"] == step and state["schedule"]["name"] == "grpo"
                and state["schedule"]["parent_weights_sha256"] == previous
                and state["tokenizer_sha256"] == inputs["tokenizer"]
                and state["dataset_sha256"] == group and state["optimizer"]["cuda"]
                and not state["optimizer"]["model_only"], "wrong checkpoint lineage")
        row["archive"] = archive(checkpoint, True)
        previous = row["archive"]["model/weights.f32"]
        phases.update(row["phase_seconds"])
    return dict(process_seconds=elapsed, phase_seconds=dict(phases), requests=rows,
                warm_seconds=sum(row["wall_seconds"] for row in rows[1:]))


def benchmark(args):
    inputs = plan(args)
    if not args.cuda:
        return inputs
    require(not args.nsys or shutil.which("nsys"), "nsys is missing from PATH")
    args.out.mkdir(parents=True, mode=0o700)
    (args.out/"plan.json").write_text(json.dumps(inputs, indent=2)+"\n")
    arms = {}
    for mode in inputs["order"]:
        arms[mode] = run_arm(args, inputs, mode)
        (args.out/mode/"timings.json").write_text(json.dumps(arms[mode], indent=2)+"\n")
    require(digest(args.trainer) == inputs["trainer"] and digest(args.tokenizer) == inputs["tokenizer"]
            and list(map(digest, args.groups)) == inputs["groups"]
            and archive(args.checkpoint, "optimizer/weights.f32" in inputs["checkpoint"])
            == inputs["checkpoint"], "benchmark inputs changed")
    result = summary(args.out, inputs, arms, args.atol, rehash=False)
    (args.out/"comparison.json").write_text(json.dumps(result["comparisons"], indent=2)+"\n")
    for row in result["comparisons"]:
        if not row["accepted"]:
            changed = [k for k in ("model", "optimizer") if row[k]["mismatches"]]
            raise ValueError(f"step {row['step']} differs in {changed}, inspect comparison.json")
    (args.out/"result.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    return result


def summary(out, inputs, arms, atol, *, rehash):
    result = compare(out, inputs, arms, atol, rehash=rehash)
    result.update(nsys=inputs["nsys"], batches=len(inputs["groups"]))
    for mode, arm in arms.items():
        result[mode] = {k:v for k,v in arm.items() if k != "requests"}
    if result["accepted"] and not inputs["nsys"]:
        fresh, worker = arms["fresh"], arms["worker"]
        result["speedup"] = fresh["process_seconds"] / worker["process_seconds"]
        result["warm_speedup"] = fresh["warm_seconds"] / worker["warm_seconds"]
    return result


def recheck(out, atol=0.):
    """Re-hash both saved trajectories and re-evaluate tolerance without writing or launching."""
    check_atol(atol)
    out = Path(out)
    inputs = read(out/"plan.json")
    arms = {mode:read(out/mode/"timings.json") for mode in ("fresh", "worker")}
    for arm in arms.values():
        phases = Counter()
        for i, row in enumerate(arm["requests"], 1):
            check_timing(row, inputs["first_step"] + i*inputs["epochs"])
            phases.update(row["phase_seconds"])
        require(math.isfinite(arm["process_seconds"]) and arm["process_seconds"] > 0.
                and arm["phase_seconds"] == dict(phases)
                and arm["warm_seconds"] == sum(row["wall_seconds"] for row in arm["requests"][1:]),
                "inconsistent timing aggregates")
    return summary(out, inputs, arms, atol, rehash=True)


if __name__ == "__main__":
    result = benchmark(arguments())
    for row in result.get("comparisons", []):
        for kind in ["model", "optimizer"]:
            row[kind].pop("tensors")
    print(json.dumps(result, indent=2))

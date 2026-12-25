#!/usr/bin/env python3
"""Compare AdamW storage and FP8 training on the synthetic rotary decoder.
Print JSON commands by default. Only --gpu runs device measurements.
"""
import argparse
import json
import math
import os
import re
from statistics import median
import subprocess
import sys


def options(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--gpu", action="store_true", help="run on the available CUDA device")
    mode.add_argument("--plan-only", action="store_true", help="run just the CPU memory planner")
    p.add_argument("--dry-run", action="store_true", help="preview commands without launching the probe")
    p.add_argument("--probe", default="target/release/examples/rotary_decoder_probe")
    p.add_argument("--model", default="32m", choices=["32m", "126m", "250m", "350m", "500m"])
    p.add_argument("--sequence", type=int, default=128,
                   choices=[128, 256, 512, 1024, 1536, 2048, 3072, 4096, 8192])
    p.add_argument("--steps", type=int, default=10, help="total steps including warmup")
    p.add_argument("--warmup", type=int, default=2, help="exclude these steps from timing medians")
    p.add_argument("--accumulations", type=int, default=1)
    p.add_argument("--microbatch-rows", type=int, default=1)
    p.add_argument("--checkpoint-blocks", type=int)
    p.add_argument("--agent", action="store_true",
                   help="masked weighted loss, local window 512, every fourth layer global")
    p.add_argument("--fused-only", action="store_true", help="skip dense and staged optimizer controls")
    p.add_argument("--autotune-matmuls", action="store_true",
                   help="compare BF16 fused with search, repeat if TNSR_AUTOTUNE_CACHE_DIR is set")
    p.add_argument("--fp8-weight-cache", action="store_true", help="add cached FP8 controls")
    args = p.parse_args(argv)
    if not 0 <= args.warmup < args.steps:
        p.error("require 0 <= warmup < steps")
    if args.accumulations < 1 or (args.fp8_weight_cache and args.accumulations < 2):
        p.error("use positive accumulations and at least two with --fp8-weight-cache")
    if args.microbatch_rows < 1 or (args.checkpoint_blocks is not None and args.checkpoint_blocks < 1):
        p.error("microbatch rows and checkpoint interval must be positive")
    if args.plan_only and args.autotune_matmuls:
        p.error("measurement needs a GPU, omit --autotune-matmuls for CPU planning")
    return args


def commands(args):
    common = [args.probe, str(args.sequence), "--model", args.model, "--streaming-swiglu",
              "--steps", str(args.steps), "--accumulations", str(args.accumulations)]
    common.extend(["--microbatch-rows", str(args.microbatch_rows)])
    if args.agent:
        common.extend(["--agent-loss", "--window", "512", "--global-every", "4"])
    if args.checkpoint_blocks:
        common.extend(["--checkpoint-blocks", str(args.checkpoint_blocks)])
    if args.plan_only:
        common.append("--plan-only")
    modes = {"bf16": [], "fp8": ["--native-fp8"]}
    if args.fp8_weight_cache:
        modes["fp8_cached"] = ["--native-fp8", "--fp8-weight-cache"]
    for compute, flags in modes.items():
        for state, storage in [("dense", []), ("packed", ["--packed-moments"]),
                               ("fused", ["--fused-packed-adamw"])]:
            if not args.fused_only or state == "fused":
                yield f"{compute}_{state}", common + flags + storage
    if args.autotune_matmuls:
        tuned = common + ["--fused-packed-adamw", "--autotune-matmuls"]
        yield "bf16_tuned_fused", tuned
        if os.environ.get("TNSR_AUTOTUNE_CACHE_DIR"):
            yield "bf16_tuned_repeat_fused", tuned


def fields(line):
    return dict(item.split("=", 1) for item in line.split() if "=" in item)


def summarize(args, name, output):
    lines = output.splitlines()
    headers = {}
    for line in lines:
        if line.startswith(("parameters=", "optimizer=", "moment_bits=", "fused_packed_adamw=", "agent_loss=", "setup_s=")):
            headers.update(fields(line))
    if (int(headers["sequence"]) != args.sequence or headers["optimizer"] != "adamw"
            or int(headers["moment_bits"]) != (32 if name.endswith("_dense") else 8)
            or headers["fused_packed_adamw"] != str(name.endswith("_fused")).lower()):
        raise ValueError("probe shape or optimizer mismatch")
    tokens = args.sequence * args.microbatch_rows * args.accumulations
    if (int(headers["rows"]) != args.microbatch_rows or int(headers["positions_per_update"]) != tokens
            or headers["agent_loss"] != str(args.agent).lower()
            or int(headers["checkpoint_interval"]) != (args.checkpoint_blocks or 0)):
        raise ValueError("probe objective, batch or checkpoint mismatch")
    result = dict(parameters=int(headers["parameters"]))
    tuning = [json.loads(line.split("=", 1)[1]) for line in lines if line.startswith("autotune=")]
    if len(tuning) != int(name.startswith("bf16_tuned_")):
        raise ValueError("unexpected schedule search mode")
    if tuning:
        reports = tuning[0]["reports"]
        result["autotune"] = dict(tuning[0], disk_hits=sum("disk=hit" in r for r in reports),
                                  disk_misses=sum("disk=miss" in r for r in reports))
    cached = name.startswith("fp8_cached_")
    fp8 = [line for line in lines if line.startswith("native_fp8=")]
    if len(fp8) != int(name.startswith("fp8_")):
        raise ValueError("unexpected FP8 mode")
    if fp8:
        # The planner prints JSON and the device probe prints Rust Debug.
        info = {k: int(v) for k, v in re.findall(r'(\w+)"?:\s*(\d+)', fp8[0])}
        if (min(info[k] for k in ("forward", "input_gradient", "weight_gradient")) <= 0
                or (info["cached_weight_packs"] > 0) != cached):
            raise ValueError("FP8 contractions or weight cache missing")
        result["fp8"] = info

    steps = [fields(line) for line in lines if line.startswith("step=")]
    if args.plan_only:
        if steps:
            raise ValueError("unexpected device measurements in plan")
        plan, = (fields(line) for line in lines if line.startswith("microbatch_rows="))
        payload = json.loads(plan["logical_plan"])
        total = int(plan["estimated_bytes"])
        if int(plan["microbatch_rows"]) != args.microbatch_rows or total <= 0 or sum(payload.values()) != total:
            raise ValueError("inconsistent memory estimate")
        stream = [fields(line) for line in lines if line.startswith("streaming_estimated_bytes=")]
        if stream:
            streaming, = stream
            adjusted = int(streaming["streaming_estimated_bytes"])
            graph = int(streaming["streaming_graph_bytes"])
            if graph <= 0 or adjusted != total - payload["graph_bytes"] + graph:
                raise ValueError("inconsistent streaming estimate")
            result.update(streaming_graph_bytes=graph, streaming_estimated_mib=adjusted / 2**20)
        return dict(result, logical_plan=payload, estimated_mib=total / 2**20)

    if [int(s["step"]) for s in steps] != list(range(1, args.steps + 1)):
        raise ValueError("missing or out-of-order steps")
    result["setup_s"] = float(headers["setup_s"])
    if not math.isfinite(result["setup_s"]) or result["setup_s"] < 0:
        raise ValueError("invalid setup time")
    traces = []
    for s in steps:
        row = {k: float(s[k]) for k in ("loss", "grad_norm", "seconds", "tokens_per_s")}
        if not all(math.isfinite(x) for x in row.values()) or min(row.values()) <= 0:
            raise ValueError("nonfinite or nonpositive sample")
        for key in ("step", "pool_used_high_mib", "pool_reserved_high_mib", "kernel_launches"):
            row[key] = int(s[key])
        if row["kernel_launches"] <= 0 or not 0 < row["pool_used_high_mib"] <= row["pool_reserved_high_mib"]:
            raise ValueError("invalid launch or pool counts")
        # The probe rounds elapsed seconds to 8 decimals and throughput to an integer.
        error = abs(row["seconds"] * row["tokens_per_s"] - tokens)
        if error > row["seconds"] * 0.51 + row["tokens_per_s"] * 5.1e-9:
            raise ValueError("timing does not match accumulation count")
        traces.append(row)
    counters = [fields(line) for line in lines if line.startswith("fp8_weight_cache_hits=")]
    if len(counters) != (args.steps if cached else 0):
        raise ValueError("missing or unexpected cache counters")
    for row, counts in zip(traces, counters):
        hits, misses = int(counts["fp8_weight_cache_hits"]), int(counts["fp8_weight_cache_misses"])
        if hits != row["step"] * (args.accumulations - 1) or misses != row["step"]:
            raise ValueError("unexpected weight pack reuse across optimizer updates")
        row.update(cache_hits=hits, cache_misses=misses)
    steady = traces[args.warmup:]
    return dict(result, steps=traces, median_tokens_per_s=median(s["tokens_per_s"] for s in steady),
                median_kernel_launches=median(s["kernel_launches"] for s in steady),
                peak_pool_used_mib=max(s["pool_used_high_mib"] for s in traces),
                peak_pool_reserved_mib=max(s["pool_reserved_high_mib"] for s in traces),
                first_loss=traces[0]["loss"], last_loss=traces[-1]["loss"],
                last_grad_norm=traces[-1]["grad_norm"], max_grad_norm=max(s["grad_norm"] for s in traces))


def run(args):
    preview = args.dry_run or not (args.gpu or args.plan_only)
    results = {}
    for name, cmd in commands(args):
        row = results[name] = dict(command=cmd)
        if preview:
            continue
        print(f"Running {name}", file=sys.stderr, flush=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="") if args.plan_only else None
        log = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True, env=env, timeout=1800)
        row.update(summarize(args, name, log.stdout))
        baseline = "bf16_fused" if args.fused_only else "bf16_dense"
        base = results[baseline]
        if row["parameters"] != base["parameters"]:
            raise ValueError("parameter count changed")
        if args.plan_only:
            row[f"estimated_mib_saved_vs_{baseline}"] = base["estimated_mib"] - row["estimated_mib"]
        else:
            row[f"speedup_vs_{baseline}"] = row["median_tokens_per_s"] / base["median_tokens_per_s"]
            row[f"pool_mib_saved_vs_{baseline}"] = base["peak_pool_used_mib"] - row["peak_pool_used_mib"]
            # Compare each optimized path with its directly corresponding control.
            controls = []
            if name == "bf16_tuned_repeat_fused":
                controls.append("bf16_tuned_fused")
            if name.endswith("_fused") and name != "bf16_fused":
                controls.append("bf16_fused")
            if name.endswith("_fused") and name.replace("_fused", "_packed") in results:
                controls.append(name.replace("_fused", "_packed"))
            if name.startswith("fp8_cached_"):
                controls.append(name.replace("_cached", ""))
            for ref in controls:
                other = results[ref]
                pairs = list(zip(row["steps"], other["steps"]))
                row.setdefault("comparisons", {})[ref] = dict(
                    setup_seconds_saved=other["setup_s"] - row["setup_s"],
                    speedup=row["median_tokens_per_s"] / other["median_tokens_per_s"],
                    pool_used_mib_saved=other["peak_pool_used_mib"] - row["peak_pool_used_mib"],
                    launches_removed=other["median_kernel_launches"] - row["median_kernel_launches"],
                    max_loss_delta=max(abs(a["loss"] - b["loss"]) for a, b in pairs),
                    max_norm_delta=max(abs(a["grad_norm"] - b["grad_norm"]) for a, b in pairs))
    return dict(dry_run=preview, plan_only=args.plan_only, model=args.model, sequence=args.sequence,
                accumulations=args.accumulations, microbatch_rows=args.microbatch_rows, agent=args.agent,
                checkpoint_blocks=args.checkpoint_blocks, steps=args.steps, warmup=args.warmup, results=results)


if __name__ == "__main__":
    try:
        print(json.dumps(run(options(None)), indent=2, allow_nan=False))
    except (OSError, subprocess.SubprocessError, KeyError, ValueError, TypeError) as exc:
        sys.exit(f"rotary decoder comparison failed: {exc}")
